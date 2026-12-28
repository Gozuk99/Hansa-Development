from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
import unittest
from unittest import mock

from training.tou_schedule import (
    ES_CONTINUOUS,
    ES_SYSTEM_REQUIRED,
    PACIFIC,
    TrainingSchedule,
    current_schedule,
    keep_windows_awake,
    next_batch_start,
    pacific_time,
    pause_training,
    split_windows,
    tariff_holidays,
    use_training_schedule,
)


class FakeClock:
    def __init__(self, wall):
        self.wall = wall
        self.waits = []
        self.awake = 0
        self.events = []

    def now(self):
        return self.wall

    def wait(self, seconds):
        assert self.awake == 1
        assert 0 < seconds <= 60
        self.waits.append(seconds)
        self.wall += timedelta(seconds=seconds)

    @contextmanager
    def keep_awake(self):
        assert self.awake == 0
        self.awake += 1
        self.events.append("awake")
        try:
            yield
        finally:
            self.awake -= 1
            self.events.append("restored")

    def schedule(self):
        return TrainingSchedule(
            clock=self.now,
            wait=self.wait,
            keep_awake=self.keep_awake,
            report=self.events.append,
        )


class TariffCalendarTests(unittest.TestCase):
    def test_tariff_holidays_and_observed_days(self):
        self.assertEqual(
            tariff_holidays(2026),
            frozenset(
                date(2026, month, day)
                for month, day in (
                    (1, 1),
                    (2, 16),
                    (5, 25),
                    (7, 4),
                    (9, 7),
                    (11, 11),
                    (11, 26),
                    (12, 25),
                )
            ),
        )
        self.assertFalse(split_windows(date(2027, 7, 5)))  # Sunday holiday observed Monday
        self.assertTrue(split_windows(date(2026, 7, 3)))  # Saturday holiday not shifted
        self.assertTrue(split_windows(date(2027, 12, 24)))  # Saturday Christmas not shifted
        self.assertFalse(split_windows(date(2027, 12, 25)))
        self.assertTrue(split_windows(date(2026, 1, 19)))  # MLK isn't a tariff holiday
        self.assertTrue(split_windows(date(2026, 6, 19)))  # neither is Juneteenth
        self.assertFalse(split_windows(date(2026, 12, 27)))

    def test_batch_start_soft_cutoffs(self):
        day = datetime(2026, 12, 28)
        tomorrow = datetime(2026, 12, 29)
        for hour, minute, expected in (
            (0, 0, None),
            (5, 29, None),
            (5, 30, day.replace(hour=10)),
            (6, 0, day.replace(hour=10)),
            (9, 59, day.replace(hour=10)),
            (10, 0, None),
            (13, 29, None),
            (13, 30, tomorrow),
            (14, 0, tomorrow),
            (23, 59, tomorrow),
        ):
            with self.subTest(hour=hour, minute=minute):
                self.assertEqual(next_batch_start(day.replace(hour=hour, minute=minute)), expected)

    def test_weekends_and_holidays_do_not_have_a_morning_gap(self):
        for day in (datetime(2026, 12, 26), datetime(2026, 12, 25), datetime(2027, 7, 5)):
            for hour in (5, 6, 8, 9, 10, 13):
                self.assertIsNone(next_batch_start(day.replace(hour=hour)))
            self.assertEqual(next_batch_start(day.replace(hour=14)), day + timedelta(days=1))

    def test_pacific_dst_and_windows_tzdata_fallback(self):
        instants = (
            (datetime(2026, 3, 8, 9, 59, tzinfo=UTC), 1, 59, -8),
            (datetime(2026, 3, 8, 10, 0, tzinfo=UTC), 3, 0, -7),
            (datetime(2026, 11, 1, 8, 59, tzinfo=UTC), 1, 59, -7),
            (datetime(2026, 11, 1, 9, 0, tzinfo=UTC), 1, 0, -8),
        )
        for fallback in (False, True):
            with mock.patch("training.tou_schedule.PACIFIC", None if fallback else PACIFIC):
                for instant, hour, minute, offset in instants:
                    local = pacific_time(instant)
                    self.assertEqual(
                        (local.hour, local.minute, local.utcoffset().total_seconds() / 3600),
                        (hour, minute, offset),
                    )
        # 6 AM is always local Pacific, not a hard-coded UTC instant.
        self.assertEqual(pacific_time(datetime(2026, 7, 6, 13, tzinfo=UTC)).hour, 6)
        self.assertEqual(pacific_time(datetime(2026, 12, 28, 14, tzinfo=UTC)).hour, 6)


class ScheduleTests(unittest.TestCase):
    def test_setup_crossing_final_cutoff_waits_to_next_day_without_false_stop(self):
        clock = FakeClock(datetime(2026, 12, 28, 13, 29))
        schedule = clock.schedule()
        schedule.prepare()
        self.assertFalse(schedule.batch_started)
        clock.wall = datetime(2026, 12, 28, 13, 30)
        self.assertTrue(schedule.before_batch())
        self.assertEqual(schedule.session_day, date(2026, 12, 29))
        self.assertEqual(clock.wall, datetime(2026, 12, 29, 0))
        self.assertFalse(schedule.stop_after_batch())

    def test_setup_generation_holds_after_morning_soft_cutoff(self):
        clock = FakeClock(datetime(2026, 12, 28, 5, 29))
        schedule = clock.schedule()
        schedule.prepare()
        clock.wall = datetime(2026, 12, 28, 5, 31)
        schedule.pause_active()
        self.assertEqual(clock.wall, datetime(2026, 12, 28, 10))
        self.assertFalse(schedule.batch_started)
        self.assertTrue(schedule.before_batch())

    def test_idle_wait_synchronizes_pending_gpu_work_once_not_hot_path(self):
        clock = FakeClock(datetime(2026, 12, 28, 5))
        schedule = clock.schedule()
        with mock.patch("training.tou_schedule.finish_pending_cuda_work") as sync:
            self.assertTrue(schedule.before_batch())
            schedule.pause_active()
            sync.assert_not_called()
            clock.wall = datetime(2026, 12, 28, 6)
            schedule.pause_active()
            sync.assert_called_once_with()

    def test_first_launch_in_morning_gap_waits_to_ten_and_arms_same_day(self):
        clock = FakeClock(datetime(2026, 12, 28, 7))
        schedule = clock.schedule()
        self.assertTrue(schedule.before_batch())
        self.assertEqual(clock.wall, datetime(2026, 12, 28, 10))
        self.assertEqual(sum(clock.waits), 3 * 3600)
        self.assertEqual(schedule.session_day, date(2026, 12, 28))
        self.assertEqual(clock.events.count("awake"), 1)
        self.assertEqual(clock.events.count("restored"), 1)
        self.assertFalse(schedule.stop_after_batch())

    def test_evening_launch_waits_to_midnight_then_trains(self):
        clock = FakeClock(datetime(2026, 12, 28, 23, 55))
        schedule = clock.schedule()
        self.assertTrue(schedule.before_batch())
        self.assertEqual(clock.wall, datetime(2026, 12, 29, 0))
        self.assertEqual(schedule.session_day, date(2026, 12, 29))
        self.assertFalse(schedule.stop_after_batch())

    def test_active_morning_batch_can_finish_in_reserve_but_pauses_at_six(self):
        clock = FakeClock(datetime(2026, 12, 28, 5, 29))
        schedule = clock.schedule()
        self.assertTrue(schedule.before_batch())
        clock.wall = datetime(2026, 12, 28, 5, 59, 59)
        with use_training_schedule(schedule):
            self.assertIs(current_schedule(), schedule)
            pause_training()
            self.assertEqual(clock.waits, [])
            clock.wall += timedelta(seconds=1)
            pause_training()
            self.assertEqual(clock.wall, datetime(2026, 12, 28, 10))
        self.assertIsNone(current_schedule())
        self.assertEqual(sum(clock.waits), 4 * 3600)
        self.assertFalse(schedule.stop_after_batch())

    def test_completed_morning_batch_waits_until_ten_instead_of_sleeping(self):
        clock = FakeClock(datetime(2026, 12, 28, 5, 0))
        schedule = clock.schedule()
        self.assertTrue(schedule.before_batch())
        clock.wall = datetime(2026, 12, 28, 5, 30)
        self.assertFalse(schedule.stop_after_batch())
        self.assertTrue(schedule.before_batch())
        self.assertEqual(clock.wall, datetime(2026, 12, 28, 10))
        self.assertEqual(sum(clock.waits), 4.5 * 3600)

    def test_afternoon_overrun_finishes_without_wait_and_stops_new_batches(self):
        for day in (datetime(2026, 12, 28), datetime(2026, 12, 26)):
            clock = FakeClock(day.replace(hour=13, minute=29))
            schedule = clock.schedule()
            self.assertTrue(schedule.before_batch())
            clock.wall = day.replace(hour=13, minute=30)
            self.assertTrue(schedule.stop_after_batch())
            clock.wall = day.replace(hour=14, minute=17)
            schedule.pause_active()
            self.assertEqual(clock.waits, [])
            self.assertTrue(schedule.stop_after_batch())
            self.assertFalse(schedule.before_batch())

    def test_teacher_reserve_defers_whole_optional_teacher_to_ten(self):
        clock = FakeClock(datetime(2026, 12, 28, 5, 20))
        schedule = clock.schedule()
        self.assertTrue(schedule.before_batch())
        clock.wall = datetime(2026, 12, 28, 5, 54)
        schedule.pause_active(reserve_seconds=300)
        self.assertEqual(clock.waits, [])
        clock.wall += timedelta(minutes=1)
        schedule.pause_active(reserve_seconds=300)
        self.assertEqual(clock.wall, datetime(2026, 12, 28, 10))

    def test_weekend_active_batch_runs_through_six_and_does_not_wait(self):
        clock = FakeClock(datetime(2026, 12, 26, 5, 20))
        schedule = clock.schedule()
        self.assertTrue(schedule.before_batch())
        clock.wall = datetime(2026, 12, 26, 8)
        schedule.pause_active()
        self.assertTrue(schedule.before_batch())
        self.assertEqual(clock.waits, [])

    def test_wake_after_cutoff_does_not_start_another_batch(self):
        clock = FakeClock(datetime(2026, 12, 28, 5, 1))
        schedule = clock.schedule()
        self.assertTrue(schedule.before_batch())
        clock.wall = datetime(2026, 12, 28, 6)
        # Unexpected manual suspend/clock jump while waiting.
        clock.wait = lambda _: setattr(clock, "wall", datetime(2026, 12, 28, 13, 31))
        schedule.wait = clock.wait
        self.assertFalse(schedule.before_batch())
        self.assertTrue(schedule.stop_after_batch())

    @mock.patch("training.tou_schedule.sys.platform", "win32")
    @mock.patch("training.tou_schedule.ctypes.WinDLL", create=True)
    def test_windows_awake_request_restored_even_on_exception(self, dll):
        set_state = dll.return_value.SetThreadExecutionState
        set_state.return_value = ES_CONTINUOUS
        with self.assertRaisesRegex(ValueError, "interrupted"):
            with keep_windows_awake():
                raise ValueError("interrupted")
        self.assertEqual(
            set_state.call_args_list,
            [
                mock.call(ES_CONTINUOUS | ES_SYSTEM_REQUIRED),
                mock.call(ES_CONTINUOUS),
            ],
        )
