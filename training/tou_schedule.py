"""Windows curriculum scheduling for SDG&E residential TOU-DR1.

Weekdays: midnight–6 AM and 10 AM–2 PM. Weekends and tariff holidays:
midnight–2 PM. Start no new batch in the final 30 minutes of either window.
An afternoon batch already underway is allowed to finish and save.
"""

from __future__ import annotations

import ctypes
import sys
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime, time, timedelta, timezone
from functools import lru_cache
from time import perf_counter, sleep
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

MORNING_SOFT = time(5, 30)
MORNING_HARD = time(6)
MORNING_RESUME = time(10)
FINAL_SOFT = time(13, 30)
WAIT_INTERVAL_SECONDS = 60
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

try:
    PACIFIC = ZoneInfo("America/Los_Angeles")
except ZoneInfoNotFoundError:
    # Windows Python may have no IANA database or tzdata package. Current US
    # Pacific DST rules (in force since 2007) avoid another dependency.
    PACIFIC = None


def _nth_weekday(year, month, weekday, occurrence):
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (occurrence - 1))


def pacific_time(instant):
    """Convert an aware instant to California wall time, even without tzdata."""
    if PACIFIC is not None:
        return instant.astimezone(PACIFIC)
    utc = instant.astimezone(UTC)
    dst_start = datetime.combine(_nth_weekday(utc.year, 3, 6, 2), time(10), UTC)
    dst_end = datetime.combine(_nth_weekday(utc.year, 11, 6, 1), time(9), UTC)
    daylight = dst_start <= utc < dst_end
    return utc.astimezone(
        timezone(timedelta(hours=-7 if daylight else -8), "PDT" if daylight else "PST")
    )


def pacific_now():
    return pacific_time(datetime.now(UTC))


@lru_cache(maxsize=4)
def tariff_holidays(year):
    # SDG&E tariff holidays: Sunday fixed holidays are observed Monday;
    # Saturday fixed holidays do NOT shift to Friday. This is not the
    # federal employee holiday calendar (e.g. no MLK Day or Juneteenth).
    fixed = [date(year, month, day) for month, day in ((1, 1), (7, 4), (11, 11), (12, 25))]
    observed = [day + timedelta(days=1) for day in fixed if day.weekday() == 6]
    memorial = date(year, 5, 31)
    memorial -= timedelta(days=memorial.weekday())
    return frozenset(
        fixed
        + observed
        + [
            _nth_weekday(year, 2, 0, 3),  # Presidents' Day
            memorial,
            _nth_weekday(year, 9, 0, 1),  # Labor Day
            _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        ]
    )


def split_windows(day):
    return day.weekday() < 5 and day not in tariff_holidays(day.year)


def next_batch_start(now):
    """Return a naive Pacific wall deadline, or None while starts are allowed."""
    now = now.replace(tzinfo=None)
    if now.time() >= FINAL_SOFT:
        return datetime.combine(now.date() + timedelta(days=1), time.min)
    if split_windows(now.date()) and MORNING_SOFT <= now.time() < MORNING_RESUME:
        return datetime.combine(now.date(), MORNING_RESUME)
    return None


@contextmanager
def keep_windows_awake():
    """Prevent idle system sleep while this thread waits; restore on exit."""
    if sys.platform != "win32":
        yield
        return
    execution_state = ctypes.WinDLL("kernel32.dll", use_last_error=True).SetThreadExecutionState
    execution_state.argtypes = (ctypes.c_uint32,)
    execution_state.restype = ctypes.c_uint32
    previous = execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    if not previous:
        # Do not discard an in-progress game if Windows refuses the temporary
        # awake request. Training remains paused, but manual wake may be needed.
        warnings.warn(
            "Windows could not prevent idle sleep during the training pause.",
            RuntimeWarning,
            stacklevel=2,
        )
        yield
        return
    try:
        yield
    finally:
        # Restore the caller's previous continuous state, not system settings.
        if not execution_state(previous | ES_CONTINUOUS):
            warnings.warn(
                "Could not restore Windows execution state.", RuntimeWarning, stacklevel=2
            )


def finish_pending_cuda_work():
    """Synchronize only at a real idle boundary, never on each interaction."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()


class TrainingSchedule:
    def __init__(
        self, *, clock=pacific_now, wait=sleep, keep_awake=keep_windows_awake, report=print
    ):
        self.clock = clock
        self.wait = wait
        self.keep_awake = keep_awake
        self.report = report
        self.session_day = None
        self.batch_started = False
        self.final_deadline = None
        self.morning_deadline = None
        self.morning_resume = None
        self.paused_seconds = 0.0

    def _wall(self):
        return self.clock().replace(tzinfo=None)

    def _wait(self, deadline_for):
        now = self._wall()
        deadline = deadline_for(now)
        if deadline is None:
            return
        finish_pending_cuda_work()
        now = self._wall()
        deadline = deadline_for(now)
        if deadline is None:
            return
        started = perf_counter()
        self.report(
            f"TOU-DR1: pausing training until {deadline:%Y-%m-%d %I:%M %p} Pacific; "
            "computer stays awake."
        )
        with self.keep_awake():
            while deadline is not None:
                # Re-read wall time after a bounded non-busy wait. Clock
                # corrections, DST, or waking the PC cannot bypass the gate.
                self.wait(min(WAIT_INTERVAL_SECONDS, max(0.001, (deadline - now).total_seconds())))
                now = self._wall()
                deadline = deadline_for(now)
        self.paused_seconds += perf_counter() - started
        self.report("TOU-DR1: training pause ended.")

    def stop_after_batch(self):
        return self.final_deadline is not None and self._wall() >= self.final_deadline

    def prepare(self):
        """Allow expensive setup only in a batch-start window, before first batch."""
        if self.batch_started:
            return
        while True:
            self._wait(next_batch_start)
            now = self._wall()
            if next_batch_start(now) is None:
                break
        self.session_day = now.date()
        self.final_deadline = datetime.combine(self.session_day, FINAL_SOFT)
        self.morning_deadline = self.morning_resume = None
        if split_windows(self.session_day):
            self.morning_deadline = datetime.combine(self.session_day, MORNING_HARD)
            self.morning_resume = datetime.combine(self.session_day, MORNING_RESUME)

    def before_batch(self):
        """Wait for an allowed batch start, or stop after an earlier saved batch."""
        if not self.batch_started:
            # Setup could have crossed a cutoff. Recheck rather than treating a
            # not-yet-started first batch as the day's finished final batch.
            self.prepare()
            self.batch_started = True
            return True

        def deadline_for(now):
            # If a clock correction/wake crossed the afternoon cutoff,
            # return to the caller to stop, not start another day's batch.
            if now >= self.final_deadline:
                return None
            return next_batch_start(now)

        self._wait(deadline_for)
        return not self.stop_after_batch()

    def pause_active(self, *, reserve_seconds=0):
        """Pause a live batch only at a morning boundary, retaining its state."""
        if not self.batch_started:
            if self.session_day is not None:
                self.prepare()
            return
        if self.morning_deadline is None:
            return
        # This check is on the interaction hot path. Do not create new
        # callbacks or timers unless we actually approach the morning boundary.
        earliest_pause = self.morning_deadline
        if reserve_seconds:
            earliest_pause -= timedelta(seconds=reserve_seconds)
        now = self._wall()
        if not earliest_pause <= now < self.morning_resume:
            # The user explicitly permits the final afternoon batch to finish
            # even beyond 2 PM. No next batch starts after final cutoff.
            return

        def deadline_for(now):
            return self.morning_resume if earliest_pause <= now < self.morning_resume else None

        self._wait(deadline_for)


_ACTIVE_SCHEDULE = ContextVar("curriculum_tou_schedule", default=None)


@contextmanager
def use_training_schedule(schedule):
    """Scope timing gates to one CLI run, not standalone engine/tests."""
    token = _ACTIVE_SCHEDULE.set(schedule)
    try:
        yield
    finally:
        _ACTIVE_SCHEDULE.reset(token)


def current_schedule():
    return _ACTIVE_SCHEDULE.get()


def pause_training(*, reserve_seconds=0):
    schedule = current_schedule()
    if schedule is not None:
        schedule.pause_active(reserve_seconds=reserve_seconds)


def paused_seconds():
    schedule = current_schedule()
    return schedule.paused_seconds if schedule is not None else 0.0
