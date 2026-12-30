"""Controlled tests for observed normal Move3 acquisition credit."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC as codec
from game.game_info import Game
from game.invariants import validate_game
from game.structured_actions import RouteInteraction
from map_data.map_attributes import BonusMarker
from tests import test_self_play_training as st
from training.development_rewards import remaining_development_fraction
from training.move3_acquisition_bonus import (
    capture_move3_acquisition,
    move3_acquisition_reward,
)


def fixture(map_num=1, seats=3, kind="Move3"):
    game = Game(map_num, seats, seed=124, interactive_errors=False)
    p = game.current_player
    rs, route = next(
        (i, r)
        for i, r in enumerate(game.selected_map.routes)
        if r.bonus_marker and r.bonus_marker.type == kind
    )
    for post in route.posts:
        shape = post.required_shape or "square"
        stock = "general_stock_squares" if shape == "square" else "personal_supply_circles"
        assert getattr(p, stock) > 0
        setattr(p, stock, getattr(p, stock) - 1)
        post.claim(p, shape)
    validate_game(game)
    idx = codec.encode(RouteInteraction(rs, 0))
    assert game.ai_action_mask()[idx]
    return game, rs, idx


def pair(game, script, *, completed=False, expected_delta=0):
    runner = st.SelfPlayTrainingTests()
    with patch("training.move3_acquisition_bonus.MOVE3_ACQUISITION_BONUS", 0):
        baseline = runner._collect_scripted_reward_trace(game, script, completed=completed)
    adjusted = runner._collect_scripted_reward_trace(game, script, completed=completed)
    assert baseline.action_trace == adjusted.action_trace
    assert baseline.spent_action_count == adjusted.spent_action_count
    assert baseline.terminal_rewards == adjusted.terminal_rewards
    old = [row.immediate_reward for row in baseline.decisions]
    new = [row.immediate_reward for row in adjusted.decisions]
    assert new == [old[0] + expected_delta, *old[1:]], (old, new, expected_delta)
    for a, b in zip(baseline.decisions, adjusted.decisions):
        assert a.receives_terminal_credit == b.receives_terminal_credit
    return old, new


def deplete_to(game, remaining):
    while len(game.selected_map.bonus_marker_pool) > remaining:
        marker = game.selected_map.bonus_marker_pool.pop()
        game.players[1].used_bonus_markers.append(BonusMarker(marker, owner=game.players[1]))
    validate_game(game)


class Move3AcquisitionRewardTests(TestCase):
    def test_actual_early_and_late_claim_receipts_all_nine_cells(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                g, _, idx = fixture(m, n)
                for score, expected in ((0, 50), (10, 25), (15, 12.5), (19, 2.5)):
                    with self.subTest(map=m, players=n, score=score):
                        trial = deepcopy(g)
                        trial.players[-1].score = score
                        old, new = pair(trial, (idx,), expected_delta=expected)
                        self.assertEqual(old, [150.0])
                        self.assertEqual(new, [150.0 + expected])

    def test_marker_remaining_clock_uses_pre_action_count_and_no_type(self):
        for m in (1, 2, 3):
            g, _, idx = fixture(m, 3)
            deplete_to(g, 6)
            g.players[-1].score = 4
            self.assertAlmostEqual(remaining_development_fraction(g), 0.5)
            pair(g, (idx,), expected_delta=25)
            other = deepcopy(g)
            other.selected_map.bonus_marker_pool.reverse()
            pair(other, (idx,), expected_delta=25)
            # The closest public clock alone wins; changes to other clocks do not stack.
            g.players[-1].score = 15
            pair(g, (idx,), expected_delta=12.5)

    def test_other_ordinary_markers_do_not_get_bonus(self):
        for m in (1, 2, 3):
            for kind in ("SwapOffice", "PlaceAdjacent"):
                g, _, idx = fixture(m, 3, kind)
                pair(g, (idx,))

    def test_marker_ending_claim_keeps_ordinary_reward_only(self):
        for m in (1, 2, 3):
            g, _, idx = fixture(m, 3)
            deplete_to(g, 0)
            pair(g, (idx,), completed=True)

    def test_receipt_requires_actual_paid_acquisition_exact_identity(self):
        g, slot, idx = fixture()
        actor = g.current_player
        action = codec.decode(idx)
        receipt = capture_move3_acquisition(g, action, g.turn_phase, actor)
        self.assertIsNotNone(receipt)
        self.assertEqual(move3_acquisition_reward(g, actor, receipt, action_was_spent=False), 0)
        self.assertEqual(move3_acquisition_reward(g, actor, receipt, action_was_spent=True), 0)
        g.apply_ai_action(idx)
        self.assertEqual(move3_acquisition_reward(g, actor, receipt, action_was_spent=True), 50)
        self.assertIsNone(capture_move3_acquisition(g, action, g.turn_phase, actor))
        actor.bonus_markers.pop()
        actor.bonus_markers.append(BonusMarker("Move3", owner=actor))
        self.assertEqual(move3_acquisition_reward(g, actor, receipt, action_was_spent=True), 0)

    def test_actual_marker_activation_and_noop_do_not_double_pay(self):
        g, _, idx = fixture()
        replay = deepcopy(g)
        replay.apply_ai_action(idx)
        self.assertTrue(replay.ai_action_mask()[593])
        replay.apply_ai_action(593)
        self.assertTrue(replay.ai_action_mask()[736])
        replay.apply_ai_action(736)
        validate_game(replay)
        pair(g, (idx, 593, 736), expected_delta=50)

    def test_exchange_transfer_not_an_acquisition_bonus(self):
        from tests import test_exchange_reward_credit as exchange

        g = exchange._fixture()
        g.players[0].score = 0
        opponent = g.players[1]
        replaced = next(m for m in opponent.used_bonus_markers if m.type == "4Actions")
        g.selected_map.bonus_marker_pool.remove("Move3")
        g.selected_map.bonus_marker_pool.append("4Actions")
        replaced.type = "Move3"
        validate_game(g)
        script = (597, 731, 602)
        replay = deepcopy(g)
        for idx in script:
            self.assertTrue(replay.ai_action_mask()[idx])
            replay.apply_ai_action(idx)
            validate_game(replay)
        self.assertIn("Move3", [m.type for m in replay.players[0].bonus_markers])
        pair(g, script)

    def test_permanent_move_any2_does_not_get_normal_marker_bonus(self):
        for map_num in (2, 3):
            g = Game(map_num, 3, seed=124, interactive_errors=False)
            actor = g.current_player
            slot, route = next(
                (i, r)
                for i, r in enumerate(g.selected_map.routes)
                if r.has_permanent_bm_type == "MoveAny2"
            )
            actor.perform_upgrade("Book")
            for post in route.posts:
                shape = post.required_shape or "square"
                suffix = "circles" if shape == "circle" else "squares"
                source = next(
                    field
                    for field in (f"general_stock_{suffix}", f"personal_supply_{suffix}")
                    if getattr(actor, field) > 0
                )
                setattr(actor, source, getattr(actor, source) - 1)
                post.claim(actor, shape)
            validate_game(g)
            idx = codec.encode(RouteInteraction(slot, 0))
            self.assertTrue(g.ai_action_mask()[idx])
            pair(g, (idx,))

    def test_own_vp_trigger_does_not_pay_future_acquisition_bonus(self):
        g, slot, idx = fixture()
        actor = g.current_player
        city = g.selected_map.routes[slot].cities[0]
        office = city.offices[0]
        office.controller = actor
        office.owner_piece_shape = office.shape
        office.color = actor.color
        suffix = "circles" if office.shape == "circle" else "squares"
        field = f"personal_supply_{suffix}"
        setattr(actor, field, getattr(actor, field) - 1)
        actor.score = 19
        validate_game(g)
        pair(g, (idx,), completed=True)
