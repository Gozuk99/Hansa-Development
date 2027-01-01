from copy import deepcopy
from unittest import TestCase
from game.action_codec import DEFAULT_ACTION_CODEC as C
from game.action_schema import ACTION_SPACE_SIZE, BONUS_MARKER_SLOT_BY_TYPE
from game.action_grant_combos import grant_combo_plan, possible_single_grant_win
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.structured_actions import BonusMarkerInteraction
from map_data.map_attributes import BonusMarker


def legal(g):
    return tuple(i for i, v in enumerate(g.ai_action_mask()) if v)


def marker(name):
    return C.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[name]))


def fixture(m, n, missions=False, ready=False):
    g = create_headless_game(m, n, seed=124, use_mission_cards=missions)
    p = g.current_player
    r, c = next(
        (r, c)
        for r in g.selected_map.routes
        if not r.permanent_bonus_marker
        and not r.bonus_marker
        and r.region is None
        and len(r.posts) >= 3
        and all(v.required_shape in (None, "square") for v in r.posts)
        for c in r.cities
        if c.offices and c.offices[0].shape == "square"
    )

    def spend():
        field = "personal_supply_squares" if p.personal_supply_squares else "general_stock_squares"
        setattr(p, field, getattr(p, field) - 1)

    spend()
    c.offices[0].controller = p
    for post in r.posts[: len(r.posts) if ready else len(r.posts) - 2]:
        spend()
        post.claim(p, "square")
    p.score = 19
    g.round_number = 2
    g.turn_number = n + 1
    for name in ("3Actions", "4Actions"):
        g.selected_map.bonus_marker_pool.remove(name)
        p.bonus_markers.append(BonusMarker(name, p))
    validate_game(g)
    return g


class SingleGrantWinTests(TestCase):
    def test_all_nine_public_wins_preserve_larger_marker(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    g = fixture(m, n)
                    p = g.current_player
                    self.assertTrue(possible_single_grant_win(g))
                    q = [0.0] * ACTION_SPACE_SIZE
                    res = grant_combo_plan(g, legal(g), q, legal, only_terminal_win=True)
                    self.assertIsNotNone(res)
                    idx, proof = res
                    self.assertEqual(idx, marker("3Actions"))
                    for i in (idx, *proof.steps):
                        self.assertIn(i, legal(g))
                        g.apply_ai_action(i)
                        validate_game(g)
                    self.assertTrue(g.game_end)
                    self.assertEqual(g.end_the_game(), [p])
                    self.assertTrue(any(b.type == "4Actions" for b in p.bonus_markers))

    def test_direct_win_conserves_marker_and_private_terminal_not_proved(self):
        q = [0.0] * ACTION_SPACE_SIZE
        for g in (fixture(1, 3, ready=True), fixture(1, 3, missions=True)):
            self.assertIsNone(grant_combo_plan(g, legal(g), q, legal, only_terminal_win=True))

    def test_actual_collector_selects_verified_win_before_ordinary_place(self):
        from unittest.mock import patch
        import torch
        from ai.ai_model import HansaNNOutput
        from training.self_play import SelfPlayTrainer, TrainingConfig, ActionSelection
        from tests.test_self_play_training import TinyDualHead, STATE
        from game.structured_actions import PostInteraction

        g = fixture(1, 3)
        target = next(
            r for r in g.selected_map.routes if any(v.owner is g.current_player for v in r.posts)
        )
        ordinary = next(
            i
            for i in legal(g)
            if isinstance(C.decode(i), PostInteraction)
            and g.post_context(C.decode(i).post_slot)[0] is not target
        )
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        scores[0, ordinary] = 1000
        trainer = SelfPlayTrainer(
            model=TinyDualHead(),
            config=TrainingConfig(max_actions=1, route_planning=True, disable_move_action=False),
        )

        def choose(_scores, legal_indices, *args):
            self.assertIn(ordinary, legal_indices)
            return ActionSelection(ordinary, False, 1, len(legal_indices))

        with (
            patch("training.self_play.record_shadow_policy_metrics"),
            patch("training.self_play.load_game", return_value=deepcopy(g)),
            patch.object(trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)),
            patch.object(trainer, "_select_action", side_effect=choose),
            patch.object(trainer, "_select_workflow_action", side_effect=choose),
        ):
            result = trainer.collect_game(STATE, evaluation=True, capture_action_limit=True)
        self.assertEqual(result.action_trace, (marker("3Actions"),))
        self.assertEqual(result.route_plans_committed, 1)

    def test_known_better_terminal_margin_wins_before_marker_size(self):
        from unittest.mock import patch
        from game.action_grant_combos import ActionGrantProof

        g = fixture(1, 3)
        small = ActionGrantProof((), (), (), 3, 4, 5)
        large = ActionGrantProof((), (), (), 4, 4, 6)
        with (
            patch(
                "game.action_grant_combos._grant_combo_plan",
                return_value=(marker("4Actions"), large),
            ),
            patch(
                "game.action_grant_combos._single_grant_win",
                return_value=(marker("3Actions"), small),
            ),
        ):
            self.assertEqual(
                grant_combo_plan(g, legal(g), None, legal, only_terminal_win=True),
                (marker("4Actions"), large),
            )

    def test_no_grant_for_public_terminal_loss(self):
        g = fixture(1, 3)
        rival = g.players[1]
        rival.score = 19
        for city in g.selected_map.cities:
            if (
                city.has_empty_office()
                and city.offices[0].controller is None
                and city.offices[0].shape == "square"
                and rival.personal_supply_squares + rival.general_stock_squares > 0
            ):
                field = (
                    "personal_supply_squares"
                    if rival.personal_supply_squares
                    else "general_stock_squares"
                )
                setattr(rival, field, getattr(rival, field) - 1)
                city.offices[0].controller = rival
                if g.projected_scores()[1] >= 35:
                    break
        validate_game(g)
        self.assertGreater(g.projected_scores()[1], g.projected_scores()[0])
        self.assertIsNone(
            grant_combo_plan(g, legal(g), [0.0] * ACTION_SPACE_SIZE, legal, only_terminal_win=True)
        )
