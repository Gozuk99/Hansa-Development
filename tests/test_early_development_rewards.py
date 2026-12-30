"""Early development should compete with offices without changing game scoring."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from game.game_info import Game
from game.game_runner import configure_simulation_rules
from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import RouteInteraction
from training.prepared_opening import PreparedOpeningGoal, goal_is_useful, prepare_opening
from training.self_play import (
    EARLY_DEVELOPMENT_UPGRADE_BONUS,
    SelfPlayTrainer,
    TrainingConfig,
    early_development_window,
    intermediate_ability_upgrade_reward,
)
from tests.test_map2_opening_practice import FrozenOpeningQ


def opening(map_num, count, seed):
    game = Game(map_num, count, seed=seed, interactive_errors=False)
    configure_simulation_rules(
        game,
        explicit_bonus_end_turn=True,
        britannia_rules_version=1,
        green_city_tribute_rules_version=2,
    )
    return game


class EarlyDevelopmentRewardTests(TestCase):
    def test_each_game_end_clock_independently_ends_the_bonus(self):
        for map_num in (1, 2, 3):
            for count in (3, 4, 5):
                with self.subTest(map=map_num, players=count):
                    base = opening(map_num, count, 711000 + map_num * 10 + count)
                    self.assertTrue(early_development_window(base))
                    # Late turn number alone cannot make a stalled board mature.
                    base.round_number = 99
                    self.assertTrue(early_development_window(base))
                    base.players[-1].score = 10
                    base.selected_map.bonus_marker_pool = base.selected_map.bonus_marker_pool[:6]
                    base.current_full_cities_count = (base.selected_map.max_full_cities - 1) // 2
                    self.assertTrue(early_development_window(base))

                    for clock in ("score", "markers", "cities", "terminal"):
                        game = deepcopy(base)
                        if clock == "score":
                            game.players[-1].score = 11
                        elif clock == "markers":
                            game.selected_map.bonus_marker_pool.pop()
                        elif clock == "cities":
                            game.current_full_cities_count += 1
                        else:
                            game.game_end_pending_immediate_resolution = True
                        self.assertFalse(early_development_window(game), clock)

    def test_bonus_applies_to_actual_intermediate_track_changes_only(self):
        before = ("WHITE", 2, 0, 3)
        for after, ordinary in (
            (("ORANGE", 2, 0, 3), 250),
            (("WHITE", 3, 0, 3), 250),
            (("WHITE", 2, 1, 3), 400),
            (("WHITE", 2, 0, 5), 250),
            (before, 0),
        ):
            with self.subTest(after=after):
                self.assertEqual(intermediate_ability_upgrade_reward(before, after), ordinary)
                self.assertEqual(
                    intermediate_ability_upgrade_reward(before, after, early_development=True),
                    ordinary + (EARLY_DEVELOPMENT_UPGRADE_BONUS if ordinary else 0),
                )
        self.assertEqual(
            intermediate_ability_upgrade_reward(
                ("WHITE", 2, 4, 3), ("WHITE", 2, 5, 3), early_development=True
            ),
            0,
        )

    @staticmethod
    def one_claim_reward(game, goals, goal, *, early=None):
        """Capture the real trainer's first completed action without training an unfinished game."""
        trainer = SelfPlayTrainer(FrozenOpeningQ(), TrainingConfig(max_actions=1))
        raw = []
        complete = trainer._complete_trajectory

        def record(decisions, *args, **kwargs):
            raw.extend(decisions)
            return complete(decisions, *args, **kwargs)

        with (
            patch("training.self_play.load_game", return_value=deepcopy(game)),
            patch.object(trainer, "_complete_trajectory", side_effect=record),
        ):
            if early is None:
                result = trainer.collect_game(
                    "in-memory",
                    prepared_opening_goals=(goal, *goals[1:]),
                    prepared_opening_force=True,
                    capture_action_limit=True,
                )
            else:
                with patch("training.self_play.early_development_window", return_value=early):
                    result = trainer.collect_game(
                        "in-memory",
                        prepared_opening_goals=(goal, *goals[1:]),
                        prepared_opening_force=True,
                        capture_action_limit=True,
                    )
        assert not result.completed and len(raw) == 1 and raw[0].action_index == goal.action_index
        return raw[0].immediate_reward

    def test_real_prepared_claims_across_all_nine_cells(self):
        # Distinct real prepared boards; no synthetic reward or illegal forced action.
        for map_num in (1, 2, 3):
            for count in (3, 4, 5):
                with self.subTest(map=map_num, players=count):
                    for offset in range(80):
                        game = opening(
                            map_num, count, 932001000 + map_num * 10000 + count * 100 + offset
                        )
                        goals = prepare_opening(game)
                        upgrade = goals[0]
                        if upgrade.benefit not in ("Actions", "Bank", "Book", "Privilege"):
                            continue
                        office = next(
                            (
                                goal
                                for action in game.get_legal_actions()
                                if isinstance(action, RouteInteraction)
                                and action.route_slot == upgrade.route_slot
                                and goal_is_useful(
                                    game,
                                    goal := PreparedOpeningGoal(
                                        0,
                                        upgrade.route_slot,
                                        DEFAULT_ACTION_CODEC.encode(action),
                                        "Office",
                                    ),
                                )
                            ),
                            None,
                        )
                        if office is not None:
                            break
                    else:
                        self.fail("No legal office-versus-upgrade fixture found")
                    old_upgrade = self.one_claim_reward(game, goals, upgrade, early=False)
                    new_upgrade = self.one_claim_reward(game, goals, upgrade)
                    self.assertEqual(new_upgrade - old_upgrade, EARLY_DEVELOPMENT_UPGRADE_BONUS)
                    self.assertEqual(
                        self.one_claim_reward(game, goals, office),
                        self.one_claim_reward(game, goals, office, early=False),
                    )
                    late = deepcopy(game)
                    late.players[1].score = 11
                    self.assertEqual(self.one_claim_reward(late, goals, upgrade), old_upgrade)

    def test_real_keys_claim_unchanged(self):
        for offset in range(80):
            game = opening(1, 3, 932001300 + offset)
            goals = prepare_opening(game)
            if goals[0].benefit == "Keys":
                break
        else:
            self.fail("No valid Keys fixture")
        self.assertEqual(
            self.one_claim_reward(game, goals, goals[0]),
            self.one_claim_reward(game, goals, goals[0], early=False),
        )
