from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.loaded_state_validation import validate_loaded_game
from game.persistence import load_game, save_game
from game.structured_actions import IncomeInteraction, RouteInteraction
from game.turn_state import TurnPhase
from tests.near_term_fixtures import shared_near_term_win
from training.balanced_state_generator import EndingCondition
from training.near_term_win import generate_near_term_win
from training.targeted_state_generator import StateGenerationError


class NearTermWinTests(unittest.TestCase):
    def test_deterministic_saved_pre_move_position_and_two_paid_action_win(self):
        fixture = generate_near_term_win(14_000_042, max_attempts=2)
        repeated = generate_near_term_win(14_000_042, max_attempts=2)
        self.assertEqual(repeated.action_indices, fixture.action_indices)
        self.assertEqual(repeated.target_route_slot, fixture.target_route_slot)
        self.assertEqual(fixture.game.turn_phase, TurnPhase.ACTIONS)
        self.assertFalse(fixture.game.game_end)

        with TemporaryDirectory() as directory:
            game = load_game(save_game(fixture.game, Path(directory) / "witness.hansa"))

        actor = game.current_player
        target = game.selected_map.routes[fixture.target_route_slot]
        actor.messages_enabled = False
        self.assertEqual([p.score for p in game.players], [19, 19, 19])
        self.assertEqual(actor.actions_remaining, 2)
        self.assertEqual(actor.book, 4)
        self.assertEqual(len(target.posts), 2)  # Useful partial Move, not maximum utilization.
        self.assertFalse(target.is_controlled_by(actor))

        alternate = deepcopy(game)
        income = next(a for a in alternate.get_legal_actions() if isinstance(a, IncomeInteraction))
        alternate.apply_structured_action(income)
        self.assertFalse(alternate.game_end)
        self.assertEqual(alternate.current_player.actions_remaining, 1)

        for index in fixture.action_indices[:-1]:
            action = DEFAULT_ACTION_CODEC.decode(index)
            self.assertIn(action, game.get_legal_actions())
            game.apply_structured_action(action)
            self.assertFalse(game.game_end)
        self.assertTrue(target.is_controlled_by(actor))
        self.assertEqual(actor.paid_move_actions_spent_this_turn, 1)
        claim = DEFAULT_ACTION_CODEC.decode(fixture.action_indices[-1])
        self.assertEqual(claim, RouteInteraction(fixture.target_route_slot, 0))
        self.assertIn(claim, game.get_legal_actions())
        game.apply_structured_action(claim)
        self.assertTrue(game.game_end)
        self.assertEqual(actor.paid_actions_spent_this_turn, 2)
        self.assertEqual(actor.score, 20)
        self.assertFalse(game.bonus_pool_exhausted_during_claim)
        self.assertLess(game.current_full_cities_count, game.selected_map.max_full_cities)
        self.assertEqual(game.end_the_game(), [actor])

    def test_bounded_witnesses_cover_every_map_and_player_count(self):
        # Map, players, requested seed, actual setup seed, capacity, route, posts, winner.
        cases = (
            (1, 3, 56, 2_000_062, 2, 6, 2, 1),
            (1, 3, 11, 11, 3, 8, 3, 1),
            (1, 4, 17, 1_000_020, 4, 27, 2, 3),
            (1, 5, 20, 20, 4, 33, 3, 3),
            (1, 3, 5, 5, 5, 14, 3, 2),
            (2, 3, 960_023_005, 960_023_005, 4, 12, 3, 1),
            (2, 4, 960_024_000, 962_024_006, 4, 20, 3, 2),
            (2, 5, 960_025_011, 962_025_017, 4, 20, 3, 2),
            (3, 3, 960_033_010, 960_033_010, 4, 34, 3, 2),
            (3, 4, 960_034_025, 961_034_028, 4, 10, 3, 3),
            (3, 5, 960_035_116, 961_035_119, 4, 13, 3, 2),
        )
        for map_num, players, seed, setup_seed, capacity, route_slot, pieces, seat in cases:
            with self.subTest(map_num=map_num, players=players, requested_seed=seed):
                witness = generate_near_term_win(
                    seed, map_num=map_num, capacity=capacity, player_count=players, max_attempts=1
                )
                game = witness.game
                self.assertEqual(game.map_num, map_num)
                self.assertEqual(len(game.players), players)
                self.assertEqual(game.seed, setup_seed)
                self.assertEqual([player.score for player in game.players], [19] * players)
                projected = game.projected_scores()
                self.assertLessEqual(max(projected) - min(projected), 3)
                self.assertEqual(game.current_player_index + 1, seat)
                self.assertEqual(game.current_player.book, capacity)
                self.assertEqual(witness.target_route_slot, route_slot)
                self.assertEqual(len(game.selected_map.routes[route_slot].posts), pieces)
                self.assertFalse(game.game_end)
                self.assertEqual(len(witness.action_indices), pieces * 2 + 1)

                replay = deepcopy(game)
                actor = replay.current_player
                actor.messages_enabled = False
                for index in witness.action_indices:
                    action = DEFAULT_ACTION_CODEC.decode(index)
                    self.assertIn(action, replay.get_legal_actions())
                    replay.apply_structured_action(action)
                self.assertTrue(replay.game_end)
                self.assertEqual(actor.paid_actions_spent_this_turn, 2)
                if (map_num, players) == (3, 5):
                    # Seats 1 and 2 share the highest score, but only seat 2 wins.
                    self.assertEqual(
                        [player.final_score for player in replay.players], [31, 31, 28, 28, 30]
                    )
                self.assertEqual([winner.order for winner in replay.end_the_game()], [seat])

    def test_empty_marker_pile_win_from_behind_in_two_paid_actions(self):
        witness = shared_near_term_win(
            10, ending_condition=EndingCondition.NEAR_BONUS_MARKERS, max_attempts=1
        )
        game = witness.game
        actor = game.current_player
        actor.messages_enabled = False
        route_slot = witness.target_route_slot
        target = game.selected_map.routes[route_slot]
        self.assertEqual(game.projected_scores(), (24, 27, 26))
        self.assertEqual(actor.order, 3)
        self.assertEqual(actor.book, 4)
        self.assertEqual(len(target.posts), 3)
        self.assertEqual(actor.actions_remaining, 2)
        self.assertFalse(game.selected_map.bonus_marker_pool)
        self.assertFalse(game.game_end)
        self.assertIsNotNone(target.bonus_marker)
        self.assertFalse(target.is_controlled_by(actor))

        control = deepcopy(game)
        without_marker = control.selected_map.routes[route_slot]
        control.selected_map.bonus_marker_pool.append(without_marker.bonus_marker.type)
        without_marker.bonus_marker = None
        without_marker.has_bonus_marker = False
        validate_loaded_game(control)

        alternate = deepcopy(game)
        income = next(a for a in alternate.get_legal_actions() if isinstance(a, IncomeInteraction))
        alternate.apply_structured_action(income)
        self.assertFalse(alternate.game_end)
        self.assertEqual(alternate.current_player.actions_remaining, 1)

        for index in witness.action_indices[:-1]:
            game.apply_ai_action(index)
            control.apply_ai_action(index)
            self.assertFalse(game.game_end)
        self.assertEqual(actor.paid_move_actions_spent_this_turn, 1)
        self.assertTrue(target.is_controlled_by(actor))
        claim_index = witness.action_indices[-1]
        self.assertEqual(DEFAULT_ACTION_CODEC.decode(claim_index), RouteInteraction(route_slot, 0))
        game.apply_ai_action(claim_index)
        control.apply_ai_action(claim_index)

        self.assertTrue(game.game_end)
        self.assertEqual(actor.paid_actions_spent_this_turn, 2)
        self.assertTrue(game.bonus_pool_exhausted_during_claim)
        self.assertLess(max(player.score for player in game.players), 20)
        self.assertLess(game.current_full_cities_count, game.selected_map.max_full_cities)
        self.assertEqual(game.end_the_game(), [actor])
        self.assertFalse(control.bonus_pool_exhausted_during_claim)
        self.assertFalse(control.game_end)

    def test_filling_final_city_wins_in_two_paid_actions(self):
        options = dict(ending_condition=EndingCondition.NEAR_COMPLETED_CITIES, max_attempts=1)
        witness = generate_near_term_win(8, **options)
        repeated = generate_near_term_win(8, **options)
        self.assertEqual(witness.action_indices, repeated.action_indices)
        self.assertEqual(witness.target_route_slot, repeated.target_route_slot)
        with TemporaryDirectory() as directory:
            game = load_game(
                save_game(witness.game, Path(directory) / "city-witness.hansa"),
                restore_ai_model=False,
            )

        actor = game.current_player
        actor.messages_enabled = False
        target = game.selected_map.routes[witness.target_route_slot]
        self.assertEqual(game.projected_scores(), (25, 27, 27))
        self.assertEqual(actor.order, 3)
        self.assertEqual(actor.actions_remaining, 2)
        self.assertEqual(actor.book, 4)
        self.assertEqual(len(target.posts), 3)
        self.assertFalse(target.is_controlled_by(actor))
        self.assertEqual(game.current_full_cities_count, game.selected_map.max_full_cities - 1)

        for index in witness.action_indices[:-1]:
            action = DEFAULT_ACTION_CODEC.decode(index)
            self.assertIn(action, game.get_legal_actions())
            game.apply_structured_action(action)
            self.assertFalse(game.game_end)
        self.assertTrue(target.is_controlled_by(actor))
        self.assertEqual(actor.paid_move_actions_spent_this_turn, 1)

        control = deepcopy(game)
        points_only = RouteInteraction(witness.target_route_slot, 0)
        self.assertIn(points_only, control.get_legal_actions())
        control.apply_structured_action(points_only)
        self.assertFalse(control.game_end)
        self.assertEqual(control.current_full_cities_count, game.current_full_cities_count)

        office_claim = DEFAULT_ACTION_CODEC.decode(witness.action_indices[-1])
        self.assertEqual(office_claim, RouteInteraction(witness.target_route_slot, 1))
        self.assertEqual(target.cities[0].name, "Minden")
        self.assertFalse(target.cities[0].city_is_full())
        self.assertIn(office_claim, game.get_legal_actions())
        game.apply_structured_action(office_claim)

        self.assertTrue(game.game_end)
        self.assertTrue(target.cities[0].city_is_full())
        self.assertEqual(game.current_full_cities_count, game.selected_map.max_full_cities)
        self.assertLess(max(player.score for player in game.players), 20)
        self.assertFalse(game.bonus_pool_exhausted_during_claim)
        self.assertEqual(actor.paid_actions_spent_this_turn, 2)
        self.assertEqual(tuple(player.final_score for player in game.players), (25, 26, 29))
        self.assertEqual(game.end_the_game(), [actor])
        validate_loaded_game(game)

    def test_opt_in_upgrade_distractor_preserves_the_two_action_win(self):
        cases = (
            (1, 3, 8, EndingCondition.NEAR_COMPLETED_CITIES, 10, 3),
            (2, 3, 0, EndingCondition.NEAR_BONUS_MARKERS, 18, 2),
            (3, 5, 960_035_116, EndingCondition.NEAR_SCORE, 13, 2),
        )

        def ability_levels(player):
            return (
                player.keys_index,
                player.actions_index,
                player.book,
                player.bank,
                player.privilege,
            )

        for map_num, players, seed, ending, target, seat in cases:
            with self.subTest(map_num=map_num, ending=ending):
                witness = generate_near_term_win(
                    seed,
                    map_num=map_num,
                    player_count=players,
                    ending_condition=ending,
                    max_attempts=1,
                    include_upgrade_distractor=True,
                )
                game = witness.game
                self.assertTrue(validate_loaded_game(game))
                self.assertEqual(witness.target_route_slot, target)
                self.assertEqual(game.current_player.order, seat)
                scores = game.projected_scores()
                self.assertLessEqual(max(scores) - min(scores), 3)
                legal = game.get_legal_actions()
                self.assertTrue(any(isinstance(action, IncomeInteraction) for action in legal))

                alternatives = []
                for action in legal:
                    if (
                        not isinstance(action, RouteInteraction)
                        or action.route_slot == target
                        or action.interaction_slot < 3
                    ):
                        continue
                    trial = deepcopy(game)
                    player = trial.current_player
                    player.messages_enabled = False
                    before = ability_levels(player)
                    paid = player.paid_actions_spent_this_turn
                    trial.apply_structured_action(action)
                    if (
                        ability_levels(player) != before
                        and player.paid_actions_spent_this_turn - paid == 1
                        and trial.current_player is player
                        and trial.turn_phase is TurnPhase.ACTIONS
                        and not trial.game_end
                        and not trial.game_end_pending_immediate_resolution
                    ):
                        self.assertTrue(validate_loaded_game(trial))
                        alternatives.append(action)
                self.assertTrue(alternatives)

                replay = deepcopy(game)
                actor = replay.current_player
                actor.messages_enabled = False
                paid = actor.paid_actions_spent_this_turn
                for index in witness.action_indices:
                    self.assertIs(replay.current_player, actor)
                    action = DEFAULT_ACTION_CODEC.decode(index)
                    self.assertIn(action, replay.get_legal_actions())
                    replay.apply_structured_action(action)
                self.assertTrue(replay.game_end)
                self.assertEqual(replay.end_the_game(), [actor])
                self.assertEqual(actor.paid_actions_spent_this_turn - paid, 2)
                self.assertEqual(
                    any(player.score >= 20 for player in replay.players),
                    ending is EndingCondition.NEAR_SCORE,
                )
                self.assertEqual(
                    replay.bonus_pool_exhausted_during_claim,
                    ending is EndingCondition.NEAR_BONUS_MARKERS,
                )
                self.assertEqual(
                    replay.current_full_cities_count >= replay.selected_map.max_full_cities,
                    ending is EndingCondition.NEAR_COMPLETED_CITIES,
                )

    def test_shared_witness_has_an_independent_game_and_rng(self):
        options = dict(ending_condition=EndingCondition.NEAR_BONUS_MARKERS, max_attempts=1)
        witness = shared_near_term_win(10, **options)
        other = shared_near_term_win(10, **options)
        start = other.game
        expected_scores = start.projected_scores()
        expected_rng = start.rng.getstate()
        expected_actions = start.get_legal_actions()

        self.assertIsNot(witness.game, start)
        self.assertEqual(witness.action_indices, other.action_indices)
        witness.game.current_player.score += 1
        witness.game.rng.random()
        self.assertEqual(start.projected_scores(), expected_scores)
        self.assertEqual(start.rng.getstate(), expected_rng)
        self.assertEqual(start.get_legal_actions(), expected_actions)

        restored = shared_near_term_win(10, **options)
        self.assertEqual(restored.game.projected_scores(), expected_scores)
        self.assertEqual(restored.game.rng.getstate(), expected_rng)
        self.assertEqual(restored.action_indices, other.action_indices)

    def test_failed_bounded_search_does_not_emit_an_unverified_position(self):
        with self.assertRaisesRegex(StateGenerationError, "within 1 attempts"):
            generate_near_term_win(0, capacity=2, max_attempts=1)
        with self.assertRaisesRegex(ValueError, "capacity"):
            generate_near_term_win(0, capacity=1)
        with self.assertRaisesRegex(ValueError, "player_count"):
            generate_near_term_win(0, player_count=2)


if __name__ == "__main__":
    unittest.main()
