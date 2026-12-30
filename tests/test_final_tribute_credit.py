"""An already decided game cannot reward a final score-neutral stock transfer."""

from copy import deepcopy
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import RouteInteraction
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker, Map
from tests import test_self_play_training as sp_tests
from tests.test_green_city_tribute_rules import green_tribute_game
from tests.test_marker_resolution import spend_fixture_piece


def office(player, city):
    entry = city.offices[0]
    entry.controller = player
    entry.owner_piece_shape = entry.shape
    entry.color = player.color
    spend_fixture_piece(player, entry.shape)


def tribute_fixture(*, terminal=True, stacked=False):
    supply = [
        marker for marker, amount in Map.STANDARD_BONUS_MARKER_SUPPLY.items() for _ in range(amount)
    ]
    supply.remove("PlaceAdjacent")
    supply.append("Tribute4EstablishingTP")
    if stacked:
        supply.remove("PlaceAdjacent")
        supply.append("Tribute4EstablishingTP")
    game = create_headless_game(1, 3, seed=124, bonus_marker_supply=supply)
    claimant, recipient, third = game.players
    claimant.score = 19 if terminal else 18
    recipient.score = 19
    claimant.perform_upgrade("Privilege")
    for ability in ("Bank", "Book", "Privilege"):
        for _ in range(5):
            recipient.perform_upgrade(ability)
    route = game.selected_map.routes[2]  # Kampen–Osnabruck
    office(claimant, route.cities[1])
    for post in route.posts:
        post.claim(claimant, "square")
        spend_fixture_piece(claimant, "square")
    nearby = next(item for item in route.cities[0].routes if item is not route)
    recipient.personal_supply_squares -= 1
    game.selected_map.bonus_marker_pool.remove("Tribute4EstablishingTP")
    recipient.used_bonus_markers.append(BonusMarker("Tribute4EstablishingTP", recipient))
    nearby.establish_tribute_on_route(recipient)
    if stacked:
        third.personal_supply_squares -= 1
        game.selected_map.bonus_marker_pool.remove("Tribute4EstablishingTP")
        third.used_bonus_markers.append(BonusMarker("Tribute4EstablishingTP", third))
        nearby.establish_tribute_on_route(third)
    recipient.general_stock_circles += recipient.personal_supply_circles
    recipient.personal_supply_circles = 0
    if not terminal:
        winning = game.selected_map.routes[6]  # Duisburg–Dortmund
        office(recipient, winning.cities[0])
        for post in winning.posts:
            post.claim(recipient, "square")
            spend_fixture_piece(recipient, "square")
    game.current_full_cities_count = sum(city.city_is_full() for city in game.selected_map.cities)
    validate_loaded_game(game)
    return game


class FinalTributeCreditTests(unittest.TestCase):
    def collect(self, game, trace):
        replay = deepcopy(game)
        for action in trace:
            self.assertTrue(replay.ai_action_mask()[action], (action, replay.turn_phase))
            replay.apply_ai_action(action)
            validate_game(replay)
        self.assertTrue(replay.game_end)
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, trace, completed=True, evaluation=False
        )
        return replay, result

    def test_any_final_stock_mix_is_score_neutral_and_not_a_winner_lesson(self):
        for action in (576, 577, 578):
            with self.subTest(action=action):
                game = tribute_fixture()
                before_response = deepcopy(game)
                before_response.apply_ai_action(300)
                self.assertTrue(before_response.game_end_pending_immediate_resolution)
                self.assertIs(before_response.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
                self.assertEqual(before_response.active_player, 1)
                self.assertEqual(before_response.projected_scores(), (26, 32, 0))
                replay, result = self.collect(game, (300, action))
                self.assertEqual(replay.projected_scores(), (26, 32, 0))
                self.assertEqual(result.winner_indices, (1,))
                self.assertEqual(result.terminal_rewards, (0, 3200, 0))
                self.assertEqual(result.spent_action_count, 1)
                first, response = result.decisions
                self.assertEqual((first.acting_player_index, first.reward_to_go), (0, 450))
                self.assertEqual(response.acting_player_index, 1)
                self.assertEqual(response.player_reward_deltas, (0, 0, 0))
                self.assertEqual(response.immediate_reward, 0)
                self.assertFalse(response.receives_terminal_credit)
                self.assertEqual(response.reward_to_go, 0)

    def test_all_contiguous_final_stock_responses_lose_only_winner_credit(self):
        game = tribute_fixture(stacked=True)
        preview = deepcopy(game)
        preview.apply_ai_action(300)
        self.assertTrue(preview.game_end_pending_immediate_resolution)
        self.assertEqual([p.order for p in preview.pending_tribute_income_owners], [2, 3])
        preview.apply_ai_action(577)
        self.assertFalse(preview.game_end)
        self.assertEqual(preview.active_player, 2)
        self.assertTrue(preview.game_end_pending_immediate_resolution)
        replay, result = self.collect(game, (300, 577, 576))
        self.assertEqual(replay.projected_scores(), (26, 32, 1))
        self.assertEqual(result.terminal_rewards, (0, 3200, 0))
        self.assertEqual(result.spent_action_count, 1)
        self.assertEqual(result.decisions[0].reward_to_go, 450)
        self.assertEqual([d.acting_player_index for d in result.decisions[1:]], [1, 2])
        for row in result.decisions[1:]:
            self.assertFalse(row.receives_terminal_credit)
            self.assertEqual(row.player_reward_deltas, (0, 0, 0))
            self.assertEqual(row.reward_to_go, 0)
        # A loaded state after the first stock response contains no earlier row.
        _, suffix = self.collect(preview, (576,))
        self.assertEqual(len(suffix.decisions), 1)
        self.assertEqual(suffix.decisions[0].acting_player_index, 2)
        self.assertFalse(suffix.decisions[0].receives_terminal_credit)
        self.assertEqual(suffix.decisions[0].reward_to_go, 0)

    def test_multiple_live_tribute_responses_before_future_turn_keep_credit(self):
        game = tribute_fixture(terminal=False, stacked=True)
        replay, result = self.collect(game, (300, 577, 576, 0, 262))
        self.assertEqual(replay.projected_scores(), (25, 36, 1))
        self.assertEqual(result.terminal_rewards, (0, 3750, 0))
        self.assertTrue(all(row.receives_terminal_credit for row in result.decisions[1:3]))
        self.assertAlmostEqual(result.decisions[1].reward_to_go, 3712.5)
        self.assertEqual(result.decisions[-1].reward_to_go, 3900)

    def test_live_tribute_before_the_recipients_future_turn_keeps_credit(self):
        game = tribute_fixture(terminal=False)
        replay, result = self.collect(game, (300, 577, 0, 262))
        self.assertEqual(replay.projected_scores(), (25, 36, 0))
        self.assertEqual(result.winner_indices, (1,))
        self.assertEqual(result.terminal_rewards, (0, 3750, 0))
        response = result.decisions[1]
        self.assertEqual((response.acting_player_index, response.immediate_reward), (1, 0))
        self.assertTrue(response.receives_terminal_credit)
        self.assertAlmostEqual(response.reward_to_go, 3712.5)
        self.assertEqual(result.decisions[-1].reward_to_go, 3900)

    def test_pending_end_can_still_have_a_useful_self_tribute_before_green_office(self):
        game, route = green_tribute_game(terminal=True)
        claim = CODEC.encode(RouteInteraction(game.selected_map.routes.index(route), 2))
        preview = deepcopy(game)
        preview.apply_ai_action(claim)
        self.assertTrue(preview.game_end_pending_immediate_resolution)
        self.assertIs(preview.turn_phase, TurnPhase.TRIBUTE_INCOME_RESPONSE)
        preview.apply_ai_action(576)
        self.assertFalse(preview.game_end)
        self.assertTrue(preview.green_city_bonus_active)
        green = CODEC.encode(preview.get_legal_actions()[0])
        before = preview.projected_scores()
        replay, result = self.collect(game, (claim, 576, green))
        self.assertGreater(replay.projected_scores()[0], before[0])
        self.assertEqual(result.winner_indices, (0,))
        response = result.decisions[1]
        self.assertEqual(response.immediate_reward, 0)
        self.assertTrue(response.receives_terminal_credit)
        self.assertGreater(response.reward_to_go, 0)
