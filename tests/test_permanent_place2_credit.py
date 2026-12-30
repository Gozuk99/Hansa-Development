"""Real permanent Place2 destinations may share a useful paid claim's existing cap."""

from copy import deepcopy
import unittest

from game.action_groups import post_contexts_by_slot
from game.game_runner import create_headless_game
from game.invariants import validate_game
from map_data.map_attributes import BonusMarker
from tests import test_self_play_training as sp_tests
from tests.test_britannia_place_two import _claim_britannia_marker
from tests.test_map3_equal_place_exceptions import occupy_office
from tests.test_move_marker_destinations import add_piece
from tests.test_promo_bonus_markers import promo_supply
from training.linked_setup_credit import linked_credits


def office(office, player):
    suffix = "circles" if office.shape == "circle" else "squares"
    stock, supply = f"general_stock_{suffix}", f"personal_supply_{suffix}"
    source = stock if getattr(player, stock) else supply
    setattr(player, source, getattr(player, source) - 1)
    office.controller = player
    office.owner_piece_shape = office.shape
    office.color = player.color


def fixture(map_num, *, paid=False):
    game = create_headless_game(map_num, 4, seed=124)
    player, rival = game.players[:2]
    player.score = rival.score = 19
    for _ in range(3):
        rival.perform_upgrade("Book")
        rival.perform_upgrade("Keys")
    if map_num == 2:
        player.perform_upgrade("Privilege")
        office(game.selected_map.routes[13].cities[0].offices[0], player)
        names = ("Lubeck", "Belgard", "Anklam", "Stettin", "Waren", "Kulm")
        marker = game.selected_map.routes[4]
    else:
        player.perform_upgrade("Book")
        office(game.selected_map.routes[4].cities[0].offices[0], player)
        names = ("London", "Cambridge", "Coventry", "Oxford", "Nottingham", "York")
        marker = game.selected_map.routes[37]
    for name in names:
        office(next(c for c in game.selected_map.cities if c.name == name).offices[0], rival)
    if not paid:
        for post in marker.posts:
            add_piece(post, player, post.required_shape or "square")
    if map_num == 3:
        player.refresh_map3_priv_actions(game)
    validate_game(game)
    return game


class PermanentPlace2CreditTests(unittest.TestCase):
    def collect(self, game, trace, *, completed=True):
        trial = deepcopy(game)
        for index in trace:
            self.assertTrue(trial.ai_action_mask()[index], (index, trial.turn_phase))
            trial.apply_ai_action(index)
            validate_game(trial)
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, trace, completed=completed, evaluation=False
        )
        return trial, result, linked_credits(result.decisions)

    def test_matched_losing_map2_and_britannia_free_vs_paid_claims(self):
        for map_num, free, paid, score, paid_credit in (
            (
                2,
                (260, 576, 43, 44, 323),
                (43, 44, 20, 21, 30, 31, 33, 34, 323),
                (26, 50, 0, 0),
                {0: 12.5, 1: 12.5},
            ),
            (
                3,
                (293, 576, 9, 10, 305),
                (9, 57, 87, 88, 98, 99, 100, 101, 10, 305),
                (33, 53, 0, 0),
                {0: 12.5, 8: 12.5},
            ),
        ):
            for normal, trace, expected in (
                (False, free, {2: 12.5, 3: 12.5}),
                (True, paid, paid_credit),
            ):
                with self.subTest(map=map_num, paid=normal):
                    trial, result, amounts = self.collect(fixture(map_num, paid=normal), trace)
                    self.assertEqual(trial.projected_scores(), score)
                    self.assertEqual(result.decisions[-1].immediate_reward, 450)
                    self.assertEqual(result.terminal_rewards[0], 0)
                    self.assertEqual(amounts, expected)
                    for row, weight in expected.items():
                        self.assertEqual(result.decisions[row].immediate_reward, 0)
                        self.assertEqual(result.decisions[row].reward_to_go, weight)
                    if not normal:
                        self.assertEqual(
                            result.decisions[-1].setup_claim_receipts,
                            ((1, "permanent_place", (2, 3)),),
                        )
                        self.assertEqual([d.reward_to_go for d in result.decisions[:2]], [0, 0])

    def test_compulsory_equivalent_land_slots_are_not_taught(self):
        game = _claim_britannia_marker((10, 11))
        player = game.current_player
        post = post_contexts_by_slot(game)[12][2]
        if post.owner is not player:
            post.owner.general_stock_squares += 1
            post.reset_post()
            add_piece(post, player, "square")
        occupy_office(game.selected_map.routes[3].cities[0], player)
        player.score = 19
        validate_game(game)
        probe = deepcopy(game)
        probe.apply_ai_action(576)
        self.assertEqual({i for i, legal in enumerate(probe.ai_action_mask()) if legal}, {10, 11})
        probe.apply_ai_action(10)
        self.assertEqual({i for i, legal in enumerate(probe.ai_action_mask()) if legal}, {11})
        _, result, amounts = self.collect(game, (576, 10, 11, 303))
        self.assertGreater(result.decisions[-1].immediate_reward, 0)
        self.assertEqual(amounts, {})

    def test_abandoned_regional_destinations_not_taught_by_later_paid_claim(self):
        trace = (293, 576, 0, 1, 9, 87, 88, 98, 99, 100, 101, 10, 305)
        _, result, amounts = self.collect(fixture(3), trace)
        self.assertEqual(
            result.decisions[-1].setup_claim_receipts, ((4, "place", (4,)), (11, "place", (11,)))
        )
        self.assertEqual(amounts, {4: 12.5, 11: 12.5})

    def test_loaded_post_selection_unknown_source_is_not_taught(self):
        for map_num, prefix, trace in (
            (2, (260, 576), (43, 44, 323)),
            (3, (293, 576), (9, 10, 305)),
        ):
            with self.subTest(map=map_num):
                game = fixture(map_num)
                for index in prefix:
                    game.apply_ai_action(index)
                    validate_game(game)
                _, result, amounts = self.collect(game, trace)
                self.assertEqual(result.decisions[-1].immediate_reward, 450)
                self.assertEqual(amounts, {})

    def test_map2_own_tribute_interleaves_without_receiving_setup_credit(self):
        game = create_headless_game(2, 4, seed=124, bonus_marker_supply=promo_supply())
        player = game.current_player
        player.score = 19
        player.perform_upgrade("Privilege")
        occupy_office(game.selected_map.routes[13].cities[0], player)
        for post in game.selected_map.routes[4].posts:
            add_piece(post, player, post.required_shape or "square")
        marker_type = "Tribute4EstablishingTP"
        game.selected_map.bonus_marker_pool.remove(marker_type)
        player.used_bonus_markers.append(BonusMarker(marker_type, owner=player))
        player.personal_supply_squares -= 1
        game.selected_map.routes[5].establish_tribute_on_route(player)
        validate_game(game)
        _, result, amounts = self.collect(game, (305, 576, 576, 43, 44, 323))
        self.assertEqual(
            result.decisions[-1].setup_claim_receipts, ((1, "permanent_place", (3, 4)),)
        )
        self.assertEqual(amounts, {3: 12.5, 4: 12.5})

    def test_one_shared_cap_with_paid_place(self):
        game = create_headless_game(3, 4, seed=124)
        player = game.current_player
        player.score = 19
        player.perform_upgrade("Book")
        occupy_office(game.selected_map.routes[11].cities[1], player)
        for post in game.selected_map.routes[37].posts:
            add_piece(post, player, post.required_shape or "square")
        player.refresh_map3_priv_actions(game)
        validate_game(game)
        trace = (29, 293, 576, 30, 31, 87, 88, 98, 99, 100, 101, 318)
        _, result, amounts = self.collect(game, trace)
        self.assertEqual(
            result.decisions[-1].setup_claim_receipts,
            ((0, "place", (0,)), (2, "permanent_place", (3, 4))),
        )
        self.assertEqual(amounts, {0: 12.5, 3: 6.25, 4: 6.25})
