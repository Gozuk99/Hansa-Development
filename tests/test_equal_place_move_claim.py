"""Actual action-efficient and padded net-one Move/Place comparisons."""

from copy import deepcopy
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.game_runner import create_headless_game
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import RouteInteraction
from map_data.map_attributes import BonusMarker
from tests import test_self_play_training as sp_tests
from training.prepared_opening import _set_first_turn


class EqualPlaceMoveClaimTests(unittest.TestCase):
    # +50 normal claim, +25 actual piece, future use fades at opponent VP19.
    LATE_UPGRADE_CLAIM = 50 + 25 + 750 / 20
    FRESH_UPGRADE_CLAIM = 50 + 450
    WINNING_UPGRADE_CLAIM = 100 + 50 + 25
    CASES = (
        (1, 0, 31, 6, 3),
        (2, 21, 11, 5, 5),
        (3, 20, 13, 18, 3),
    )

    def collect(self, game, seq, complete=True):
        return sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, seq, completed=complete, evaluation=not complete
        )

    @staticmethod
    def game(map_num=1):
        g = create_headless_game(map_num, 3, seed=124)
        g.set_interactive_errors(False)
        return g

    @staticmethod
    def put(player, post, shape="square"):
        gs = f"general_stock_{shape}s"
        ps = f"personal_supply_{shape}s"
        attr = gs if getattr(player, gs) else ps
        setattr(player, attr, getattr(player, attr) - 1)
        post.claim(player, shape)

    @staticmethod
    def office(player, city):
        office = city.offices[0]
        office.controller = player
        office.owner_piece_shape = "square"
        office.color = player.color
        player.personal_supply_squares -= 1

    def fixture(self, case, seat=0, *, two_missing=False, no_supply=False, winner=False):
        m, target, donor, end, claim_ix = case
        game = self.game(m)
        _set_first_turn(game, seat)
        game.round_number = 2
        game.turn_number = 4 + seat
        p = game.current_player
        opponent = game.players[(seat + 1) % 3]
        if two_missing:
            p.perform_upgrade("Actions")
            p.start_turn()
        routes = game.selected_map.routes
        t, d, e = routes[target], routes[donor], routes[end]
        for post in t.posts[: -(2 if two_missing else 1)] + d.posts:
            self.put(p, post)
        if winner:
            city = next(c for c in t.cities if c.offices[0].shape == "square")
            self.office(p, city)
            p.score = 19
        else:
            for post in e.posts:
                self.put(opponent, post)
            city = next(
                c
                for c in e.cities
                if c.offices[0].shape == "square" and c.offices[0].color == "WHITE"
            )
            self.office(opponent, city)
            opponent.score = 19
        if no_supply:
            p.general_stock_squares += p.personal_supply_squares
            p.general_stock_circles += p.personal_supply_circles
            p.personal_supply_squares = p.personal_supply_circles = 0
        game.current_full_cities_count = int(len(city.offices) == 1)
        validate_loaded_game(game)
        slots = lambda r: tuple(
            i for i, (route, _) in enumerate(game._post_catalogue) if route is r
        )
        return (
            game,
            slots(t),
            slots(d),
            CODEC.encode(RouteInteraction(target, claim_ix)),
            CODEC.encode(RouteInteraction(end, 0)),
        )

    def test_place_and_padded_move_equalize_all_maps_and_seats(self):
        for case in self.CASES:
            for seat in range(3):
                with self.subTest(m=case[0], seat=seat):
                    game, target, donor, claim, end = self.fixture(case, seat)
                    place = self.collect(game, (target[-1], claim, end))
                    move = self.collect(
                        game, (donor[0], donor[1], target[-1], donor[1], claim, end)
                    )
                    self.assertEqual(place.decisions[-2].immediate_reward, self.LATE_UPGRADE_CLAIM)
                    self.assertEqual(move.decisions[-2].immediate_reward, self.LATE_UPGRADE_CLAIM)
                    self.assertEqual(place.spent_action_count, move.spent_action_count)
                    self.assertEqual(place.final_scores, move.final_scores)
                    self.assertEqual(place.linked_setup_credit_total, 25)
                    self.assertEqual(move.linked_setup_credit_total, 25)
                    self.assertTrue(all(d.receives_terminal_credit for d in move.decisions[:-2]))
                    self.assertEqual(move.move_claim_conversions, 1)
                    self.assertEqual(move.single_piece_move_claim_conversions, 0)
                    self.assertEqual(move.move_claim_reward_awarded, 0)

    def test_fresh_manual_paths_all_maps(self):
        cases = (
            (
                1,
                (0, 1, 65, 66, 42, 43, 98, 99, 67, 460, 44, 432, 100, 576, 576, 65, 576, 42),
                (2, 376),
                (98, 99, 2, 99, 376),
            ),
            (
                2,
                (66, 67, 40, 41, 85, 86, 37, 38, 42, 424, 87, 490, 39, 576, 576, 40, 576, 85),
                (68, 462),
                (37, 38, 68, 38, 462),
            ),
            (
                3,
                (61, 62, 64, 65, 74, 75, 40, 41, 66, 460, 76, 472, 42, 576, 576, 64, 576, 74),
                (63, 456),
                (40, 41, 63, 41, 456),
            ),
        )
        for m, prefix, place, move in cases:
            with self.subTest(m=m):
                direct = self.collect(self.game(m), prefix + place, complete=False)
                detour = self.collect(self.game(m), prefix + move, complete=False)
                self.assertEqual(direct.decisions[-1].immediate_reward, self.FRESH_UPGRADE_CLAIM)
                self.assertEqual(detour.decisions[-1].immediate_reward, self.FRESH_UPGRADE_CLAIM)
                self.assertEqual(detour.move_claim_conversions, 1)
                self.assertEqual(detour.move_claim_reward_awarded, 0)

    def test_no_supply_keeps_genuine_net_one_move_reward(self):
        game, t, d, claim, end = self.fixture(self.CASES[0], no_supply=True)
        self.assertFalse(game.ai_action_mask()[t[-1]])
        result = self.collect(game, (d[0], d[1], t[-1], d[1], claim, end))
        self.assertEqual(result.decisions[-2].immediate_reward, self.LATE_UPGRADE_CLAIM + 250)
        self.assertEqual(result.move_claim_reward_awarded, 1)

    def test_equivalent_source_post_return_is_still_net_one(self):
        game, t, d, claim, end = self.fixture(self.CASES[0])
        result = self.collect(game, (d[0], d[1], t[-1], d[0], claim, end))
        self.assertEqual(result.decisions[-2].immediate_reward, self.LATE_UPGRADE_CLAIM)
        self.assertEqual(result.move_claim_conversions, 1)
        self.assertEqual(result.move_claim_reward_awarded, 0)

    def test_two_real_transfers_preserve_action_saving_reward(self):
        game, t, d, claim, end = self.fixture(self.CASES[0], two_missing=True)
        place = self.collect(game, (t[1], t[2], claim, end))
        move = self.collect(game, (d[0], d[1], t[1], t[2], claim, 3, end))
        self.assertEqual(place.decisions[-2].immediate_reward, self.LATE_UPGRADE_CLAIM)
        self.assertEqual(move.decisions[-3].immediate_reward, self.LATE_UPGRADE_CLAIM + 250)
        self.assertEqual(move.move_claim_conversions, 1)
        self.assertEqual(move.move_claim_reward_awarded, 1)

    def test_free_budget_marker_preserves_proof_other_effect_invalidates_it(self):
        for name, workflow, earned_combo in (
            ("3Actions", (595,), False),
            ("4Actions", (596,), False),
            ("UpgradeAbility", (594, 720), True),
            ("Move3", (593, 3, 736, 7), True),
        ):
            with self.subTest(name=name):
                game, t, d, claim, _ = self.fixture(self.CASES[0], winner=True)
                p = game.current_player
                game.selected_map.bonus_marker_pool.remove(name)
                p.bonus_markers.append(BonusMarker(name, owner=p))
                if name == "Move3":
                    self.put(game.players[1], game.post_context(3)[1])
                validate_loaded_game(game)
                result = self.collect(game, (d[0], d[1], t[-1], d[1], *workflow, claim))
                self.assertEqual(
                    result.decisions[-1].immediate_reward,
                    self.WINNING_UPGRADE_CLAIM + (250 if earned_combo else 0),
                )
                self.assertEqual(result.move_claim_conversions, 1)
                self.assertEqual(result.move_claim_reward_awarded, int(earned_combo))
                self.assertTrue(all(row.receives_terminal_credit for row in result.decisions[:4]))

    def test_free_move3_same_land_route_with_marker_is_semantically_unchanged(self):
        game, t, d, claim, _ = self.fixture(self.CASES[0], winner=True)
        p = game.current_player
        game.selected_map.bonus_marker_pool.remove("Move3")
        p.bonus_markers.append(BonusMarker("Move3", owner=p))
        self.assertIsNotNone(game.post_context(20)[0].bonus_marker)
        self.put(game.players[1], game.post_context(20)[1])
        validate_loaded_game(game)
        result = self.collect(game, (d[0], d[1], t[-1], d[1], 593, 20, 736, 21, claim))
        self.assertEqual(result.decisions[-1].immediate_reward, self.WINNING_UPGRADE_CLAIM)
        self.assertEqual(result.move_claim_conversions, 1)
        self.assertEqual(result.move_claim_reward_awarded, 0)

    def test_delayed_or_different_claim_not_recorded_as_conversion(self):
        game, t, d, claim, end = self.fixture(self.CASES[0])
        # Another paid Place consumes the immediate combo; a later turn's
        # true claim retains existing delayed terminal/setup provenance.
        seq = (d[0], d[1], t[-1], d[1], 3)
        delayed = self.collect(game, seq, complete=False)
        self.assertEqual(delayed.move_claim_conversions, 0)
        self.assertEqual(delayed.move_claim_reward_awarded, 0)
        # A separate complete winning route is deliberately the next claim.
        game, t, d, claim, end = self.fixture(self.CASES[0], winner=True)
        p = game.current_player
        for post in game.selected_map.routes[6].posts:
            self.put(p, post)
        self.office(p, game.selected_map.routes[6].cities[0])
        game.current_full_cities_count = 1
        validate_loaded_game(game)
        result = self.collect(game, (d[0], d[1], t[-1], d[1], end))
        self.assertEqual(result.move_claim_conversions, 0)
        self.assertEqual(result.move_claim_reward_awarded, 0)
        self.assertEqual(result.decisions[-1].immediate_reward, 150)


if __name__ == "__main__":
    unittest.main()
