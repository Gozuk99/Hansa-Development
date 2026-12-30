"""Actual engine and collector witnesses for marker/tile reward attribution."""

from copy import deepcopy
import unittest

from game.game_runner import create_headless_game
from game.invariants import validate_game
from map_data.map_attributes import BonusMarker
from tests import test_self_play_training as sp_tests
from tests.test_self_play_training import post_contexts_by_slot


def add_marker(game, name):
    actor = game.current_player
    game.selected_map.bonus_marker_pool.remove(name)
    actor.bonus_markers.append(BonusMarker(name, owner=actor))


def occupy_office(city, player):
    office = city.offices[0]
    office.controller = player
    office.owner_piece_shape = office.shape
    office.color = player.color
    if office.shape == "square":
        player.personal_supply_squares -= 1
    else:
        player.personal_supply_circles -= 1


def terminal_route(game, player):
    for slot in (0, 1, 2):
        post_contexts_by_slot(game)[slot][2].claim(player, "square")
        player.general_stock_squares -= 1
    occupy_office(game.selected_map.routes[0].cities[0], player)
    player.score = 19


def move3_start(*opponent_posts):
    game = create_headless_game(2, 3, seed=124)
    actor, opponent = game.players[:2]
    terminal_route(game, actor)
    for slot, shape in opponent_posts:
        post_contexts_by_slot(game)[slot][2].claim(opponent, shape)
        if shape == "square":
            opponent.personal_supply_squares -= 1
        else:
            opponent.personal_supply_circles -= 1
    add_marker(game, "Move3")
    validate_game(game)
    return game


def tile_start(marker_names, *, winning=False):
    game = create_headless_game(2, 3, seed=124, use_emperors_favour=True)
    actor, opponent = game.players[:2]
    terminal_route(game, opponent)
    occupy_office(game.selected_map.routes[5].cities[1], actor)
    if winning:
        actor.score = 18
    for name in marker_names:
        add_marker(game, name)
    validate_game(game)
    return game


class MarkerWorkflowRewardCreditTest(unittest.TestCase):
    def collect(self, game, trace):
        actual = deepcopy(game)
        for index in trace:
            self.assertTrue(actual.ai_action_mask()[index])
            actual.apply_ai_action(index)
            validate_game(actual)
        self.assertTrue(actual.game_end)
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, trace, completed=True, evaluation=False
        )
        return actual, result

    def test_move3_noop_does_not_receive_winner_credit(self):
        # No pickups, exact restore, equivalent ordinary route rearrangement,
        # and a maritime exact restore. The following real claim remains rewarded.
        for posts, workflow in (
            (((16, "square"),), (593, 736)),
            (((16, "square"),), (593, 16, 736, 16)),
            (((16, "square"),), (593, 16, 736, 18)),
            (((3, "circle"),), (593, 124, 736, 124)),
            (
                ((16, "square"), (17, "square")),
                (593, 16, 17, 736, 18, 19),
            ),
        ):
            with self.subTest(workflow=workflow):
                game = move3_start(*posts)
                actual, result = self.collect(game, (*workflow, 256))
                self.assertEqual(result.terminal_rewards, (2550, 0, 0))
                rows = result.decisions[:-1]
                self.assertEqual([row.immediate_reward for row in rows], [0] * len(rows))
                self.assertEqual([row.reward_to_go for row in rows], [0] * len(rows))
                self.assertFalse(any(row.receives_terminal_credit for row in rows))
                self.assertTrue(result.decisions[-1].receives_terminal_credit)
                self.assertEqual(result.decisions[-1].reward_to_go, 2700)
                actor = actual.players[0]
                self.assertFalse(actor.bonus_markers)
                self.assertEqual([marker.type for marker in actor.used_bonus_markers], ["Move3"])

    def test_move3_changed_occupancy_retains_credit(self):
        for posts, workflow in (
            (((16, "square"),), (593, 16, 736, 20)),
            # Circle moved from required circle to unrestricted sea post.
            (((3, "circle"),), (593, 124, 736, 126)),
            # A partial restore with another actual relocation is not a no-op.
            (
                ((16, "square"), (17, "square")),
                (593, 16, 17, 736, 16, 20),
            ),
        ):
            with self.subTest(workflow=workflow):
                _, result = self.collect(move3_start(*posts), (*workflow, 256))
                self.assertEqual(result.terminal_rewards, (2550, 0, 0))
                rows = result.decisions[:-1]
                self.assertTrue(all(row.receives_terminal_credit for row in rows))
                self.assertEqual([row.reward_to_go for row in rows], [2550] * len(rows))

    def test_tile_score_belongs_to_tile_choice_with_two_or_more_markers(self):
        for winning in (False, True):
            for markers, workflow in (
                (("SwapOffice", "Move3"), (644,)),
                (("SwapOffice", "Move3", "PlaceAdjacent"), (644, 592, 593)),
                (
                    ("SwapOffice", "Move3", "PlaceAdjacent", "3Actions"),
                    (644, 592, 593),
                ),
            ):
                with self.subTest(winning=winning, markers=markers):
                    game = tile_start(markers, winning=winning)
                    before = game.projected_scores()[0]
                    actual, result = self.collect(game, (*workflow, 256))
                    buyer = actual.players[0]
                    self.assertEqual(buyer.tiles, ["+4PtsPerOwnedCity"])
                    self.assertEqual(len(buyer.bonus_markers), len(markers) - 2)
                    self.assertEqual(len(buyer.used_bonus_markers), 2)
                    self.assertEqual(actual.projected_scores()[0] - before, 2)
                    rows = result.decisions[:-1]
                    expected = [200] + [0] * (len(rows) - 1)
                    self.assertEqual([row.immediate_reward for row in rows], expected)
                    self.assertEqual([row.player_reward_deltas[0] for row in rows], expected)
                    self.assertEqual(bool(result.terminal_rewards[0]), winning)
                    terminal = result.terminal_rewards[0]
                    self.assertEqual(
                        [row.reward_to_go for row in rows],
                        [reward + terminal for reward in expected],
                    )

    def test_midpayment_save_does_not_invent_missing_tile_choice(self):
        game = tile_start(("SwapOffice", "Move3", "PlaceAdjacent"))
        game.apply_ai_action(644)
        validate_game(game)
        # Once purchased, the tile-payment phase cannot be cancelled or ended.
        self.assertFalse(game.ai_action_mask()[736])
        actual, result = self.collect(game, (592, 593, 256))
        self.assertEqual(actual.players[0].tiles, ["+4PtsPerOwnedCity"])
        self.assertEqual([d.immediate_reward for d in result.decisions[:2]], [0, 200])


if __name__ == "__main__":
    unittest.main()
