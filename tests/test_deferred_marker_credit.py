"""Legal and collector-level coverage for deferred marker winner attribution."""

from copy import deepcopy
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.structured_actions import PieceShape, PostInteraction
from tests import test_self_play_training as sp_tests
from tests.test_britannia_place_two import _occupy


def _office(game, name, owner):
    city = next(city for city in game.selected_map.cities if city.name == name)
    office = city.offices[0]
    office.controller = owner
    office.owner_piece_shape = office.shape
    office.color = owner.color
    suffix = "circles" if office.shape == "circle" else "squares"
    source = f"general_stock_{suffix}"
    if not getattr(owner, source):
        source = f"personal_supply_{suffix}"
    setattr(owner, source, getattr(owner, source) - 1)


def _fill(game, slots):
    for slot in slots:
        post = sp_tests.post_contexts_by_slot(game)[slot][2]
        _occupy(post, post.required_shape or "square", (game.current_player,))


def _atp(game):
    game.selected_map.bonus_marker_pool.remove("PlaceAdjacent")
    game.current_player.bonus_markers.append(
        sp_tests.BonusMarker("PlaceAdjacent", owner=game.current_player)
    )


def _game(map_num):
    game = sp_tests.create_headless_game(map_num, 3, seed=124)
    game.set_interactive_errors(False)
    game.current_player.score = 19
    return game


def _plain_atp(opponent_control):
    game = _game(2)
    player, opponent = game.players[:2]
    _office(game, "Lubeck", player)
    if opponent_control:
        _office(game, "Belgard", opponent)
    _fill(game, (0, 1, 2, 24, 25, 26))
    _atp(game)
    sp_tests.validate_game(game)
    return game


def _place2(map_num, adjacent=False, direct_benefit=False):
    game = _game(map_num)
    player, opponent = game.players[:2]
    player.perform_upgrade("Book")
    route = game.selected_map.routes[32 if map_num == 3 else 4]
    _office(game, "Carlisle" if map_num == 3 else "Lubeck", player)
    _office(game, route.cities[0].name, player if direct_benefit else opponent)
    if direct_benefit:
        player.score = 18
    _fill(game, (28, 29, 30, 102, 103, 104) if map_num == 3 else (0, 1, 2, 12, 13, 14, 15))
    if adjacent:
        _atp(game)
    sp_tests.validate_game(game)
    return game


class DeferredMarkerCreditTests(unittest.TestCase):
    def _trace(self, game, script, completed=True):
        replay = deepcopy(game)
        for index in script:
            self.assertTrue(replay.ai_action_mask()[index])
            replay.apply_ai_action(index)
            sp_tests.validate_game(replay)
        self.assertEqual(replay.game_end, completed)
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, script, completed=completed, evaluation=not completed
        )
        return replay, result

    def test_only_useful_additional_office_claim_credits_activation(self):
        for opponent_control, terminal, office_reward in (
            (True, 2550, -50),
            (False, 2750, 250),
        ):
            with self.subTest(opponent_control=opponent_control):
                replay, result = self._trace(_plain_atp(opponent_control), (600, 404, 256))
                self.assertEqual(result.terminal_rewards, (terminal, 0, 0))
                self.assertEqual(replay.projected_scores()[0], 24 if opponent_control else 26)
                self.assertEqual(
                    [d.immediate_reward for d in result.decisions], [0, office_reward, 150]
                )
                expected = not opponent_control
                self.assertEqual(
                    [d.receives_terminal_credit for d in result.decisions],
                    [expected, expected, True],
                )
                self.assertEqual(result.decisions[0].reward_to_go, terminal if expected else 0)
                self.assertEqual(
                    result.decisions[1].reward_to_go, office_reward + (terminal if expected else 0)
                )

    def test_incomplete_or_loaded_atp_never_invents_activation_credit(self):
        game = _plain_atp(False)
        _, partial = self._trace(game, (600,), completed=False)
        self.assertFalse(partial.decisions[0].receives_terminal_credit)
        game.apply_ai_action(600)
        sp_tests.validate_game(game)
        _, loaded = self._trace(game, (404, 256))
        self.assertEqual(len(loaded.decisions), 2)
        self.assertTrue(all(d.receives_terminal_credit for d in loaded.decisions))
        self.assertEqual(loaded.decisions[0].immediate_reward, 250)

    def test_place2_claim_waits_for_both_actual_destination_placements(self):
        for map_num, script in (
            (2, (260, 576, 8, 10, 256)),
            (3, (288, 576, 10, 11, 265)),
        ):
            with self.subTest(map_num=map_num):
                game = _place2(map_num)
                # Selecting two stock pieces and even the first drop is not enough.
                for prefix in (script[:1], script[:2], script[:3]):
                    _, partial = self._trace(game, prefix, completed=False)
                    self.assertFalse(partial.decisions[0].receives_terminal_credit)
                _, settled = self._trace(game, script[:-1], completed=False)
                self.assertTrue(settled.decisions[0].receives_terminal_credit)
                _, result = self._trace(game, script)
                self.assertEqual(result.terminal_rewards, (2450, 0, 0))
                self.assertEqual(result.decisions[0].immediate_reward, -100)
                self.assertEqual(result.decisions[0].reward_to_go, 2350)
                self.assertTrue(result.decisions[0].receives_terminal_credit)

    def test_deferred_evidence_restores_matching_atp_and_claim_only_after_closure(self):
        circle = DEFAULT_ACTION_CODEC.encode(PostInteraction(10, PieceShape.MERCHANT))
        for map_num, script in (
            (2, (600, 392, 576, 8, 10, 256)),
            (3, (600, 504, 577, circle, 11, 265)),
        ):
            with self.subTest(map_num=map_num):
                game = _place2(map_num, adjacent=True)
                for prefix in (script[:2], script[:3], script[:4]):
                    _, partial = self._trace(game, prefix, completed=False)
                    self.assertEqual(
                        [d.receives_terminal_credit for d in partial.decisions[:2]], [False, False]
                    )
                _, result = self._trace(game, script)
                self.assertEqual(result.terminal_rewards, (2550, 0, 0))
                self.assertEqual([d.immediate_reward for d in result.decisions[:2]], [0, -50])
                self.assertEqual([d.reward_to_go for d in result.decisions[:2]], [2550, 2500])
                self.assertTrue(all(d.receives_terminal_credit for d in result.decisions[:2]))

    def test_declined_britannia_place2_cannot_restore_terminal_credit(self):
        for adjacent, script, terminal in (
            (False, (288, 736, 265), 2450),
            (True, (600, 504, 736, 265), 2550),
        ):
            with self.subTest(adjacent=adjacent):
                _, result = self._trace(_place2(3, adjacent=adjacent), script)
                self.assertEqual(result.terminal_rewards, (terminal, 0, 0))
                self.assertTrue(result.decisions[-1].receives_terminal_credit)
                self.assertTrue(all(not d.receives_terminal_credit for d in result.decisions[:-1]))
                self.assertEqual(result.decisions[-2].reward_to_go, 0)

    def test_direct_own_points_survive_even_when_britannia_placement_is_declined(self):
        game = _place2(3, direct_benefit=True)
        _, result = self._trace(game, (288, 736, 265))
        self.assertGreater(result.terminal_rewards[0], 0)
        self.assertEqual([d.immediate_reward for d in result.decisions], [150, 0, 150])
        self.assertEqual(
            [d.receives_terminal_credit for d in result.decisions], [True, False, True]
        )
        self.assertEqual(result.decisions[0].reward_to_go, 150 + result.terminal_rewards[0])

    def test_permanent_move_any_two_preserves_rival_blocking_and_own_route_completion(self):
        for rival in (True, False):
            with self.subTest(rival=rival):
                game = sp_tests.SelfPlayTrainingTests._permanent_claim_fixture(3, "MoveAny2")
                player, opponent, third = game.players
                player.score = 19
                _office(game, "Lubeck", player)
                _fill(game, (0, 1, 2))
                contexts = sp_tests.post_contexts_by_slot(game)
                for slot, owner in (
                    (16, opponent if rival else player),
                    (20, third if rival else player),
                ):
                    _occupy(contexts[slot][2], "square", (owner,))
                if not rival:
                    _fill(game, (26,))
                sp_tests.validate_game(game)
                script = (257, 16, 20, 24, 25, 256)
                _, partial = self._trace(game, script[:3], completed=False)
                self.assertFalse(partial.decisions[0].receives_terminal_credit)
                replay, result = self._trace(game, script)
                route = sp_tests.post_contexts_by_slot(replay)[24][1]
                self.assertEqual(
                    [post.owner.order if post.owner else None for post in route.posts],
                    [2, 3, None] if rival else [1, 1, 1],
                )
                self.assertEqual(result.terminal_rewards, (2450, 0, 0))
                self.assertEqual([d.immediate_reward for d in result.decisions], [0] * 5 + [150])
                self.assertTrue(all(d.receives_terminal_credit for d in result.decisions))
                self.assertEqual([d.reward_to_go for d in result.decisions[:5]], [2450] * 5)

    def test_move_any_two_initial_skip_does_not_earn_winner_credit(self):
        game = sp_tests.SelfPlayTrainingTests._permanent_claim_fixture(3, "MoveAny2")
        player, opponent = game.players[:2]
        player.score = 19
        _office(game, "Lubeck", player)
        _fill(game, (0, 1, 2))
        _occupy(sp_tests.post_contexts_by_slot(game)[16][2], "square", (opponent,))
        sp_tests.validate_game(game)
        partial, _ = self._trace(game, (257,), completed=False)
        after_claim = [
            (post.owner, post.owner_piece_shape)
            for _, _, post in sp_tests.post_contexts_by_slot(partial)
        ]
        skipped = deepcopy(partial)
        skipped.apply_ai_action(736)
        sp_tests.validate_game(skipped)
        self.assertEqual(
            [
                (post.owner.order if post.owner else None, post.owner_piece_shape)
                for _, _, post in sp_tests.post_contexts_by_slot(skipped)
            ],
            [(owner.order if owner else None, shape) for owner, shape in after_claim],
        )
        _, result = self._trace(game, (257, 736, 256))
        self.assertEqual(result.terminal_rewards, (2450, 0, 0))
        self.assertEqual([d.immediate_reward for d in result.decisions], [0, 0, 150])
        self.assertEqual(
            [d.receives_terminal_credit for d in result.decisions], [False, False, True]
        )
        self.assertEqual([d.reward_to_go for d in result.decisions], [0, 0, 2600])

    def test_move_any_two_meaningful_single_finish_mixed_and_rival_swap(self):
        for first_owner, second_owner, workflow, destinations, expected in (
            (2, 3, (16, 736, 24), (24, 20), (2, 3)),
            (1, 2, (16, 20, 24, 25), (24, 25), (1, 2)),
            (2, 3, (16, 20, 20, 16), (16, 20), (3, 2)),
        ):
            with self.subTest(workflow=workflow):
                game = sp_tests.SelfPlayTrainingTests._permanent_claim_fixture(3, "MoveAny2")
                player = game.current_player
                player.score = 19
                _office(game, "Lubeck", player)
                _fill(game, (0, 1, 2))
                contexts = sp_tests.post_contexts_by_slot(game)
                for slot, owner in ((16, first_owner), (20, second_owner)):
                    _occupy(contexts[slot][2], "square", (game.players[owner - 1],))
                sp_tests.validate_game(game)
                replay, result = self._trace(game, (257, *workflow, 256))
                self.assertEqual(
                    tuple(
                        sp_tests.post_contexts_by_slot(replay)[slot][2].owner.order
                        for slot in destinations
                    ),
                    expected,
                )
                self.assertEqual(result.terminal_rewards, (2450, 0, 0))
                self.assertTrue(all(d.receives_terminal_credit for d in result.decisions))
                self.assertEqual(
                    [d.immediate_reward for d in result.decisions],
                    [0] * (len(workflow) + 1) + [150],
                )
                self.assertEqual(
                    [d.reward_to_go for d in result.decisions[:-1]], [2450] * (len(workflow) + 1)
                )

    def test_game_ending_move_any_two_claim_keeps_own_points_when_skip_is_required(self):
        game = sp_tests.SelfPlayTrainingTests._permanent_claim_fixture(3, "MoveAny2")
        player = game.current_player
        player.score = 19
        _office(game, "Mismar", player)
        sp_tests.validate_game(game)
        pending, _ = self._trace(game, (257,), completed=False)
        self.assertTrue(pending.game_end_pending_immediate_resolution)
        self.assertEqual([i for i, legal in enumerate(pending.ai_action_mask()) if legal], [736])
        _, result = self._trace(game, (257, 736))
        self.assertGreater(result.terminal_rewards[0], 0)
        self.assertEqual([d.immediate_reward for d in result.decisions], [150, 0])
        self.assertEqual([d.receives_terminal_credit for d in result.decisions], [True, False])
        self.assertEqual(
            [d.reward_to_go for d in result.decisions], [result.terminal_rewards[0] + 150, 0]
        )


if __name__ == "__main__":
    unittest.main()
