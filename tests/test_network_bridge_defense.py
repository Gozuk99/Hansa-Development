from copy import deepcopy
import pickle
import random
import unittest

from game.game_runner import create_headless_game
from game.invariants import validate_game
from tests import test_self_play_training as sp_tests
from tests.test_self_play_training import post_contexts_by_slot
from training.network_defense import capture_network_bridges, lost_network_bridge


def _fixture(response_post=None, *, bridge=True):
    game = create_headless_game(1, 3, seed=124)
    game.set_interactive_errors(False)
    threatened = game.players[1]
    contexts = post_contexts_by_slot(game)

    def consume_square():
        if threatened.general_stock_squares:
            threatened.general_stock_squares -= 1
        else:
            threatened.personal_supply_squares -= 1

    for name in ("Minden", "Hildesheim") if bridge else ("Minden",):
        office = next(city for city in game.selected_map.cities if city.name == name).offices[0]
        office.controller = threatened
        office.owner_piece_shape = office.shape
        office.color = threatened.color
        consume_square()
    slots = (29, 30, 31) if response_post is None else (29, 30, 31, response_post)
    for slot in slots:
        contexts[slot][2].claim(threatened, "square")
        consume_square()
    validate_game(game)
    return game


def _replay(game, trace):
    trial = deepcopy(game)
    for action in trace:
        assert trial.ai_action_mask()[action]
        trial.apply_ai_action(action)
        validate_game(trial)
    return trial


class NetworkBridgeDefenseTest(unittest.TestCase):
    def test_genuine_bridge_denial_and_equivalent_response(self):
        for response_post, responses, expected, later_claim in (
            (None, (23, 24), 25, None),
            (55, (56, 57), 0, 332),
            (23, (24, 25), 25, 264),
        ):
            with self.subTest(response_post=response_post):
                game = _fixture(response_post)
                direct = _replay(game, (0, 1, 317))
                self.assertEqual(direct.projected_scores(), (0, 10, 0))
                self.assertEqual(game.projected_scores(), (0, 5, 0))
                self.assertEqual(_replay(game, (0, 1, 266)).projected_scores(), (0, 6, 0))
                receipt = capture_network_bridges(game, 10, 1)
                self.assertEqual(len(receipt), 1)
                self.assertEqual(
                    (receipt[0].city, receipt[0].network_gain, receipt[0].projected_gain),
                    ("Paderborn", 2, 5),
                )
                trace = (29,) + responses
                after = _replay(game, trace)
                self.assertEqual(lost_network_bridge(after, 1, receipt), bool(expected))
                result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
                    game, trace
                )
                self.assertEqual(
                    [row.immediate_reward for row in result.decisions], [expected, 0, 0]
                )
                if later_claim is not None:
                    response = _replay(game, trace + (0, later_claim))
                    self.assertEqual(
                        response.projected_scores(), (0, 10 if later_claim == 332 else 6, 0)
                    )

    def test_ordinary_single_network_office_not_new_defensive_bonus(self):
        game = _fixture(bridge=False)
        self.assertEqual(capture_network_bridges(game, 10, 1), ())
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(game, (29, 23, 24))
        self.assertEqual([row.immediate_reward for row in result.decisions], [0, 0, 0])

    def test_proofs_do_not_change_live_game_or_rng(self):
        game = _fixture(55)
        # Warm the lazy action catalogue before byte-for-byte state comparison.
        game.get_legal_actions()
        state = pickle.dumps(game)
        random_state = random.getstate()
        receipts = capture_network_bridges(game, 10, 1)
        self.assertTrue(receipts)
        self.assertEqual(pickle.dumps(game), state)
        self.assertEqual(random.getstate(), random_state)
        response = _replay(game, (29, 56, 57))
        response.get_legal_actions()
        state = pickle.dumps(response)
        random_state = random.getstate()
        self.assertFalse(lost_network_bridge(response, 1, receipts))
        self.assertEqual(pickle.dumps(response), state)
        self.assertEqual(random.getstate(), random_state)
