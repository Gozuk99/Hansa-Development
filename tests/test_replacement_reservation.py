"""AI-only final Place guard for required replacement bonus markers."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ai.observation_encoder import ObservationEncoder
from drawing.game_window import GameWindow
from experiments.save_search import _HansaBatchAdapter
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import ACTION_SELECTION_PROTOCOL, ai_replacement_reservation_indices
from game.game_actions import can_replace_bonus_marker
from game.game_info import Game
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker
from tests.test_bonus_turn_end import prepare_route
from tests import test_self_play_training as sp_tests
from training.self_play import SelfPlayTrainer, training_action_mask
import torch


def deadlock_witness(*, spare=False):
    game = Game(1, 5, seed=124, interactive_errors=False)
    claim = prepare_route(game, marker=True)
    claimed_route = game.selected_map.routes[claim.route_slot]

    def supply(shape):
        suffix = "squares" if shape == "square" else "circles"
        player, field = next(
            (player, field)
            for player in game.players[1:]
            for field in (f"general_stock_{suffix}", f"personal_supply_{suffix}")
            if getattr(player, field) > 0
        )
        setattr(player, field, getattr(player, field) - 1)
        return player

    for city in claimed_route.cities:
        for office in city.offices:
            office.controller = supply(office.shape)
            office.owner_piece_shape = office.shape
            office.color = office.controller.color
    game.current_full_cities_count = sum(city.city_is_full() for city in game.selected_map.cities)
    eligible = [r for r in game.selected_map.routes if can_replace_bonus_marker(game, r)]
    for route in eligible[2 if spare else 1 :]:
        route.posts[0].claim(supply("square"), "square")
    validate_loaded_game(game)
    validate_game(game)
    return game, DEFAULT_ACTION_CODEC.encode(claim)


def indices(game):
    return tuple(i for i, enabled in enumerate(game.ai_action_mask()) if enabled)


class ReplacementReservationTest(unittest.TestCase):
    def test_true_engine_legality_preserved_but_ai_avoids_last_location(self):
        game, claim = deadlock_witness()
        self.assertEqual(claim, 263)
        game.apply_ai_action(claim)
        validate_game(game)
        self.assertEqual(game.replace_bonus_marker, 1)
        self.assertEqual(game.current_player.actions_remaining, 1)
        self.assertEqual(
            [
                i
                for i, r in enumerate(game.selected_map.routes)
                if can_replace_bonus_marker(game, r)
            ],
            [0],
        )
        legal = indices(game)
        original = game.ai_action_mask()
        self.assertIn(0, legal)
        self.assertIn(4, legal)
        filtered = ai_replacement_reservation_indices(game, legal)
        self.assertNotIn(0, filtered)
        self.assertNotIn(121, filtered)
        self.assertIn(4, filtered)
        self.assertEqual(game.ai_action_mask(), original)
        self.assertEqual(
            set(filtered),
            set(legal) - {i for i in legal if i in (0, 1, 2, 121, 122, 123)},
        )
        self.assertEqual(
            training_action_mask(game, disable_move_action=False).nonzero().flatten().tolist(),
            list(filtered),
        )
        # The actual AI desktop and model-backed SAVE use the same filter.
        window = type("Window", (), {"game": game})()
        self.assertEqual(GameWindow._model_actions(window, legal), filtered)
        adapter = _HansaBatchAdapter(
            torch, None, ObservationEncoder(), DEFAULT_ACTION_CODEC, TurnPhase.ACTIONS, 1
        )
        self.assertEqual(adapter.decision(game).legal, filtered)

        bad = deepcopy(game)
        bad.apply_ai_action(0)
        bad.apply_ai_action(737)
        validate_game(bad)
        self.assertEqual(indices(bad), ())

        good = deepcopy(game)
        for action in (4, 737, 256):
            self.assertTrue(good.ai_action_mask()[action])
            good.apply_ai_action(action)
            validate_game(good)
        self.assertEqual(good.replace_bonus_marker, 0)
        self.assertEqual(good.current_player.order, 2)

    def test_production_collector_uses_safe_policy_after_marker_claim(self):
        game, claim = deadlock_witness()
        result = sp_tests.SelfPlayTrainingTests()._collect_scripted_reward_trace(
            game, (claim, 4, 737, 256), completed=False, evaluation=True
        )
        self.assertEqual(result.action_trace, (claim, 4, 737, 256))
        self.assertFalse(result.decisions[1].legal_action_mask[0])
        self.assertTrue(result.decisions[1].legal_action_mask[4])
        self.assertTrue(result.decisions[0].legal_action_mask[claim])
        self.assertEqual(result.decisions[3].immediate_reward, 0)

    def test_keep_moves_without_safe_alternative_or_when_recovery_is_possible(self):
        game, claim = deadlock_witness()
        game.apply_ai_action(claim)
        self.assertEqual(ai_replacement_reservation_indices(game, (0, 1)), (0, 1))
        # Two actions left means it is too early to prove the deadlock.
        game.current_player.grant_actions(1)
        legal = indices(game)
        self.assertEqual(ai_replacement_reservation_indices(game, legal), legal)
        game.current_player.spend_action()

        # Free Actions/Move/Upgrade/Exchange can change the next opportunities.
        for name in ("3Actions", "4Actions", "Move3", "UpgradeAbility"):
            with self.subTest(name=name):
                recovery = deepcopy(game)
                recovery.selected_map.bonus_marker_pool.remove(name)
                actor = recovery.current_player
                actor.bonus_markers.append(BonusMarker(name, owner=actor))
                validate_game(recovery)
                legal = indices(recovery)
                self.assertEqual(ai_replacement_reservation_indices(recovery, legal), legal)

    def test_previous_selection_protocol_checkpoint_loads_without_migration(self):
        trainer = sp_tests.SelfPlayTrainingTests().trainer()
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pth"
            trainer.save_checkpoint(checkpoint, (sp_tests.STATE,))
            contents = torch.load(checkpoint, map_location="cpu")
            self.assertEqual(contents["action_selection_protocol"], ACTION_SELECTION_PROTOCOL)
            contents["action_selection_protocol"] = ACTION_SELECTION_PROTOCOL.rsplit("+", 1)[0]
            torch.save(contents, checkpoint)
            resumed = SelfPlayTrainer.from_checkpoint(checkpoint)
            self.assertEqual(resumed.config, trainer.config)
            self.assertEqual(resumed.rng.getstate(), trainer.rng.getstate())
            self.assertEqual(resumed.optimizer.state_dict(), trainer.optimizer.state_dict())
            for name, value in trainer.model.state_dict().items():
                self.assertTrue(torch.equal(resumed.model.state_dict()[name], value))
            resumed.save_checkpoint(checkpoint, (sp_tests.STATE,))
            updated = torch.load(checkpoint, map_location="cpu")
            self.assertEqual(updated["action_selection_protocol"], ACTION_SELECTION_PROTOCOL)

    def test_useful_claim_stays_available_with_pending_replacement(self):
        game, claim = deadlock_witness()
        game.apply_ai_action(claim)
        actor = game.current_player
        route = game.selected_map.routes[14]  # Stade–Hamburg Privilege route.
        for post in route.posts:
            if post.owner is not None:
                post.owner.general_stock_squares += 1
                post.reset_post()
            if actor.general_stock_squares:
                actor.general_stock_squares -= 1
            else:
                actor.personal_supply_squares -= 1
            post.claim(actor, "square")
        validate_game(game)
        legal = indices(game)
        self.assertIn(432, legal)
        self.assertIn(432, ai_replacement_reservation_indices(game, legal))
        self.assertTrue(training_action_mask(game, disable_move_action=False)[432])
        game.apply_ai_action(432)
        self.assertEqual(actor.privilege, "ORANGE")
        validate_game(game)

    def test_extra_eligible_route_and_hidden_draw_type_do_not_change_policy(self):
        spare, claim = deadlock_witness(spare=True)
        spare.apply_ai_action(claim)
        legal = indices(spare)
        self.assertEqual(ai_replacement_reservation_indices(spare, legal), legal)

        game, claim = deadlock_witness()
        game.apply_ai_action(claim)
        hidden = deepcopy(game)
        other = next(
            i
            for i, kind in enumerate(hidden.selected_map.bonus_marker_pool)
            if kind != hidden.pending_bonus_markers[0]
        )
        hidden.pending_bonus_markers[0], hidden.selected_map.bonus_marker_pool[other] = (
            hidden.selected_map.bonus_marker_pool[other],
            hidden.pending_bonus_markers[0],
        )
        validate_game(hidden)
        self.assertEqual(
            ai_replacement_reservation_indices(game, indices(game)),
            ai_replacement_reservation_indices(hidden, indices(hidden)),
        )
        self.assertTrue(
            torch.equal(
                ObservationEncoder().get_game_state(game),
                ObservationEncoder().get_game_state(hidden),
            )
        )


if __name__ == "__main__":
    unittest.main()
