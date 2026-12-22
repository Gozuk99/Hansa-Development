"""A paid turn can finish with free bonus-marker decisions before replacement."""

import unittest
from random import Random

from drawing.action_ui import action_label, phase_prompt
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_actions import InvalidActionError, can_replace_bonus_marker
from game.game_info import Game
from game.game_runner import select_progress_action
from game.invariants import validate_game
from game.loaded_state_validation import validate_loaded_game
from game.persistence import _deserialize_snapshot, _serialize_snapshot
from game.structured_actions import (
    AbilityInteraction,
    BonusMarkerInteraction,
    ControlInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker


END = ControlInteraction(1)


def new_game(*markers, modern=True):
    game = Game(1, 3, seed=124, interactive_errors=False, explicit_bonus_end_turn=modern)
    for marker in markers:
        game.selected_map.bonus_marker_pool.remove(marker)
        game.current_player.bonus_markers.append(BonusMarker(marker, owner=game.current_player))
    validate_loaded_game(game)
    return game


def bonus(name):
    return BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[name])


def placement(game):
    return next(
        action
        for action in game.get_legal_actions()
        if isinstance(action, PostInteraction)
        and action.shape == PieceShape.TRADER
        and not game.post_context(action.post_slot)[1].is_owned()
    )


def prepare_route(game, *, marker=False):
    index, route = next(
        (index, route)
        for index, route in enumerate(game.selected_map.routes)
        if (route.bonus_marker is not None) == marker
        and not any(post.is_owned() for post in route.posts)
        and len(route.posts) <= game.current_player.general_stock_squares
    )
    for post in route.posts:
        game.current_player.general_stock_squares -= 1
        post.claim(game.current_player, "square")
    return RouteInteraction(index, 0)


def spend_paid_action(game):
    for action in game.get_legal_actions():
        if isinstance(action, IncomeInteraction):
            game.apply_structured_action(action)
            return
    game.apply_structured_action(placement(game))


class BonusTurnEndTests(unittest.TestCase):
    def test_all_paid_action_types_offer_free_markers_and_end(self):
        for last in ("place", "move", "claim", "income"):
            with self.subTest(last=last):
                game = new_game("3Actions", "4Actions")
                player = game.current_player
                claim = prepare_route(game) if last == "claim" else None
                first = placement(game)
                game.apply_structured_action(first)
                if last == "place":
                    game.apply_structured_action(placement(game))
                elif last == "move":
                    game.apply_structured_action(first)
                    self.assertIs(game.turn_phase, TurnPhase.MOVE_PIECES)
                    self.assertNotIn(END, game.get_legal_actions())
                    destination = next(
                        a
                        for a in game.get_legal_actions()
                        if isinstance(a, PostInteraction)
                        and a.post_slot != first.post_slot
                        and not game.post_context(a.post_slot)[1].is_owned()
                    )
                    game.apply_structured_action(destination)
                elif last == "claim":
                    game.apply_structured_action(claim)
                else:
                    game.apply_structured_action(
                        next(
                            a for a in game.get_legal_actions() if isinstance(a, IncomeInteraction)
                        )
                    )
                self.assertIs(game.current_player, player)
                self.assertIs(game.turn_phase, TurnPhase.TURN_COMPLETE)
                self.assertEqual(player.paid_actions_spent_this_turn, 2)
                actions = game.get_legal_actions()
                self.assertEqual(set(actions), {bonus("3Actions"), bonus("4Actions"), END})
                self.assertTrue(game.ai_action_mask()[DEFAULT_ACTION_CODEC.encode(END)])
                restored = _deserialize_snapshot(_serialize_snapshot(game, None))["game"]
                validate_loaded_game(restored)
                self.assertEqual(restored.get_legal_actions(), actions)
                for candidate in (game, restored):
                    candidate.apply_structured_action(END)
                    self.assertEqual(candidate.current_player.order, 2)
                    self.assertEqual(len(candidate.players[0].bonus_markers), 2)
                    validate_game(candidate)

    def test_last_displacement_resolves_before_optional_marker_choice(self):
        game = new_game("3Actions")
        actor, opponent = game.players[:2]
        _, post = game.post_context(0)
        opponent.personal_supply_squares -= 1
        post.claim(opponent, "square")
        validate_loaded_game(game)
        game.apply_structured_action(placement(game))
        game.apply_structured_action(PostInteraction(0, PieceShape.TRADER))
        self.assertIs(game.turn_phase, TurnPhase.DISPLACEMENT)
        rng = Random(124)
        for _ in range(20):
            if game.turn_phase is not TurnPhase.DISPLACEMENT:
                break
            self.assertNotIn(bonus("3Actions"), game.get_legal_actions())
            legal = tuple(i for i, enabled in enumerate(game.ai_action_mask()) if enabled)
            game.apply_ai_action(select_progress_action(game, legal, rng))
        self.assertIs(game.current_player, actor)
        self.assertIs(game.turn_phase, TurnPhase.TURN_COMPLETE)
        self.assertEqual(actor.paid_actions_spent_this_turn, 2)
        self.assertEqual(set(game.get_legal_actions()), {END, bonus("3Actions")})
        self.assertEqual(action_label(DEFAULT_ACTION_CODEC.encode(END), game), "Finish / End turn")
        game.apply_structured_action(END)
        self.assertIs(game.current_player, opponent)
        validate_game(game)

    def test_action_grants_reopen_paid_actions_and_upgrade_resolves(self):
        for marker, granted in (("3Actions", 3), ("4Actions", 4)):
            with self.subTest(marker=marker):
                game = new_game(marker, "UpgradeAbility")
                player = game.current_player
                for _ in range(2):
                    game.apply_structured_action(placement(game))
                game.apply_structured_action(bonus(marker))
                self.assertIs(game.current_player, player)
                self.assertEqual(player.actions_remaining, granted)
                self.assertEqual(player.paid_actions_spent_this_turn, 2)
                self.assertIs(game.turn_phase, TurnPhase.ACTIONS)
                for _ in range(granted):
                    spend_paid_action(game)
                self.assertIs(game.turn_phase, TurnPhase.TURN_COMPLETE)
                game.apply_structured_action(bonus("UpgradeAbility"))
                self.assertIs(game.turn_phase, TurnPhase.BONUS_MARKER_CHOICE)
                self.assertNotIn(END, game.get_legal_actions())
                game.apply_structured_action(
                    next(a for a in game.get_legal_actions() if isinstance(a, AbilityInteraction))
                )
                self.assertEqual(game.current_player.order, 2)
                validate_game(game)

    def test_replacement_start_is_irreversible_and_last_replacement_hands_off(self):
        for count in (1, 2):
            with self.subTest(count=count):
                game = new_game("3Actions", "4Actions")
                actor = game.current_player
                claims = [prepare_route(game, marker=True)]
                if count == 2:
                    claims.append(prepare_route(game, marker=True))
                else:
                    game.apply_structured_action(placement(game))
                for claim in claims:
                    game.apply_structured_action(claim)
                self.assertEqual(game.replace_bonus_marker, count)
                self.assertIs(game.turn_phase, TurnPhase.REPLACE_BONUS_MARKERS)
                self.assertIn("End Turn", phase_prompt(game))
                self.assertIn(bonus("3Actions"), game.get_legal_actions())
                self.assertIn(bonus("4Actions"), game.get_legal_actions())
                self.assertFalse(
                    any(isinstance(a, RouteInteraction) for a in game.get_legal_actions())
                )
                game.apply_structured_action(bonus("3Actions"))
                self.assertEqual(actor.actions_remaining, 3)
                self.assertIs(game.turn_phase, TurnPhase.ACTIONS)
                while actor.actions_remaining:
                    spend_paid_action(game)
                self.assertEqual(game.replace_bonus_marker, count)
                self.assertIn(bonus("4Actions"), game.get_legal_actions())
                game.apply_structured_action(END)
                self.assertTrue(actor.ending_turn)
                self.assertEqual(
                    phase_prompt(game), "Place every pending marker on a legal empty route"
                )
                self.assertNotIn(bonus("4Actions"), game.get_legal_actions())
                with self.assertRaises(InvalidActionError):
                    game.apply_structured_action(bonus("4Actions"))
                for left in range(count, 0, -1):
                    self.assertEqual(game.replace_bonus_marker, left)
                    replacement = next(
                        a for a in game.get_legal_actions() if isinstance(a, RouteInteraction)
                    )
                    game.apply_structured_action(replacement)
                self.assertEqual(game.current_player.order, 2)
                self.assertEqual(game.replace_bonus_marker, 0)
                self.assertIn("4Actions", [marker.type for marker in actor.bonus_markers])
                validate_game(game)

    def test_replacement_prompt_offers_only_end_turn_without_a_usable_marker(self):
        for modern in (False, True):
            with self.subTest(modern=modern):
                game = new_game(modern=modern)
                claim = prepare_route(game, marker=True)
                game.apply_structured_action(placement(game))
                game.apply_structured_action(claim)
                self.assertIs(game.turn_phase, TurnPhase.REPLACE_BONUS_MARKERS)
                self.assertEqual(game.get_legal_actions(), [END])
                self.assertEqual(phase_prompt(game), "End Turn to place replacements")

    def test_replacement_prompt_reports_when_every_route_is_blocked(self):
        game = Game(1, 5, seed=124, interactive_errors=False)
        claim = prepare_route(game, marker=True)
        route = game.selected_map.routes[claim.route_slot]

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

        for city in route.cities:
            for office in city.offices:
                office.controller = supply(office.shape)
                office.owner_piece_shape = office.shape
        game.current_full_cities_count = sum(
            city.city_is_full() for city in game.selected_map.cities
        )
        for candidate in game.selected_map.routes:
            if can_replace_bonus_marker(game, candidate):
                candidate.posts[0].claim(supply("square"), "square")

        validate_loaded_game(game)
        game.apply_structured_action(placement(game))
        game.apply_structured_action(claim)
        game.apply_structured_action(END)
        validate_loaded_game(game)
        self.assertIs(game.turn_phase, TurnPhase.REPLACE_BONUS_MARKERS)
        self.assertEqual(game.get_legal_actions(), [])
        self.assertEqual(phase_prompt(game), "No legal route for the replacement marker")

    def test_last_paid_action_can_be_followed_by_move_three_and_another_marker(self):
        game = new_game("Move3", "4Actions")
        actor, opponent = game.players[:2]
        _, opponent_post = game.post_context(0)
        opponent.personal_supply_squares -= 1
        opponent_post.claim(opponent, "square")
        validate_loaded_game(game)
        for _ in range(2):
            game.apply_structured_action(placement(game))
        game.apply_structured_action(bonus("Move3"))
        self.assertIs(game.turn_phase, TurnPhase.BONUS_MARKER_CHOICE)
        self.assertNotIn(END, game.get_legal_actions())
        game.apply_structured_action(PostInteraction(0, PieceShape.TRADER))
        self.assertIn(ControlInteraction(0), game.get_legal_actions())
        game.apply_structured_action(ControlInteraction(0))
        game.apply_structured_action(PostInteraction(0, PieceShape.TRADER))
        self.assertIs(game.current_player, actor)
        self.assertEqual(actor.actions_remaining, 0)
        self.assertEqual(actor.paid_actions_spent_this_turn, 2)
        self.assertEqual(set(game.get_legal_actions()), {END, bonus("4Actions")})
        self.assertIs(opponent_post.owner, opponent)
        game.apply_structured_action(END)
        self.assertEqual(game.current_player.order, 2)
        validate_game(game)

    def test_automatic_handoff_and_legacy_saved_policy(self):
        for game in (new_game(), new_game("Move3"), new_game("3Actions", modern=False)):
            for _ in range(2):
                game.apply_structured_action(placement(game))
            self.assertEqual(game.current_player.order, 2)
        old = new_game("3Actions", modern=False)
        del old.explicit_bonus_end_turn  # Native snapshot from before the policy field existed.
        restored = _deserialize_snapshot(_serialize_snapshot(old, None))["game"]
        for _ in range(2):
            restored.apply_structured_action(placement(restored))
        self.assertEqual(restored.current_player.order, 2)
        self.assertEqual(restored.players[0].bonus_markers[0].type, "3Actions")

    def test_final_scoring_does_not_offer_additional_markers(self):
        game = new_game("3Actions")
        actor = game.current_player
        claim = prepare_route(game)
        actor.score = 19
        # Ensure route claim triggers the actual end via office points at one endpoint.
        route = game.selected_map.routes[claim.route_slot]
        city = route.cities[0]
        office = city.offices[0]
        field = "general_stock_squares" if office.shape == "square" else "general_stock_circles"
        setattr(actor, field, getattr(actor, field) - 1)
        office.controller = actor
        office.owner_piece_shape = office.shape
        game.apply_structured_action(claim)
        self.assertTrue(game.game_end)
        self.assertEqual(game.get_legal_actions(), [])


if __name__ == "__main__":
    unittest.main()
