"""Legal last-action displacement responses with exact final score receipts."""

from unittest import TestCase
import pickle

from game.defensive_threats import winning_displacement_response
from game.strategic_coach import displacement_response, strategic_goal_candidates
from game.adaptive_goals import select_teacher_goal
from game.turn_state import TurnPhase
from tests.test_defensive_threats import (
    CODEC,
    PostInteraction,
    RouteInteraction,
    apply,
    create_headless_game,
    legal,
    occupy_office,
    post_index,
    q,
    spend_fixture_piece,
    validate_game,
)


def fixture(n=3, *, book=False, final=True, rival_point=False, next_seat=True):
    game = create_headless_game(1, n, seed=431)
    player = game.players[1 if next_seat else 2]
    displacer = game.current_player

    def route(*names):
        return next(r for r in game.selected_map.routes if {c.name for c in r.cities} == set(names))

    target = route("Kampen", "Osnabruck")
    origin = route("Emden", "Osnabruck")
    alternative = route("Groningen", "Emden")
    for city in target.cities:
        while city.has_empty_office():
            owner = game.players[2] if rival_point and city.name == "Osnabruck" else player
            occupy_office(owner, city)
    for r in (target, origin, alternative):
        spend_fixture_piece(player, "square")
        r.posts[0].claim(player, "square")
    if book:
        player.perform_upgrade("Book")
        player.perform_upgrade("Book")
        occupy_office(player, alternative.cities[0])
    player.score = 19 if book else 18
    if rival_point:
        game.players[2].score = 19
    if final:
        displacer.spend_action()
    validate_game(game)
    apply(game, post_index(game, origin.posts[0]))
    return game, target, alternative


def complete_response(game):
    while game.turn_phase is TurnPhase.DISPLACEMENT:
        index = displacement_response(game, legal(game), q)
        if index is None:
            index = next(i for i in legal(game) if isinstance(CODEC.decode(i), PostInteraction))
        apply(game, index)


class WinningDisplacementTests(TestCase):
    def test_actual_direct_win_after_response_all_three_seat_counts(self):
        for n in (3, 4, 5):
            game, target, _ = fixture(n)
            original = pickle.dumps(game)
            self.assertEqual(
                displacement_response(game, legal(game), q), post_index(game, target.posts[-1])
            )
            self.assertEqual(original, pickle.dumps(game))
            complete_response(game)
            self.assertEqual(game.current_player_index, 1)
            claim = CODEC.encode(RouteInteraction(game.selected_map.routes.index(target), 0))
            goal = select_teacher_goal(
                game,
                legal(game),
                q,
                legal_for_board=legal,
                candidates=strategic_goal_candidates(game, legal(game), q),
            )
            self.assertEqual(goal.action_index, claim)
            self.assertTrue(goal.verification.sole_public_win)
            apply(game, claim)
            self.assertEqual(game.players[1].score, 20)
            self.assertEqual(game.end_the_game(), [game.players[1]])

    def test_higher_margin_final_book_upgrade_beats_score_only_claim(self):
        for n in (3, 4, 5):
            game, _, alternative = fixture(n, book=True)
            index = displacement_response(game, legal(game), q)
            self.assertIs(game.post_context(CODEC.decode(index).post_slot)[0], alternative)
            complete_response(game)
            self.assertEqual(game.current_player_index, 1)
            claim = CODEC.encode(RouteInteraction(game.selected_map.routes.index(alternative), 3))
            apply(game, claim)
            self.assertEqual(game.players[1].book, 5)
            self.assertEqual(game.end_the_game(), [game.players[1]])
            self.assertEqual(
                sum(
                    game.projected_score_breakdown(game.players[1], include_missions=False).values()
                ),
                35,
            )

    def test_unsafe_handoff_or_opponent_winner_is_not_certified(self):
        for options in ({"final": False}, {"rival_point": True}, {"next_seat": False}):
            game, _, _ = fixture(**options)
            self.assertIsNone(winning_displacement_response(game, legal(game), q))
