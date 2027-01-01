"""Revision-bound, optional desktop execution of a proved sole same-turn win."""

from time import monotonic

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.invariants import GameInvariantError, validate_game
from game.route_planning import _step, step_matches
from game.structured_actions import BonusMarkerInteraction
from game.turn_state import TurnPhase
from game.win_rollout import snapshot_for_rollout

WAIT_FOR_FINISH = object()
WAIT_SECONDS = 0.7
BIND_SECONDS = 0.05
MAX_BIND_STEPS = 64


def eligible_finish_position(game):
    """Cheap public gate: no speculative work in ordinary opening positions."""
    configuration = getattr(game, "configuration", None)
    return (
        not game.game_end
        and game.turn_phase is TurnPhase.ACTIONS
        and game.active_player == game.current_player_index
        # Historical rules may replay exact recorded choices, not modern
        # tactical overrides. Keep their desktop behaviour unchanged.
        and game.explicit_bonus_end_turn
        and (game.map_num != 3 or game.britannia_rules_version == 1)
        and (game.map_num != 2 or game.green_city_tribute_rules_version == 2)
        and not game.use_mission_cards
        and not getattr(configuration, "use_promo_markers", False)
        and not getattr(configuration, "randomize_starting_bonus_marker_locations", False)
        and set(game.selected_map.bonus_marker_pool)
        <= game.selected_map.STANDARD_BONUS_MARKER_SUPPLY.keys()
        and (
            max(p.score for p in game.players) >= 15
            or game.current_full_cities_count >= game.selected_map.max_full_cities - 2
            or len(game.selected_map.bonus_marker_pool) <= 3
        )
    )


def bind_finish(game, finish, legal_for_board):
    """Replay a worker's complete winning sequence against the desktop mask.

    No model, private draw order or opponent choice may enter the bindings.
    An otherwise valid proof may be declined if the desktop filters a step.
    """
    actor = game.current_player_index
    if finish.winner_seat != actor + 1 or not 0 < len(finish.action_indices) <= MAX_BIND_STEPS:
        return ()
    deadline = monotonic() + BIND_SECONDS
    board = snapshot_for_rollout(game)
    if board is None:
        return ()
    turn = board.turn_number
    rng = board.rng.getstate()
    steps = []
    try:
        for index in finish.action_indices:
            if (
                monotonic() >= deadline
                or board.game_end
                or board.current_player_index != actor
                or board.active_player != actor
                or board.turn_number != turn
                or index not in legal_for_board(board)
            ):
                return ()
            # Draws consume the pre-shuffled pile without touching RNG.
            # Never bind a hidden replacement location or Exchange choice;
            # only a visible held action grant may postpone marker placement.
            action = CODEC.decode(index)
            if board.waiting_for_bm_exchange_bm or (
                board.turn_phase in (TurnPhase.REPLACE_BONUS_MARKERS, TurnPhase.TURN_COMPLETE)
                and not (
                    isinstance(action, BonusMarkerInteraction)
                    and action.marker_slot
                    in (
                        BONUS_MARKER_SLOT_BY_TYPE["3Actions"],
                        BONUS_MARKER_SLOT_BY_TYPE["4Actions"],
                    )
                )
            ):
                return ()
            steps.append(_step(board, index))
            board.apply_action(index)
            if board.rng.getstate() != rng:
                return ()
            validate_game(board)
        if (
            monotonic() >= deadline
            or not board.game_end
            or board.end_the_game() != [board.players[actor]]
            or tuple(p.final_score for p in board.players) != finish.final_scores
        ):
            return ()
    except (ValueError, RuntimeError, GameInvariantError):
        return ()
    return tuple(steps)


class MagnusFinishQueue:
    """A controller consuming the existing async sidebar proof, not another worker."""

    def __init__(self):
        self.steps = ()
        self.expected_revision = None
        self.pending_action = None
        self.wait_revision = None
        self.wait_until = 0.0

    def clear(self):
        self.steps = ()
        self.expected_revision = self.pending_action = None

    def record_action(self, event, revision):
        """Only the actual recorded planned action may advance the queue."""
        if (
            self.steps
            and self.expected_revision == revision
            and self.pending_action == event == self.steps[0].action_index
        ):
            self.steps = self.steps[1:]
            self.expected_revision = revision + 1
            self.pending_action = None
        else:
            self.clear()

    def choose(self, game, legal, estimate, revision, legal_for_board, *, now=None):
        if self.steps:
            if self.expected_revision == revision and step_matches(game, self.steps[0], legal):
                self.pending_action = self.steps[0].action_index
                return self.pending_action
            self.clear()
        if not eligible_finish_position(game):
            return None
        if estimate is not None and estimate.revision == revision:
            if estimate.finish is None:
                return None
            self.steps = bind_finish(game, estimate.finish, legal_for_board)
            if not self.steps or not step_matches(game, self.steps[0], legal):
                self.clear()
                return None
            self.expected_revision = revision
            self.pending_action = self.steps[0].action_index
            return self.pending_action
        now = monotonic() if now is None else now
        if self.wait_revision != revision:
            self.wait_revision = revision
            self.wait_until = now + WAIT_SECONDS
        return WAIT_FOR_FINISH if now < self.wait_until else None
