"""Opt-in history for trusted local games, independent of the save format."""

from dataclasses import dataclass
from hashlib import sha256
from weakref import WeakKeyDictionary

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_execution import execute_action


SNAPSHOT_INTERVAL = 15
_histories = WeakKeyDictionary()


@dataclass(frozen=True)
class Decision:
    turn: int
    turn_owner_seat: int
    acting_seat: int
    phase: str
    action_index: int

    @classmethod
    def capture(cls, game, action_index):
        return cls(
            game.turn_number,
            game.current_player_index + 1,
            game.active_player + 1,
            game.turn_phase.value,
            action_index,
        )


@dataclass(frozen=True)
class Snapshot:
    completed_turns: int
    decision_count: int
    payload: bytes
    checksum: str


class GameHistory:
    """Record accepted interactions since attachment, outside the game object."""

    def __init__(self, game):
        self.initial_turn = game.turn_number
        self.decisions = []
        self.snapshots = []
        self._snapshot(game)

    @classmethod
    def start(cls, game):
        if game in _histories:
            raise ValueError("This game already has an action history")
        history = cls(game)
        _histories[game] = history
        return history

    def _snapshot(self, game):
        from game.persistence import _serialize_snapshot

        payload = _serialize_snapshot(game, None)
        self.snapshots.append(
            Snapshot(
                game.turn_number - self.initial_turn,
                len(self.decisions),
                payload,
                sha256(payload).hexdigest(),
            )
        )

    def restore(self, decision_count):
        """Replay to an interaction offset from the nearest preceding snapshot."""
        from game.persistence import _deserialize_snapshot

        if type(decision_count) is not int or not 0 <= decision_count <= len(self.decisions):
            raise ValueError("Decision count is outside the recorded history")
        snapshot = next(
            snapshot
            for snapshot in reversed(self.snapshots)
            if snapshot.decision_count <= decision_count
        )
        if sha256(snapshot.payload).hexdigest() != snapshot.checksum:
            raise ValueError("Action history snapshot checksum mismatch")
        game = _deserialize_snapshot(snapshot.payload)["game"]
        for offset in range(snapshot.decision_count, decision_count):
            decision = self.decisions[offset]
            actual = Decision.capture(game, decision.action_index)
            if actual != decision:
                raise ValueError(f"Action history context mismatch at decision {offset + 1}")
            game.apply_ai_action(decision.action_index)
        return game


def execute_recorded_action(game, action):
    """Apply an already-validated interaction and record it only if it succeeds."""
    history = _histories.get(game)
    if history is None:
        execute_action(game, action)
        return

    turn = game.turn_number
    decision = Decision.capture(game, DEFAULT_ACTION_CODEC.encode(action))
    execute_action(game, action)
    history.decisions.append(decision)
    completed = game.turn_number - history.initial_turn
    if game.game_end or (game.turn_number != turn and completed % SNAPSHOT_INTERVAL == 0):
        history._snapshot(game)
