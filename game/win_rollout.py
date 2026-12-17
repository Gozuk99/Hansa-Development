"""Verify same-turn finishes and summarize public scores off the live board."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from random import Random
from threading import Event
from time import monotonic

from game.tactical_finish import TacticalFinish, find_tactical_finish
from map_data.constants import (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    PRIVILEGE_COLORS,
)


@dataclass(frozen=True)
class RolloutResult:
    revision: int
    trials: int
    completed: int
    shares: tuple[float, ...] | None
    finish: TacticalFinish | None = None

    def shares_for(self, current_revision):
        return self.shares if current_revision == self.revision else None


def snapshot_for_rollout(game):
    """Copy on the game thread before submitting anything to a worker."""
    configuration = getattr(game, "configuration", None)
    if (
        game.game_end
        or game.use_mission_cards
        or getattr(configuration, "use_promo_markers", False)
        or getattr(configuration, "randomize_starting_bonus_marker_locations", False)
        or not set(game.selected_map.bonus_marker_pool)
        <= game.selected_map.STANDARD_BONUS_MARKER_SUPPLY.keys()
    ):
        return None
    snapshot = deepcopy(game, {id(game.ai_model): None})
    snapshot.seed = None
    if configuration is not None:
        snapshot.configuration = replace(configuration, seed=None)
    snapshot.set_interactive_errors(False)
    snapshot.selected_map.bonus_marker_pool.sort()
    snapshot.rng = snapshot.selected_map.rng = Random(0)
    return snapshot


def partial_upgrade_adjustment(player):
    """Small sidebar credit for progress not yet counted in end-game scoring."""
    tracks = (
        (player.actions, ACTIONS_MAX_VALUES),
        (player.bank, BANK_MAX_VALUES),
        (player.book, BOOK_OF_KNOWLEDGE_MAX_VALUES),
        (player.privilege, PRIVILEGE_COLORS),
    )
    # Keys already affect network points; completed tracks already score.
    progressed = sum(value not in (track[0], track[-1]) for value, track in tracks)
    return min(0.1, 0.05 * progressed)


def _route_presence_adjustments(game):
    pieces = {player.order: 0.0 for player in game.players}
    for route in game.selected_map.routes:
        weight = 1.5 if game.map_num == 3 and route.region in ("Wales", "Scotland") else 1.0
        for post in route.posts:
            if post.owner is not None:
                pieces[post.owner.order] += weight
    # Board presence breaks close ties but never outweighs one partial upgrade.
    return tuple(0.04 * count / (count + 2) for count in pieces.values())


def score_outlook(game, revision):
    regions = game.calculate_britannia_region_points() if game.map_num == 3 else {}
    weights = tuple(
        max(
            0, sum(game.projected_score_breakdown(player, regions, include_missions=False).values())
        )
        for player in game.players
    )
    total = sum(weights)
    shares = (
        tuple(weight / total for weight in weights) if total else (1 / len(weights),) * len(weights)
    )
    count = len(shares)
    adjustments = tuple(
        (partial_upgrade_adjustment(player) + presence) / count
        for player, presence in zip(game.players, _route_presence_adjustments(game), strict=True)
    )
    # Reserve a tiny portion of the existing shares; never invent extra shares.
    remaining = 1 - sum(adjustments)
    shares = tuple(
        share * remaining + adjustment
        for share, adjustment in zip(shares, adjustments, strict=True)
    )
    return RolloutResult(revision, 0, 0, shares)


def analyze_position(snapshot, revision, *, stop):
    """Prefer a verified finish this turn; otherwise estimate the outlook."""
    finish = find_tactical_finish(snapshot, should_stop=stop.is_set)
    if finish is not None:
        return RolloutResult(revision, 0, 0, None, finish)
    return score_outlook(snapshot, revision)


class LiveRollouts:
    """Run one estimate at a time and discard results for old positions."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.revision = 0
        self.attempted = None
        self.future = None
        self.stop = Event()
        self.ready_at = 0.0
        self.result = None

    def changed(self):
        self.revision += 1
        self.ready_at = monotonic() + 0.25
        self.result = None
        self.stop.set()

    def poll(self, game):
        if self.future is not None:
            if not self.future.done():
                return "running", None
            try:
                result = self.future.result()
            except (RuntimeError, ValueError):
                result = None
            self.future = None
            if result is not None and result.revision == self.revision:
                self.result = result

        if self.revision == self.attempted:
            if self.result is not None and (
                self.result.finish is not None or self.result.shares_for(self.revision) is not None
            ):
                return "ready", self.result
            self.result = score_outlook(game, self.revision)
            return "ready", self.result
        if monotonic() < self.ready_at:
            return "running", None

        self.attempted = self.revision
        snapshot = snapshot_for_rollout(game)
        if snapshot is None:
            self.result = score_outlook(game, self.revision)
            return "ready", self.result
        self.stop = Event()
        self.future = self.executor.submit(
            analyze_position, snapshot, self.revision, stop=self.stop
        )
        return "running", None

    def close(self):
        self.stop.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
