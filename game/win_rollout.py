"""Small, model-free estimates under the Hansa progress policy (not calibrated odds)."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from random import Random
from threading import Event
from time import monotonic

from game.game_runner import legal_action_indices, select_progress_action
from game.tactical_finish import TacticalFinish, find_tactical_finish

TRIALS = 8
MAX_ACTIONS = 800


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


def winner_orders(snapshot, trial_seed, max_actions, stop):
    game = deepcopy(snapshot)
    draw_rng = Random(trial_seed)
    game.rng = game.selected_map.rng = draw_rng
    draw_rng.shuffle(game.selected_map.bonus_marker_pool)
    policy_rng = Random(trial_seed ^ 0x10000)
    for _ in range(max_actions):
        if game.game_end or (stop is not None and stop.is_set()):
            break
        legal = legal_action_indices(game)
        if not legal:
            break
        game.apply_action(select_progress_action(game, legal, policy_rng))
    return tuple(p.order for p in game.end_the_game()) if game.game_end else ()


def run_rollouts(snapshot, revision, *, seed=0, trials=TRIALS, max_actions=MAX_ACTIONS, stop=None):
    """Safe to run in a background worker; report no estimate if any trial is capped."""
    if snapshot.use_emperors_favour:
        return RolloutResult(revision, trials, 0, None)
    rng = Random(seed)
    credits = dict.fromkeys((p.order for p in snapshot.players), 0.0)
    completed = 0
    for _ in range(trials):
        if stop is not None and stop.is_set():
            break
        winners = winner_orders(snapshot, rng.getrandbits(64), max_actions, stop)
        if not winners:
            continue
        completed += 1
        for order in winners:
            credits[order] += 1 / len(winners)
    shares = (
        tuple(credits[p.order] / completed for p in snapshot.players)
        if completed == trials and trials > 0
        else None
    )
    return RolloutResult(revision, trials, completed, shares)


def analyze_position(snapshot, revision, *, stop):
    """Prefer a verified finish this turn; otherwise estimate the outlook."""
    finish = find_tactical_finish(snapshot, should_stop=stop.is_set)
    if finish is not None:
        return RolloutResult(revision, 0, 0, None, finish)
    return run_rollouts(snapshot, revision, stop=stop)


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
            return "unavailable", None
        if monotonic() < self.ready_at:
            return "running", None

        self.attempted = self.revision
        snapshot = snapshot_for_rollout(game)
        if snapshot is None:
            return "unavailable", None
        self.stop = Event()
        self.future = self.executor.submit(
            analyze_position, snapshot, self.revision, stop=self.stop
        )
        return "running", None

    def close(self):
        self.stop.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
