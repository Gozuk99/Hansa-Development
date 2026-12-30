from dataclasses import dataclass
import json
import random

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import (
    ACTION_SPACE_SIZE,
    action_schema_metadata,
    validate_action_schema_metadata,
    validate_action_trace_schema,
)
from game.game_info import Game, apply_replay_action, is_recorded_green_city_skip
from game.income_rules import legacy_partial_bank_all_index
from game.invariants import validate_game
from game.green_city_rules import GREEN_CITY_OFFICE_CAP, GreenCityCapacityError
from map_data.constants import DARK_GREEN
from game.turn_state import TurnPhase
from game.structured_actions import (
    ControlInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
)


FAVOUR_ACTION_TIMING_VERSION = 2


def set_favour_replay_timing(game, version):
    """Set historical timing only on a game being replayed for review."""
    if type(version) is not int or version not in (0, 1, FAVOUR_ACTION_TIMING_VERSION):
        raise ValueError("Favour action timing version must be 0, 1 or 2")
    if game.use_emperors_favour and version < FAVOUR_ACTION_TIMING_VERSION:
        game._replay_legacy_favour_turn_end = True
        if version == 0:
            game._replay_legacy_favour_timing = True


def clear_favour_replay_timing(game):
    """A returned board must use live rules if it is played further."""
    vars(game).pop("_replay_legacy_favour_timing", None)
    vars(game).pop("_replay_legacy_favour_turn_end", None)


@dataclass(frozen=True)
class GameRunResult:
    map_num: int
    num_players: int
    seed: int
    action_count: int
    terminal_reason: str
    final_scores: tuple
    action_trace: tuple
    use_mission_cards: bool = False
    use_emperors_favour: bool = False
    bonus_marker_supply: tuple[str, ...] | None = None
    explicit_bonus_end_turn: bool = False
    britannia_rules_version: int = 0
    green_city_tribute_rules_version: int = 0

    def replay_record(self):
        return ReplayRecord(
            map_num=self.map_num,
            num_players=self.num_players,
            seed=self.seed,
            action_trace=self.action_trace,
            use_mission_cards=self.use_mission_cards,
            use_emperors_favour=self.use_emperors_favour,
            bonus_marker_supply=self.bonus_marker_supply,
            explicit_bonus_end_turn=self.explicit_bonus_end_turn,
            britannia_rules_version=self.britannia_rules_version,
            green_city_tribute_rules_version=self.green_city_tribute_rules_version,
        )


@dataclass(frozen=True)
class ReplayRecord:
    map_num: int
    num_players: int
    seed: int
    action_trace: tuple[int, ...]
    use_mission_cards: bool = False
    use_emperors_favour: bool = False
    bonus_marker_supply: tuple[str, ...] | None = None
    explicit_bonus_end_turn: bool = False
    britannia_rules_version: int = 0
    green_city_tribute_rules_version: int = 0
    favour_action_timing_version: int = FAVOUR_ACTION_TIMING_VERSION

    def replay(self):
        """Reconstruct the game with the setup captured alongside its trace."""
        return replay_game(
            self.action_trace,
            self.map_num,
            self.num_players,
            self.seed,
            use_mission_cards=self.use_mission_cards,
            use_emperors_favour=self.use_emperors_favour,
            bonus_marker_supply=self.bonus_marker_supply,
            explicit_bonus_end_turn=self.explicit_bonus_end_turn,
            britannia_rules_version=self.britannia_rules_version,
            green_city_tribute_rules_version=self.green_city_tribute_rules_version,
            favour_action_timing_version=self.favour_action_timing_version,
        )

    def to_dict(self):
        data = {**action_schema_metadata(), **vars(self), "action_trace": list(self.action_trace)}
        if not self.use_emperors_favour:
            data.pop("favour_action_timing_version")
        return data

    @classmethod
    def from_dict(cls, data):
        validate_action_schema_metadata(data, "Replay")
        validate_action_trace_schema(data, data["action_trace"], "Replay")
        missions = data.get("use_mission_cards", False)
        favour = data.get("use_emperors_favour", False)
        supply = data.get("bonus_marker_supply")
        explicit_end = data.get("explicit_bonus_end_turn", False)
        britannia_version = data.get("britannia_rules_version", 0)
        green_city_version = data.get("green_city_tribute_rules_version", 0)
        favour_timing = data.get(
            "favour_action_timing_version", 0 if favour else FAVOUR_ACTION_TIMING_VERSION
        )
        if type(favour_timing) is not int or favour_timing not in (
            0,
            1,
            FAVOUR_ACTION_TIMING_VERSION,
        ):
            raise ValueError("Replay Favour action timing version must be 0, 1 or 2")
        if type(green_city_version) is not int or green_city_version not in (0, 1, 2):
            raise ValueError("Replay Green-city Tribute rules version must be 0, 1 or 2")
        if data["map_num"] != 2 and green_city_version:
            raise ValueError("Replay Green-city Tribute rules apply only to Map 2")
        if type(britannia_version) is not int or britannia_version not in (0, 1):
            raise ValueError("Replay Britannia rules version must be 0 or 1")
        if type(explicit_end) is not bool:
            raise ValueError("Replay bonus end-turn mode must be boolean")
        if not isinstance(missions, bool) or not isinstance(favour, bool):
            raise ValueError("Replay module options must be boolean")
        if supply is not None and (
            not isinstance(supply, (list, tuple))
            or not all(isinstance(marker, str) for marker in supply)
        ):
            raise ValueError("Replay bonus-marker supply must be a list of marker names")
        return cls(
            map_num=data["map_num"],
            num_players=data["num_players"],
            seed=data["seed"],
            action_trace=tuple(data["action_trace"]),
            use_mission_cards=missions,
            use_emperors_favour=favour,
            bonus_marker_supply=None if supply is None else tuple(supply),
            explicit_bonus_end_turn=explicit_end,
            britannia_rules_version=britannia_version,
            green_city_tribute_rules_version=green_city_version,
            favour_action_timing_version=favour_timing,
        )


def save_replay(record, filename):
    with open(filename, "w", encoding="utf-8") as replay_file:
        json.dump(record.to_dict(), replay_file, indent=2)


def load_replay(filename):
    with open(filename, encoding="utf-8") as replay_file:
        return ReplayRecord.from_dict(json.load(replay_file))


class GameRunError(RuntimeError):
    """Raised when a headless game cannot make safe forward progress."""


def create_headless_game(
    map_num=2,
    num_players=3,
    seed=124,
    use_mission_cards=False,
    use_emperors_favour=False,
    bonus_marker_supply=None,
    explicit_bonus_end_turn=True,
    britannia_rules_version=1,
    green_city_tribute_rules_version=2,
):
    game = Game(
        map_num=map_num,
        num_players=num_players,
        seed=seed,
        interactive_errors=False,
        use_mission_cards=use_mission_cards,
        use_emperors_favour=use_emperors_favour,
        bonus_marker_supply=bonus_marker_supply,
        explicit_bonus_end_turn=explicit_bonus_end_turn,
        britannia_rules_version=britannia_rules_version,
        green_city_tribute_rules_version=green_city_tribute_rules_version,
    )
    validate_game(game)
    return game


def configure_simulation_rules(
    game, *, explicit_bonus_end_turn, britannia_rules_version, green_city_tribute_rules_version=2
):
    """Choose explicitly recorded or new-game rules for a starting position."""
    if type(explicit_bonus_end_turn) is not bool:
        raise ValueError("Bonus end-turn mode must be boolean")
    if type(britannia_rules_version) is not int or britannia_rules_version not in (0, 1):
        raise ValueError("Britannia rules version must be 0 or 1")
    if type(
        green_city_tribute_rules_version
    ) is not int or green_city_tribute_rules_version not in (0, 1, 2):
        raise ValueError("Green-city Tribute rules version must be 0, 1 or 2")
    if game.map_num != 2:
        green_city_tribute_rules_version = 0
    elif green_city_tribute_rules_version == 2:
        cities = [city for city in game.selected_map.cities if city.color == DARK_GREEN]
        if any(len(city.offices) > GREEN_CITY_OFFICE_CAP for city in cities):
            raise GreenCityCapacityError(
                "Historical green-city position exceeds the current ten-office house-rule limit"
            )
        if game.waiting_for_bm_green_city and all(
            sum(office.controller is not None for office in city.offices) >= GREEN_CITY_OFFICE_CAP
            for city in cities
        ):
            raise GreenCityCapacityError(
                "Cannot enable the green-city house rule during an exhausted pending marker"
            )
    if (
        getattr(game, "green_city_tribute_rules_version", 0) != green_city_tribute_rules_version
        and game.current_player in game.pending_tribute_income_owners
    ):
        raise ValueError(
            "Cannot change Green-city Tribute rules during a pending own Tribute response"
        )
    if game.map_num != 3:
        britannia_rules_version = 0
    previous_version = getattr(game, "britannia_rules_version", 0)
    if game.map_num == 3 and previous_version != britannia_rules_version:
        actor = game.current_player
        if (
            game.turn_phase != TurnPhase.ACTIONS
            or actor.paid_actions_spent_this_turn
            or actor.actions_granted_this_turn
            or actor.actions_remaining != actor.actions_at_turn_start
        ):
            raise ValueError(
                "Cannot change Britannia rules midway through a turn; use a fresh turn start"
            )
        game.britannia_rules_version = britannia_rules_version
        if not britannia_rules_version:
            vars(game).pop("regional_permissions_spent", None)
        actor.refresh_map3_priv_actions(game)
    else:
        game.britannia_rules_version = britannia_rules_version
    game.green_city_tribute_rules_version = green_city_tribute_rules_version
    game.explicit_bonus_end_turn = explicit_bonus_end_turn


def legal_action_indices(game):
    return _legal_indices_from_mask(game.ai_action_mask())


def _legal_indices_from_mask(mask):
    if len(mask) != ACTION_SPACE_SIZE:
        raise GameRunError(f"Expected a {ACTION_SPACE_SIZE}-entry action mask, got {len(mask)}")
    return tuple(index for index, enabled in enumerate(mask) if enabled)


def replay_game(
    action_trace,
    map_num=2,
    num_players=3,
    seed=124,
    use_mission_cards=False,
    use_emperors_favour=False,
    bonus_marker_supply=None,
    explicit_bonus_end_turn=False,
    britannia_rules_version=0,
    green_city_tribute_rules_version=0,
    favour_action_timing_version=FAVOUR_ACTION_TIMING_VERSION,
):
    """Restore a seeded headless game by replaying validated action indices."""
    game = create_headless_game(
        map_num,
        num_players,
        seed,
        use_mission_cards=use_mission_cards,
        use_emperors_favour=use_emperors_favour,
        bonus_marker_supply=bonus_marker_supply,
        explicit_bonus_end_turn=explicit_bonus_end_turn,
        britannia_rules_version=britannia_rules_version,
        green_city_tribute_rules_version=green_city_tribute_rules_version,
    )
    set_favour_replay_timing(game, favour_action_timing_version)
    for step, action_index in enumerate(action_trace):
        if is_recorded_green_city_skip(game, action_index) or legacy_partial_bank_all_index(
            game, action_index
        ):
            apply_replay_action(game, action_index)
        else:
            mask = game.ai_action_mask()
            if action_index not in _legal_indices_from_mask(mask):
                raise GameRunError(
                    f"Replay action {action_index} is illegal at step {step}; "
                    f"player={game.current_player_index}, phase={game.turn_phase.value}"
                )
            game._apply_prevalidated_ai_action(action_index, mask)
        validate_game(game)
    clear_favour_replay_timing(game)
    return game


def select_progress_action(game, legal_actions, policy_rng):
    """Choose a legal action with a bias toward reaching a terminal state."""
    indexed_actions = [(index, DEFAULT_ACTION_CODEC.decode(index)) for index in legal_actions]
    controls = [
        index for index, action in indexed_actions if isinstance(action, ControlInteraction)
    ]
    if controls:
        return controls[0]

    route_actions = [
        (index, action) for index, action in indexed_actions if isinstance(action, RouteInteraction)
    ]
    if route_actions:
        marker_route_actions = [
            index
            for index, action in route_actions
            if game.selected_map.routes[action.route_slot].bonus_marker
        ]
        if marker_route_actions:
            return policy_rng.choice(marker_route_actions)
        return policy_rng.choice(route_actions)[0]

    income_actions = [
        index for index, action in indexed_actions if isinstance(action, IncomeInteraction)
    ]
    personal_supply = (
        game.current_player.personal_supply_squares + game.current_player.personal_supply_circles
    )
    if income_actions and personal_supply <= 1:
        return policy_rng.choice(income_actions)

    post_actions = [
        (index, action) for index, action in indexed_actions if isinstance(action, PostInteraction)
    ]
    pending_post_workflow = game.has_pending_immediate_workflow
    progressing_post_actions = []
    post_action_scores = {}
    for index, action in post_actions:
        route, post = game.post_context(action.post_slot)
        if pending_post_workflow or (post is not None and post.owner is not game.current_player):
            progressing_post_actions.append(index)
            post_action_scores[index] = sum(
                route_post.owner is game.current_player for route_post in route.posts
            ) + (100 if route.bonus_marker is not None else 0)
    if progressing_post_actions:
        best_score = max(post_action_scores.values())
        best_actions = [
            action
            for action in progressing_post_actions
            if post_action_scores[action] == best_score
        ]
        return policy_rng.choice(best_actions)

    if income_actions:
        return policy_rng.choice(income_actions)

    if post_actions:
        return policy_rng.choice(post_actions)[0]

    return policy_rng.choice(legal_actions)


def run_game(
    map_num=2,
    num_players=3,
    seed=124,
    max_actions=10_000,
    use_mission_cards=False,
    use_emperors_favour=False,
    bonus_marker_supply=None,
    explicit_bonus_end_turn=True,
    britannia_rules_version=1,
    green_city_tribute_rules_version=2,
):
    """Run a deterministic legal-action baseline until terminal or a safety limit."""
    if bonus_marker_supply is not None:
        bonus_marker_supply = tuple(bonus_marker_supply)
    game = create_headless_game(
        map_num,
        num_players,
        seed,
        use_mission_cards=use_mission_cards,
        use_emperors_favour=use_emperors_favour,
        bonus_marker_supply=bonus_marker_supply,
        explicit_bonus_end_turn=explicit_bonus_end_turn,
        britannia_rules_version=britannia_rules_version,
        green_city_tribute_rules_version=green_city_tribute_rules_version,
    )
    policy_rng = random.Random(seed)
    action_trace = []

    for _ in range(max_actions):
        mask = game.ai_action_mask()
        legal_actions = _legal_indices_from_mask(mask)
        if not legal_actions:
            raise GameRunError(
                f"No legal actions after {len(action_trace)} actions; "
                f"player={game.current_player_index}, active_player={game.active_player}"
            )

        action_index = select_progress_action(game, legal_actions, policy_rng)
        action_trace.append(action_index)
        game._apply_prevalidated_ai_action(action_index, mask)
        validate_game(game)
        if game.game_end:
            return GameRunResult(
                map_num=map_num,
                num_players=num_players,
                seed=seed,
                action_count=len(action_trace),
                terminal_reason="game_end",
                final_scores=tuple(player.final_score for player in game.players),
                action_trace=tuple(action_trace),
                use_mission_cards=use_mission_cards,
                use_emperors_favour=use_emperors_favour,
                bonus_marker_supply=bonus_marker_supply,
                explicit_bonus_end_turn=explicit_bonus_end_turn,
                britannia_rules_version=game.britannia_rules_version,
                green_city_tribute_rules_version=game.green_city_tribute_rules_version,
            )

    raise GameRunError(
        f"Game did not finish within {max_actions} actions "
        f"(map={map_num}, players={num_players}, seed={seed})"
    )
