"""Model-free, bounded, engine-verified upgrade demonstrations.

Fresh examples start in a real empty game; later starts are generated legal
boards, never a fresh board with altered round counters.  Only teacher
interactions chosen to advance the target seat are marked teach=True.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
import pickle
from random import Random

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_execution import execute_action
from game.game_config import GameConfiguration, human_players
from game.structured_actions import (
    ControlInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from game.loaded_state_validation import validate_loaded_game
from game.green_city_rules import green_city_overflow
from map_data.constants import (
    UPGRADE_MAX_VALUES,
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    PRIVILEGE_COLORS,
    DARK_GREEN,
    CITY_KEYS_MAX_VALUES,
)
from training.tou_schedule import pause_training
from training.balanced_state_generator import (
    BRITANNIA_END_TRAINING_SCORE_SPREAD,
    DEFAULT_PROJECTED_SCORE_SPREAD,
    BalancedGenerationRequest,
    EndingCondition,
    StartingPosition,
    generate_balanced_state,
    _configure_turn,
    starting_scores_have_valid_sources,
)
from training.targeted_state_generator import (
    StateGenerationError,
    _configure_player,
    _apply_upgrade,
    _prepare_player_for_office,
    _next_open_office,
    _place_office,
    _development_total,
    _complete_balanced_development,
    _divide_remaining_supply,
    _configure_bonus_marker_scenario,
    _route_shapes,
)

ABILITIES = ("Actions", "Bank", "Book", "Privilege", "Keys")
APPROACHES = ("place", "move", "displace")
STAGES = ("fresh", "early", "mid", "late", "end")
SHAPES = ("square", "circle")
MAX_PREFIX_INTERACTIONS = 240
MAX_FRESH_ROUNDS = 10
MAX_ATTEMPTS = 24


class UpgradeDemonstrationUnavailable(StateGenerationError):
    """All bounded board-generation attempts were exhausted."""


@dataclass(frozen=True)
class UpgradeDemonstration:
    start_game: object
    action_trace: tuple[int, ...]
    actor_index: int
    ability: str
    track_before: int
    track_after: int
    learner_action_positions: tuple[int, ...]
    stage: str
    approach: str
    route_slot: int
    collector_actions: tuple[tuple[int, int, bool], ...]
    network_size: int | None = None
    secondary_ability: str | None = None
    secondary_route_slot: int | None = None
    secondary_action_index: int | None = None


def track_index(player, ability):
    if ability == "Actions":
        return player.actions_index
    if ability == "Keys":
        return player.keys_index
    values = {
        "Bank": BANK_MAX_VALUES,
        "Book": BOOK_OF_KNOWLEDGE_MAX_VALUES,
        "Privilege": PRIVILEGE_COLORS,
    }
    return values[ability].index(getattr(player, ability.lower()))


def _routes(game, ability):
    for slot, route in enumerate(game.selected_map.routes):
        for endpoint, city in enumerate(route.cities):
            for choice, upgrade in enumerate(city.upgrade_city_type):
                if upgrade == ability:
                    yield slot, RouteInteraction(slot, 3 + endpoint * 2 + choice)


def _slots(game, route_slot):
    route = game.selected_map.routes[route_slot]
    return [i for i, (r, _) in enumerate(game._post_catalogue) if r is route]


def _shape_action(slot, shape):
    return PostInteraction(slot, PieceShape.TRADER if shape == "square" else PieceShape.MERCHANT)


def _quiet(game):
    game.set_interactive_errors(False)
    for player in game.players:
        player.messages_enabled = False


def _record(game, action, records, actor, teach):
    if action not in game.get_legal_actions():
        raise StateGenerationError("Upgrade demonstration action is not engine legal")
    actual_actor = game.active_player
    records.append(
        (actual_actor, DEFAULT_ACTION_CODEC.encode(action), bool(teach and actual_actor == actor))
    )
    # The authoritative current legal list was checked immediately above.
    execute_action(game, action)


def _take_stock(player, shape):
    for stock in (f"personal_supply_{shape}s", f"general_stock_{shape}s"):
        amount = getattr(player, stock)
        if amount:
            setattr(player, stock, amount - 1)
            return True
    return False


def _stage_piece(game, slot, player, shape):
    post = game.post_context(slot)[1]
    if (
        post.is_owned()
        or post.required_shape not in (None, shape)
        or not _take_stock(player, shape)
    ):
        return False
    post.claim(player, shape)
    return True


def _ensure_supply(player, shape, cost):
    """Redistribute already unlocked pieces during generated setup only."""
    personal = f"personal_supply_{shape}s"
    stock = f"general_stock_{shape}s"
    if getattr(player, personal) == 0:
        if getattr(player, stock) == 0:
            return False
        setattr(player, stock, getattr(player, stock) - 1)
        setattr(player, personal, 1)
    while player.personal_supply_squares + player.personal_supply_circles < cost:
        for other in SHAPES:
            gs = f"general_stock_{other}s"
            ps = f"personal_supply_{other}s"
            if getattr(player, gs):
                setattr(player, gs, getattr(player, gs) - 1)
                setattr(player, ps, getattr(player, ps) + 1)
                break
        else:
            return False
    return True


def _post_shape(post, rng):
    return post.required_shape or rng.choice(("square", "square", "square", "circle"))


def _hole_options(game, route_slot, approach, attacker_shape, defender_shape, rng):
    result = []
    for slot in _slots(game, route_slot):
        post = game.post_context(slot)[1]
        attackers = (attacker_shape,) if attacker_shape else SHAPES
        victims = (
            ((defender_shape,) if defender_shape else SHAPES) if approach == "displace" else (None,)
        )
        for shape in attackers:
            for victim in victims:
                if post.required_shape is not None and (
                    post.required_shape != shape or victim not in (None, shape)
                ):
                    continue
                result.append((slot, shape, victim))
    rng.shuffle(result)
    return result


def _move_donor_candidates(game, route_slot, hole, shape, player, reserved=()):
    route = game.selected_map.routes[route_slot]
    target = game.post_context(hole)[1]
    return [
        i
        for i, (other, post) in enumerate(game._post_catalogue)
        if i not in reserved
        and other is not route
        and post.required_shape in (None, shape)
        and player.is_valid_region_transition(post.region, target.region)
    ]


def _move_witness(game, actor, donor, hole, claim, rng, extra_move=None):
    """Plan a full-capacity, ordinary Move from before the first pickup."""
    player = game.players[actor]
    occupied = {
        a.post_slot
        for a in game.get_legal_actions()
        if isinstance(a, PostInteraction) and game.post_context(a.post_slot)[1].owner is player
    }
    useful = ((donor, hole),) + (() if extra_move is None else ((extra_move[2], extra_move[0]),))
    useful_origins = tuple(origin for origin, _ in useful)
    useful_destinations = tuple(destination for _, destination in useful)
    capacity = min(player.book, len(occupied))
    if (
        any(origin not in occupied for origin in useful_origins)
        or len(set(useful_origins)) != len(useful_origins)
        or len(set(useful_destinations)) != len(useful_destinations)
        or len(useful) > capacity
        or any(game.post_context(slot)[1].is_owned() for slot in useful_destinations)
    ):
        return None
    # A one-hole fallback is a real Move lesson only when no legal Place can
    # fill that hole directly. A two-hole Move completes the same route for
    # one paid action rather than two, even if both ordinary Places are legal.
    if extra_move is None and any(
        _shape_action(hole, shape) in game.get_legal_actions() for shape in SHAPES
    ):
        return None
    others = sorted(occupied - set(useful_origins))
    for _ in range(12):
        rng.shuffle(others)
        fillers = tuple(others[: capacity - len(useful)])
        origins = (*useful_origins, *fillers)
        destinations = (*useful_destinations, *fillers)
        trial = deepcopy(game)
        records = []
        shapes = [trial.post_context(slot)[1].owner_piece_shape for slot in origins]
        try:
            # Each taught pickup and destination is a real donor-to-vacancy
            # transfer. Unavoidable full-capacity restorations are context,
            # never positive demonstrations.
            for index, (slot, shape) in enumerate(zip(origins, shapes, strict=True)):
                _record(trial, _shape_action(slot, shape), records, actor, index < len(useful))
            for index, (slot, shape) in enumerate(zip(destinations, shapes, strict=True)):
                _record(trial, _shape_action(slot, shape), records, actor, index < len(useful))
            _record(trial, claim, records, actor, True)
        except (StateGenerationError, ValueError):
            continue
        return trial, records
    return None


def _finish_witness(
    game, actor, approach, hole, shape, donor, claim, rng, extra_place=None, extra_move=None
):
    if game.current_player_index != actor or game.turn_phase is not TurnPhase.ACTIONS:
        return None
    if game.current_player.actions_remaining < (3 if extra_place is not None else 2):
        return None
    if approach == "move":
        return _move_witness(game, actor, donor, hole, claim, rng, extra_move)
    trial = deepcopy(game)
    records = []
    try:
        if extra_place is not None:
            _record(trial, _shape_action(*extra_place), records, actor, True)
        _record(trial, _shape_action(hole, shape), records, actor, True)
        for _ in range(12):  # displacement is finite; responses never teach the defender
            if trial.turn_phase is not TurnPhase.DISPLACEMENT:
                break
            legal = sorted(trial.get_legal_actions(), key=DEFAULT_ACTION_CODEC.encode)
            if not legal:
                return None
            _record(trial, rng.choice(legal), records, actor, False)
        if trial.turn_phase is not TurnPhase.ACTIONS:
            return None
        _record(trial, claim, records, actor, True)
    except (StateGenerationError, ValueError):
        return None
    return trial, records


def _finalize(
    start, trial, records, actor, ability, stage, approach, route_slot, network_size=None
):
    before = track_index(start.players[actor], ability)
    after = track_index(trial.players[actor], ability)
    if (
        network_size is not None
        and trial.calculate_largest_network(trial.players[actor]) != network_size
    ):
        return None
    if trial.game_end or trial.game_end_pending_immediate_resolution or after != before + 1:
        return None
    if not records or records[-1][0] != actor or not records[-1][2]:
        return None
    if green_city_overflow(start) or green_city_overflow(trial):
        return None
    validate_loaded_game(start)
    return UpgradeDemonstration(
        start,
        tuple(i for _, i, _ in records),
        actor,
        ability,
        before,
        after,
        tuple(n for n, (_, _, teach) in enumerate(records) if teach),
        stage,
        approach,
        route_slot,
        tuple(records),
        network_size,
    )


def _income(game, legal, desired_shape, rng):
    choices = [a for a in legal if isinstance(a, IncomeInteraction)]
    if not choices or game.round_number == 1:
        return None
    scored = []
    # Every hypothetical Income begins from the same state. These throwaway
    # clones are never returned or used as the demonstrated starting board.
    snapshot = pickle.dumps(game, protocol=pickle.HIGHEST_PROTOCOL)
    for a in choices:
        trial = pickle.loads(snapshot)
        p = trial.current_player
        before_total = p.personal_supply_squares + p.personal_supply_circles
        before_desired = getattr(p, f"personal_supply_{desired_shape}s")
        trial.apply_structured_action(a)
        gain = p.personal_supply_squares + p.personal_supply_circles - before_total
        desired = getattr(p, f"personal_supply_{desired_shape}s") - before_desired
        scored.append((gain, desired, rng.random(), a))
    return max(scored, key=lambda s: s[:3])[3]


def _context_progress(game, legal, excluded, rng):
    """Opponent context only: preserve every reserved route and learner resource."""
    player = game.current_player
    if player.personal_supply_squares + player.personal_supply_circles < max(
        2, player.actions_remaining
    ):
        return None
    protected = {game.post_context(slot)[0] for slot in excluded}
    claims = []
    placements = []
    for action in legal:
        if isinstance(action, RouteInteraction):
            route = game.selected_map.routes[action.route_slot]
            if (
                route in protected
                or route.bonus_marker
                or route.permanent_bonus_marker
                or action.interaction_slot == 0
                or any(city.determine_controller() is not None for city in route.cities)
            ):
                continue
            # Only ordinary trader offices or actual nonmaxed abilities.
            if action.interaction_slot in (1, 2):
                city = route.cities[action.interaction_slot - 1]
                if city.get_next_open_office_shape() != "square":
                    continue
            else:
                endpoint, choice = divmod(action.interaction_slot - 3, 2)
                upgrades = route.cities[endpoint].upgrade_city_type
                if choice >= len(upgrades):
                    continue
                ability = upgrades[choice].lower()
                if (
                    ability not in UPGRADE_MAX_VALUES
                    or getattr(player, ability) == UPGRADE_MAX_VALUES[ability]
                ):
                    continue
            claims.append(action)
        elif isinstance(action, PostInteraction):
            route, post = game.post_context(action.post_slot)
            if (
                route in protected
                or post.is_owned()
                or route.bonus_marker
                or route.permanent_bonus_marker
                or any(other.owner not in (None, player) for other in route.posts)
            ):
                continue
            useful = any(
                any(
                    ability.lower() in UPGRADE_MAX_VALUES
                    and getattr(player, ability.lower()) != UPGRADE_MAX_VALUES[ability.lower()]
                    for ability in city.upgrade_city_type
                )
                or (
                    city.has_empty_office()
                    and city.get_next_open_office_shape() == "square"
                    and player.player_can_claim_office(city.get_next_open_office_color())
                )
                for city in route.cities
            )
            if not useful:
                continue
            # Do not consume merchants for an unrelated setup when traders fit.
            if action.shape is not PieceShape.TRADER:
                continue
            placements.append(
                (sum(other.owner is player for other in route.posts), -len(route.posts), action)
            )
    if claims:
        # Only actual legal choices above; the full demonstration replay still
        # validates score/stage, inventory, and the learner's exact upgrade.
        return rng.choice(claims)
    if placements:
        priority = max(item[:2] for item in placements)
        return rng.choice(
            [action for own, length, action in placements if (own, length) == priority]
        )
    return None


def _filler(
    game,
    legal,
    excluded,
    rng,
    desired_shape="square",
    preserve_merchant=False,
    *,
    opponent_context=False,
):
    """Do not acquire the demonstration route or trigger a gratuitous Move."""
    if game.turn_phase is TurnPhase.MOVE_PIECES and game.current_player.holding_pieces:
        player = game.current_player
        snapshot = game.normal_move_pre_board_snapshot
        pickup = [
            a
            for a in legal
            if isinstance(a, PostInteraction) and game.post_context(a.post_slot)[1].owner is player
        ]
        has_placed = player.book - player.pieces_to_pickup > len(player.holding_pieces)
        if pickup and not has_placed:
            safe = [a for a in pickup if a.post_slot not in excluded]
            return rng.choice(safe or pickup)
        drops = [
            a
            for a in legal
            if isinstance(a, PostInteraction) and not game.post_context(a.post_slot)[1].is_owned()
        ]
        if snapshot is not None:
            restored = []
            for a in drops:
                route, post = game.post_context(a.post_slot)
                route_slot = game.selected_map.routes.index(route)
                old_owner, old_shape = snapshot[route_slot][route.posts.index(post)]
                if old_owner is player and old_shape == (
                    "square" if a.shape is PieceShape.TRADER else "circle"
                ):
                    restored.append(a)
            if restored:
                return rng.choice(restored)
        safe = [a for a in drops if a.post_slot not in excluded]
        return rng.choice(safe or drops) if drops else None
    if game.turn_phase is not TurnPhase.ACTIONS:
        return rng.choice(legal) if legal else None
    if opponent_context:
        progress = _context_progress(game, legal, excluded, rng)
        if progress is not None:
            return progress
    income = _income(game, legal, desired_shape, rng)
    if income is not None:
        return income
    empty = [
        a
        for a in legal
        if isinstance(a, PostInteraction)
        and a.post_slot not in excluded
        and not game.post_context(a.post_slot)[1].is_owned()
        and (not preserve_merchant or a.shape is PieceShape.TRADER)
    ]
    if preserve_merchant:
        # Avoid spending a merchant or other compensation solely to bridge turns.
        controls = [a for a in legal if isinstance(a, ControlInteraction)]
        if controls:
            return rng.choice(controls)
    if empty:
        return rng.choice(empty)
    claim = [
        a
        for a in legal
        if isinstance(a, RouteInteraction)
        and not excluded.intersection(_slots(game, a.route_slot))
        and not game.selected_map.routes[a.route_slot].permanent_bonus_marker
    ]
    if claim:
        return rng.choice(claim)
    controls = [a for a in legal if isinstance(a, ControlInteraction)]
    if controls:
        return rng.choice(controls)
    if game.round_number > 1:
        pickups = [
            a
            for a in legal
            if isinstance(a, PostInteraction)
            and a.post_slot not in excluded
            and game.post_context(a.post_slot)[1].owner is game.current_player
        ]
        if pickups:
            return rng.choice(pickups)
    return None


def _network_plan(game, actor, reserved, rng, network_size, preserve_merchant=False):
    """Select a reachable ordinary office adjacent to an existing actor office."""
    p = game.players[actor]
    owned = {c for c in game.selected_map.cities if any(o.controller is p for o in c.offices)}
    choices = []
    # On Eastern Hanseatic maps especially, white offices occur in disconnected
    # clusters. Start in a cluster large enough to support the requested network.
    reachable = {
        city
        for city in game.selected_map.cities
        if city.color != DARK_GREEN
        and (
            (office := _next_open_office(city)) is not None
            and p.player_can_claim_office(office.printed_privilege or "WHITE")
            and (not preserve_merchant or office.shape == "square")
            or city in owned
        )
    }

    def reachable_size(city):
        seen, todo = {city}, [city]
        while todo:
            here = todo.pop()
            for r in here.routes:
                for other in r.cities:
                    if other in reachable and other not in seen:
                        seen.add(other)
                        todo.append(other)
        return sum(
            max(
                1,
                sum(
                    o.controller is p
                    or o.controller is None
                    and p.player_can_claim_office(o.printed_privilege or "WHITE")
                    and (not preserve_merchant or o.shape == "square")
                    for o in n.offices
                ),
            )
            for n in seen
        )

    for slot, route in enumerate(game.selected_map.routes):
        slots = _slots(game, slot)
        if route.region or route.permanent_bonus_marker or reserved.intersection(slots):
            continue
        if any(post.owner not in (None, p) for post in route.posts):
            continue
        for endpoint, city in enumerate(route.cities):
            office = _next_open_office(city)
            if (
                city.color == DARK_GREEN
                or office is None
                or not p.player_can_claim_office(office.printed_privilege or "WHITE")
                or preserve_merchant
                and office.shape != "square"
            ):
                continue
            if not owned and reachable_size(city) < network_size:
                continue
            if (
                owned
                and city not in owned
                and not any(c in owned for r in city.routes for c in r.cities)
            ):
                continue
            # Ordinary neutral routes, simple shape-compatible office, no printed VP
            # requirement. Choose a route able to provide the office's actual shape.
            if preserve_merchant and any(post.required_shape == "circle" for post in route.posts):
                continue
            if not any(post.required_shape in (None, office.shape) for post in route.posts):
                continue
            choices.append(
                (
                    len(route.posts)
                    + (2 if office.shape == "circle" else 0)
                    - (min(len(city.routes), 4) if not owned else 0),
                    rng.random(),
                    slots,
                    RouteInteraction(slot, endpoint + 1),
                    office.shape,
                )
            )
    if not choices:
        return None
    # Short routes reduce forced prefix length without hardcoding a city.
    _, _, slots, claim, office_shape = min(choices, key=lambda x: x[:2])
    wanted = {}
    own_shapes = [
        game.post_context(i)[1].owner_piece_shape
        for i in slots
        if game.post_context(i)[1].owner is p
    ]
    required = office_shape not in own_shapes
    for i in slots:
        post = game.post_context(i)[1]
        if post.owner is None:
            shape = post.required_shape or (office_shape if required else "square")
            wanted[i] = shape
            required &= shape != office_shape
    if required:
        return None
    return slots, claim, wanted


def _keys_board(seed, map_num, player_count, profile, network_size, rng, dual_upgrade=False):
    """Construct an exact connected network with printed office/inventory rules."""
    game = GameConfiguration(
        map_num=map_num,
        player_count=player_count,
        player_controls=human_players(player_count),
        seed=seed,
    ).create_game()
    _quiet(game)
    pools = {p: _configure_player(p) for p in game.players}
    actor = rng.choice(game.players)
    rival = rng.choice([p for p in game.players if p is not actor])
    minimum, maximum = profile.development_range
    if network_size + int(dual_upgrade) > maximum:
        return None
    if dual_upgrade:
        # Reserve an actual Actions-track advance in generated setup. No free
        # action grants: the normal turn starts from the resulting track.
        _apply_upgrade(actor, pools, ("actions", "square"))
    cities = [
        c
        for c in game.selected_map.cities
        if c.color != DARK_GREEN and c.name != "IsleOfMan" and c.routes
    ]
    network = set()
    # Shared/non-controlled and multi-office cases varied by seed and available
    # development budget. A shared city may give the rival control of tied offices.
    shared = rng.random() < 0.7
    multiple = rng.random() < 0.5 and network_size >= 3 and network_size < maximum

    def place(city, owner):
        office = _next_open_office(city)
        if office is None:
            return False
        # Prevent a generated office from silently advancing development beyond
        # the stage. Account for any privilege upgrades necessary to reach it.
        privilege_steps = max(
            0,
            PRIVILEGE_COLORS.index(office.printed_privilege or "WHITE")
            - PRIVILEGE_COLORS.index(owner.privilege),
        )
        reserve = (
            max(1, network_size - game.calculate_largest_network(owner)) if owner is actor else 1
        )
        if _development_total(game, owner) + reserve + privilege_steps > maximum:
            return False
        if not pools[owner][office.shape]:
            return False
        return _prepare_player_for_office(owner, office, pools, rng) and _place_office(
            office, owner, pools
        )

    def network_capacity(city):
        # At least one white-reachable connected region must fit the requested
        # offices without exceeding the maturity development budget.
        max_privilege = maximum - network_size - int(dual_upgrade)
        reachable = {
            c
            for c in cities
            if c.offices
            and PRIVILEGE_COLORS.index(c.offices[0].printed_privilege or "WHITE") <= max_privilege
        }
        if city not in reachable:
            return 0
        seen, pending = {city}, [city]
        while pending:
            current = pending.pop()
            for route in current.routes:
                for neighbor in route.cities:
                    if neighbor in reachable and neighbor not in seen:
                        seen.add(neighbor)
                        pending.append(neighbor)
        return sum(
            sum(
                PRIVILEGE_COLORS.index(o.printed_privilege or "WHITE") <= max_privilege
                for o in c.offices
            )
            for c in seen
        )

    seeds = [
        c
        for c in cities
        if len(c.offices) >= (4 if multiple and shared else 2 if shared or multiple else 1)
        and network_capacity(c) >= network_size
    ]
    if not seeds:
        seeds = [c for c in cities if network_capacity(c) >= network_size]
    rng.shuffle(seeds)
    for first in seeds:
        if place(first, actor):
            network.add(first)
            break
    else:
        return None
    if multiple:
        place(first, actor)
    if shared:
        for _ in range(sum(o.controller is actor for o in first.offices)):
            if not place(first, rival):
                break
    while game.calculate_largest_network(actor) < network_size:
        connected = [
            c
            for c in cities
            if _next_open_office(c) is not None
            and (c in network or any(n in network for r in c.routes for n in r.cities))
        ]
        rng.shuffle(connected)
        # Prefer new cities on tight development budgets, avoiding expensive
        # privilege requirements just to fill duplicate office slots.
        connected.sort(key=lambda c: c in network)
        for city in connected:
            if place(city, actor):
                network.add(city)
                break
        else:
            return None
    if game.calculate_largest_network(actor) != network_size:
        return None
    for player in game.players:
        if player is actor:
            continue
        if not any(city.determine_controller() is player for city in game.selected_map.cities):
            vacant = [
                city for city in cities if all(office.controller is None for office in city.offices)
            ]
            rng.shuffle(vacant)
            if not any(place(city, player) for city in vacant):
                return None
    if (
        _complete_balanced_development(game, pools, rng, (minimum, maximum), allow_offices=False)
        is None
    ):
        return None
    if actor.keys_index >= len(CITY_KEYS_MAX_VALUES) - 1:
        return None
    _divide_remaining_supply(game.players, pools, rng)
    low, high = profile.score_range
    for player in game.players:
        printed = sum(
            o.awards_points
            for c in game.selected_map.cities
            for o in c.offices
            if o.controller is player
        )
        if printed > high:
            return None
        player.score = rng.randint(max(low, printed), high)
    if not starting_scores_have_valid_sources(game):
        return None
    game.current_full_cities_count = sum(c.city_is_full() for c in game.selected_map.cities)
    if game.current_full_cities_count >= game.selected_map.max_full_cities:
        return None
    _configure_bonus_marker_scenario(game, rng, profile.bonus_markers_remaining)
    _configure_turn(
        game,
        rng,
        BalancedGenerationRequest(
            seed=seed,
            map_num=map_num,
            player_count=player_count,
            ending_condition=EndingCondition.NEAR_SCORE,
            starting_position=StartingPosition.TWO_DECISIONS_BEFORE,
            round_range=profile.round_range,
        ),
        actor,
    )
    if green_city_overflow(game):
        raise StateGenerationError("Generated board exceeds the ten-office green-city limit")
    validate_loaded_game(game)
    return game


def _fresh(
    seed,
    map_num,
    player_count,
    stage,
    ability,
    approach,
    attacker_shape,
    defender_shape,
    target_slot=None,
    network_size=None,
    preserve_merchant=False,
    move_two=True,
):
    rng = Random(seed)
    game = GameConfiguration(
        map_num=map_num,
        player_count=player_count,
        player_controls=human_players(player_count),
        seed=seed,
    ).create_game()
    _quiet(game)
    initial = deepcopy(game)
    actor = rng.randrange(player_count)
    defender = rng.choice([s for s in range(player_count) if s != actor])
    player = game.players[actor]
    targets = [(s, a) for s, a in _routes(game, ability) if target_slot is None or s == target_slot]
    rng.shuffle(targets)
    for route_slot, claim in targets:
        holes = _hole_options(game, route_slot, approach, attacker_shape, defender_shape, rng)
        if holes:
            break
    else:
        return None
    hole, shape, victim = holes[0]
    route = game.selected_map.routes[route_slot]
    target_slots = _slots(game, route_slot)
    extra_hole = (
        rng.choice([slot for slot in target_slots if slot != hole])
        if approach == "move" and move_two and len(target_slots) >= 2
        else None
    )
    extra_shape = (
        game.post_context(extra_hole)[1].required_shape or "square"
        if extra_hole is not None
        else None
    )
    # A fresh Keys merchant displacement needs that merchant after building a network.
    needed = {
        slot: (
            game.post_context(slot)[1].required_shape or "square"
            if preserve_merchant
            else _post_shape(game.post_context(slot)[1], rng)
        )
        for slot in target_slots
        if slot not in (hole, extra_hole)
    }
    reserved = set(target_slots)
    if approach == "displace":
        needed[hole] = victim
    donor = None
    extra_move = None
    donors = []
    if approach == "move":
        for destination, donor_shape in ((hole, shape), (extra_hole, extra_shape)):
            if destination is None:
                continue
            candidates = _move_donor_candidates(
                game, route_slot, destination, donor_shape, player, reserved
            )
            if not candidates:
                return None
            rng.shuffle(candidates)
            selected_donor = candidates[0]
            reserved.add(selected_donor)
            donors.append((selected_donor, donor_shape))
            if donor is None:
                donor = selected_donor
            else:
                extra_move = (destination, donor_shape, selected_donor)
    permission = None
    if route.region:
        city = {"Wales": "Cardiff", "Scotland": "Carlisle"}.get(route.region)
        options = [
            (i, r, j)
            for i, r in enumerate(game.selected_map.routes)
            for j, c in enumerate(r.cities)
            if c.name == city
            and r.region is None
            and not r.permanent_bonus_marker
            and i != route_slot
            and all(p.required_shape in (None, "square") for p in r.posts)
        ]
        if not options:
            return None
        permission_slot, _, endpoint = rng.choice(options)
        permission_posts = _slots(game, permission_slot)
        if any(slot in permission_posts for slot, _ in donors):
            return None
        permission = (permission_posts, RouteInteraction(permission_slot, endpoint + 1))
        reserved.update(permission_posts)
    # Place teacher resources using actual legal actions. Opponents are context,
    # not examples. Stop before any invalid or undesired terminal sequence.
    records = []
    network_plan = None
    for _ in range(600 if network_size else MAX_PREFIX_INTERACTIONS):
        if (
            game.game_end
            or game.round_number > (25 if network_size else MAX_FRESH_ROUNDS)
            or (
                stage == "fresh"
                and track_index(player, ability) != track_index(initial.players[actor], ability)
            )
        ):
            return None
        if stage == "early" and (game.round_number > 5 or max(p.score for p in game.players) > 5):
            return None
        seat = game.current_player_index
        legal = sorted(game.get_legal_actions(), key=DEFAULT_ACTION_CODEC.encode)
        if not legal:
            return None
        action = None
        teach = False
        desired_shape = shape
        if (
            network_size is not None
            and game.calculate_largest_network(player) < network_size
            and game.turn_phase is TurnPhase.ACTIONS
            and seat == actor
        ):
            if network_plan is None:
                network_plan = _network_plan(
                    game, actor, reserved, rng, network_size, preserve_merchant
                )
                if network_plan is None:
                    return None
            posts, office_claim, wanted = network_plan
            if office_claim in legal:
                action = office_claim
                network_plan = None
            else:
                for i, desired in wanted.items():
                    candidate = _shape_action(i, desired)
                    if not game.post_context(i)[1].is_owned() and candidate in legal:
                        action = candidate
                        break
                missing = [
                    desired
                    for i, desired in wanted.items()
                    if not game.post_context(i)[1].is_owned()
                ]
                desired_shape = missing[0] if missing else "square"
            if action is None:
                action = _filler(
                    game, legal, reserved | set(posts), rng, desired_shape, preserve_merchant
                )
            if action is None:
                return None
            try:
                _record(game, action, records, actor, False)
            except (ValueError, StateGenerationError):
                return None
            continue
        if game.turn_phase is TurnPhase.ACTIONS and seat == actor:
            wanted = list(needed.items())
            if approach == "displace":
                wanted.remove((hole, victim))
            route_ready = all(game.post_context(i)[1].owner is player for i, _ in wanted)
            hole_ready = (
                game.post_context(hole)[1].owner is game.players[defender]
                if approach == "displace"
                else not game.post_context(hole)[1].is_owned()
            )
            if extra_hole is not None:
                hole_ready &= not game.post_context(extra_hole)[1].is_owned()
            donor_ready = all(game.post_context(slot)[1].owner is player for slot, _ in donors)
            if route_ready and hole_ready and donor_ready and game.round_number >= 2:
                result = _finish_witness(
                    game, actor, approach, hole, shape, donor, claim, rng, extra_move=extra_move
                )
                if result is not None:
                    trial, suffix = result
                    start, actions = (
                        (initial, records + suffix)
                        if stage == "fresh"
                        else (deepcopy(game), suffix)
                    )
                    demo = _finalize(
                        start,
                        trial,
                        actions,
                        actor,
                        ability,
                        stage,
                        approach,
                        route_slot,
                        network_size,
                    )
                    if demo is not None:
                        return demo
            # Regional access must be acquired by a genuine office claim.
            if (
                permission
                and game.london_priv is not player
                and (game.cardiff_priv if route.region == "Wales" else game.carlisle_priv)
                is not player
            ):
                posts, office_claim = permission
                if office_claim in legal:
                    action = office_claim
                else:
                    choices = [
                        _shape_action(i, "square")
                        for i in posts
                        if not game.post_context(i)[1].is_owned()
                    ]
                    action = next((a for a in choices if a in legal), None)
                desired_shape = "square"
            if action is None:
                rng.shuffle(wanted)
                if not donor_ready:
                    wanted = [
                        (slot, donor_shape)
                        for slot, donor_shape in donors
                        if game.post_context(slot)[1].owner is not player
                    ] + wanted
                for i, desired in wanted:
                    if not game.post_context(i)[1].is_owned():
                        desired_shape = desired
                        candidate = _shape_action(i, desired)
                        if candidate in legal:
                            action = candidate
                            break
            # Staging donors elsewhere establishes context; it must not
            # teach an unrelated placement as if it advanced the upgrade.
            teach = action is not None and not (
                approach == "move"
                and isinstance(action, PostInteraction)
                and action.post_slot in {slot for slot, _ in donors}
            )
        elif game.turn_phase is TurnPhase.ACTIONS and seat == defender and approach == "displace":
            if not game.post_context(hole)[1].is_owned():
                candidate = _shape_action(hole, victim)
                if candidate in legal:
                    action = candidate
                desired_shape = victim
        if action is None:
            protected = set()
            if network_size is not None and game.calculate_largest_network(player) < network_size:
                owned = {
                    c
                    for c in game.selected_map.cities
                    if any(o.controller is player for o in c.offices)
                }
                connected = owned | {n for c in owned for r in c.routes for n in r.cities}
                protected = {
                    i
                    for i, (r, _) in enumerate(game._post_catalogue)
                    if any(c in connected for c in r.cities)
                }
            action = _filler(
                game,
                legal,
                reserved | protected | (set(network_plan[0]) if network_plan else set()),
                rng,
                desired_shape,
                preserve_merchant and seat == actor,
                opponent_context=seat != actor,
            )
            # Necessary Income for the target actor is meaningful, unlike arbitrary filler.
            teach = (
                seat == actor
                and isinstance(action, IncomeInteraction)
                and game.turn_phase is TurnPhase.ACTIONS
            )
        if action is None:
            return None
        try:
            _record(game, action, records, actor, teach)
        except (ValueError, StateGenerationError):
            return None
    return None


def _dual_claim_candidates(start, actor, primary_ability, primary_slot, rng):
    """Stage a second complete own route with resources already unlocked."""
    player = start.players[actor]
    maximum = {
        "Actions": len(ACTIONS_MAX_VALUES) - 1,
        "Keys": len(CITY_KEYS_MAX_VALUES) - 1,
        "Bank": len(BANK_MAX_VALUES) - 1,
        "Book": len(BOOK_OF_KNOWLEDGE_MAX_VALUES) - 1,
        "Privilege": len(PRIVILEGE_COLORS) - 1,
    }
    choices = [
        (ability, slot, action)
        for ability in ABILITIES
        if ability != primary_ability and track_index(player, ability) < maximum[ability]
        for slot, action in _routes(start, ability)
        if slot != primary_slot
    ]
    rng.shuffle(choices)
    for ability, slot, action in choices:
        route = start.selected_map.routes[slot]
        if route.permanent_bonus_marker:
            continue
        if route.is_controlled_by(player):
            yield deepcopy(start), ability, action
            continue
        # New regional pieces require the actor's current valid permission.
        # Existing completed routes can be legally claimed regardless of how
        # they were acquired in earlier rounds.
        if route.region is not None and not start.check_brown_blue_priv(route):
            continue
        # Do not take an opponent's piece or alter any occupied route.
        if any(post.is_owned() for post in route.posts):
            continue
        pool = {
            shape: getattr(player, f"personal_supply_{shape}s")
            + getattr(player, f"general_stock_{shape}s")
            for shape in SHAPES
        }
        shapes = _route_shapes(route, pool, rng=rng)
        if shapes is None:
            continue
        candidate = deepcopy(start)
        owner = candidate.players[actor]
        for post, shape in zip(candidate.selected_map.routes[slot].posts, shapes, strict=True):
            # Spend GS first so the existing primary Place/Displace has the
            # best chance of retaining its prevalidated personal supply.
            for stock in (f"general_stock_{shape}s", f"personal_supply_{shape}s"):
                count = getattr(owner, stock)
                if count:
                    setattr(owner, stock, count - 1)
                    break
            else:
                raise StateGenerationError("Secondary upgrade route exhausted its validated stock")
            post.claim(owner, shape)
        yield candidate, ability, action


def _verify_dual_claim(demo, trial, ability, secondary_action):
    """Prove both legal choices from the exact last pre-claim decision."""
    before = deepcopy(demo.start_game)
    for actor, index, _teach in demo.collector_actions[:-1]:
        if before.active_player != actor:
            return None
        before.apply_ai_action(index)
    if (
        trial.turn_phase is not TurnPhase.ACTIONS
        or trial.current_player_index != demo.actor_index
        or secondary_action not in trial.get_legal_actions()
        or before.turn_phase is not TurnPhase.ACTIONS
        or before.current_player_index != demo.actor_index
    ):
        return None
    primary = DEFAULT_ACTION_CODEC.decode(demo.action_trace[-1])
    legal = before.get_legal_actions()
    if (
        not isinstance(primary, RouteInteraction)
        or primary.route_slot == secondary_action.route_slot
        or primary not in legal
        or secondary_action not in legal
    ):
        return None
    player = before.players[demo.actor_index]
    track_before = track_index(player, ability)
    if track_index(trial.players[demo.actor_index], ability) != track_before:
        return None
    before.apply_structured_action(secondary_action)
    if track_index(player, ability) != track_before + 1:
        return None
    return replace(
        demo,
        secondary_ability=ability,
        secondary_route_slot=secondary_action.route_slot,
        secondary_action_index=DEFAULT_ACTION_CODEC.encode(secondary_action),
    )


def _extended_setup_witness(
    start, actor, approach, hole, shape, donor, claim, route_slot, rng, extra_move=None
):
    """Try a genuine extra paid setup without adding a generation retry.

    A missing post means the original claim is no longer ready after one
    setup. Income is taught only if the intended Place/Displace is unavailable
    before Income and becomes legal after it. Stock is conserved in either
    case, and the whole sequence is checked again by the engine.
    """
    if start.players[actor].actions_remaining < 3:
        return None
    variants = ["place"] if approach == "move" else ["income", "place"]
    rng.shuffle(variants)
    for variant in variants:
        candidate = deepcopy(start)
        player = candidate.players[actor]
        if variant == "place":
            # Do not invent a post or touch the donor or displacement victim.
            # Return one already staged piece on the target route to supply.
            slots = [
                slot
                for slot in _slots(candidate, route_slot)
                if slot != hole and candidate.post_context(slot)[1].owner is player
            ]
            if not slots:
                continue
            slot = rng.choice(slots)
            post = candidate.post_context(slot)[1]
            piece_shape = post.owner_piece_shape
            post.reset_post()
            ps = f"personal_supply_{piece_shape}s"
            setattr(player, ps, getattr(player, ps) + 1)
            preparation = _shape_action(slot, piece_shape)
        else:
            # No shape can pay for a Place/Displace from empty supply.
            # The board generator already owns these pieces; only change
            # their split between personal and general supply.
            for piece_shape in SHAPES:
                ps, gs = f"personal_supply_{piece_shape}s", f"general_stock_{piece_shape}s"
                setattr(player, gs, getattr(player, gs) + getattr(player, ps))
                setattr(player, ps, 0)
            legal = candidate.get_legal_actions()
            if any(_shape_action(hole, piece_shape) in legal for piece_shape in SHAPES):
                continue
            preparation = _income(candidate, candidate.get_legal_actions(), shape, rng)
            if preparation is None:
                continue
        try:
            if green_city_overflow(candidate):
                raise StateGenerationError(
                    "Generated board exceeds the ten-office green-city limit"
                )
            validate_loaded_game(candidate)
            prepared = deepcopy(candidate)
            records = []
            _record(prepared, preparation, records, actor, True)
            if (
                variant == "income"
                and _shape_action(hole, shape) not in prepared.get_legal_actions()
            ):
                continue
            result = _finish_witness(
                prepared, actor, approach, hole, shape, donor, claim, rng, extra_move=extra_move
            )
            if result is None:
                continue
            trial, suffix = result
            return candidate, trial, records + suffix
        except (ValueError, StateGenerationError):
            continue
    return None


def _generated(
    seed,
    map_num,
    player_count,
    stage,
    ability,
    approach,
    attacker_shape,
    defender_shape,
    profile,
    target_slot=None,
    network_size=None,
    dual_upgrade=False,
    projected_score_spread=DEFAULT_PROJECTED_SCORE_SPREAD,
    extended_setup=False,
    move_two=True,
):
    rng = Random(seed)
    if network_size is not None:
        game = _keys_board(seed, map_num, player_count, profile, network_size, rng, dual_upgrade)
        if game is None:
            return None
    else:
        generated = generate_balanced_state(
            BalancedGenerationRequest(
                seed=seed,
                map_num=map_num,
                player_count=player_count,
                ending_condition=EndingCondition.NEAR_SCORE,
                score_range=profile.score_range,
                projected_score_spread=projected_score_spread,
                development_range=profile.development_range,
                bonus_markers_remaining=profile.bonus_markers_remaining,
                completed_cities_below_limit=profile.completed_cities_below_limit,
                starting_position=StartingPosition.TWO_DECISIONS_BEFORE,
                prepared_routes_one_short=True,
                round_range=profile.round_range,
            ),
            max_attempts=8,
        )
        game = generated.game
    _quiet(game)
    actor = game.current_player_index
    # In a dual lesson the second claim must be immediately available after
    # the first. Actions itself can add one when moving onto a higher value.
    if dual_upgrade and game.current_player.actions_remaining < 3:
        idx = game.current_player.actions_index
        gains_action = (
            ability == "Actions"
            and idx + 1 < len(ACTIONS_MAX_VALUES)
            and ACTIONS_MAX_VALUES[idx + 1] > ACTIONS_MAX_VALUES[idx]
        )
        if not gains_action:
            return None
    targets = [(s, a) for s, a in _routes(game, ability) if target_slot is None or s == target_slot]
    rng.shuffle(targets)
    for route_slot, claim in targets:
        route = game.selected_map.routes[route_slot]
        if any(post.is_owned() for post in route.posts) or route.permanent_bonus_marker:
            continue
        if approach != "move" and not game.check_brown_blue_priv(route):
            continue
        for hole, shape, victim in _hole_options(
            game, route_slot, approach, attacker_shape, defender_shape, rng
        )[:8]:
            start = deepcopy(game)
            player = start.players[actor]
            slots = _slots(start, route_slot)
            extra_place = None
            if (
                approach == "place"
                and route.region is None
                and len(slots) >= 3
                and player.actions_remaining >= (4 if dual_upgrade else 3)
                and rng.random() < 0.4
            ):
                extra = rng.choice([i for i in slots if i != hole])
                extra_place = (extra, _post_shape(start.post_context(extra)[1], rng))
            extra_hole = (
                rng.choice([slot for slot in slots if slot != hole])
                if approach == "move" and move_two and len(slots) >= 2
                else None
            )
            extra_shape = (
                start.post_context(extra_hole)[1].required_shape or "square"
                if extra_hole is not None
                else None
            )
            open_slots = {hole, *(() if extra_place is None else (extra_place[0],))}
            if extra_hole is not None:
                open_slots.add(extra_hole)
            # Reserve the final required shape by filling other slots first;
            # randomly sample among actually available piece shapes.
            if not all(
                _stage_piece(start, i, player, _post_shape(start.post_context(i)[1], rng))
                for i in slots
                if i not in open_slots
            ):
                continue
            donor = None
            extra_move = None
            if approach == "displace":
                defenders = [p for p in start.players if p is not player]
                rng.shuffle(defenders)
                if not any(_stage_piece(start, hole, other, victim) for other in defenders):
                    continue
                if not _ensure_supply(player, shape, 2 if victim == "square" else 3):
                    continue
            elif approach == "place":
                needed = [shape] + ([] if extra_place is None else [extra_place[1]])
                feasible = True
                for piece_shape in set(needed):
                    ps, gs = f"personal_supply_{piece_shape}s", f"general_stock_{piece_shape}s"
                    required = needed.count(piece_shape)
                    while getattr(player, ps) < required and getattr(player, gs):
                        setattr(player, gs, getattr(player, gs) - 1)
                        setattr(player, ps, getattr(player, ps) + 1)
                    feasible &= getattr(player, ps) >= required
                if not feasible:
                    continue
            else:
                used = set()
                feasible = True
                for destination, donor_shape in ((hole, shape), (extra_hole, extra_shape)):
                    if destination is None:
                        continue
                    eligible = _move_donor_candidates(
                        start, route_slot, destination, donor_shape, player, used
                    )
                    rng.shuffle(eligible)
                    selected_donor = next(
                        (
                            i
                            for i in eligible
                            if start.post_context(i)[1].owner is player
                            and start.post_context(i)[1].owner_piece_shape == donor_shape
                        ),
                        None,
                    )
                    if selected_donor is None:
                        for i in eligible:
                            if _stage_piece(start, i, player, donor_shape):
                                selected_donor = i
                                break
                    if selected_donor is None:
                        feasible = False
                        break
                    used.add(selected_donor)
                    if donor is None:
                        donor = selected_donor
                    else:
                        extra_move = (destination, donor_shape, selected_donor)
                if not feasible:
                    continue
                if extra_move is None:
                    # Only a fallback generated board is deliberately prepared
                    # with empty personal supply. Stock remains conserved; an
                    # Income+Place would require an extra paid action.
                    for piece_shape in SHAPES:
                        ps = f"personal_supply_{piece_shape}s"
                        gs = f"general_stock_{piece_shape}s"
                        setattr(player, gs, getattr(player, gs) + getattr(player, ps))
                        setattr(player, ps, 0)
            candidates = (
                _dual_claim_candidates(start, actor, ability, route_slot, rng)
                if dual_upgrade
                else ((start, None, None),)
            )
            for candidate, secondary_ability, secondary_action in candidates:
                try:
                    if green_city_overflow(candidate):
                        raise StateGenerationError(
                            "Generated board exceeds the ten-office green-city limit"
                        )
                    validate_loaded_game(candidate)
                    result = _finish_witness(
                        candidate,
                        actor,
                        approach,
                        hole,
                        shape,
                        donor,
                        claim,
                        rng,
                        extra_place,
                        extra_move,
                    )
                    if result is None:
                        continue
                    trial, records = result
                    demo = _finalize(
                        candidate,
                        trial,
                        records,
                        actor,
                        ability,
                        stage,
                        approach,
                        route_slot,
                        network_size,
                    )
                    if demo is None:
                        continue
                    if dual_upgrade:
                        demo = _verify_dual_claim(demo, trial, secondary_ability, secondary_action)
                    if demo is not None:
                        # Preserve the already-proved ordinary witness whenever
                        # the optional longer sequence is unavailable. No new
                        # attempts, seed changes, or ordinary-game fallback.
                        if extended_setup and not dual_upgrade and extra_place is None:
                            setup_rng = Random(seed + 31_337)
                            if setup_rng.random() < 0.5:
                                extended = _extended_setup_witness(
                                    candidate,
                                    actor,
                                    approach,
                                    hole,
                                    shape,
                                    donor,
                                    claim,
                                    route_slot,
                                    setup_rng,
                                    extra_move,
                                )
                                if extended is not None:
                                    expanded = _finalize(
                                        extended[0],
                                        extended[1],
                                        extended[2],
                                        actor,
                                        ability,
                                        stage,
                                        approach,
                                        route_slot,
                                        network_size,
                                    )
                                    if expanded is not None:
                                        return expanded
                        return demo
                except (ValueError, StateGenerationError):
                    continue
    return None


def generate_upgrade_demonstration(
    map_num,
    player_count,
    seed,
    stage,
    ability,
    approach="place",
    *,
    attacker_shape=None,
    defender_shape=None,
    maturity_profile=None,
    route_slot=None,
    network_size=None,
    dual_upgrade=False,
    projected_score_spread=DEFAULT_PROJECTED_SCORE_SPREAD,
    extended_setup=False,
):
    if map_num not in (1, 2, 3) or player_count not in (3, 4, 5):
        raise ValueError("Unsupported map or player count")
    if stage not in STAGES or ability not in ABILITIES or approach not in APPROACHES:
        raise ValueError("Unsupported upgrade demonstration stage, ability or approach")
    if type(dual_upgrade) is not bool or dual_upgrade and stage not in ("mid", "late", "end"):
        raise ValueError("Dual upgrades require a Mid/Late/End board")
    if network_size is not None and (
        ability != "Keys" or type(network_size) is not int or not 2 <= network_size <= 7
    ):
        raise ValueError("Network size must be an integer 2–7 for Keys")
    if dual_upgrade and stage == "mid" and network_size == 7:
        raise ValueError("Mid Keys network7 has no development budget for a third paid action")
    if stage == "early" and network_size is not None and network_size > 4:
        raise ValueError("Early Keys start cannot exceed its development profile")
    if (
        type(projected_score_spread) is not int
        or projected_score_spread
        not in (DEFAULT_PROJECTED_SCORE_SPREAD, BRITANNIA_END_TRAINING_SCORE_SPREAD)
        or (
            projected_score_spread != DEFAULT_PROJECTED_SCORE_SPREAD
            and (map_num != 3 or stage != "end" or network_size is not None)
        )
    ):
        raise ValueError("Wider projected-score spread requires a Britannia End generated lesson")
    if attacker_shape not in (None, *SHAPES) or defender_shape not in (None, *SHAPES):
        raise ValueError("Unsupported demonstration piece shape")
    if (
        stage not in ("fresh", "early") or (stage == "early" and network_size is not None)
    ) and maturity_profile is None:
        from training.balanced_curriculum import _PROFILE_BY_NAME

        maturity_profile = _PROFILE_BY_NAME[stage]
    # Prefer two genuine transfers throughout the bounded first pass.
    # Only then try a single-hole lesson with a proved unavailable Place;
    # this retains the same planned map/stage/ability/route/network cell.
    for attempt in range(MAX_ATTEMPTS * (2 if approach == "move" else 1)):
        pause_training()
        attempt_seed = seed + attempt * 8 * 1_000_003
        move_two = attempt < MAX_ATTEMPTS
        try:
            if stage == "fresh" or (stage == "early" and network_size is None):
                result = _fresh(
                    attempt_seed,
                    map_num,
                    player_count,
                    stage,
                    ability,
                    approach,
                    attacker_shape,
                    defender_shape,
                    route_slot,
                    network_size,
                    move_two=move_two,
                )
            else:
                result = _generated(
                    attempt_seed,
                    map_num,
                    player_count,
                    stage,
                    ability,
                    approach,
                    attacker_shape,
                    defender_shape,
                    maturity_profile,
                    route_slot,
                    network_size,
                    dual_upgrade,
                    projected_score_spread,
                    extended_setup,
                    move_two=move_two,
                )
            if result is not None:
                return result
        except StateGenerationError:
            continue
    # A Fresh Eastern Hanseatic Keys displacement with a merchant can exhaust
    # that single piece while building the network. Preserve it only after
    # the ordinary randomized attempts fail, retaining successful old seeds.
    if (
        map_num == 2
        and stage == "fresh"
        and ability == "Keys"
        and approach == "displace"
        and attacker_shape == "circle"
        and network_size is not None
    ):
        for attempt in range(MAX_ATTEMPTS):
            pause_training()
            attempt_seed = seed + (MAX_ATTEMPTS + attempt) * 8 * 1_000_003
            try:
                result = _fresh(
                    attempt_seed,
                    map_num,
                    player_count,
                    stage,
                    ability,
                    approach,
                    attacker_shape,
                    defender_shape,
                    route_slot,
                    network_size,
                    preserve_merchant=True,
                )
            except StateGenerationError:
                continue
            if result is not None:
                return result
    raise UpgradeDemonstrationUnavailable(
        f"No legal {stage} {approach} {ability} demonstration for map {map_num}/{player_count}"
    )
