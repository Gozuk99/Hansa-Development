"""Bounded, legal focused starting positions; never play a model or save a pool."""

from copy import deepcopy
from dataclasses import dataclass
from random import Random

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_config import GameConfiguration, human_players
from game.game_runner import legal_action_indices
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from map_data.constants import DARK_GREEN
from tools.check_move_claim_pairs import _regional_discovery, _verify_pair
from tools.generate_move_claim_early import (
    board_fingerprint,
    generate_regional_case,
    regional_transitions,
)
from training.balanced_state_generator import (
    BalancedGenerationRequest,
    EndingCondition,
    MoveContinuationScenario,
    StartingPosition,
    _configure_turn,
    generate_balanced_state,
)
from training.targeted_state_generator import (
    StateGenerationError,
    _apply_upgrade,
    _can_prepare_route,
    _configure_player,
    _divide_remaining_supply,
    _ensure_personal_piece,
    _ensure_pool_count,
    _fill_prepared_route,
    _next_open_office,
    _place_office,
    _prepare_player_for_office,
    _upgrade_choices,
)
from training.upgrade_practice import (
    _early_upgrade_alternative,
    available_upgrade_claims,
    generate_early_upgrade_claim,
)


@dataclass(frozen=True)
class FocusedStart:
    game: object
    stage: str
    label: str
    proof: tuple[int, ...]
    alternatives: tuple[int, ...]
    alternate_proof: tuple[int, ...] = ()


def focused_position_key(game):
    """Identify a generated decision state, not its setup seed or RNG stream."""
    board = game.selected_map

    def seat(player):
        return None if player is None else player.order

    def piece_states(route_snapshot):
        return tuple(
            tuple((seat(owner), shape) for owner, shape in route) for route in route_snapshot
        )

    def marker_type(marker):
        return None if marker is None else marker.type

    # Focused starts are normal action decisions or loaded ordinary Moves.
    # Their paid budgets and pre-pickup layouts affect both legality and credit.
    if game.turn_phase not in (TurnPhase.ACTIONS, TurnPhase.MOVE_PIECES):
        raise StateGenerationError("Unsupported focused decision phase")
    key = (
        board_fingerprint(game),
        game.current_player_index,
        game.active_player,
        game.turn_phase.value,
        game.turn_number,
        game.round_number,
        getattr(game, "explicit_bonus_end_turn", False),
        getattr(game, "britannia_rules_version", 0),
        getattr(game, "green_city_tribute_rules_version", 0),
        tuple(sorted(getattr(game, "regional_permissions_spent", ()))),
        tuple(
            (
                tuple(
                    (
                        seat(office.controller),
                        office.owner_piece_shape,
                        office.shape,
                        office.printed_privilege,
                        office.awards_points,
                        office.place_adjacent_office,
                    )
                    for office in city.offices
                ),
                tuple(seat(owner) for owner in city.tributed_players),
            )
            for city in board.cities
        ),
        tuple(
            (
                marker_type(route.bonus_marker),
                marker_type(route.permanent_bonus_marker),
                tuple(seat(owner) for owner in route.tribute_owners),
                tuple(seat(owner) for owner in route.block_marker_owners),
                tuple(post.blocked_bm for post in route.posts),
            )
            for route in board.routes
        ),
        tuple(
            (
                player.score,
                player.keys_index,
                player.actions_index,
                player.privilege,
                player.book,
                player.bank,
                player.general_stock_squares,
                player.general_stock_circles,
                player.personal_supply_squares,
                player.personal_supply_circles,
                player.actions_remaining,
                player.actions_at_turn_start,
                player.actions_granted_this_turn,
                player.paid_actions_spent_this_turn,
                player.paid_move_actions_spent_this_turn,
                player.consecutive_paid_move_actions,
                player.ending_turn,
                player.pieces_to_pickup,
                player.pieces_to_place,
                tuple(
                    (shape, seat(owner), region) for shape, owner, region in player.holding_pieces
                ),
                player.brown_priv_count,
                player.blue_priv_count,
                player.london_priv_count,
                tuple(marker.type for marker in player.bonus_markers),
                tuple(marker.type for marker in player.used_bonus_markers),
                tuple(player.mission_card or ()),
                tuple(player.tiles),
            )
            for player in game.players
        ),
        (
            None
            if game.normal_move_pre_board_snapshot is None
            else piece_states(game.normal_move_pre_board_snapshot)
        ),
        tuple(board.bonus_marker_pool),
        tuple(game.pending_bonus_markers),
        game.replace_bonus_marker,
        game.use_mission_cards,
        game.use_emperors_favour,
        tuple(game.tile_pool),
        tuple(sorted(seat(owner) for owner in game.players_who_completed_east_west)),
        tuple(
            seat(space["owner"])
            for space in (
                board.specialprestigepoints.circle_data if board.specialprestigepoints else ()
            )
        ),
    )
    visible_history = tuple(
        (
            tuple(sorted(getattr(player, "visible_move_claim_route_slots", ()))),
            tuple(sorted(getattr(player, "visible_move_focus_route_slots", ()))),
        )
        for player in game.players
    )
    # Neutral positions retain their previous identity.
    if any(pending or focus for pending, focus in visible_history):
        return key + (visible_history,)
    return key


def _move_claim_start(slot, seed, profile):
    if profile is None or profile.name not in {"mid", "late", "end"}:
        raise ValueError("Focused Move requires an existing Mid/Late/End maturity profile")
    capacity = 3 + slot.occurrence % 2
    generated = generate_balanced_state(
        BalancedGenerationRequest(
            seed=seed,
            map_num=slot.map_num,
            player_count=slot.player_count,
            ending_condition=EndingCondition.NEAR_SCORE,
            score_range=profile.score_range,
            development_range=profile.development_range,
            bonus_markers_remaining=profile.bonus_markers_remaining,
            completed_cities_below_limit=profile.completed_cities_below_limit,
            starting_position=profile.starting_position,
            prepared_routes_one_short=True,
            round_range=profile.round_range,
            move_continuation_scenario=MoveContinuationScenario.MOVE_TO_CLAIM,
            move_capacity=capacity,
            move_held_piece_count=capacity,
        ),
        max_attempts=32,
    )
    game = generated.game
    trial = deepcopy(game)
    actor = trial.current_player
    route = trial.selected_map.routes[generated.move_target_route_index]
    if len(actor.holding_pieces) != actor.book or actor.book != capacity:
        raise StateGenerationError("Focused Move does not hold its full capacity")
    actions = []
    first_alternatives = ()
    while actor.holding_pieces:
        shape = PieceShape.MERCHANT if actor.holding_pieces[0][0] == "circle" else PieceShape.TRADER
        legal = tuple(trial.get_legal_actions())
        choices = [
            action
            for action in legal
            if isinstance(action, PostInteraction)
            and action.shape is shape
            and trial.post_context(action.post_slot)[0] is route
        ]
        if not choices:
            raise StateGenerationError("Focused Move cannot legally fill its target")
        if not actions:
            first_alternatives = tuple(
                DEFAULT_ACTION_CODEC.encode(action)
                for action in legal
                if isinstance(action, PostInteraction)
                and trial.post_context(action.post_slot)[0] is not route
            )
        action = choices[0]
        actions.append(DEFAULT_ACTION_CODEC.encode(action))
        trial.apply_structured_action(action)
    claims = [
        action
        for action in trial.get_legal_actions()
        if isinstance(action, RouteInteraction)
        and action.route_slot == generated.move_target_route_index
    ]
    if not claims or not first_alternatives:
        raise StateGenerationError("Focused Move needs a claim and an alternate destination")
    actions.append(DEFAULT_ACTION_CODEC.encode(claims[0]))
    return FocusedStart(
        game,
        profile.name,
        f"move_to_claim_book{capacity}",
        tuple(actions),
        first_alternatives,
    )


def _network_keys_start(slot, seed):
    """Construct a legal Keys claim with a connected office network of a known size."""
    rng = Random(seed)
    size = (1, 2, 4, 8)[slot.occurrence % 4]
    keys_index = slot.occurrence // 4 % 4
    game = GameConfiguration(
        map_num=slot.map_num,
        player_count=slot.player_count,
        player_controls=human_players(slot.player_count),
        seed=seed,
        randomize_starting_bonus_marker_locations=True,
    ).create_game()
    game.set_interactive_errors(False)
    pools = {player: _configure_player(player) for player in game.players}
    actor = rng.choice(game.players)
    rival = rng.choice([player for player in game.players if player is not actor])
    for _ in range(keys_index):
        _apply_upgrade(actor, pools, ("keys", "square"))

    # Standard offices on ordinary, non-regional routes can be built without
    # a permanent-marker or regional-placement permission assumption.
    cities = [
        city
        for city in game.selected_map.cities
        if city.color != DARK_GREEN
        and city.name != "IsleOfMan"
        and any(
            route.region is None and route.permanent_bonus_marker is None for route in city.routes
        )
    ]
    initial_offices = min(2, size)

    def has_room_to_grow(city):
        connected = {city}
        pending = [city]
        capacity = 0
        while pending:
            current = pending.pop()
            for route in current.routes:
                for neighbor in route.cities:
                    if neighbor in cities and neighbor not in connected:
                        connected.add(neighbor)
                        pending.append(neighbor)
                        capacity += len(neighbor.offices)
            if capacity >= size - initial_offices:
                return True
        return False

    shared_candidates = [
        city
        for city in cities
        if len(city.offices) >= initial_offices * 2 and has_room_to_grow(city)
    ]
    if not shared_candidates:
        raise StateGenerationError("No suitable shared city for a Keys network")
    shared = rng.choice(shared_candidates)

    def place_next(city, owner):
        office = _next_open_office(city)
        return (
            office is not None
            and _prepare_player_for_office(owner, office, pools, rng)
            and _place_office(office, owner, pools)
        )

    # Use real printed office order and privilege. A tied rival owns the
    # rightmost office, so our offices count toward network but not control.
    for owner in (actor, rival):
        for _ in range(initial_offices):
            if not place_next(shared, owner):
                raise StateGenerationError("Could not legally populate the shared city")
    if shared.determine_controller() is not rival:
        raise StateGenerationError("The shared city must not be controlled by the Keys player")

    network = {shared}
    for _ in range(size - initial_offices):
        connected = [
            city
            for city in cities
            if city is not shared
            and _next_open_office(city) is not None
            and (
                city in network
                or any(
                    neighbor in network
                    for route in city.routes
                    for neighbor in route.cities
                    if neighbor is not city
                )
            )
        ]
        rng.shuffle(connected)
        for city in connected:
            if place_next(city, actor):
                network.add(city)
                break
        else:
            raise StateGenerationError("Could not grow the connected Keys network")

    # Add competing development, not identical empty opponent boards.
    for owner in game.players:
        if owner is actor:
            continue
        for _ in range(rng.randint(1, min(3, size))):
            choices = _upgrade_choices(owner)
            if choices:
                _apply_upgrade(owner, pools, rng.choice(choices))
        candidates = [
            city for city in cities if city not in network and _next_open_office(city) is not None
        ]
        rng.shuffle(candidates)
        for city in candidates:
            if place_next(city, owner):
                break

    if actor.keys_index != keys_index or game.calculate_largest_network(actor) != size:
        raise StateGenerationError("Keys setup changed its intended track or network size")
    if shared.determine_controller() is not rival:
        raise StateGenerationError("The shared city lost its rival controller")
    targets = [
        route
        for route in game.selected_map.routes
        if route.region is None
        and _can_prepare_route(route)
        and any("Keys" in city.upgrade_city_type for city in route.cities)
    ]
    rng.shuffle(targets)
    for route in targets:
        prepared, _ = _fill_prepared_route(route, actor, pools[actor], None, False, rng)
        if prepared:
            break
    else:
        raise StateGenerationError("No legal full Keys route fits the network's piece supply")

    _divide_remaining_supply(game.players, pools, rng)
    # Retain a productive placement alternative, even when all route posts
    # are ready. No movement or scoring choice is forced during training.
    _ensure_personal_piece(actor, "square")
    stage = "early" if size <= 2 and keys_index == 0 else "mid"
    for player in game.players:
        printed_points = sum(
            office.awards_points
            for city in game.selected_map.cities
            for office in city.offices
            if office.controller is player
        )
        player.score = printed_points + rng.randint(0, 3 if stage == "early" else 7)
    game.current_full_cities_count = sum(city.city_is_full() for city in game.selected_map.cities)
    _configure_turn(
        game,
        rng,
        BalancedGenerationRequest(
            seed=seed,
            map_num=slot.map_num,
            player_count=slot.player_count,
            ending_condition=EndingCondition.NEAR_SCORE,
            starting_position=StartingPosition.TWO_DECISIONS_BEFORE,
            round_range=(4, 7) if stage == "early" else (8, 15),
        ),
        actor,
    )
    validate_loaded_game(game)
    legal = legal_action_indices(game)
    route_slot = game.selected_map.routes.index(route)
    for claim in available_upgrade_claims(game, legal):
        action = DEFAULT_ACTION_CODEC.decode(claim["action_index"])
        if action.route_slot != route_slot or claim["upgrade"] != "Keys":
            continue
        alternate = _early_upgrade_alternative(game, legal, claim, route_slot, rng)
        if alternate is None:
            continue
        return FocusedStart(
            game,
            stage,
            f"upgrade_keys_network{size}_track{keys_index}",
            (claim["action_index"],),
            (alternate,),
        )
    raise StateGenerationError("Keys setup does not offer an exact legal upgrade and alternate")


def _merchant_office_start(slot, seed):
    """Offer two ordinary offices on one route without prescribing either claim."""
    rng = Random(seed)
    scarce = slot.occurrence % 2 == 0
    config = GameConfiguration(
        map_num=slot.map_num,
        player_count=slot.player_count,
        player_controls=human_players(slot.player_count),
        seed=seed,
    )
    baseline = config.create_game()
    baseline.set_interactive_errors(False)
    candidates = [
        (route_index, side, office_index)
        for route_index, route in enumerate(baseline.selected_map.routes)
        if route.region is None
        and _can_prepare_route(route)
        and not any(post.required_shape for post in route.posts)
        and all(city.color != DARK_GREEN for city in route.cities)
        for side, city in enumerate(route.cities)
        if route.cities[1 - side].offices and route.cities[1 - side].offices[0].shape == "square"
        for office_index, office in enumerate(city.offices)
        if office.shape == "circle" and len(city.offices) > 1
    ]
    rng.shuffle(candidates)
    for attempt, (route_index, side, office_index) in enumerate(candidates):
        if seed is None:
            game = deepcopy(baseline)
        else:
            game = config.create_game() if attempt else baseline
            game.set_interactive_errors(False)
        actor_index = rng.randrange(slot.player_count)
        actor = game.players[actor_index]
        rival = game.players[(actor_index + 1) % slot.player_count]
        pools = {player: _configure_player(player) for player in game.players}
        route = game.selected_map.routes[route_index]
        merchant_city, trader_city = route.cities[side], route.cities[1 - side]
        if not all(
            _prepare_player_for_office(rival, office, pools, rng)
            and _place_office(office, rival, pools)
            for office in merchant_city.offices[:office_index]
        ):
            continue
        if not all(
            _prepare_player_for_office(actor, office, pools, rng)
            for office in (merchant_city.offices[office_index], trader_city.offices[0])
        ):
            continue
        if not _ensure_pool_count(actor, pools, "circle", 1 if scarce else rng.randint(2, 4), rng):
            continue
        if scarce and pools[actor]["circle"] != 1:
            continue
        if pools[actor]["square"] < len(route.posts) - 1:
            continue
        reusable = pools[actor]["circle"]
        merchant_post = rng.randrange(len(route.posts))
        for index, post in enumerate(route.posts):
            shape = "circle" if index == merchant_post else "square"
            post.claim(actor, shape)
            pools[actor][shape] -= 1
        _divide_remaining_supply(game.players, pools, rng)
        for player in game.players:
            player.score = sum(
                office.awards_points
                for city in game.selected_map.cities
                for office in city.offices
                if office.controller is player
            )
        game.current_full_cities_count = sum(
            city.city_is_full() for city in game.selected_map.cities
        )
        _configure_turn(
            game,
            rng,
            BalancedGenerationRequest(
                seed=seed,
                map_num=slot.map_num,
                player_count=slot.player_count,
                ending_condition=EndingCondition.NEAR_SCORE,
                starting_position=StartingPosition.TWO_DECISIONS_BEFORE,
                round_range=(4, 7),
            ),
            actor,
        )
        merchant = RouteInteraction(route_index, side + 1)
        trader = RouteInteraction(route_index, 2 - side)
        legal = game.get_legal_actions()
        if merchant not in legal or trader not in legal:
            continue
        # Both outcomes are actual office claims, not just different action IDs.
        for action, endpoint, target_index, shape in (
            (merchant, side, office_index, "circle"),
            (trader, 1 - side, 0, "square"),
        ):
            trial = deepcopy(game)
            trial_actor = trial.current_player
            office = trial.selected_map.routes[route_index].cities[endpoint].offices[target_index]
            trial.apply_structured_action(action)
            expected = reusable - int(shape == "circle")
            if (
                trial.game_end
                or office.controller is not trial_actor
                or office.owner_piece_shape != shape
                or trial_actor.general_stock_circles + trial_actor.personal_supply_circles
                != expected
            ):
                break
            validate_loaded_game(trial)
        else:
            merchant_index = DEFAULT_ACTION_CODEC.encode(merchant)
            trader_index = DEFAULT_ACTION_CODEC.encode(trader)
            return FocusedStart(
                game,
                "early",
                "merchant_office_scarce" if scarce else "merchant_office_surplus",
                (merchant_index,),
                (trader_index,),
                (trader_index,),
            )
    raise StateGenerationError("No legal Merchant office with a competing Trader office")


def generate_focused_start(slot, seed, *, move_profile=None):
    """Return one validated start and a useful witness, not a prescribed move."""
    if not slot.focused:
        raise ValueError("A normal slot does not request a focused start")
    if slot.family == "early_upgrade":
        result = generate_early_upgrade_claim(slot.map_num, slot.player_count, seed=seed)
        if result is None:
            raise StateGenerationError("No bounded early upgrade claim for this seed")
        claim, game = result
        start = FocusedStart(
            game,
            claim["stage"],
            f"upgrade_{claim['upgrade'].lower()}",
            (claim["action_index"],),
            (claim["alternate_action_index"],),
        )
    elif slot.family == "network_keys":
        start = _network_keys_start(slot, seed)
    elif slot.family == "merchant_office":
        start = _merchant_office_start(slot, seed)
    elif slot.family == "regional_move_to_claim":
        transitions = regional_transitions(slot.player_count)
        origin, target = transitions[slot.occurrence % len(transitions)]
        case = generate_regional_case(slot.player_count, seed, origin, target)
        if case is None:
            raise StateGenerationError("No bounded regional Move-to-Claim for this seed")
        game, pair = _verify_pair(case)
        _regional_discovery(game, pair, origin, target)
        start = FocusedStart(
            game,
            pair["phase"],
            f"regional_{origin.lower()}_to_{(target or 'England').lower()}",
            tuple(pair["move_and_claim"]),
            (),
            tuple(pair["other_move"]),
        )
    elif slot.family == "move_to_claim":
        start = _move_claim_start(slot, seed, move_profile)
    else:
        raise ValueError(f"Unknown focused family: {slot.family}")
    validate_loaded_game(start.game)
    if (start.game.map_num, len(start.game.players)) != (slot.map_num, slot.player_count):
        raise StateGenerationError("Focused generator changed its planned board or player count")
    return start
