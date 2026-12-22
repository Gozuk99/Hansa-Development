"""Generate small, reachable first-round Move→Claim practice setups."""

from copy import deepcopy
import hashlib
import json
from random import Random

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import unmasked_action_groups
from game.game_runner import configure_simulation_rules  # noqa: E402
from game.game_config import GameConfiguration, human_players
from game.structured_actions import (
    ControlInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase


MAX_ROUND = 3
MAX_INTERACTIONS = 75


def claimable_routes(game):
    return {
        action.route_slot
        for action in game.get_legal_actions()
        if isinstance(action, RouteInteraction)
    }


def _moves(game, route_slot, origin, destination, rng):
    actor = game.current_player
    before = claimable_routes(game)
    if route_slot in before or actor.actions_remaining < 2:
        return None
    available = game.get_legal_actions()
    pickups = [
        action
        for action in available
        if isinstance(action, PostInteraction) and action.post_slot == origin
    ]
    for pickup in pickups:
        moved = deepcopy(game)
        moved.apply_structured_action(pickup)
        drops = [
            action for action in moved.get_legal_actions() if isinstance(action, PostInteraction)
        ]
        fill = next((action for action in drops if action.post_slot == destination), None)
        if fill is None:
            continue
        useful = deepcopy(moved)
        useful.apply_structured_action(fill)
        if claimable_routes(useful) - before != {route_slot}:
            continue
        claim = next(
            action
            for action in useful.get_legal_actions()
            if isinstance(action, RouteInteraction) and action.route_slot == route_slot
        )
        wrong = [
            action
            for action in drops
            if action.post_slot != origin
            and moved.post_context(action.post_slot)[1].owner is None
            and moved.post_context(action.post_slot)[0] is not moved.selected_map.routes[route_slot]
        ]
        rng.shuffle(wrong)
        for other in wrong[:12]:
            branch = deepcopy(moved)
            branch.apply_structured_action(other)
            if (
                branch.current_player.paid_actions_spent_this_turn
                == actor.paid_actions_spent_this_turn + 1
                and claimable_routes(branch) == before
            ):
                return tuple(map(DEFAULT_ACTION_CODEC.encode, (pickup, fill, claim, other)))
    return None


def start_board(
    board,
    seats,
    seed,
    *,
    explicit_bonus_end_turn=True,
    britannia_rules_version=1,
    green_city_tribute_rules_version=1,
):
    """Use one identical standard setup for generation and verification."""
    game = GameConfiguration(
        map_num=board, player_count=seats, player_controls=human_players(seats), seed=seed
    ).create_game()
    configure_simulation_rules(
        game,
        explicit_bonus_end_turn=explicit_bonus_end_turn,
        britannia_rules_version=britannia_rules_version,
        green_city_tribute_rules_version=green_city_tribute_rules_version,
    )
    game.set_interactive_errors(False)
    for player in game.players:
        player.messages_enabled = False
    return game


def generate_case(board, seats, seed):
    """Return one legal trace or None within three rounds and 75 interactions."""
    rng = Random(seed)
    game = start_board(board, seats, seed)
    route_slot = rng.choice(
        [
            slot
            for slot, route in enumerate(game.selected_map.routes)
            if 2 <= len(route.posts) <= 3 and not route.has_permanent_bm_type
        ]
    )
    target = game.selected_map.routes[route_slot]
    indexed = enumerate(game._post_catalogue)
    route_slots = [index for index, (route, _post) in indexed if route is target]
    rng.shuffle(route_slots)
    destination = route_slots.pop()
    actor = rng.randrange(seats)
    donor = None
    prefix = []
    for _ in range(MAX_INTERACTIONS):
        if game.round_number > MAX_ROUND or game.game_end:
            return None
        is_actor = game.current_player_index == actor
        if is_actor and not route_slots and donor is not None:
            suffix = _moves(game, route_slot, donor, destination, rng)
            if suffix is not None:
                return board, seats, seed, "early", tuple(prefix), suffix
        if game.turn_phase is not TurnPhase.ACTIONS:
            return None
        legal = game.get_legal_actions()
        empty = [
            action
            for action in legal
            if isinstance(action, PostInteraction)
            and game.post_context(action.post_slot)[1].owner is None
        ]
        outside = [
            action for action in empty if game.post_context(action.post_slot)[0] is not target
        ]
        if is_actor and route_slots:
            wanted = [action for action in empty if action.post_slot in route_slots]
        else:
            wanted = []
        if wanted:
            action = rng.choice(wanted)
            route_slots.remove(action.post_slot)
        elif outside:
            action = rng.choice(outside)
            if is_actor and donor is None:
                donor = action.post_slot
        else:
            # Only end the turn; don't fabricate Income or another action to advance.
            action = next((item for item in legal if isinstance(item, ControlInteraction)), None)
            if action is None:
                return None
        # Reuse the legal choices from this unchanged board for execution.
        action_index = DEFAULT_ACTION_CODEC.encode(action)
        game._apply_prevalidated_ai_action(action_index, DEFAULT_ACTION_CODEC.create_mask(legal))
        prefix.append(action_index)
    return None


def board_fingerprint(game):
    """Dedup the visible piece layout and active seat, independent of RNG or seed."""
    posts = [
        (None if post.owner is None else post.owner.order, post.owner_piece_shape)
        for _route, post in game._post_catalogue
    ]
    return hashlib.sha256(
        json.dumps(
            (
                game.map_num,
                len(game.players),
                game.current_player.order,
                posts,
            )
        ).encode()
    ).hexdigest()


MAX_REGIONAL_ROUND = 8
MAX_REGIONAL_INTERACTIONS = 130

# Scotland is not on the three-player board.
REGIONAL_TRANSITIONS = (
    ("Wales", "Wales"),
    ("Wales", None),
    ("Scotland", "Scotland"),
    ("Scotland", None),
)


def regional_transitions(seats):
    return tuple(pair for pair in REGIONAL_TRANSITIONS if seats > 3 or pair[0] == "Wales")


def _representative_actions(game):
    """Return one legal representative of each semantic group."""
    indices = tuple(sorted(DEFAULT_ACTION_CODEC.encode(a) for a in game.get_legal_actions()))
    groups = unmasked_action_groups(game, indices)
    return [DEFAULT_ACTION_CODEC.decode(group[0]) for group in groups]


def _regional_moves(game, route_slot, origin, rng):
    """Complete Book2's pickup scaffold before placing either piece."""
    player = game.current_player
    if (
        player.book != 2
        or player.actions_remaining < 2
        or player.general_stock_squares + player.general_stock_circles
    ):
        return None
    before = claimable_routes(game)
    if route_slot in before:
        return None
    donor_route, donor_post = game.post_context(origin)
    pickup = next(
        (
            action
            for action in _representative_actions(game)
            if isinstance(action, PostInteraction)
            and game.post_context(action.post_slot)[0] is donor_route
            and game.post_context(action.post_slot)[1].owner is player
            and game.post_context(action.post_slot)[1].owner_piece_shape
            == donor_post.owner_piece_shape
        ),
        None,
    )
    if pickup is None:
        return None
    one = deepcopy(game)
    one.apply_structured_action(pickup)
    target = one.selected_map.routes[route_slot]
    fillers = [
        action
        for action in _representative_actions(one)
        if isinstance(action, PostInteraction)
        and one.post_context(action.post_slot)[0] is target
        and one.post_context(action.post_slot)[1].owner is one.current_player
    ]
    rng.shuffle(fillers)
    for filler in fillers:
        moved = deepcopy(one)
        moved.apply_structured_action(filler)
        target = moved.selected_map.routes[route_slot]
        drops = [
            action
            for action in _representative_actions(moved)
            if isinstance(action, PostInteraction)
            and not moved.post_context(action.post_slot)[1].is_owned()
        ]
        useful_drops = [
            action for action in drops if moved.post_context(action.post_slot)[0] is target
        ]
        other_drops = [
            action
            for action in drops
            if moved.post_context(action.post_slot)[0] is not target
            and action.post_slot != pickup.post_slot
        ]
        rng.shuffle(other_drops)
        for fill in useful_drops:
            useful = deepcopy(moved)
            useful.apply_structured_action(fill)
            restore_options = [
                action
                for action in _representative_actions(useful)
                if isinstance(action, PostInteraction)
                and useful.post_context(action.post_slot)[0]
                is useful.selected_map.routes[route_slot]
                and not useful.post_context(action.post_slot)[1].is_owned()
            ]
            for restore in restore_options:
                completed = deepcopy(useful)
                completed.apply_structured_action(restore)
                if claimable_routes(completed) != before | {route_slot}:
                    continue
                claim = next(
                    action
                    for action in _representative_actions(completed)
                    if isinstance(action, RouteInteraction) and action.route_slot == route_slot
                )
                for other in other_drops[:12]:
                    branch = deepcopy(moved)
                    branch.apply_structured_action(other)
                    returns = [
                        action
                        for action in _representative_actions(branch)
                        if isinstance(action, PostInteraction)
                        and branch.post_context(action.post_slot)[0]
                        is branch.selected_map.routes[route_slot]
                        and not branch.post_context(action.post_slot)[1].is_owned()
                    ]
                    for return_piece in returns:
                        alternative = deepcopy(branch)
                        alternative.apply_structured_action(return_piece)
                        if claimable_routes(alternative) == before:
                            pickups = (pickup, filler)
                            encode = DEFAULT_ACTION_CODEC.encode
                            return (
                                tuple(map(encode, pickups + (fill, restore, claim))),
                                tuple(map(encode, pickups + (other, return_piece))),
                            )
    return None


def generate_regional_case(seats, seed, origin_region, target_region):
    """Earn regional access by a real office claim, then build a Move→Claim pair."""
    if (origin_region, target_region) not in regional_transitions(seats):
        raise ValueError("Choose a region transition supported by this Britannia board.")
    rng = Random(seed)
    game = start_board(3, seats, seed)
    permission_city = {"Wales": "Cardiff", "Scotland": "Carlisle"}[origin_region]
    routes = list(enumerate(game.selected_map.routes))
    permission_slot, permission = rng.choice(
        [
            (slot, route)
            for slot, route in routes
            if route.region is None
            and not (route.bonus_marker or route.permanent_bonus_marker)
            and any(city.name == permission_city for city in route.cities)
            and all(post.required_shape in (None, "square") for post in route.posts)
        ]
    )
    permission_claim = RouteInteraction(
        permission_slot,
        1 + next(i for i, city in enumerate(permission.cities) if city.name == permission_city),
    )
    route_slot, target = rng.choice(
        [
            (slot, route)
            for slot, route in routes
            if route is not permission
            and route.region == target_region
            and 2 <= len(route.posts) <= 3
            and not route.has_permanent_bm_type
        ]
    )
    indexed = list(enumerate(game._post_catalogue))
    permission_posts = {i for i, (route, _) in indexed if route is permission}
    target_posts = [i for i, (route, _) in indexed if route is target]
    destination = rng.choice(target_posts)
    target_posts.remove(destination)
    required = game.post_context(destination)[1].required_shape
    donor_shape = required or rng.choice(("square", "circle"))
    donor_choices = [
        i
        for i, (route, post) in indexed
        if route not in (permission, target)
        and post.region == origin_region
        and post.required_shape in (None, donor_shape)
    ]
    if not donor_choices:
        return None
    donor = rng.choice(donor_choices)
    donor_action_shape = PieceShape.TRADER if donor_shape == "square" else PieceShape.MERCHANT
    reserved_posts = permission_posts | set(target_posts) | {destination, donor}
    actor = rng.randrange(seats)
    prefix = []
    permission_earned = False
    for _ in range(MAX_REGIONAL_INTERACTIONS):
        if game.round_number > MAX_REGIONAL_ROUND or game.game_end:
            return None
        is_actor = game.current_player_index == actor
        if (
            is_actor
            and permission_earned
            and all(
                game.post_context(i)[1].owner is game.current_player for i in (*target_posts, donor)
            )
        ):
            suffix = _regional_moves(game, route_slot, donor, rng)
            if suffix is not None:
                return 3, seats, seed, "early", tuple(prefix), suffix
        if game.turn_phase is not TurnPhase.ACTIONS:
            return None
        legal = game.get_legal_actions()
        empty = [
            action
            for action in legal
            if isinstance(action, PostInteraction)
            and game.post_context(action.post_slot)[1].owner is None
        ]
        if is_actor and permission_claim in legal and not permission_earned:
            action = permission_claim
            permission_earned = True
        else:
            wanted = []
            if is_actor:
                desired = (*target_posts, donor) if permission_earned else permission_posts
                wanted = [
                    action
                    for action in empty
                    if action.post_slot in desired
                    and (
                        action.post_slot not in permission_posts
                        or action.shape is PieceShape.TRADER
                    )
                    and (action.post_slot != donor or action.shape is donor_action_shape)
                ]
            outside = [action for action in empty if action.post_slot not in reserved_posts]
            incomes = [action for action in legal if isinstance(action, IncomeInteraction)]
            if wanted:
                action = rng.choice(wanted)
            elif is_actor and incomes:
                action = rng.choice(incomes)
            elif outside:
                action = rng.choice(outside)
            elif incomes:
                action = rng.choice(incomes)
            else:
                action = next((a for a in legal if isinstance(a, ControlInteraction)), None)
                if action is None:
                    return None
        # Reuse the legal choices from this unchanged board for execution.
        action_index = DEFAULT_ACTION_CODEC.encode(action)
        game._apply_prevalidated_ai_action(action_index, DEFAULT_ACTION_CODEC.create_mask(legal))
        prefix.append(action_index)
    return None
