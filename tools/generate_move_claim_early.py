"""Generate small, reachable first-round Move→Claim practice setups."""

from copy import deepcopy
import hashlib
import json
from random import Random

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_config import GameConfiguration, human_players
from game.structured_actions import ControlInteraction, PostInteraction, RouteInteraction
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


def start_board(board, seats, seed):
    """Use one identical standard setup for generation and verification."""
    game = GameConfiguration(
        map_num=board, player_count=seats, player_controls=human_players(seats), seed=seed
    ).create_game()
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
        game.apply_structured_action(action)
        prefix.append(DEFAULT_ACTION_CODEC.encode(action))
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
