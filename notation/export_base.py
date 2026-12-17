"""Prototype exporter for complete, supported standard turns."""

from game.action_codec import DEFAULT_ACTION_CODEC, ActionCodecError
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE, ROUTE_OUTCOME_SLOT_START
from game.game_runner import create_headless_game
from game.structured_actions import (
    AbilityInteraction,
    BonusMarkerInteraction,
    ControlInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from notation.htn import HTNError, parse
from notation.replay import _ABILITY, replay
from notation.setup import BOARDS, MARKERS, board_addresses, city_code

# Standard starter (gold) markers never grant extra actions.
_ACTION_GRANT_MARKERS = {
    BONUS_MARKER_SLOT_BY_TYPE["3Actions"]: "A3s",
    BONUS_MARKER_SLOT_BY_TYPE["4Actions"]: "A4s",
}


def _claim_reward(route, slot):
    if slot == 0:
        return ""
    if slot <= 2:
        return f" >{city_code(route.cities[slot - 1])}"
    outcome_slot = slot - ROUTE_OUTCOME_SLOT_START
    if any("SpecialPrestigePoints" in city.upgrade_city_type for city in route.cities):
        return f" ${outcome_slot + 1}"
    endpoint, upgrade = divmod(outcome_slot, 2)
    city = route.cities[endpoint]
    ability = next(
        letter for letter, name in _ABILITY.items() if name == city.upgrade_city_type[upgrade]
    )
    return f" ^{ability}@{city_code(city)}"


def _displacement_response(game, action, posts):
    if action == ControlInteraction(0):
        return "A-"
    if not isinstance(action, PostInteraction) or game.post_context(action.post_slot)[1].owner:
        raise HTNError("Board-fallback and optional-source displacement are not supported")
    displaced = game.displaced_player
    shape = action.shape.value[0]
    mandatory = (
        not displaced.played_displaced_shape
        and not displaced.use_optional_displaced_shape
        and displaced.displaced_shape == {"t": "square", "m": "circle"}[shape]
    )
    if (
        not mandatory
        and displaced.is_general_stock_empty()
        and displaced.is_personal_supply_empty()
    ):
        raise HTNError("Board-fallback displacement is not supported")
    return f"{'R' if mandatory else 'A'}{shape} {posts[action.post_slot]}"


def _move_item(pickups, placements):
    """Write pickup-first relocations as steps on a progressively updated board."""
    pending = dict(zip(pickups, placements, strict=True))
    steps = []
    while pending:
        for source, destination in pending.items():
            if destination not in pending:
                steps.append(f"{source}>{destination}")
                break
            if source != destination and pending[destination] == source:
                steps.append(f"{source}<>{destination}")
                break
        else:
            raise HTNError("Unsupported Move: returning a piece or rotating three or more pieces")
        del pending[source]
        # Only a swap can still have a pending source at its destination.
        pending.pop(destination, None)
    return "M " + " ".join(steps)


def _seat(owner):
    return owner.order if owner is not None else None


def _public_outcome(game):
    board = game.selected_map
    return {
        "turn": (game.turn_number, game.active_player, game.current_player_index, game.turn_phase),
        "posts": tuple(
            (_seat(post.owner), post.owner_piece_shape)
            for route in board.routes
            for post in route.posts
        ),
        "offices": tuple(
            tuple((_seat(office.controller), office.owner_piece_shape) for office in city.offices)
            for city in board.cities
        ),
        "stocks": tuple(
            (
                player.general_stock_squares,
                player.general_stock_circles,
                player.personal_supply_squares,
                player.personal_supply_circles,
            )
            for player in game.players
        ),
        "players": tuple(
            (
                player.score,
                player.actions_remaining,
                player.actions_index,
                player.book,
                player.bank,
                player.keys_index,
                player.privilege,
                tuple(marker.type for marker in player.bonus_markers),
                tuple(marker.type for marker in player.used_bonus_markers),
            )
            for player in game.players
        ),
        "markers": (
            tuple(
                route.bonus_marker.type if route.bonus_marker else None for route in board.routes
            ),
            tuple(game.pending_bonus_markers),
            len(board.bonus_marker_pool),
        ),
        "region permissions": tuple(
            (player.brown_priv_count, player.blue_priv_count, player.london_priv_count)
            for player in game.players
        ),
        "east-west connections": tuple(sorted(map(_seat, game.players_who_completed_east_west))),
        "prestige": tuple(
            _seat(space["owner"])
            for space in (
                board.specialprestigepoints.circle_data if board.specialprestigepoints else ()
            )
        ),
    }


def export_base_game(record):
    """Translate a complete existing ReplayRecord; no write, mutation, or partial result."""
    if (
        record.map_num not in {1, 2, 3}
        or record.use_mission_cards
        or record.use_emperors_favour
        or record.bonus_marker_supply is not None
    ):
        raise HTNError("Export requires a fresh standard game with a standard marker pool")
    game = create_headless_game(record.map_num, record.num_players, record.seed)
    route_slots, post_slots = board_addresses(game)
    routes = {slot: address for address, slot in route_slots.items()}
    posts = {slot: address for address, slot in post_slots.items()}
    markers = {name: letter for letter, name in MARKERS.items()}
    board = next(
        board
        for board, (map_num, counts) in BOARDS.items()
        if map_num == record.map_num and record.num_players in counts
    )
    starters = " ".join(
        f"{routes[slot]}={markers[route.bonus_marker.type]}g"
        for slot, route in enumerate(game.selected_map.routes)
        if route.bonus_marker
    )
    headers = [
        '[Spec "0.1.0-draft"]',
        f'[Board "{board}"]',
        '[BoardVersion "1"]',
        f'[Players "{record.num_players}"]',
        '[Modules "-"]',
        '[StartSeat "1"]',
        f'[Markers "{starters}"]',
    ]

    turns = {}
    responses = []
    outcomes = []
    pickups = []
    placements = []
    for number, index in enumerate(record.action_trace, 1):
        if game.game_end:
            raise HTNError(f"Decision {number} comes after game end")
        try:
            action = DEFAULT_ACTION_CODEC.decode(index)
        except ActionCodecError as error:
            raise HTNError(f"Invalid action index at decision {number}: {index}") from error
        if action not in game.get_legal_actions():
            raise HTNError(f"Decision {number} is not legal")
        phase = game.turn_phase
        turn = game.turn_number
        actor = game.current_player
        item = ""
        displacing = False
        response_seat = game.active_player + 1
        if phase == TurnPhase.REPLACE_BONUS_MARKERS:
            if isinstance(action, RouteInteraction):
                item = "*" + routes[action.route_slot]
            elif action != ControlInteraction(1):
                raise HTNError(f"Unsupported replacement choice at decision {number}")
        elif phase == TurnPhase.DISPLACEMENT:
            try:
                responses.append(_displacement_response(game, action, posts))
            except HTNError as error:
                raise HTNError(f"Decision {number}: {error}") from error
        elif phase == TurnPhase.MOVE_PIECES:
            post = game.post_context(action.post_slot)[1]
            if post.owner is actor:
                if placements:
                    raise HTNError(f"Unsupported Move pickup after placement at decision {number}")
                pickups.append(posts[action.post_slot])
            else:
                placements.append(posts[action.post_slot])
        elif game.waiting_for_bm_upgrade_ability and isinstance(action, AbilityInteraction):
            ability = game.selected_map.upgrade_cities[action.ability_slot].upgrade_type
            code = next(letter for letter, name in _ABILITY.items() if name == ability)
            item = f"B DVs[{code}]"
        elif phase != TurnPhase.ACTIONS:
            raise HTNError(f"Unsupported {phase.value} at decision {number}")
        elif isinstance(action, PostInteraction):
            owner = game.post_context(action.post_slot)[1].owner
            if owner is actor:
                pickups.append(posts[action.post_slot])
            else:
                displacing = owner is not None
                verb = "D" if displacing else "P"
                item = f"{verb}{action.shape.value[0]} {posts[action.post_slot]}"
        elif isinstance(action, RouteInteraction):
            route = game.selected_map.routes[action.route_slot]
            item = f"C {routes[action.route_slot]}{_claim_reward(route, action.interaction_slot)}"
            if route.bonus_marker and game.selected_map.bonus_marker_pool:
                item += " =" + markers[game.selected_map.bonus_marker_pool[-1]]
            if route.permanent_bonus_marker:
                marker = route.permanent_bonus_marker.type
                if marker != "+1Priv":
                    raise HTNError(f"Decision {number}: Unsupported permanent marker {marker}")
                item += " +DP"
        elif isinstance(action, BonusMarkerInteraction):
            # Develop Ability is written together with the subsequent ability choice.
            if action.marker_slot != BONUS_MARKER_SLOT_BY_TYPE["UpgradeAbility"]:
                token = _ACTION_GRANT_MARKERS.get(action.marker_slot)
                if token is None:
                    raise HTNError(f"Unsupported bonus marker at decision {number}")
                item = f"B {token}"
        elif not isinstance(action, IncomeInteraction):
            raise HTNError(f"Unsupported choice at decision {number}")

        squares, circles = actor.general_stock_squares, actor.general_stock_circles
        game.apply_structured_action(action)
        if phase == TurnPhase.MOVE_PIECES and not actor.holding_pieces:
            try:
                item = _move_item(pickups, placements)
            except HTNError as error:
                raise HTNError(f"Decision {number}: {error}") from error
            pickups.clear()
            placements.clear()
        elif displacing:
            paid = "t" * (actor.general_stock_squares - squares)
            paid += "m" * (actor.general_stock_circles - circles)
            item += " -" + paid
        elif phase == TurnPhase.DISPLACEMENT and not game.waiting_for_displaced_player:
            item = f"({response_seat}: {' '.join(responses)})"
            responses.clear()
        elif isinstance(action, IncomeInteraction):
            taken = (
                (squares - actor.general_stock_squares, "t"),
                (circles - actor.general_stock_circles, "m"),
            )
            item = "I" + "".join(f"{count}{shape}" for count, shape in taken if count)
        if item:
            turns.setdefault(turn, [f"{turn}. {actor.order}:"]).append(item)
            outcomes.append(_public_outcome(game))

    if not game.game_end:
        raise HTNError("Prototype export requires a complete game")
    text = "\n".join(headers + [""] + [" ".join(items) for items in turns.values()]) + "\n"
    expected_outcomes = iter(outcomes)

    def verify_item(position, item):
        expected = next(expected_outcomes, None)
        actual = _public_outcome(position)
        if expected != actual:
            differences = ", ".join(
                name
                for name, value in actual.items()
                if expected is None or expected[name] != value
            )
            raise item.error(f"Exported replay differs in {differences}")

    imported = replay(parse(text), after_item=verify_item).game
    if next(expected_outcomes, None) is not None:
        raise HTNError("Exported HTN did not replay every recorded outcome")
    if (
        not imported.game_end
        or tuple(p.final_score for p in imported.players)
        != tuple(p.final_score for p in game.players)
        or [p.order for p in imported.end_the_game()] != [p.order for p in game.end_the_game()]
    ):
        raise HTNError("Exported HTN did not reproduce the finished game")
    return text
