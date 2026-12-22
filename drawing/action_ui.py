"""Human-readable descriptions for codec-backed legal interactions."""

from __future__ import annotations

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_legality import has_usable_turn_end_marker
from game.action_schema import (
    ADDITIONAL_TRADING_POST_SLOT,
    BONUS_MARKER_PAYMENT_TYPES,
    BONUS_MARKER_TYPES,
    EXCHANGED_BONUS_MARKER_START,
    GREEN_CITY_SLOT_START,
    PRESTIGE_VALUES,
    ROUTE_COMPLETE_SLOT,
    ROUTE_OFFICE_SLOT_START,
    ROUTE_OUTCOME_SLOT_START,
    TILE_TYPES,
    city_pair_catalogue,
    green_city_catalogue,
    special_prestige_endpoint,
)
from game.game_actions import can_replace_bonus_marker
from game.structured_actions import (
    AbilityInteraction,
    BonusMarkerInteraction,
    CityInteraction,
    ControlInteraction,
    IncomeInteraction,
    PlayerInteraction,
    PostInteraction,
    RouteInteraction,
    SupplyInteraction,
    TileInteraction,
)
from game.turn_state import TurnPhase
from map_data.constants import COLOR_NAMES

BONUS_MARKER_LABELS = dict(
    zip(
        BONUS_MARKER_TYPES,
        (
            "Swap Office",
            "Move 3",
            "Upgrade Ability",
            "+3 Actions",
            "+4 Actions",
            "Exchange Bonus Marker",
            "Tribute Trading Post",
            "Block Trade Route",
        ),
        strict=True,
    )
)
TILE_LABELS = dict(
    zip(
        TILE_TYPES,
        (
            "Buy Displace Anywhere",
            "Buy +1 Action",
            "Buy Income Favour",
            "Buy +1 Displaced Piece",
            "Buy City Scoring",
            "Buy Ability Scoring",
        ),
        strict=True,
    )
)


def fit_text(font, text, max_width):
    """Truncate a rendered label to the available logical width."""
    if font.size(text)[0] <= max_width:
        return text
    suffix = "…"
    while text and font.size(text + suffix)[0] > max_width:
        text = text[:-1]
    return text.rstrip() + suffix


def wrap_text(font, text, max_width):
    """Wrap instructions at word boundaries without shortening them."""
    lines = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}" if line else word
        if line and font.size(candidate)[0] > max_width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


def _marker_move_owner_prefix(game, owner):
    if not (
        getattr(game, "waiting_for_bm_move3", False)
        or getattr(game, "waiting_for_bm_move_any_2", False)
    ):
        return ""
    color_name = COLOR_NAMES.get(getattr(owner, "color", None))
    return f"{color_name.replace('_', ' ').title()} " if color_name else ""


def phase_prompt(game) -> str:
    """Describe what the current phase requires from the active human."""
    prompts = {
        TurnPhase.ACTIONS: f"Choose an action — {game.current_player.actions_remaining} remaining",
        TurnPhase.DISPLACEMENT: "Resolve displacement on the nearest legal route",
        TurnPhase.MOVE_PIECES: "Finish moving every picked-up tradesman",
        TurnPhase.BONUS_MARKER_CHOICE: "Complete the selected bonus-marker effect",
        TurnPhase.BUY_TILE_PAYMENT: "Choose two unused bonus markers as payment",
        TurnPhase.INCOME_FAVOUR_RESPONSE: "Take a Trader, take a Merchant, or decline",
        TurnPhase.TRIBUTE_INCOME_RESPONSE: "Choose the two-piece Tribute income mix",
        TurnPhase.PLACE_ADJACENT_ROUTE: "Choose city and piece for Additional Trading Post",
        TurnPhase.PERMANENT_ROUTE_PIECE_SELECTION: "Choose the required two-piece mix",
        TurnPhase.REPLACE_BONUS_MARKERS: "Place every pending marker on a legal empty route",
        TurnPhase.TURN_COMPLETE: "Use an optional marker or finish the turn",
        TurnPhase.GAME_OVER: "Game over",
    }
    phase = game.turn_phase
    if phase is TurnPhase.REPLACE_BONUS_MARKERS:
        if not game.current_player.ending_turn:
            if getattr(game, "explicit_bonus_end_turn", False) and has_usable_turn_end_marker(game):
                return "Use an optional marker or End Turn to place replacements"
            return "End Turn to place replacements"
        if not any(can_replace_bonus_marker(game, route) for route in game.selected_map.routes):
            return "No legal route for the replacement marker"
    if phase is TurnPhase.BUY_TILE_PAYMENT and game.first_bm_to_spend_on_tile is not None:
        return "Choose one more bonus marker to complete payment"
    prompt = prompts[phase]
    if (
        phase is TurnPhase.DISPLACEMENT
        and getattr(game, "DisplaceAnywhereOwner", None) is game.players[game.active_player]
    ):
        prompt = "Resolve displacement on any legal route"
    if phase is TurnPhase.PERMANENT_ROUTE_PIECE_SELECTION:
        prompt = (
            "Choose two pieces for Wales or Scotland, or skip"
            if getattr(game, "pending_britannia_place2", False)
            else "Choose two pieces from the claimed route"
        )
    elif phase is TurnPhase.BONUS_MARKER_CHOICE:
        if getattr(game, "waiting_for_place2_in_scotland_or_wales", False):
            prompt = "Place the chosen pieces in Wales or Scotland"
        elif getattr(game, "waiting_for_place2_from_route", False):
            prompt = "Place the pieces from the claimed route"
    if phase in (TurnPhase.MOVE_PIECES, TurnPhase.DISPLACEMENT, TurnPhase.BONUS_MARKER_CHOICE):
        held = game.players[game.active_player].holding_pieces
        if held:
            shape = {"square": "Trader", "circle": "Merchant"}.get(held[0][0])
            if shape is not None:
                owner = _marker_move_owner_prefix(game, held[0][1])
                return f"{prompt}. Next placement: {owner}{shape} ({len(held)} held)"
    return prompt


def action_label(index: int, game=None) -> str:
    """Describe one action index using its decoded structured interaction."""
    action = DEFAULT_ACTION_CODEC.decode(index)
    if isinstance(action, PostInteraction):
        return _post_action_label(action, game)
    if isinstance(action, RouteInteraction):
        return _route_action_label(action, game)
    if isinstance(action, IncomeInteraction):
        return _income_action_label(action, game)
    if isinstance(action, BonusMarkerInteraction):
        if action.marker_slot == ADDITIONAL_TRADING_POST_SLOT:
            label = "Additional Trading Post"
        else:
            marker_slot = action.marker_slot
            if marker_slot >= EXCHANGED_BONUS_MARKER_START:
                marker_slot = (marker_slot - EXCHANGED_BONUS_MARKER_START) % len(BONUS_MARKER_TYPES)
            label = BONUS_MARKER_LABELS[BONUS_MARKER_TYPES[marker_slot]]
        if getattr(game, "waiting_for_buy_tile_with_bm", False):
            verb = "Pay"
        else:
            verb = "Take used" if getattr(game, "exchange_target_player", None) else "Use"
        return f"{verb} {label}"
    if isinstance(action, TileInteraction):
        return _tile_action_label(action, game)
    if isinstance(action, PlayerInteraction):
        return f"Exchange with Player {action.player_slot + 1}"
    if isinstance(action, CityInteraction):
        return _city_context_label(action, game)
    if isinstance(action, AbilityInteraction):
        if game is not None and action.ability_slot < len(game.selected_map.upgrade_cities):
            upgrade = game.selected_map.upgrade_cities[action.ability_slot]
            return f"Upgrade {upgrade.upgrade_type}"
        return f"Ability choice {action.ability_slot + 1}"
    if isinstance(action, ControlInteraction):
        if game is not None and (game.pending_britannia_place2 or game.green_city_bonus_active):
            return "Skip permanent bonus"
        if game is not None and game.turn_phase == TurnPhase.DISPLACEMENT:
            return "Finish: skip extra pieces"
        if (
            game is not None
            and action.control_slot == 0
            and game.turn_phase is TurnPhase.BONUS_MARKER_CHOICE
            and (game.waiting_for_bm_move3 or game.waiting_for_bm_move_any_2)
        ):
            return "Finish picking up pieces"
        return "Finish / End turn"
    if isinstance(action, SupplyInteraction):
        if game is not None and game.turn_phase == TurnPhase.DISPLACEMENT:
            shape = game.displaced_player.displaced_shape
            piece = "Merchant" if shape == "circle" else "Trader"
            return f"Use extra {piece} first"
        return "Select player supply"
    return f"Action {index}"


def _post_action_label(action, game) -> str:
    piece = action.shape.value
    context = game.post_context(action.post_slot) if game is not None else None
    if context is None:
        return f"Post {action.post_slot}: {piece.title()}"
    route, post = context
    first, second = (city.name for city in route.cities)
    route_name = f"{first}–{second}"
    address = f"{route_name} #{route.posts.index(post) + 1}"
    if game.waiting_for_bm_tribute_trading_post:
        return f"Establish tribute · {route_name}"
    if game.waiting_for_bm_block_trade_route:
        return f"Block route · {route_name}"
    if post.owner is not None:
        if (
            post.owner is game.current_player
            or game.waiting_for_displaced_player
            or game.waiting_for_bm_move3
            or game.waiting_for_bm_move_any_2
        ):
            held_piece = "merchant" if post.owner_piece_shape == "circle" else "trader"
            return f"Pick up {held_piece} · {address}"
        color = COLOR_NAMES[post.owner.color].replace("_", " ").title()
        return f"Displace {color} with a {piece} · {address}"
    if game.waiting_for_displaced_player:
        displaced = game.displaced_player
        displaced_piece = "merchant" if displaced.displaced_shape == "circle" else "trader"
        if (
            not displaced.played_displaced_shape
            and not displaced.use_optional_displaced_shape
            and piece == displaced_piece
        ):
            return f"Relocate displaced {piece} · {address}"
        return f"Place extra {piece} · {address}"
    if game.current_player.holding_pieces:
        placing_two = getattr(game, "waiting_for_place2_from_route", False) or getattr(
            game, "waiting_for_place2_in_scotland_or_wales", False
        )
        verb = "Place" if placing_two else "Move"
        owner = _marker_move_owner_prefix(game, game.current_player.holding_pieces[0][1])
        return f"{verb} {owner}{piece} here · {address}"
    return f"Place {piece} · {address}"


def _income_action_label(action, game) -> str:
    circles = action.merchant_count
    if game is not None and game.turn_phase == TurnPhase.PERMANENT_ROUTE_PIECE_SELECTION:
        return _piece_mix_label(total=2, circles=circles)
    if game is not None and game.turn_phase == TurnPhase.TRIBUTE_INCOME_RESPONSE:
        owner = game.pending_tribute_income_owners[0]
        total = min(2, owner.general_stock_squares + owner.general_stock_circles)
        return _piece_mix_label(total=total, circles=circles)
    if game is not None:
        player = game.current_player
        selected_circles = min(player.general_stock_circles, circles)
        selected_squares = min(player.general_stock_squares, player.bank - selected_circles)
        return "Income: " + _piece_mix_label(
            total=selected_squares + selected_circles,
            circles=selected_circles,
        )
    return f"Income choice {circles}"


def _piece_mix_label(*, total: int, circles: int) -> str:
    traders = total - circles
    parts = []
    if traders:
        parts.append(f"{traders} Trader{'s' if traders != 1 else ''}")
    if circles:
        parts.append(f"{circles} Merchant{'s' if circles != 1 else ''}")
    return " + ".join(parts)


def _route_action_label(action, game) -> str:
    if game is None:
        return f"Route {action.route_slot}: interaction {action.interaction_slot}"
    route = game.selected_map.routes[action.route_slot]
    if game.turn_phase == TurnPhase.REPLACE_BONUS_MARKERS:
        return f"Place marker: {route.cities[0].name}—{route.cities[1].name}"
    if action.interaction_slot == ROUTE_COMPLETE_SLOT:
        return f"Complete route (no office): {route.cities[0].name}—{route.cities[1].name}"
    if action.interaction_slot < ROUTE_OUTCOME_SLOT_START:
        endpoint = action.interaction_slot - ROUTE_OFFICE_SLOT_START
        return f"Office in {route.cities[endpoint].name}"

    route_choice = action.interaction_slot - ROUTE_OUTCOME_SLOT_START
    if getattr(game, "waiting_for_bm_place_adjacent", False):
        city_index, shape_index = divmod(route_choice, 2)
        return (
            f"Additional {('Trader', 'Merchant')[shape_index]} office "
            f"in {route.cities[city_index].name}"
        )
    special_city = special_prestige_endpoint(route)
    if special_city is not None:
        return f"Prestige {PRESTIGE_VALUES[route_choice]}: {special_city.name}"
    city_index, upgrade_index = divmod(route_choice, 2)
    city = route.cities[city_index]
    if upgrade_index < len(city.upgrade_city_type):
        return f"Upgrade {city.upgrade_city_type[upgrade_index]} in {city.name}"
    return f"Route choice: {route.cities[0].name}—{route.cities[1].name}"


def _tile_action_label(action, game) -> str:
    choice = action.tile_slot
    if getattr(game, "pending_income_favour_owner", None) is not None:
        labels = ("Income favour: Trader", "Income favour: Merchant", "Decline income favour")
        return labels[choice] if choice < len(labels) else f"Income favour choice {choice + 1}"
    if getattr(game, "waiting_for_buy_tile_with_bm", False):
        marker_type = BONUS_MARKER_PAYMENT_TYPES[choice]
        if marker_type == "PlaceAdjacent":
            return "Pay Additional Trading Post"
        return f"Pay {BONUS_MARKER_LABELS[marker_type]}"
    if choice < len(TILE_TYPES):
        return TILE_LABELS[TILE_TYPES[choice]]
    return f"Tile choice {choice + 1}"


def _city_context_label(action, game) -> str:
    if game is None:
        return f"City choice {action.city_interaction_slot}"
    if game.waiting_for_bm_swap_office:
        catalogue = city_pair_catalogue(game.selected_map.cities)
        city, pair = catalogue[action.city_interaction_slot]
        return f"Swap offices {pair[0] + 1}/{pair[1] + 1} in {city.name}"
    if game.waiting_for_bm_green_city:
        catalogue = green_city_catalogue(game.selected_map.cities)
        city, shape = catalogue[action.city_interaction_slot - GREEN_CITY_SLOT_START]
        return f"Green office in {city.name}: {shape.title()}"
    return f"City choice {action.city_interaction_slot + 1}"
