from game.green_city_rules import GREEN_CITY_OFFICE_CAP, green_city_cap_enabled
from map_data.constants import DARK_GREEN


class GameInvariantError(AssertionError):
    """Raised when the mutable game graph enters an internally inconsistent state."""


def _require(condition, message):
    if not condition:
        raise GameInvariantError(message)


def _group_by_owner(players, locations, owner_field):
    """Group physical locations once by the owning player's object identity."""
    groups = {id(player): [] for player in players}
    for location in locations:
        owned = groups.get(id(getattr(location, owner_field)))
        if owned is not None:
            owned.append(location)
    return groups


def validate_game(game):
    """Validate inexpensive invariants that must hold after every complete action."""
    _require(3 <= len(game.players) <= 5, "game must contain between 3 and 5 players")
    _require(
        0 <= game.current_player_index < len(game.players),
        f"invalid current_player_index: {game.current_player_index}",
    )
    _require(
        game.current_player is game.players[game.current_player_index],
        "current_player does not match current_player_index",
    )
    _require(
        0 <= game.active_player < len(game.players),
        f"invalid active_player: {game.active_player}",
    )
    _require(game.turn_number >= 1, f"invalid turn_number: {game.turn_number}")
    _require(game.round_number >= 1, f"invalid round_number: {game.round_number}")
    # Accessing turn_phase also rejects contradictory pending workflows.
    game.turn_phase

    owned_posts = owned_offices = None
    for player in game.players:
        counts = {
            "actions_remaining": player.actions_remaining,
            "general_stock_squares": player.general_stock_squares,
            "general_stock_circles": player.general_stock_circles,
            "personal_supply_squares": player.personal_supply_squares,
            "personal_supply_circles": player.personal_supply_circles,
            "pieces_to_pickup": player.pieces_to_pickup,
            "pieces_to_place": player.pieces_to_place,
            "consecutive_paid_move_actions": player.consecutive_paid_move_actions,
            "paid_actions_spent_this_turn": player.paid_actions_spent_this_turn,
            "paid_move_actions_spent_this_turn": player.paid_move_actions_spent_this_turn,
        }
        for name, value in counts.items():
            _require(value >= 0, f"player {player.order} has negative {name}: {value}")
        _require(
            player.paid_move_actions_spent_this_turn <= player.paid_actions_spent_this_turn,
            f"player {player.order} has more paid Moves than paid actions",
        )
        _require(
            player.consecutive_paid_move_actions <= player.paid_move_actions_spent_this_turn,
            f"player {player.order} has an invalid consecutive paid-Move count",
        )
        route_slots = set(range(len(game.selected_map.routes)))
        _require(
            set(player.pending_move_claim_route_slots) <= route_slots,
            f"player {player.order} has an invalid pending Move->Claim route",
        )
        _require(
            set(player.rewarded_move_focus_route_slots) <= route_slots,
            f"player {player.order} has an invalid rewarded Move-focus route",
        )

        _require(
            set(player.visible_move_claim_route_slots) <= route_slots,
            f"player {player.order} has an invalid public Move->Claim route",
        )
        _require(
            set(player.visible_move_focus_route_slots) <= route_slots,
            f"player {player.order} has an invalid public Move-focus route",
        )

        # Group ownership once, but inspect each player's piece shapes only
        # after their own scalar checks to preserve their diagnostic order.
        if owned_posts is None:
            owned_posts = _group_by_owner(
                game.players,
                (post for route in game.selected_map.routes for post in route.posts),
                "owner",
            )
        posts = owned_posts[id(player)]
        board_squares = sum(post.owner_piece_shape == "square" for post in posts)
        board_circles = sum(post.owner_piece_shape == "circle" for post in posts)
        if owned_offices is None:
            owned_offices = _group_by_owner(
                game.players,
                (office for city in game.selected_map.cities for office in city.offices),
                "controller",
            )
        offices = owned_offices[id(player)]
        office_squares = sum(
            (office.owner_piece_shape or office.shape) == "square" for office in offices
        )
        office_circles = sum(
            (office.owner_piece_shape or office.shape) == "circle" for office in offices
        )
        held_pieces = (piece for holder in game.players for piece in holder.holding_pieces)
        held_squares = sum(
            shape == "square" and owner is player for shape, owner, _region in held_pieces
        )
        held_pieces = (piece for holder in game.players for piece in holder.holding_pieces)
        held_circles = sum(
            shape == "circle" and owner is player for shape, owner, _region in held_pieces
        )
        prestige_circles = 0
        special_prestige = game.selected_map.specialprestigepoints
        if special_prestige is not None:
            prestige_circles = sum(
                circle["owner"] is player for circle in special_prestige.circle_data
            )
        displaced_square = int(
            game.waiting_for_displaced_player
            and game.displaced_player.player is player
            and not game.displaced_player.played_displaced_shape
            and game.displaced_player.displaced_shape == "square"
        )
        displaced_circle = int(
            game.waiting_for_displaced_player
            and game.displaced_player.player is player
            and not game.displaced_player.played_displaced_shape
            and game.displaced_player.displaced_shape == "circle"
        )
        promo_marker_squares = sum(
            route.tribute_owners.count(player) + route.block_marker_owners.count(player)
            for route in game.selected_map.routes
        )

        trader_total = (
            player.general_stock_squares
            + player.personal_supply_squares
            + player.locked_ability_traders
            + board_squares
            + office_squares
            + held_squares
            + displaced_square
            + promo_marker_squares
            + 1  # score-track marker
        )
        merchant_total = (
            player.general_stock_circles
            + player.personal_supply_circles
            + player.locked_ability_merchants
            + board_circles
            + office_circles
            + held_circles
            + prestige_circles
            + displaced_circle
        )
        _require(
            trader_total == 27,
            f"player {player.order} trader conservation failed: {trader_total}",
        )
        _require(
            merchant_total == 4,
            f"player {player.order} merchant conservation failed: {merchant_total}",
        )

    known_players = set(game.players)
    for route in game.selected_map.routes:
        for post in route.posts:
            _require(
                (post.owner is None) == (post.owner_piece_shape is None),
                "post owner and owner_piece_shape disagree",
            )
            _require(
                post.owner is None or post.owner in known_players,
                "post owner is not a player in this game",
            )
            _require(
                post.required_shape in (None, "square", "circle"),
                "post has an invalid required shape",
            )
            _require(
                post.owner is None or post.required_shape in (None, post.owner_piece_shape),
                "piece violates a post's required shape",
            )

    capped_green_cities = green_city_cap_enabled(game)
    for city in game.selected_map.cities:
        if capped_green_cities and city.color == DARK_GREEN:
            _require(
                len(city.offices) <= GREEN_CITY_OFFICE_CAP,
                f"{city.name} exceeds the ten-office green-city house-rule limit",
            )
        for office in city.offices:
            _require(
                office.controller is None or office.controller in known_players,
                f"office in {city.name} has an unknown controller",
            )
            _require(
                office.controller is not None or office.owner_piece_shape is None,
                f"empty office in {city.name} has an occupied piece shape",
            )
            _require(
                office.owner_piece_shape in (None, "square", "circle"),
                f"office in {city.name} has an invalid piece shape",
            )

    if game.waiting_for_displaced_player:
        _require(game.displaced_player.player in known_players, "missing displaced player")
        _require(
            game.displaced_player.displaced_shape in ("square", "circle"),
            "invalid displaced piece shape",
        )
        _require(
            game.original_route_of_displacement is not None,
            "displacement is missing its original route",
        )
    else:
        _require(game.displaced_player.player is None, "stale displaced player state")

    if game.game_end:
        for player in game.players:
            _require(player.final_score >= player.score, "terminal final score is below score")

    return True
