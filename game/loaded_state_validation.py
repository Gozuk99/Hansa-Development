"""Thorough validation for game graphs crossing the save-file boundary."""

from collections import Counter
from functools import lru_cache

from game.action_schema import TILE_TYPES
from game.invariants import GameInvariantError, validate_game
from map_data.constants import (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    CITY_KEYS_MAX_VALUES,
    PRIVILEGE_COLORS,
    STARTING_BONUS_MARKER_TYPES,
)
from map_data.map1 import Map1
from map_data.map2 import Map2
from map_data.map3 import Map3
from map_data.map_attributes import Map


def _require(condition, message):
    if not condition:
        raise GameInvariantError(message)


def validate_loaded_game(game):
    """Reject structurally impossible or internally contradictory saved games.

    This deliberately runs only when saving or loading.  The normal engine keeps
    using :func:`validate_game`, whose inexpensive checks are suitable after each
    action.
    """
    validate_game(game)
    players = game.players
    known_players = set(players)

    _require(game.num_players == len(players), "num_players does not match players")
    _require(game.map_num in (1, 2, 3), f"unsupported map number: {game.map_num}")
    expected_map_type = {1: Map1, 2: Map2, 3: Map3}[game.map_num]
    _require(
        isinstance(game.selected_map, expected_map_type),
        f"selected map does not match map {game.map_num}",
    )
    _require(
        [player.order for player in players] == list(range(1, len(players) + 1)),
        "player orders must be consecutive and match their seats",
    )
    _require(len({player.color for player in players}) == len(players), "player colors repeat")
    _validate_east_west_awards(game, players)
    configuration = getattr(game, "configuration", None)
    if configuration is not None:
        configuration.validate()
        _require(configuration.map_num == game.map_num, "configuration map does not match game")
        _require(
            configuration.player_count == len(players),
            "configuration player count does not match game",
        )

    for player in players:
        _require(0 <= player.keys_index < len(CITY_KEYS_MAX_VALUES), "invalid Keys level")
        _require(
            player.keys == CITY_KEYS_MAX_VALUES[player.keys_index], "Keys value/index disagree"
        )
        _require(player.privilege in PRIVILEGE_COLORS, "invalid Privilege level")
        _require(player.book in BOOK_OF_KNOWLEDGE_MAX_VALUES, "invalid Book level")
        _require(0 <= player.actions_index < len(ACTIONS_MAX_VALUES), "invalid Actions level")
        _require(
            player.actions == ACTIONS_MAX_VALUES[player.actions_index],
            "Actions value/index disagree",
        )
        _require(player.bank in BANK_MAX_VALUES, "invalid Bank level")
        _require(player.score >= 0 and player.final_score >= 0, "player score is negative")
        legal_turn_starts = set(ACTIONS_MAX_VALUES)
        if game.OneActionOwner is player:
            legal_turn_starts.update(value + 1 for value in ACTIONS_MAX_VALUES)
        _require(
            player.actions_at_turn_start in legal_turn_starts
            and player.actions_at_turn_start <= player.actions + int(game.OneActionOwner is player),
            f"player {player.order} has an invalid turn-start action count",
        )
        _require(
            player.actions_granted_this_turn >= 0,
            f"player {player.order} has a negative action grant",
        )
        _require(
            player is game.current_player or player.actions_granted_this_turn == 0,
            f"player {player.order} retains an action grant outside their turn",
        )
        _require(
            player.actions_remaining
            <= player.actions_at_turn_start + player.actions_granted_this_turn,
            f"player {player.order} has too many remaining actions",
        )

    _validate_map_graph(game, known_players, expected_map_type)
    _validate_optional_modules(game, known_players)
    _validate_pending_state(game, known_players)
    _validate_terminal_state(game)
    return True


def _route_layout(selected_map):
    return tuple(
        (
            tuple(city.name for city in route.cities),
            route.region,
            tuple(post.required_shape for post in route.posts),
        )
        for route in selected_map.routes
    )


@lru_cache(maxsize=9)
def _reference_route_layout(map_type, player_count):
    # Keep only immutable layout data, never the mutable reference map itself.
    reference = map_type() if map_type is Map2 else map_type(player_count)
    return _route_layout(reference)


def _validate_east_west_awards(game, players):
    count = game.east_west_completed_count
    awardees = game.players_who_completed_east_west
    _require(type(count) is int and 0 <= count <= 3, "invalid East-West award count")
    _require(type(awardees) is set, "East-West awardees must be a set")
    _require(
        all(any(owner is player for player in players) for owner in awardees),
        "East-West awardee is not a player in this game",
    )
    _require(len(awardees) == count, "East-West award count and players disagree")


def _validate_map_graph(game, known_players, expected_map_type):
    selected_map = game.selected_map
    _require(selected_map is not None, "game has no selected map")
    known_cities = set(selected_map.cities)
    known_routes = set(selected_map.routes)
    _require(len(known_cities) == len(selected_map.cities), "map contains a duplicate city object")
    _require(len(known_routes) == len(selected_map.routes), "map contains a duplicate route object")

    for route in selected_map.routes:
        _require(len(route.cities) == 2, "route must connect exactly two cities")
        _require(
            all(city in known_cities for city in route.cities), "route references an unknown city"
        )
        _require(all(route in city.routes for city in route.cities), "city/route links disagree")
        for post in route.posts:
            _require(
                post.required_shape in (None, "square", "circle"), "invalid required post shape"
            )
            if post.owner is not None:
                _require(
                    post.required_shape in (None, post.owner_piece_shape),
                    "piece violates a post's required shape",
                )
        _require(
            all(owner in known_players for owner in route.tribute_owners), "unknown Tribute owner"
        )
        _require(
            all(owner in known_players for owner in route.block_marker_owners),
            "unknown Block owner",
        )

    # Route order and required shapes affect action slots. Compare each board with
    # its canonical layout, not a reference constructed by a loaded map subclass.
    _require(
        _route_layout(selected_map) == _reference_route_layout(expected_map_type, game.num_players),
        "saved route layout does not match the selected board",
    )

    for city in selected_map.cities:
        _require(len(set(city.routes)) == len(city.routes), f"{city.name} repeats a route")
        _require(
            all(route in known_routes and city in route.cities for route in city.routes),
            f"{city.name} city/route links disagree",
        )
        for office in city.offices:
            _require(office.shape in ("square", "circle"), f"invalid office shape in {city.name}")
            _require(
                office.owner_piece_shape in (None, "square", "circle"),
                f"invalid occupied office shape in {city.name}",
            )
            _require(
                office.controller is not None or office.owner_piece_shape is None,
                f"empty office has an occupied piece shape in {city.name}",
            )

    _require(
        game.original_route_of_displacement is None
        or game.original_route_of_displacement in known_routes,
        "displacement references an unknown route",
    )
    known_posts = None
    for post in game.all_empty_posts:
        if known_posts is None:
            known_posts = {candidate for route in known_routes for candidate in route.posts}
        _require(post in known_posts, "displacement references an unknown post")


def _validate_optional_modules(game, known_players):
    if game.use_mission_cards:
        _require(game.map_num == 1, "Mission Cards are only valid on map 1")
        cards = [player.mission_card for player in game.players]
        deck = game.selected_map.mission_cards
        _require(
            all(isinstance(card, (list, tuple)) and len(card) == 3 for card in cards),
            "each player must have one three-city Mission Card",
        )
        _require(isinstance(deck, (list, tuple)), "Mission Card deck must be a collection")
        city_names = {city.name for city in game.selected_map.cities}
        all_cards = [*cards, *deck]
        _require(
            all(
                isinstance(card, (list, tuple))
                and len(card) == 3
                and all(isinstance(name, str) and name in city_names for name in card)
                and len(set(card)) == 3
                for card in all_cards
            ),
            "Mission Cards must contain three distinct known cities",
        )
        # Card identity is its city set, regardless of display or HTN mapping order.
        expected = Counter(frozenset(card) for card in Map1.MISSION_CARDS)
        _require(
            Counter(frozenset(card) for card in all_cards) == expected,
            "Mission Card deal and remaining deck do not match the nine distinct Base cards",
        )
    else:
        _require(
            all(player.mission_card is None for player in game.players),
            "Mission Card exists while disabled",
        )

    tile_owners = {
        "DisplaceAnywhere": game.DisplaceAnywhereOwner,
        "+1Action": game.OneActionOwner,
        "+1IncomeIfOthersIncome": game.OneIncomeIfOthersIncomeOwner,
        "+1DisplacedPiece": game.OneDisplacedPieceOwner,
        "+4PtsPerOwnedCity": game.FourPtsPerOwnedCityOwner,
        "+7PtsPerCompletedAbility": game.SevenPtsPerCompletedAbilityOwner,
    }
    owned_tiles = [tile for player in game.players for tile in player.tiles]
    if game.use_emperors_favour:
        _require(
            all(tile in TILE_TYPES for tile in game.tile_pool + owned_tiles),
            "unknown Emperor's Favour tile",
        )
        _require(
            len(game.tile_pool) + len(owned_tiles) == len(game.players),
            "Emperor's Favour tile count changed",
        )
        _require(
            len(set(game.tile_pool + owned_tiles)) == len(game.tile_pool + owned_tiles),
            "Emperor's Favour tile repeats",
        )
        for tile, owner in tile_owners.items():
            _require(
                owner is None or (owner in known_players and tile in owner.tiles),
                f"invalid owner for {tile}",
            )
        for player in game.players:
            for tile in player.tiles:
                _require(tile_owners[tile] is player, f"{tile} ownership fields disagree")
    else:
        _require(
            not game.tile_pool and not owned_tiles, "Emperor's Favour tile exists while disabled"
        )
        _require(
            all(owner is None for owner in tile_owners.values()),
            "Emperor's Favour owner exists while disabled",
        )
        _require(
            game.tile_to_buy is None and not game.waiting_for_buy_tile_with_bm,
            "Emperor's Favour purchase pending while disabled",
        )

    allowed_markers = set(Map.STANDARD_BONUS_MARKER_SUPPLY) | set(Map.PROMO_BONUS_MARKERS)
    markers = [
        marker.type
        for player in game.players
        for marker in player.bonus_markers + player.used_bonus_markers
    ]
    markers += [route.bonus_marker.type for route in game.selected_map.routes if route.bonus_marker]
    markers += list(game.selected_map.bonus_marker_pool) + list(game.pending_bonus_markers)
    if game.pending_exchange_marker is not None:
        markers.append(game.pending_exchange_marker.type)
    _require(all(marker in allowed_markers for marker in markers), "unknown bonus-marker type")
    _require(
        len(markers) == 15, f"bonus-marker supply must contain 15 markers, found {len(markers)}"
    )
    marker_counts = Counter(markers)
    allowed_counts = {**Map.STANDARD_BONUS_MARKER_SUPPLY, **Map.PROMO_BONUS_MARKERS}
    for starting_marker in STARTING_BONUS_MARKER_TYPES:
        allowed_counts[starting_marker] += 1
    _require(
        all(count <= allowed_counts[marker] for marker, count in marker_counts.items()),
        "bonus-marker type exceeds its available supply",
    )
    configuration = getattr(game, "configuration", None)
    if configuration is not None and not configuration.use_promo_markers:
        _require(
            not (set(markers) & set(Map.PROMO_BONUS_MARKERS)),
            "promotional bonus marker exists while disabled",
        )


def _validate_pending_state(game, known_players):
    player_refs = (
        game.pending_income_favour_owner,
        game.exchange_target_player,
        game.cardiff_priv,
        game.carlisle_priv,
        game.london_priv,
    )
    _require(
        all(player is None or player in known_players for player in player_refs),
        "pending state references an unknown player",
    )
    _require(
        all(player in known_players for player in game.pending_tribute_income_owners),
        "pending Income references an unknown player",
    )
    favour_owner = game.pending_income_favour_owner
    if favour_owner is not None:
        _require(
            favour_owner is game.income_favour_responder(game.current_player),
            "pending Emperor's Favour income has the wrong recipient",
        )
        _require(
            game.active_player == favour_owner.order - 1,
            "active player does not match the Emperor's Favour income recipient",
        )
    if game.pending_tribute_income_owners:
        tribute_actor = (
            game.current_player
            if game.route_pieces_before_tribute
            else game.pending_tribute_income_owners[0]
        )
        _require(
            game.active_player == tribute_actor.order - 1,
            "active player does not match the pending Tribute workflow",
        )
    _require(game.replace_bonus_marker >= 0, "negative replacement bonus-marker count")
    _require(
        len(game.pending_bonus_markers) <= game.replace_bonus_marker,
        "replacement bonus-marker state is inconsistent",
    )
    held_by = [player for player in game.players if player.holding_pieces]
    allowed_holder = (
        game.displaced_player.player if game.waiting_for_displaced_player else game.current_player
    )
    _require(
        all(player is allowed_holder for player in held_by),
        "pieces are held by a player outside the active workflow",
    )
    for holder in held_by:
        for shape, owner, _region in holder.holding_pieces:
            _require(shape in ("square", "circle"), "held piece has an invalid shape")
            _require(owner in known_players, "held piece has an unknown owner")

    if game.waiting_for_bm_exchange_bm:
        _require(game.pending_exchange_marker is not None, "Exchange Bonus Marker has no marker")
        target = game.exchange_target_player
        if target is not None:
            _require(
                target is not game.current_player and bool(target.used_bonus_markers),
                "pending Exchange Bonus Marker target has no eligible used marker",
            )
    else:
        _require(game.pending_exchange_marker is None, "stale Exchange Bonus Marker")
        _require(game.exchange_target_player is None, "stale Exchange Bonus Marker target")

    if game.waiting_for_buy_tile_with_bm:
        _require(game.use_emperors_favour, "tile purchase is pending while its module is disabled")
        _require(game.tile_to_buy in game.tile_pool, "pending tile purchase is unavailable")
        first_marker = game.first_bm_to_spend_on_tile
        _require(
            first_marker is None
            or any(first_marker is marker for marker in game.current_player.bonus_markers),
            "pending tile payment references an unavailable bonus marker",
        )
    else:
        _require(game.tile_to_buy is None, "stale pending tile purchase")
        _require(game.first_bm_to_spend_on_tile is None, "stale tile payment marker")
    if game.waiting_for_displaced_player:
        displaced = game.displaced_player
        _require(
            game.active_player == displaced.player.order - 1,
            "active player does not match the displaced player",
        )
        initial_piece_count = 3 if displaced.displaced_shape == "circle" else 2
        if (
            displaced.displaced_shape == "square"
            and game.OneDisplacedPieceOwner is displaced.player
        ):
            initial_piece_count += 1
        maximum_remaining = initial_piece_count - int(displaced.played_displaced_shape)
        _require(
            1 <= displaced.total_pieces_to_place <= maximum_remaining,
            "active displacement has an impossible remaining-piece count",
        )
        _require(
            not displaced.use_optional_displaced_shape
            or (not displaced.played_displaced_shape and displaced.total_pieces_to_place > 1),
            "optional displaced piece selection is inconsistent",
        )
    else:
        displaced = game.displaced_player
        _require(displaced.displaced_shape is None, "stale displaced shape")
        _require(not displaced.played_displaced_shape, "stale displaced-piece progress")
        _require(not displaced.use_optional_displaced_shape, "stale optional displaced piece")
        _require(displaced.total_pieces_to_place == 0, "stale displacement piece count")


def _validate_terminal_state(game):
    full_cities = sum(city.city_is_full() for city in game.selected_map.cities)
    _require(
        game.current_full_cities_count == full_cities,
        "completed-city count does not match the board",
    )
    ending_condition = (
        game.bonus_pool_exhausted_during_claim
        or any(player.score >= 20 for player in game.players)
        or full_cities >= game.selected_map.max_full_cities
    )
    if game.game_end:
        _require(ending_condition, "completed game has no valid ending condition")
        _require(not game.pending_workflows, "completed game has a pending workflow")
        _require(
            not game.game_end_pending_immediate_resolution,
            "completed game still has deferred ending",
        )
        _require(game.current_player.actions_remaining == 0, "completed game has actions remaining")
        for player in game.players:
            breakdown = game.projected_score_breakdown(player)
            _require(
                player.final_score == sum(breakdown.values()),
                f"player {player.order} has an incorrect final score",
            )
            recorded = dict(player.final_score_breakdown or {})
            # Non-Britannia saves need not record an inapplicable zero.
            if game.map_num != 3:
                recorded.setdefault("Britannia Region Points", 0)
            _require(
                recorded == breakdown,
                f"player {player.order} has an incorrect final scoring breakdown",
            )
    elif game.game_end_pending_immediate_resolution:
        _require(ending_condition, "deferred game end has no valid ending condition")
        _require(
            game.has_pending_immediate_workflow,
            "deferred game end has no pending workflow",
        )
    else:
        _require(not ending_condition, "active game has passed a mandatory ending condition")
        _require(
            all(
                player.final_score == 0 and not player.final_score_breakdown
                for player in game.players
            ),
            "active game contains final scoring",
        )
