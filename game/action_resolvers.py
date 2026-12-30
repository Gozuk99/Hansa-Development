from game.action_schema import (
    BONUS_MARKER_PAYMENT_TYPES,
    BONUS_MARKER_SLOT_BY_TYPE,
    GREEN_CITY_SLOT_START,
    ROUTE_COMPLETE_SLOT,
    ROUTE_OUTCOME_SLOT_START,
    TILE_TYPES,
    city_pair_catalogue,
    green_city_catalogue,
    special_prestige_endpoint,
)
from game.britannia_place_two import plan_britannia_place_two
from game.game_actions import (
    InvalidActionError,
    assign_new_bonus_marker_on_route,
    buy_tile,
    can_replace_bonus_marker,
    claim_post_action,
    claim_route_for_additional_office,
    claim_route_for_office,
    claim_route_for_points,
    claim_route_for_upgrade,
    displace_action,
    displace_claim,
    finish_displacement,
    move_action,
    queue_office_tribute,
)
from game.turn_state import TurnPhase


def _raise_invalid_action(game, route=None):
    route_description = "unknown route"
    if route is not None:
        route_description = " - ".join(city.name for city in route.cities)

    raise InvalidActionError(
        f"Invalid action on {route_description}; "
        f"current_player={game.current_player_index}, active_player={game.active_player}"
    )


def resolve_post_interaction(game, post_slot, post_type, *, block_payment=None):
    current_player = game.current_player
    selected = game.post_context(post_slot)
    if selected is None:
        raise InvalidActionError(f"Post slot does not exist: {post_slot}")
    selected_route, selected_post = selected

    is_post_owned = selected_post.is_owned()
    is_post_empty = not is_post_owned
    if block_payment is not None and (
        not is_post_empty or game.turn_phase != TurnPhase.ACTIONS or current_player.holding_pieces
    ):
        raise InvalidActionError("Recorded Block payment applies only to ordinary placement")
    can_displace = (
        current_player.personal_supply_squares + current_player.personal_supply_circles > 1
    )

    if game.waiting_for_displaced_player:
        can_pick_up_fallback = (
            selected_post.owner == game.displaced_player.player
            and game.displaced_player.is_general_stock_empty()
            and game.displaced_player.is_personal_supply_empty()
        )
        if can_pick_up_fallback or selected_post in game.all_empty_posts:
            displace_claim(game, selected_post, post_type)
        else:
            _raise_invalid_action(game, selected_route)

    elif game.waiting_for_bm_move_any_2 or game.waiting_for_place2_from_route:
        move_action(game, selected_post)

    elif game.waiting_for_place2_in_scotland_or_wales:
        if not selected_post.is_owned() and selected_post.region in ("Scotland", "Wales"):
            move_action(game, selected_post)
        else:
            _raise_invalid_action(game, selected_route)

    elif game.waiting_for_bm_move3:
        if selected_post.owner != current_player:
            move_action(game, selected_post)
        else:
            _raise_invalid_action(game, selected_route)
    elif game.waiting_for_bm_tribute_trading_post:
        current_player.personal_supply_squares -= 1
        selected_route.establish_tribute_on_route(current_player)
        game.waiting_for_bm_tribute_trading_post = False
    elif game.waiting_for_bm_block_trade_route:
        current_player.personal_supply_squares -= 1
        selected_route.establish_blocked_route(current_player)
        game.waiting_for_bm_block_trade_route = False
    else:
        post_type_available = any(piece[0] == post_type for piece in current_player.holding_pieces)

        if current_player.holding_pieces:
            valid_empty_destination = (
                is_post_empty
                and post_type_available
                and selected_post.required_shape in (None, post_type)
            )
            valid_additional_pickup = (
                is_post_owned
                and selected_post.owner == current_player
                and current_player.pieces_to_pickup > 0
                and len(current_player.holding_pieces) < current_player.book
            )
            if valid_empty_destination or valid_additional_pickup:
                move_action(game, selected_post)
            else:
                _raise_invalid_action(game, selected_route)
        elif is_post_owned and selected_post.owner == current_player:
            move_action(game, selected_post)
        elif is_post_empty and game.check_brown_blue_priv(selected_route):
            if current_player.has_personal_supply(post_type) and (
                selected_post.required_shape is None or selected_post.required_shape == post_type
            ):
                claim_post_action(
                    game, selected_route, selected_post, post_type, block_payment=block_payment
                )
            else:
                _raise_invalid_action(game, selected_route)
        elif (
            is_post_owned
            and selected_post.owner != current_player
            and game.check_brown_blue_priv(selected_route)
            and can_displace
        ):
            displace_action(game, selected_post, selected_route, post_type)
        else:
            _raise_invalid_action(game, selected_route)


def resolve_route_interaction(game, route_idx, interaction_slot):
    """Resolve one structured interaction with a completed route."""
    route = game.selected_map.routes[route_idx]

    if interaction_slot == ROUTE_COMPLETE_SLOT:
        if route.is_controlled_by(game.current_player):
            claim_route_for_points(game, route)
        else:
            _raise_invalid_action(game, route)

    elif interaction_slot <= 2:
        city_idx = interaction_slot - 1
        city = route.cities[city_idx]
        if city.has_empty_office() and route.is_controlled_by(game.current_player):
            claim_route_for_office(game, city, route)
        else:
            _raise_invalid_action(game, route)

    elif interaction_slot <= 6:
        adjusted_index = interaction_slot - ROUTE_OUTCOME_SLOT_START
        city_idx, upgrade_idx = divmod(adjusted_index, 2)

        city = route.cities[city_idx]
        if game.waiting_for_bm_place_adjacent:
            shape = ("square", "circle")[upgrade_idx]
            claim_route_for_additional_office(game, city, route, shape)
            game.check_for_game_end()
            return
        special_city = special_prestige_endpoint(route)
        if special_city is not None:
            prestige_value = [7, 8, 9, 11][adjusted_index % 4]
            if route.is_controlled_by(game.current_player):
                claim_route_for_upgrade(
                    game,
                    special_city,
                    route,
                    "SpecialPrestigePoints",
                    prestige_value=prestige_value,
                )
            else:
                _raise_invalid_action(game, route)
        elif city.upgrade_city_type and len(city.upgrade_city_type) > upgrade_idx:
            upgrade_choice = city.upgrade_city_type[upgrade_idx]
            if route.is_controlled_by(game.current_player):
                claim_route_for_upgrade(game, city, route, upgrade_choice)
            else:
                _raise_invalid_action(game, route)
        else:
            _raise_invalid_action(game, route)

    else:
        raise InvalidActionError(f"Invalid route interaction slot: {interaction_slot}")

    game.check_for_game_end()


def resolve_income_interaction(game, index):
    if game.turn_phase == TurnPhase.TRIBUTE_INCOME_RESPONSE:
        game.resolve_tribute_income(index)
        return

    if game.pending_britannia_place2:
        player = game.current_player
        selected = plan_britannia_place_two(game, index)
        if selected is None:
            raise InvalidActionError("Selected Britannia pieces cannot both be placed")

        holding = []
        for shape, source, post in selected:
            region = post.region if post is not None else None
            if source == "board":
                post.reset_post()
            elif source == "general_stock":
                if shape == "square":
                    player.general_stock_squares -= 1
                else:
                    player.general_stock_circles -= 1
            elif shape == "square":
                player.personal_supply_squares -= 1
            else:
                player.personal_supply_circles -= 1
            holding.append((shape, player, region))
        player.holding_pieces = holding
        player.pieces_to_pickup = 0
        game.pending_britannia_place2 = False
        game.waiting_for_place2_in_scotland_or_wales = True
        return

    if game.pending_route_piece_choices:
        available_circles = sum(
            shape == "circle" for shape, _owner, _region in game.pending_route_piece_choices
        )
        available_squares = len(game.pending_route_piece_choices) - available_circles
        circles = index
        squares = 2 - circles
        if circles > available_circles or squares > available_squares:
            raise InvalidActionError("Selected route-piece composition is unavailable")
        chosen = []
        remaining = list(game.pending_route_piece_choices)
        for shape, count in (("circle", circles), ("square", squares)):
            for _ in range(count):
                piece = next(piece for piece in remaining if piece[0] == shape)
                remaining.remove(piece)
                chosen.append(piece)
                if shape == "circle":
                    game.current_player.general_stock_circles -= 1
                else:
                    game.current_player.general_stock_squares -= 1
        game.current_player.holding_pieces = chosen
        game.current_player.pieces_to_place = 2
        game.current_player.pieces_to_pickup = 0
        game.pending_route_piece_choices = []
        game.waiting_for_place2_from_route = True
        if game.pending_tribute_income_owners:
            game.refresh_tribute_income_response()
        return

    current_player = game.current_player
    num_circles = current_player.general_stock_circles
    num_squares = current_player.general_stock_squares

    if num_circles == 0 and num_squares == 0:
        raise InvalidActionError("Income selected with an empty general stock")

    if num_circles == 0:
        current_player.income_action(min(num_squares, current_player.bank), 0)
        game.begin_income_favour_response(current_player)
        return

    if index == 0:
        squares_to_take = min(num_squares, current_player.bank)
        circles_to_take = 0
    else:
        circles_to_take = min(num_circles, index)
        squares_to_take = min(num_squares, current_player.bank - circles_to_take)

    current_player.income_action(squares_to_take, circles_to_take)
    game.begin_income_favour_response(current_player)


def resolve_bonus_marker_interaction(game, index):
    if game.waiting_for_buy_tile_with_bm and game.tile_to_buy is not None:
        resolve_tile_interaction(game, index)
        return
    current_player = game.current_player

    if game.waiting_for_bm_exchange_bm:
        target = game.exchange_target_player
        if target is None:
            raise InvalidActionError("An exchange target must be selected first")
        marker_type = BONUS_MARKER_PAYMENT_TYPES[index]
        exchanged_marker = next(
            (marker for marker in target.used_bonus_markers if marker.type == marker_type),
            None,
        )
        if exchanged_marker is None:
            raise InvalidActionError("Selected used bonus marker is unavailable")
        target.used_bonus_markers.remove(exchanged_marker)
        exchanged_marker.owner = current_player
        current_player.bonus_markers.append(exchanged_marker)
        game.pending_exchange_marker.owner = target
        target.used_bonus_markers.append(game.pending_exchange_marker)
        # The target's used types were explicitly revealed in this workflow.
        # Save only the result of a completed same-type no-op, never inspect
        # an unselected opponent. A real exchange invalidates stale facts.
        if exchanged_marker.type == game.pending_exchange_marker.type:
            scope = (game.turn_number, current_player.order)
            prior = getattr(game, "observed_exchange_noops", None)
            facts = (
                dict(prior[1])
                if isinstance(prior, tuple)
                and len(prior) == 2
                and prior[0] == scope
                and isinstance(prior[1], dict)
                else {}
            )
            facts[target.order] = (
                len(target.used_bonus_markers),
                all(marker.type == "ExchangeBonusMarker" for marker in target.used_bonus_markers),
            )
            game.observed_exchange_noops = (scope, facts)
        else:
            game.observed_exchange_noops = None
        game.pending_exchange_marker = None
        game.exchange_target_player = None
        game.waiting_for_bm_exchange_bm = False
        return
    selected_bm = next(
        (
            marker
            for marker in current_player.bonus_markers
            if BONUS_MARKER_SLOT_BY_TYPE.get(marker.type) == index
        ),
        None,
    )
    if selected_bm is None:
        raise InvalidActionError("Selected bonus marker is unavailable")
    if selected_bm.type == "SwapOffice":
        game.waiting_for_bm_swap_office = True
    elif selected_bm.type == "Move3":
        selected_bm.handle_move3(game)
    elif selected_bm.type == "UpgradeAbility":
        game.waiting_for_bm_upgrade_ability = True
    elif selected_bm.type == "3Actions":
        selected_bm.handle_3_actions(current_player)
    elif selected_bm.type == "4Actions":
        selected_bm.handle_4_actions(current_player)

    elif selected_bm.type == "ExchangeBonusMarker":
        game.waiting_for_bm_exchange_bm = True
        game.pending_exchange_marker = selected_bm
    elif (
        selected_bm.type == "Tribute4EstablishingTP" and current_player.personal_supply_squares > 0
    ):
        game.waiting_for_bm_tribute_trading_post = True
    elif selected_bm.type == "BlockTradeRoute" and current_player.personal_supply_squares > 0:
        game.waiting_for_bm_block_trade_route = True

    game.current_player.bonus_markers.remove(selected_bm)
    if selected_bm.type != "ExchangeBonusMarker":
        selected_bm.owner = current_player
        current_player.used_bonus_markers.append(selected_bm)
    return


def resolve_additional_office_marker(game):
    if game.waiting_for_buy_tile_with_bm and game.tile_to_buy is not None:
        resolve_tile_interaction(game, 8)
        return
    if not any(marker.type == "PlaceAdjacent" for marker in game.current_player.bonus_markers):
        raise InvalidActionError("No Additional Trading Post marker is available")
    game.waiting_for_bm_place_adjacent = True


def resolve_tile_interaction(game, index):
    current_player = game.current_player
    if game.pending_income_favour_owner is not None:
        game.resolve_income_favour({0: "square", 1: "circle", 2: None}[index])
        return

    if game.waiting_for_buy_tile_with_bm:
        marker_type = BONUS_MARKER_PAYMENT_TYPES[index]
        marker = next(
            (
                candidate
                for candidate in current_player.bonus_markers
                if candidate.type == marker_type and candidate is not game.first_bm_to_spend_on_tile
            ),
            None,
        )
        if marker is None:
            raise InvalidActionError("Selected bonus-marker payment is unavailable")
        if game.first_bm_to_spend_on_tile is None:
            game.first_bm_to_spend_on_tile = marker
        else:
            buy_tile(
                game,
                game.tile_to_buy,
                game.first_bm_to_spend_on_tile,
                marker,
            )
            game.waiting_for_buy_tile_with_bm = False
            game.first_bm_to_spend_on_tile = None
            game.tile_to_buy = None
        return

    if len(current_player.bonus_markers) == 2:
        buy_tile(
            game,
            TILE_TYPES[index],
            current_player.bonus_markers[0],
            current_player.bonus_markers[1],
        )
    elif len(current_player.bonus_markers) > 2:
        game.waiting_for_buy_tile_with_bm = True
        game.tile_to_buy = TILE_TYPES[index]
    else:
        raise InvalidActionError("Two unused bonus markers are required")

    return


def resolve_replacement_marker(game, index):
    current_player = game.current_player
    if not (
        current_player.actions_remaining == 0
        and current_player.ending_turn
        and game.replace_bonus_marker > 0
    ):
        raise InvalidActionError("Bonus-marker replacement is not pending")
    if not 0 <= index < len(game.selected_map.routes):
        raise InvalidActionError(f"Route slot does not exist: {index}")

    route = game.selected_map.routes[index]
    if not can_replace_bonus_marker(game, route):
        _raise_invalid_action(game, route)

    assign_new_bonus_marker_on_route(game, route)
    if game.replace_bonus_marker < 0:
        raise InvalidActionError("Bonus-marker replacement count became negative")
    if game.replace_bonus_marker == 0:
        current_player.ending_turn = False
        game.switch_player_if_needed()


def resolve_player_interaction(game, player_slot):
    if not game.waiting_for_bm_exchange_bm or game.exchange_target_player is not None:
        raise InvalidActionError("Player interaction has no active workflow")
    target = game.players[player_slot]
    if target is game.current_player or not target.used_bonus_markers:
        raise InvalidActionError("Selected player has no used marker to exchange")
    game.exchange_target_player = target


def resolve_city_interaction(game, action):
    if game.waiting_for_bm_swap_office:
        catalogue = city_pair_catalogue(game.selected_map.cities)
        city, pair = catalogue[action.city_interaction_slot]
        if not city.swap_office_pair(game.current_player, pair, game):
            raise InvalidActionError("Trading-post exchange is no longer legal")
        game.waiting_for_bm_swap_office = False
        return

    if game.waiting_for_bm_green_city:
        catalogue = green_city_catalogue(game.selected_map.cities)
        city, shape = catalogue[action.city_interaction_slot - GREEN_CITY_SLOT_START]
        if not city.claim_green_city(game, shape):
            raise InvalidActionError("Green-city choice is no longer legal")
        game.mark_observation_structure_changed()
        game.waiting_for_bm_green_city = False
        queue_office_tribute(game, city)
        game.check_for_east_west_connection()
        if not game.game_end_pending_immediate_resolution:
            game.check_for_game_end()
        return

    raise InvalidActionError("City interaction has no active workflow")


def resolve_ability_interaction(game, index):
    for upgrade_idx, upgrade_city in enumerate(game.selected_map.upgrade_cities):
        if upgrade_idx == index and game.waiting_for_bm_upgrade_ability:
            upgrade_type = upgrade_city.upgrade_type
            game.current_player.perform_upgrade(upgrade_type)
            game.waiting_for_bm_upgrade_ability = False


def resolve_control_interaction(game):
    if game.pending_britannia_place2:
        game.pending_britannia_place2 = False
        game.current_player.pieces_to_place = 0
        return

    if game.waiting_for_bm_move3 or game.waiting_for_bm_move_any_2:
        finishing_move_any_2 = game.waiting_for_bm_move_any_2
        game.current_player.pieces_to_pickup = 0
        if not game.current_player.holding_pieces:
            game.current_player.finish_move()
            game.waiting_for_bm_move3 = False
            game.waiting_for_bm_move_any_2 = False
            if finishing_move_any_2:
                game.clear_normal_move_pre_board_snapshot()
        return

    if game.turn_phase == TurnPhase.DISPLACEMENT:
        finish_displacement(game)
        game.switch_player_if_needed()
        return

    if game.current_player.actions_remaining != 0:
        raise InvalidActionError("Cannot end a turn while ordinary actions remain")

    game.current_player.ending_turn = True
    if game.replace_bonus_marker == 0:
        game.switch_player_if_needed()
