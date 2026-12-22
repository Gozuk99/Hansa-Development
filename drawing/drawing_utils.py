from dataclasses import dataclass, field
from functools import cache

import pygame

from drawing.action_ui import TILE_LABELS, action_label, fit_text
from game.action_schema import CONTROL, INCOME
from map_data.constants import (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BLACK,
    BLUE,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    BUFFER,
    CIRCLE_RADIUS,
    CITY_KEYS_MAX_VALUES,
    COLOR_NAMES,
    ORANGE,
    PINK,
    SPACING,
    SQUARE_SIZE,
    TAN,
    WHITE,
    YELLOW,
)

pygame.font.init()

FONT_LARGE = pygame.font.Font(None, 36)
FONT_PLAYERBOARD = pygame.font.SysFont(None, 32)
FONT_SMALL = pygame.font.Font(None, 24)
FONT_MARKER = pygame.font.SysFont(None, 20)
FONT_TILE_COMPACT = pygame.font.Font(None, 17)
FONT_TILE_TIGHT = pygame.font.Font(None, 15)
FONT_STOCK = pygame.font.SysFont(None, 36)
FONT_MISSION = pygame.font.SysFont(None, 25)
FONT_CONTEXT = pygame.font.SysFont(None, 28)
BORDER_WIDTH = 2


@dataclass
class DrawLayout:
    """Clickable regions produced by a render pass, kept outside engine state."""

    action_rects: dict[int, pygame.Rect] = field(default_factory=dict)
    tile_rects: dict[str, pygame.Rect] = field(default_factory=dict)


@dataclass(frozen=True)
class PlayerBoardLayout:
    """GUI-only placement for one player's board."""

    x: int
    y: int
    player: object
    width: int = 790
    height: int = 200


def player_board_layout(map_width, player):
    return PlayerBoardLayout(map_width, (player.order - 1) * 220, player)


def draw_shape(window, shape_to_draw, color, x, y, width=None, height=None, points=None):
    if shape_to_draw == "circle":
        if width is None:
            raise ValueError("For circle, 'width' is required as the radius.")
        pygame.draw.circle(window, color, (x, y), width)
        pygame.draw.circle(window, BLACK, (x, y), width, BORDER_WIDTH)  # Border

    elif shape_to_draw == "rectangle":
        if width is None or height is None:
            raise ValueError("For rectangle, both 'width' and 'height' are required.")
        pygame.draw.rect(window, color, (x, y, width, height))
        pygame.draw.rect(window, BLACK, (x, y, width, height), BORDER_WIDTH)  # Border

    elif shape_to_draw == "polygon":
        if points is None:
            raise ValueError("For polygon, 'points' is required as a list of points.")
        pygame.draw.polygon(window, color, points)
        pygame.draw.polygon(window, BLACK, points, BORDER_WIDTH)  # Border
    else:
        raise ValueError("Invalid shape_to_draw value.")


def draw_text(window, text, x, y, font, color=BLACK, centered=False):
    text_surface = font.render(text, True, color)

    if centered:
        text_rect = text_surface.get_rect(center=(x, y))
    else:
        text_rect = text_surface.get_rect(topleft=(x, y))

    window.blit(text_surface, text_rect)


def draw_upgrades(win, selected_map):
    for upgrade_type in selected_map.upgrade_cities:
        draw_upgrade_on_map(win, upgrade_type)
    draw_special_prestige_points(win, selected_map.specialprestigepoints)


def draw_upgrade_on_map(window, upgrade_type):
    draw_shape(
        window,
        "rectangle",
        YELLOW,
        upgrade_type.x_pos,
        upgrade_type.y_pos,
        width=upgrade_type.width,
        height=upgrade_type.height,
    )

    # If upgrade type is 'SpecialPrestigePoints', handle it differently
    if upgrade_type.upgrade_type == "SpecialPrestigePoints":
        draw_special_prestige_points(window, upgrade_type)
        return

    x_font_centered = upgrade_type.x_pos + (upgrade_type.width / 2)
    y_font_centered = upgrade_type.y_pos + (upgrade_type.height / 2)
    draw_text(
        window,
        upgrade_type.upgrade_type,
        x_font_centered,
        y_font_centered,
        FONT_SMALL,
        color=BLACK,
        centered=True,
    )


def draw_special_prestige_points(window, upgrade_type):
    draw_shape(
        window,
        "rectangle",
        YELLOW,
        upgrade_type.x_pos,
        upgrade_type.y_pos,
        width=upgrade_type.width,
        height=upgrade_type.height,
    )

    total_width = (CIRCLE_RADIUS * 2) * 4 + (SPACING * 3)
    start_x = upgrade_type.x_pos + (upgrade_type.width - total_width) / 2 + CIRCLE_RADIUS
    start_y = upgrade_type.y_pos + upgrade_type.height / 2

    for circle in upgrade_type.circle_data:
        pygame.draw.circle(window, circle["color"], (int(start_x), int(start_y)), CIRCLE_RADIUS)
        text_surface = FONT_LARGE.render(
            str(circle["value"]), True, WHITE if circle["color"] == BLACK else BLACK
        )
        text_rect = text_surface.get_rect(center=(start_x, start_y))
        window.blit(text_surface, text_rect)

        start_x += CIRCLE_RADIUS * 2 + SPACING


def draw_completed_cities_indicator(win, game):
    selected_map = game.selected_map
    num_full_cities = game.current_full_cities_count

    draw_text(
        win,
        "Completed Cities",
        selected_map.max_full_cities_x_pos,
        selected_map.max_full_cities_y_pos + SQUARE_SIZE + 5,
        FONT_SMALL,
        BLACK,
        centered=False,
    )

    for i in range(selected_map.max_full_cities):
        rect_x = selected_map.max_full_cities_x_pos + (SQUARE_SIZE + SPACING) * i
        rect_y = selected_map.max_full_cities_y_pos
        color = BLACK if i < num_full_cities else WHITE

        draw_shape(win, "rectangle", color, rect_x, rect_y, SQUARE_SIZE, SQUARE_SIZE)

        draw_text(
            win,
            str(i + 1),
            rect_x + SQUARE_SIZE // 2,
            rect_y + SQUARE_SIZE // 2,
            FONT_SMALL,
            WHITE if color == BLACK else BLACK,
            centered=True,
        )


def draw_bonus_markers(win, selected_map):
    routes = selected_map.routes

    win.fill(TAN)

    for route in routes:
        draw_line(win, route.color, route.cities[0].midpoint, route.cities[1].midpoint, 10, 2)
        if not (route.bonus_marker or route.permanent_bonus_marker):
            continue
        city_pair = tuple(sorted([route.cities[0].name, route.cities[1].name]))
        bonus_marker_pos = selected_map.bonus_marker_positions.get(city_pair)
        if not bonus_marker_pos:
            continue
        if route.bonus_marker:
            draw_board_bonus_markers(win, route.bonus_marker, bonus_marker_pos)
        if route.permanent_bonus_marker:
            draw_board_bonus_markers(
                win, route.permanent_bonus_marker, bonus_marker_pos, color=BLUE
            )


def draw_board_bonus_markers(
    screen, bonus_marker, position, color=BLACK, *, radius=30, compact=False
):
    pygame.draw.circle(screen, color, position, radius)
    label = fit_text(FONT_MARKER, bonus_marker.type, radius * 2) if compact else bonus_marker.type
    text = FONT_MARKER.render(label, True, WHITE)
    screen.blit(text, text.get_rect(center=position))


def draw_line(surface, color, start_pos, end_pos, line_width, border_width):
    # Draw the thicker border line first
    pygame.draw.line(surface, BLACK, start_pos, end_pos, line_width + 2 * border_width)
    # Draw the main line on top of the border
    pygame.draw.line(surface, color, start_pos, end_pos, line_width)


def draw_cities_and_offices(win, cities):
    for city in cities:
        draw_city_rectangle(win, city)
        draw_city_offices(win, city)


def draw_city_rectangle(win, city):
    rect_x, rect_y = city.x_pos, city.y_pos
    draw_shape(win, "rectangle", city.color, rect_x, rect_y, city.width, city.height)
    draw_text_below_rectangle(win, city.name, rect_x, rect_y, city.width, city.height)

    if any(player is not None for player in city.tributed_players):
        square_size = 15
        square_padding = 3
        total_width = len(city.tributed_players) * (square_size + square_padding) - square_padding
        square_x = rect_x + (city.width - total_width) // 2
        square_y = rect_y - square_size - 3

        for i, player in enumerate(city.tributed_players):
            draw_shape(win, "rectangle", player.color, square_x, square_y, square_size, square_size)
            square_x += square_size + square_padding


def draw_text_below_rectangle(win, text, rect_x, rect_y, rect_width, rect_height):
    text_width, text_height = FONT_LARGE.size(text)
    text_x = rect_x + (rect_width - text_width) // 2
    text_y = rect_y + rect_height
    draw_text(win, text, text_x, text_y, FONT_LARGE, BLACK)


def draw_office_awards_points(win, office, center_x, center_y):
    if office.awards_points > 0:
        text = str(office.awards_points)
        text_width, text_height = FONT_LARGE.size(text)
        # Calculate the centered text coordinates
        text_x = center_x - text_width // 2
        text_y = center_y - text_height // 2
        draw_text(win, text, text_x, text_y, FONT_LARGE, BLACK)


def _draw_office_occupant(win, office, center_x, center_y):
    piece = getattr(office, "owner_piece_shape", None)
    if office.controller is None or piece not in ("square", "circle") or piece == office.shape:
        draw_office_awards_points(win, office, center_x, center_y)
        return

    # The colored background is the printed slot; this inset shows the actual piece.
    if piece == "circle":
        center = (center_x, center_y)
        pygame.draw.circle(win, WHITE, center, 8)
        pygame.draw.circle(win, BLACK, center, 8, 1)
    else:
        badge = pygame.Rect(center_x - 8, center_y - 8, 16, 16)
        pygame.draw.rect(win, WHITE, badge)
        pygame.draw.rect(win, BLACK, badge, 1)
    if office.awards_points > 0:
        draw_text(
            win, str(office.awards_points), center_x, center_y, FONT_MARKER, BLACK, centered=True
        )


def draw_square_office(win, office, start_x, start_y):
    # Draw the square office
    color = office.controller.color if office.controller is not None else office.color
    draw_shape(win, "rectangle", color, start_x, start_y, SQUARE_SIZE, SQUARE_SIZE)
    # Calculate the center of the square
    center_x = start_x + SQUARE_SIZE // 2
    center_y = start_y + SQUARE_SIZE // 2
    # Draw the points text centered in the square
    _draw_office_occupant(win, office, center_x, center_y)


def draw_circle_office(win, office, start_x, start_y):
    # Calculate the center of the circle
    center_x = start_x + CIRCLE_RADIUS
    center_y = start_y + CIRCLE_RADIUS
    # Draw the circle office
    color = office.controller.color if office.controller is not None else office.color
    draw_shape(win, "circle", color, center_x, center_y, CIRCLE_RADIUS)
    # Draw the points text centered in the circle
    _draw_office_occupant(win, office, center_x, center_y)


def draw_city_offices(win, city):
    start_x = city.x_pos + BUFFER
    start_y = city.y_pos + city.height // 2 - SQUARE_SIZE // 2

    for office in city.offices:
        if office.shape == "square":
            draw_square_office(win, office, start_x, start_y)
            start_x += SQUARE_SIZE + SPACING
        else:  # office.shape == "circle"
            draw_circle_office(
                win, office, start_x, start_y - CIRCLE_RADIUS // 2
            )  # Adjust Y for circle center
            start_x += CIRCLE_RADIUS * 2 + SPACING


def draw_routes(win, routes):
    for route in routes:
        for post in route.posts:
            draw_route_post(win, post)


@cache
def _post_circle_pixels():
    """Reuse the renderer's raster edge instead of approximating it per click."""
    diameter = 2 * CIRCLE_RADIUS
    surface = pygame.Surface((diameter, diameter), pygame.SRCALPHA)
    pygame.draw.circle(surface, WHITE, (CIRCLE_RADIUS, CIRCLE_RADIUS), CIRCLE_RADIUS)
    return pygame.mask.from_surface(surface)


def post_covers_pixel(post, position):
    """Does the rendered post cover this pixel, before the forgiving hit margin?"""
    x, y = map(int, position)
    post_x, post_y = post.pos
    dx = x - int(post_x) + CIRCLE_RADIUS
    dy = y - int(post_y) + CIRCLE_RADIUS
    diameter = 2 * CIRCLE_RADIUS
    if 0 <= dx < diameter and 0 <= dy < diameter and _post_circle_pixels().get_at((dx, dy)):
        return True
    if post.required_shape != "circle" and post.owner_piece_shape in (None, "square"):
        left = int(post_x - SQUARE_SIZE // 2)
        top = int(post_y - SQUARE_SIZE // 2)
        return left <= x < left + SQUARE_SIZE and top <= y < top + SQUARE_SIZE
    return False


def draw_route_post(win, post):
    post_x, post_y = post.pos
    if post.owner is None:
        # Preserve the explicit displacement highlight, not stale saved colors.
        empty_color = WHITE if post.circle_color == post.square_color == WHITE else TAN
        circle_color = square_color = empty_color
    else:
        circle_color = post.owner.color if post.owner_piece_shape == "circle" else TAN
        square_color = post.owner.color if post.owner_piece_shape == "square" else TAN

    # If the post requires being a circle, draw only a circle
    if post.required_shape == "circle":
        draw_shape(win, "circle", circle_color, post_x, post_y, CIRCLE_RADIUS)
    else:
        # Draw a circle and a square (if the post is not owned or owned as a square)
        draw_shape(win, "circle", circle_color, post_x, post_y, CIRCLE_RADIUS)
        if post.owner_piece_shape is None or post.owner_piece_shape == "square":
            draw_shape(
                win,
                "rectangle",
                square_color,
                post_x - SQUARE_SIZE // 2,
                post_y - SQUARE_SIZE // 2,
                SQUARE_SIZE,
                SQUARE_SIZE,
            )
    if post.blocked_bm:
        draw_text(win, "X", post_x, post_y, FONT_SMALL, color=BLACK, centered=True)


def draw_actions_remaining(win, game):
    padding = 5
    banner_player = game.current_player
    if game.waiting_for_displaced_player:
        displaced = game.displaced_player
        banner_player = displaced.player
        attacker = COLOR_NAMES[game.current_player.color]
        victim = COLOR_NAMES[banner_player.color]
        if displaced.played_displaced_shape and not banner_player.holding_pieces:
            text_str = f"{attacker} displaced {victim}: Place extra pieces or finish"
        else:
            text_str = f"{attacker} displaced {victim}: Resolve displacement"
    elif game.pending_tribute_income_owners and game.active_player != game.current_player_index:
        banner_player = game.players[game.active_player]
        text_str = f"{COLOR_NAMES[banner_player.color]}: Choose Tribute income"
    else:
        text_str = f"Actions: {game.current_player.actions_remaining}"

    combined_text = FONT_LARGE.render(text_str, True, banner_player.color)
    text_width = combined_text.get_width() + 2 * padding  # Add padding to width
    text_height = combined_text.get_height() + 2 * padding  # Add padding to height
    text_x = game.selected_map.map_width // 2 - text_width // 2
    text_y = game.selected_map.map_height - 50 - text_height // 2

    draw_shape(win, "rectangle", WHITE, text_x, text_y, text_width, text_height)
    win.blit(combined_text, (text_x + padding, text_y + padding))


def draw_tiles(win, tile_pool, start_x, start_y, *, max_label_width=None):
    tiles_pool_height = len(tile_pool) * 20 + 50
    tiles_pool_width = 200
    tiles_pool_rect = pygame.Rect(start_x, start_y, tiles_pool_width, tiles_pool_height)

    # Fill the tiles_pool background
    win.fill(TAN, tiles_pool_rect)

    # Draw the tiles_pool label at the top
    score_board_label = FONT_LARGE.render("Tile Pool:", True, BLACK)
    win.blit(score_board_label, tiles_pool_rect.topleft)

    y_offset = score_board_label.get_height() + 5

    tile_rects = {}  # Dictionary to store the Rect for each tile's text box

    for index, tile in enumerate(tile_pool):
        tile_text = f"{tile}"
        font = FONT_SMALL
        if max_label_width is not None and font.size(tile_text)[0] > max_label_width:
            font = FONT_TILE_COMPACT
        text_surface = font.render(tile_text, True, BLACK)
        text_position = (start_x, start_y + y_offset + (index * 25))
        win.blit(text_surface, text_position)

        # Create a Rect for the tile's text box and store it in the dictionary
        text_rect = pygame.Rect(text_position, text_surface.get_size())
        tile_rects[tile] = text_rect
    return tile_rects  # Return the dictionary of tile Rects


def draw_scoreboard(win, game, start_x, start_y):
    players = game.players
    scoreboard_height = len(players) * 20 + 50
    scoreboard_width = 200
    scoreboard_rect = pygame.Rect(start_x, start_y, scoreboard_width, scoreboard_height)

    # Fill the scoreboard background
    win.fill(TAN, scoreboard_rect)

    # Draw the scoreboard label at the top
    title = "Final scores:" if game.game_end else "Score Board:"
    score_board_label = FONT_PLAYERBOARD.render(title, True, BLACK)
    win.blit(score_board_label, scoreboard_rect.topleft)

    # Set initial Y offset for player scores just below the label
    y_offset = score_board_label.get_height() + 5

    # Draw each player's score
    for index, player in enumerate(players):
        points = player.final_score if game.game_end else player.score
        score_text = f"Player {index + 1}: {points}"
        text_surface = FONT_PLAYERBOARD.render(score_text, True, player.color)
        text_position = (
            start_x + 10,
            start_y + y_offset + (index * 25),
        )  # Y position adjusted here
        win.blit(text_surface, text_position)


def draw_end_turn(win, game):
    start_x = game.selected_map.map_width + 415
    start_y = game.selected_map.map_height - 170
    is_displacement = game.waiting_for_displaced_player
    finish_pickups = game.waiting_for_bm_move3 or game.waiting_for_bm_move_any_2
    skip_bonus = (
        game.pending_britannia_place2
        or game.green_city_bonus_active
        or (finish_pickups and not game.current_player.holding_pieces)
    )
    if skip_bonus:
        top_label, bottom_label = "Skip", "Bonus"
    elif finish_pickups:
        top_label, bottom_label = "Finish", "Pickups"
    elif is_displacement:
        top_label, bottom_label = "Finish", "Displacement"
    else:
        top_label, bottom_label = "End", "Turn"
    wide_button = is_displacement or game.pending_britannia_place2 or game.green_city_bonus_active
    end_turn_width = 145 if wide_button else 75
    end_turn_height = 70

    # Draw the End Turn rectangle background
    draw_shape(win, "rectangle", TAN, start_x, start_y, end_turn_width, end_turn_height)

    # Calculate center position for the End Turn label
    label_center_x = start_x + end_turn_width // 2
    label_center_y = start_y + end_turn_height // 3

    # Draw the End Turn label centered
    acting_player = game.players[game.active_player]
    draw_text(
        win,
        top_label,
        label_center_x,
        label_center_y,
        FONT_SMALL if finish_pickups else FONT_LARGE,
        acting_player.color,
        centered=True,
    )
    label_center_y += end_turn_height // 3
    draw_text(
        win,
        bottom_label,
        label_center_x,
        label_center_y,
        FONT_SMALL if is_displacement or finish_pickups else FONT_LARGE,
        acting_player.color,
        centered=True,
    )
    return pygame.Rect(start_x, start_y, end_turn_width, end_turn_height)


def draw_end_game(win, winning_players, *, historical=False):
    # Create a semi-transparent surface
    transparent_surface = pygame.Surface(win.get_size(), pygame.SRCALPHA)
    transparent_surface.fill((0, 0, 0, 64))  # 64 here for 25% transparency

    # Blit the semi-transparent surface onto the window
    win.blit(transparent_surface, (0, 0))

    # Now create and blit the end game text
    if len(winning_players) == 1:
        winner = winning_players[0]
        winner_text_str = (
            f"Game Over! {COLOR_NAMES[winner.color]} wins with {winner.final_score} points!"
        )
    else:
        winners_str = ", ".join(
            f"{COLOR_NAMES[player.color]} ({player.final_score} points)"
            for player in winning_players
        )
        winner_text_str = f"Game Over! It's a tie: {winners_str}"

    if historical:
        winner_text_str = winner_text_str.replace("Game Over!", "Historical result (old scoring):")
    # Create the text surface
    winner_text = FONT_LARGE.render(winner_text_str, True, WHITE)
    text_rect = winner_text.get_rect(center=(win.get_width() // 2, win.get_height() // 2))

    # Blit the text surface onto the window
    win.blit(winner_text, text_rect)


def draw_bonus_marker_pool(win, game):
    start_x = game.selected_map.map_width + 5
    start_y = game.selected_map.map_height - 170
    bonus_marker_pool_text_box_width = 250
    bonus_marker_pool_text_box_height = 140

    draw_shape(
        win,
        "rectangle",
        TAN,
        start_x,
        start_y,
        bonus_marker_pool_text_box_width,
        bonus_marker_pool_text_box_height,
    )

    # Define label details
    label = f"Bonus Marker Pool - ({len(game.selected_map.bonus_marker_pool)} left):"
    label_x = start_x + bonus_marker_pool_text_box_width // 2
    label_y = start_y + 10  # 10 pixels from the top of the box

    # Draw the label
    draw_text(win, label, label_x, label_y, FONT_SMALL, BLACK, centered=True)

    draw_text(
        win,
        "Face-down supply",
        start_x + bonus_marker_pool_text_box_width // 2,
        start_y + 55,
        FONT_SMALL,
        BLACK,
        centered=True,
    )


def redraw_window(win, game, legal_actions=(), *, show_scoreboard=True):
    selected_map = game.selected_map
    layout = DrawLayout()
    acting_player = game.players[game.active_player]

    draw_bonus_markers(win, selected_map)
    draw_upgrades(win, selected_map)
    draw_cities_and_offices(win, selected_map.cities)
    draw_routes(win, selected_map.routes)
    draw_actions_remaining(win, game)
    tiles_x = selected_map.map_width + 500
    scoreboard_x = selected_map.map_width + 650
    layout.tile_rects = draw_tiles(
        win,
        game.tile_pool,
        tiles_x,
        selected_map.map_height - 170,
        max_label_width=scoreboard_x - tiles_x if show_scoreboard else None,
    )
    if show_scoreboard:
        draw_scoreboard(win, game, scoreboard_x, selected_map.map_height - 170)
    draw_completed_cities_indicator(win, game)

    for player in game.players:
        board = player_board_layout(selected_map.map_width, player)
        layout.action_rects.update(
            draw_player_board(
                win,
                board,
                acting_player,
                game,
                legal_actions,
            )
        )

    for control_action in range(CONTROL.start, CONTROL.active_stop):
        if control_action in legal_actions:
            layout.action_rects[control_action] = draw_end_turn(win, game)

    draw_bonus_marker_pool(win, game)
    return layout


def draw_player_board(window, board, current_player, game=None, legal_actions=()):
    player = board.player
    action_rects = {}

    # Draw board background with player color
    draw_shape(window, "rectangle", board.player.color, board.x, board.y, board.width, board.height)
    border_color = WHITE if player == current_player else BLACK
    pygame.draw.rect(
        window,
        border_color,
        pygame.Rect(board.x, board.y, board.width, board.height),
        5 if player == current_player else 2,
    )
    draw_city_keys_section(window, board)
    draw_privilegium_section(window, board)
    draw_bonus_markers_section(window, board)
    draw_liber_sophiae_section(window, board)
    draw_tiles_section(window, board)
    draw_actiones_section(window, board)
    draw_bank_section(window, board)
    # Imported review seats have no controller; display their public boards only.
    control = getattr(current_player, "control", None)
    show_private_information = (
        player == current_player and control is not None and getattr(control, "is_human", True)
    )
    draw_used_bm_section(
        window,
        board,
        current_player if show_private_information else None,
    )
    draw_general_stock(window, board)
    draw_personal_supply(window, board)

    if show_private_information:
        draw_player_card(window, board)
        if game is not None:
            action_rects.update(
                draw_context_action_buttons(
                    window,
                    board,
                    game,
                    legal_actions,
                )
            )
    return action_rects


def draw_city_keys_section(window, board):
    # Draw "City Keys" section as diamonds
    for i, value in enumerate(CITY_KEYS_MAX_VALUES):
        color = WHITE if board.player.has_unlocked_key(i) else board.player.color
        points = [
            (board.x + 10 + i * (SQUARE_SIZE + 5), board.y + 10 + SQUARE_SIZE // 2),
            (board.x + 10 + i * (SQUARE_SIZE + 5) + SQUARE_SIZE // 2, board.y + 10),
            (board.x + 10 + i * (SQUARE_SIZE + 5) + SQUARE_SIZE, board.y + 10 + SQUARE_SIZE // 2),
            (board.x + 10 + i * (SQUARE_SIZE + 5) + SQUARE_SIZE // 2, board.y + 10 + SQUARE_SIZE),
        ]
        draw_shape(window, "polygon", color, None, None, points=points)
        draw_text(
            window,
            str(value),
            board.x + 10 + i * (SQUARE_SIZE + 5) + SQUARE_SIZE // 2,
            board.y + 10 + SQUARE_SIZE // 2,
            FONT_PLAYERBOARD,
            BLACK,
            centered=True,
        )

    draw_text(window, "Keys", board.x + 10, board.y + 10 + SQUARE_SIZE + 5, FONT_PLAYERBOARD, BLACK)


def draw_privilegium_section(window, board):
    privilege_y = board.y + 10 + 2 * SQUARE_SIZE + 10
    colors = [WHITE, ORANGE, PINK, BLACK]
    for i, color in enumerate(colors):
        color_to_use = color if board.player.has_unlocked_privilege(i) else board.player.color
        draw_shape(
            window,
            "rectangle",
            color_to_use,
            board.x + 10 + i * (SQUARE_SIZE + 5),
            privilege_y,
            width=SQUARE_SIZE,
            height=SQUARE_SIZE,
        )

    draw_text(
        window, "Privilege", board.x + 10, privilege_y + SQUARE_SIZE + 5, FONT_PLAYERBOARD, BLACK
    )


def draw_bonus_markers_section(window, board):
    bm_start_y = board.y + board.height - CIRCLE_RADIUS * 2

    markers = board.player.bonus_markers
    pitch = CIRCLE_RADIUS * 2 + 30
    first_x = 20 + CIRCLE_RADIUS
    radius = 30
    compact = first_x + (len(markers) - 1) * pitch + radius > board.width
    if compact:
        margin = 8
        pitch = (board.width - 2 * margin) // len(markers)
        first_x = margin + pitch // 2
        radius = min(radius, (pitch - 4) // 2)
    for i, marker in enumerate(markers):
        x = board.x + first_x + i * pitch
        draw_board_bonus_markers(window, marker, (x, bm_start_y), radius=radius, compact=compact)


def draw_liber_sophiae_section(window, board):
    # Draw "Liber Sophiae" section (circles)
    colors = [WHITE, ORANGE, PINK, BLACK]
    start_x = board.x + len(colors) * 43  # buffer after Privilege

    circle_label = FONT_PLAYERBOARD.render("Liber Sophiae", True, BLACK)
    circle_section_width = len(BOOK_OF_KNOWLEDGE_MAX_VALUES) * (
        CIRCLE_RADIUS * 2 + 5
    )  # total width of all circles combined
    circle_label_width = circle_label.get_width()

    # Adjust start_x to center the "Liber Sophiae" section
    start_x += (circle_section_width - circle_label_width) // 2

    for i, value in enumerate(BOOK_OF_KNOWLEDGE_MAX_VALUES):
        color = WHITE if board.player.has_unlocked_book(i) else board.player.color

        draw_shape(
            window,
            "circle",
            color,
            start_x + i * (CIRCLE_RADIUS * 2 + 5),
            board.y + 10 + CIRCLE_RADIUS,
            width=CIRCLE_RADIUS,
        )
        draw_text(
            window,
            str(value),
            start_x + i * (CIRCLE_RADIUS * 2 + 5),
            board.y + 10 + CIRCLE_RADIUS,
            FONT_PLAYERBOARD,
            BLACK,
            centered=True,
        )

    draw_text(
        window,
        "Liber Sophiae",
        start_x - CIRCLE_RADIUS,
        board.y + 10 + CIRCLE_RADIUS * 2 + 5,
        FONT_PLAYERBOARD,
        BLACK,
    )


def _board_right_tracks_x(board):
    start_x = board.x + 4 * 43
    circle_label_width = FONT_PLAYERBOARD.size("Liber Sophiae")[0]
    circle_section_width = len(BOOK_OF_KNOWLEDGE_MAX_VALUES) * (CIRCLE_RADIUS * 2 + 5)
    start_x += (circle_section_width - circle_label_width) // 2
    return start_x + len(BOOK_OF_KNOWLEDGE_MAX_VALUES) * (CIRCLE_RADIUS * 2 + 5)


def draw_tiles_section(window, board):
    # Calculate initial y-position for the "Tiles" section based on "Liber Sophiae" section height
    tiles_y = board.y + 10 + CIRCLE_RADIUS * 2 + 5 + FONT_PLAYERBOARD.get_height() + 5

    # Calculate x-position for the "Tiles" section based on "Liber Sophiae" section
    tiles_start_x = (
        _board_right_tracks_x(board)
        - (len(BOOK_OF_KNOWLEDGE_MAX_VALUES) * (CIRCLE_RADIUS * 2 + 5))
        - CIRCLE_RADIUS
    )

    tiles = board.player.tiles
    font = FONT_PLAYERBOARD
    pitch = SQUARE_SIZE + 5
    row_height = SQUARE_SIZE
    column_step = 0
    width = _board_right_tracks_x(board) - tiles_start_x
    compact = len(tiles) > 2 or any(font.size(tile)[0] >= width for tile in tiles)
    labels = tiles
    if compact:
        labels = [TILE_LABELS[tile].removeprefix("Buy ") for tile in tiles]
        font = FONT_TILE_COMPACT
        # Two short columns stay above the action buttons and bonus markers.
        column_step = max(font.size(label)[0] for label in labels[::2]) + 2
        if column_step + max((font.size(label)[0] for label in labels[1::2]), default=0) > width:
            font = FONT_TILE_TIGHT
            column_step = max(font.size(label)[0] for label in labels[::2]) + 2
        pitch = font.get_height() + 4
        row_height = pitch - 1

    for i, label in enumerate(labels):
        x = tiles_start_x + (i % 2) * column_step
        y = tiles_y + (i // 2 if compact else i) * pitch
        text_width = font.size(label)[0]
        draw_shape(window, "rectangle", WHITE, x, y, width=text_width, height=row_height)
        draw_text(window, label, x, y, font, BLACK)


def draw_actiones_section(window, board):
    # Calculate y-position for the "Actiones" section first
    actions_y = board.y + 10
    start_x = _board_right_tracks_x(board)

    # Draw "Actiones" section (squares)
    for i, value in enumerate(ACTIONS_MAX_VALUES):
        # Color the boxes up to actions_index with WHITE and the rest with player's color
        color = WHITE if i <= board.player.actions_index else board.player.color

        draw_shape(
            window,
            "rectangle",
            color,
            start_x + i * (SQUARE_SIZE + 5),
            actions_y,
            width=SQUARE_SIZE,
            height=SQUARE_SIZE,
        )
        draw_text(
            window,
            str(value),
            start_x + i * (SQUARE_SIZE + 5) + SQUARE_SIZE // 2,
            actions_y + SQUARE_SIZE // 2,
            FONT_PLAYERBOARD,
            BLACK,
            centered=True,
        )

    draw_text(window, "Actiones", start_x, actions_y + SQUARE_SIZE + 5, FONT_PLAYERBOARD, BLACK)


def draw_bank_section(window, board):
    # Calculate y-position for the "Bank" section based on "Actiones" section height
    actions_y = board.y + 10
    start_x = _board_right_tracks_x(board)
    bank_y = actions_y + SQUARE_SIZE + 5 + FONT_PLAYERBOARD.get_height() + 5

    # Draw "Bank" section (squares)
    for i, value in enumerate(BANK_MAX_VALUES):
        color = WHITE if board.player.has_unlocked_bank(i) else board.player.color

        draw_shape(
            window,
            "rectangle",
            color,
            start_x + i * (SQUARE_SIZE + 5),
            bank_y,
            width=SQUARE_SIZE,
            height=SQUARE_SIZE,
        )
        draw_text(
            window,
            str(value),
            start_x + i * (SQUARE_SIZE + 5) + SQUARE_SIZE // 2,
            bank_y + SQUARE_SIZE // 2,
            FONT_PLAYERBOARD,
            BLACK,
            centered=True,
        )

    draw_text(window, "Bank", start_x, bank_y + SQUARE_SIZE + 5, FONT_PLAYERBOARD, BLACK)


def draw_used_bm_section(window, board, current_player):
    if not board.player.used_bonus_markers:
        return

    # Calculate initial y-position for the "Used BMs" section based on "Actiones" section height
    used_bm_y = board.y + 10

    # Calculate x-position for the "Used BMs" section based on "Actiones" section
    used_bm_x = _board_right_tracks_x(board) + 6 * (SQUARE_SIZE + 5)

    # Draw the Used BMs text centered on both axes
    draw_text(window, "Used BMs:", used_bm_x, used_bm_y, FONT_SMALL, BLACK)
    used_bm_y += FONT_SMALL.get_height() + 5  # Adjust y-position for the first used BM

    if board.player != current_player:
        draw_text(
            window,
            f"{len(board.player.used_bonus_markers)} face-down",
            used_bm_x,
            used_bm_y,
            FONT_SMALL,
            BLACK,
        )
        return
    for i, bm in enumerate(board.player.used_bonus_markers):
        draw_text(window, bm.type, used_bm_x, used_bm_y + i * 22, FONT_SMALL, BLACK)


def _draw_piece_supply(window, board, label, y_offset, squares, circles):
    x_offset = board.x + 650
    draw_text(window, label, x_offset, y_offset, FONT_STOCK, BLACK)

    x_offset += 50
    draw_shape(window, "rectangle", board.player.color, x_offset, y_offset, 40, 40)
    draw_text(
        window,
        str(squares),
        x_offset + 20,
        y_offset + 20,
        FONT_STOCK,
        BLACK,
        centered=True,
    )

    x_offset += 60
    draw_shape(window, "circle", board.player.color, x_offset, y_offset + 20, 20)
    draw_text(
        window,
        str(circles),
        x_offset,
        y_offset + 20,
        FONT_STOCK,
        BLACK,
        centered=True,
    )


def draw_general_stock(window, board):
    _draw_piece_supply(
        window,
        board,
        "GS:",
        board.y + 10,
        board.player.general_stock_squares,
        board.player.general_stock_circles,
    )


def draw_personal_supply(window, board):
    _draw_piece_supply(
        window,
        board,
        "PS:",
        board.y + 80,
        board.player.personal_supply_squares,
        board.player.personal_supply_circles,
    )


def draw_player_card(window, board):
    x_offset = board.x + 700
    y_offset = board.y + 90

    if board.player.mission_card:
        # draw each city in the player mission card
        for i, city in enumerate(board.player.mission_card):
            draw_text(
                window,
                str(city),
                x_offset + 35,
                y_offset + 40 + i * 25,
                FONT_MISSION,
                BLACK,
                centered=True,
            )


def draw_context_action_buttons(window, board, game, legal_actions):
    choice_x = board.x + board.width - 560
    choice_y = board.y + board.height - 70

    # Button dimensions and spacing
    button_width = 170
    button_height = 30
    horizontal_spacing = 180  # Spacing between columns
    vertical_spacing = 35  # Spacing between rows

    # Calculate the center coordinates of the button
    button_center_x = choice_x + button_width / 2
    button_center_y = choice_y + button_height / 2

    contextual_actions = [
        action for action in legal_actions if INCOME.start <= action < INCOME.active_stop
    ]
    if not contextual_actions:
        return {}
    draw_text(
        window,
        "Choose:",
        button_center_x,
        button_center_y,
        FONT_CONTEXT,
        BLACK,
        centered=True,
    )

    rects = {}
    for i, action in enumerate(contextual_actions):
        label = fit_text(
            FONT_MARKER,
            action_label(action, game),
            button_width - 10,
        )
        if i == 0:
            button_x = choice_x
            button_y = choice_y + vertical_spacing
        elif i == 1:
            button_x = choice_x + horizontal_spacing
            button_y = choice_y
        elif i == 2:
            button_x = choice_x + horizontal_spacing
            button_y = choice_y + vertical_spacing
        elif i == 3:
            button_x = choice_x + 2 * horizontal_spacing
            button_y = choice_y
        elif i == 4:
            button_x = choice_x + 2 * horizontal_spacing
            button_y = choice_y + vertical_spacing

        # Draw the button
        button_rect = pygame.Rect(button_x, button_y, button_width, button_height)
        rects[action] = button_rect
        draw_shape(window, "rectangle", BLACK, button_x, button_y, button_width, button_height)

        # Label for the button
        draw_text(
            window,
            label,
            button_x + (button_width // 2),
            button_y + (button_height // 2),
            FONT_MARKER,
            WHITE,
            centered=True,
        )
    return rects
