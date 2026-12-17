"""Render the map's thin stacked score outlook."""

import pygame

WIN_ODDS_WIDTH = 36
_NEUTRAL = (199, 194, 183)
_INK = (30, 25, 20)


def _text_color(color):
    # Compare contrast against black and white using the swatch's sRGB lightness.
    channels = (channel / 255 for channel in color)
    linear = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in channels)
    luminance = sum(weight * x for weight, x in zip((0.2126, 0.7152, 0.0722), linear, strict=True))
    return (0, 0, 0) if luminance >= 0.179 else (255, 255, 255)


def draw_win_odds(canvas, font, game, *, opening, status="unavailable", result=None):
    height = canvas.get_height()
    canvas.fill(_NEUTRAL, (0, 0, WIN_ODDS_WIDTH, height))
    finish = None if opening or game.game_end or result is None else result.finish
    points = game.game_end or finish is not None
    winners = set()
    if game.game_end:
        scores = [player.final_score for player in game.players]
        winners = {player.order for player in game.end_the_game()}
    elif opening:
        scores = [1.0] * len(game.players)
    elif finish is not None:
        scores = finish.final_scores
        winners = {finish.winner_seat}
    elif result is not None and result.shares is not None:
        scores = [len(game.players) * share for share in result.shares]
    else:
        image = font.render("…" if status == "running" else "—", True, _INK)
        canvas.blit(image, image.get_rect(center=(WIN_ODDS_WIDTH // 2, height // 2)))
        return
    values = sorted(
        zip(game.players, scores, strict=True),
        key=lambda row: (row[0].order not in winners, -row[1], row[0].order),
    )
    total = sum(max(0, value) for _, value in values)
    if not total:
        return
    top = 0
    cumulative = 0
    for player, value in values:
        cumulative += max(0, value)
        bottom = round(height * cumulative / total)
        if bottom <= top:
            continue
        segment = pygame.Rect(0, top, WIN_ODDS_WIDTH, bottom - top)
        canvas.fill(player.color, segment)
        if points:
            number = str(value)
        elif opening:
            number = f"{value:.1f}"
        else:
            number = f"{value:.2f}".rstrip("0").rstrip(".")
        image = font.render(number, True, _text_color(player.color))
        if image.get_width() + 4 <= segment.width and image.get_height() + 4 <= segment.height:
            canvas.blit(image, image.get_rect(center=segment.center))
        top = bottom
