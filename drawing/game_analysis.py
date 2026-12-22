"""Open a separate, read-only heat map for a selected HTN archive."""

import argparse
from dataclasses import replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from textwrap import wrap

import pygame

from drawing.drawing_utils import draw_cities_and_offices, draw_routes, draw_upgrades
from drawing.scaled_display import ScaledDisplay
from game.game_runner import create_headless_game
from map_data.constants import (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    PRIVILEGE_COLORS,
    TAN,
)
from notation.game_archive import (
    MAX_EXTENDED_FILES,
    MAX_FILES,
    UPGRADE_ABILITIES,
    ArchiveScanCancelled,
    GameFilter,
    read_game_archive,
)
from notation.setup import board_addresses, city_code

_HEAT_COLOR = (215, 48, 66)
_FOOTER_HEIGHT = 194
_SIDEBAR_WIDTH = 310
_MAPS = ((1, "Base"), (2, "East"), (3, "Britannia"))
_PLAYERS = ((3, "3"), (4, "4"), (5, "5"))
_VIEW_FILTERS = {"view_map": "map_num", "view_seats": "player_count"}
_OPTIONS = (
    ("map_num", "Filter map", ((None, "All"), *_MAPS)),
    ("player_count", "Filter players", ((None, "All"), *_PLAYERS)),
    ("tiles", "Filter tiles", ((None, "Any"), (True, "On"), (False, "Off"))),
    ("view_map", "View map", _MAPS),
    ("view_seats", "View players", _PLAYERS),
    (
        "metric",
        "Analysis",
        (
            ("displacements", "Displacements"),
            ("claims", "Route claims"),
            ("winner_cities", "Winner city control"),
            ("winner_first_routes", "Winner first route action"),
            ("first_upgrades", "First upgrades"),
            ("favour_acquisition", "Tile acquisition"),
            ("marker_acquisition", "Marker acquisition"),
            ("winner_offices", "Winner office ownership"),
            ("prestige_claims", "Extra VP claims"),
            ("route_arrivals", "Route piece arrivals"),
            ("upgrade_progression", "Upgrade progression"),
            ("displacement_players", "Actions by player"),
            ("board_players", "Board and moves by player"),
            ("final_scores_players", "Final scores by player"),
            ("winner_comparison", "Winners vs other players"),
            ("final_cities_players", "Final cities by player"),
        ),
    ),
)
_TILE_CHOICES = (
    ("DA", "Displace anywhere"),
    ("XA", "+1 action"),
    ("IT", "Income on others' Income"),
    ("DC", "Extra displaced piece"),
    ("CS", "4 pts per owned city"),
    ("AS", "7 pts per max ability"),
)


def _archive_options(archive):
    marker_options = []
    for marker, field, title in (
        ("AP", "starter_ap", "Starting Place Adjacent"),
        ("M3", "starter_m3", "Starting Move 3"),
        ("EX", "starter_ex", "Starting Swap Office"),
    ):
        routes = sorted(
            {
                (game.map_num, route)
                for game in archive.games
                for route, code in game.starter_markers or ()
                if code == marker
            }
        )
        marker_options.append(
            (
                field,
                title,
                ((None, "Any"), *((value, f"Map {value[0]}: {value[1]}") for value in routes)),
            )
        )
    return (
        *_OPTIONS,
        *marker_options,
        ("offered_tile", "Starting tile offered", ((None, "Any"), *_TILE_CHOICES)),
        (
            "purchased_tile",
            "Tile purchased",
            ((None, "Any"), ("none", "None bought"), *_TILE_CHOICES),
        ),
        (
            "recorded_controller",
            "Game source",
            (
                (None, "All"),
                ("human-only", "Human only"),
                ("mixed", "Mixed"),
                ("unknown", "Unknown"),
            ),
        ),
    )


def _draw_analysis_table(
    canvas, heading, subtitle, columns, rows, *, top=0, font_size=40, row_spacing=70
):
    """Draw a small table in the same area as the map, using the visible board scope."""
    title = pygame.font.Font(None, 56)
    font = pygame.font.Font(None, font_size)
    ink = (34, 31, 30)

    def label(text, x, y, font=font):
        canvas.blit(font.render(text, True, ink), (x, y))

    label(heading, 100, top + 80, title)
    label(subtitle, 100, top + 152)
    for heading, x in columns:
        label(heading, x, top + 240)
    for index, row in enumerate(rows):
        y = top + 310 + index * row_spacing
        for value, (_, x) in zip(row, columns, strict=True):
            label(value, x, y)


def _draw_first_upgrades(canvas, total_seats, counts):
    columns = (("Ability", 100), ("Seats", 500), ("Share", 680))
    rows = tuple(
        (ability, str(count), f"{count / total_seats:.1%}" if total_seats else "n/a")
        for ability, count in counts
    )
    _draw_analysis_table(
        canvas,
        "First completed upgrade",
        f"{total_seats} seats in the matching games",
        columns,
        rows,
    )


def _draw_favour_acquisition(canvas, matching, unknown, counts):
    columns = (
        ("Tile", 100),
        ("Offered", 570),
        ("Bought", 750),
        ("Buy %", 930),
        ("First", 1120),
        ("Winners", 1300),
    )
    labels = dict(_TILE_CHOICES)
    rows = tuple(
        (
            labels[tile],
            str(offered),
            str(bought),
            f"{bought / offered:.1%}" if offered else "n/a",
            str(first),
            str(winners),
        )
        for tile, offered, bought, first, winners in counts
    )
    _draw_analysis_table(
        canvas,
        "Favour tile acquisition",
        f"{matching - unknown} matching games with verified tile facts; {unknown} unavailable",
        columns,
        rows,
    )


def _draw_marker_acquisition(canvas, stats):
    labels = (
        ("PlaceAdjacent", "Additional trading post"),
        ("SwapOffice", "Swap office"),
        ("Move3", "Move 3"),
        ("UpgradeAbility", "Develop ability"),
        ("3Actions", "+3 actions"),
        ("4Actions", "+4 actions"),
    )
    totals = {marker: [0, 0] for marker, _ in labels}
    for _, _, marker, count, winners in stats.counts:
        totals[marker][0] += count
        totals[marker][1] += winners
    known = stats.matching_games - stats.unknown_games
    rows = tuple(
        (
            label,
            str(totals[marker][0]) if known else "n/a",
            str(totals[marker][1]) if known else "n/a",
        )
        for marker, label in labels
    )
    _draw_analysis_table(
        canvas,
        "Bonus-marker acquisition",
        f"{known} matching games with verified marker facts; {stats.unknown_games} unavailable",
        (("Marker", 100), ("Acquired", 560), ("By winners", 850)),
        rows,
    )


def _draw_prestige_claims(canvas, matching, unknown, counts):
    known = matching - unknown
    rows = tuple(
        (str(value), str(claimed) if known else "n/a", str(winners) if known else "n/a")
        for value, claimed, winners in counts
    )
    _draw_analysis_table(
        canvas,
        "Special prestige claims",
        f"{known} matching games with verified prestige facts; {unknown} unavailable",
        (("Extra VP", 100), ("Claimed games", 450), ("By winners", 850)),
        rows,
    )


def _draw_upgrade_progression(canvas, matching, unknown, counts):
    known = matching - unknown
    rows = tuple(
        (
            ability,
            str(count) if known else "n/a",
            f"{mean:.1f}" if mean is not None else "n/a",
            str(winners) if known else "n/a",
            f"{winner_mean:.1f}" if winner_mean is not None else "n/a",
        )
        for ability, count, mean, winners, winner_mean in counts
    )
    _draw_analysis_table(
        canvas,
        "Completed upgrade progression",
        f"{known} matching games with verified upgrade facts; {unknown} unavailable",
        (
            ("Ability", 100),
            ("Steps", 430),
            ("Avg turn", 610),
            ("Winner steps", 900),
            ("Winner avg turn", 1220),
        ),
        rows,
    )


def _count_label(values, matching):
    known = [value for value in values if value is not None]
    if not known:
        return "n/a"
    if matching == 1:
        return str(known[0])
    average = f"{sum(known) / len(known):.1f}"
    return f"{average} ({len(known)}/{matching})" if len(known) < matching else average


def _draw_player_marker_counts(canvas, games):
    columns = (
        ("Seat", 100),
        ("Claimed", 325),
        ("Used for effects", 550),
        ("Unused at finish", 880),
        ("Paid for tiles", 1260),
    )
    fields = ("claimed", "activated", "unused", "tile_payment")
    rows = []
    if games:
        counts_by_game = [game.player_marker_counts for game in games]
        for seat in range(games[0].player_count):
            counts = [records[seat] for records in counts_by_game]
            rows.append(
                (
                    f"Player {seat + 1}",
                    *(
                        _count_label((getattr(row, field) for row in counts), len(games))
                        for field in fields
                    ),
                )
            )
    _draw_analysis_table(
        canvas,
        "Markers by player",
        _player_count_subtitle(len(games)),
        columns,
        rows,
        top=620,
    )


def _player_count_subtitle(matching):
    if not matching:
        return "No verified games match this view."
    if matching == 1:
        return "Event counts; n/a = unverified."
    return "Average per game; n/a = unverified; partial figures show (verified/matching)."


def _draw_player_tile_purchases(canvas, games):
    matching = len(games)
    if matching == 1:
        purchases = games[0].purchased_tiles
        labels = dict(_TILE_CHOICES)
        rows = [
            (str(index), f"Player {seat}", labels[tile])
            for index, (seat, tile) in enumerate(purchases or (), 1)
        ]
        subtitle = "Exact order from the recording."
        if purchases is None:
            subtitle = "Tile purchase order is unverified."
        elif not purchases:
            subtitle = "No tiles were bought in this game."
        _draw_analysis_table(
            canvas,
            "Tile purchase order",
            subtitle,
            (("Purchase #", 100), ("Player", 420), ("Tile", 740)),
            rows,
            top=620,
        )
        return
    rows = []
    if games:
        counts_by_game = [game.player_marker_counts for game in games]
        for seat in range(games[0].player_count):
            purchases = [counts[seat].tiles_purchased for counts in counts_by_game]
            rows.append(
                (
                    f"Player {seat + 1}",
                    _count_label(
                        (len(tiles) if tiles is not None else None for tiles in purchases), matching
                    ),
                )
            )
    _draw_analysis_table(
        canvas,
        "Tiles bought by player",
        _player_count_subtitle(matching),
        (("Seat", 100), ("Tiles bought", 420)),
        rows,
        top=620,
    )


def _draw_player_action_counts(canvas, games):
    core_fields = ("income", "moves", "placements", "route_claims", "upgrades")
    matching = len(games)
    action_rows = []
    other_rows = []
    if matching:
        by_game = [(game.player_action_counts, game.displacement_counts) for game in games]
        fields = (*core_fields, "paid_actions", "turns_taken")
        for seat in range(games[0].player_count):
            actions = [rows[seat] if rows is not None else None for rows, _ in by_game]
            displacements = [rows[seat] for _, rows in by_game]
            counts = {
                field: _count_label((getattr(row, field, None) for row in actions), matching)
                for field in fields
            }
            player = f"Player {seat + 1}"
            action_rows.append((player, *(counts[field] for field in core_fields)))
            other_rows.append(
                (
                    player,
                    counts["paid_actions"],
                    counts["turns_taken"],
                    _count_label((initiated for initiated, _ in displacements), matching),
                    _count_label((received for _, received in displacements), matching),
                )
            )
    subtitle = "Event counts" if matching == 1 else "Average per matching game"
    _draw_analysis_table(
        canvas,
        "Actions by player",
        f"{subtitle}. Income and Move count paid actions only; claims and upgrades can overlap.",
        (
            ("Seat", 100),
            ("Income", 330),
            ("Moves", 570),
            ("Placements", 810),
            ("Route claims", 1060),
            ("Upgrades", 1340),
        ),
        action_rows,
    )
    _draw_analysis_table(
        canvas,
        "Turns and displacements",
        "Displacements count once; response placements do not add to the totals.",
        (
            ("Seat", 100),
            ("Paid actions", 330),
            ("Turns taken", 595),
            ("Displacements", 855),
            ("Was displaced", 1170),
        ),
        other_rows,
        top=555,
    )


def _draw_player_upgrades(canvas, games):
    matching = len(games)
    rows = []
    if games:
        by_game = [game.upgrades_by_ability for game in games]
        for seat in range(games[0].player_count):
            rows.append(
                (
                    f"Player {seat + 1}",
                    *(
                        _count_label(
                            (
                                counts[seat][ability] if counts is not None else None
                                for counts in by_game
                            ),
                            matching,
                        )
                        for ability in range(len(UPGRADE_ABILITIES))
                    ),
                )
            )
    _draw_analysis_table(
        canvas,
        "Upgrade steps by player",
        _player_count_subtitle(matching),
        (("Seat", 100), *zip(UPGRADE_ABILITIES, (330, 560, 790, 1020, 1250), strict=True)),
        rows,
        top=555,
    )


def _trigger_label(triggers, seat):
    known = [trigger for trigger in triggers if trigger is not None]
    if not known:
        return "n/a"
    if len(triggers) == 1:
        return "Yes" if known[0] == seat else "No"
    share = f"{known.count(seat) / len(known):.1%}"
    return f"{share} ({len(known)}/{len(triggers)})" if len(known) < len(triggers) else share


def _draw_player_board_stats(canvas, games):
    fields = (
        "offices_established_by_seat",
        "city_controls_acquired_by_seat",
        "final_offices_by_seat",
        "final_controlled_cities_by_seat",
        "pieces_relocated_by_seat",
        "bonus_pieces_relocated_by_seat",
    )
    matching = len(games)
    board_rows = []
    movement_rows = []
    if games:
        by_field = [[getattr(game, field) for game in games] for field in fields]
        triggers = [game.end_trigger_seat for game in games]
        for seat in range(games[0].player_count):
            player = f"Player {seat + 1}"
            counts = [
                _count_label((row[seat] if row is not None else None for row in rows), matching)
                for rows in by_field
            ]
            board_rows.append((player, *counts[:4]))
            movement_rows.append((player, *counts[4:], _trigger_label(triggers, seat + 1)))
    _draw_analysis_table(
        canvas,
        "Offices and city control by player",
        _player_count_subtitle(matching),
        (
            ("Seat", 100),
            ("Offices established", 330),
            ("Control gains", 680),
            ("Final offices", 1010),
            ("Final cities controlled", 1290),
        ),
        board_rows,
    )
    _draw_analysis_table(
        canvas,
        "Movement and game end by player",
        "Net relocations: pieces returned to their starting post do not count.",
        (
            ("Seat", 100),
            ("Pieces moved (paid)", 360),
            ("Pieces moved (bonus)", 740),
            ("Triggered game end", 1160),
        ),
        movement_rows,
        top=555,
    )


_FINAL_SCORE_COLUMNS = (
    ("In-game", "Initial Points", 486),
    ("Upgrades", "Ability Points", 672),
    ("Markers", "Bonus Marker Points", 858),
    ("Prestige", "Special Prestige Points", 1044),
    ("City control", "City Control Points", 1210),
    ("Network", "Largest Network Points", 1400),
    ("Regions", "Britannia Region Points", 1580),
)
_FINAL_TRACK_VALUES = (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    None,  # Keys multiplier already has its own display column.
    PRIVILEGE_COLORS,
)
_OUTCOME_METRICS = (
    "Final VP",
    "Largest network",
    "Cities controlled at finish",
    "Income actions",
    "Place actions",
    "Move actions (paid)",
    "Routes claimed",
    "Upgrade steps",
    "Paid actions",
    "Turns taken",
    "Net pieces moved (paid)",
    "Net pieces moved (bonus)",
    "Displacements initiated",
    "Times displaced",
    "Markers used for effects",
    "Tiles bought",
)


def _seat_fact(values, seat):
    return values[seat] if values else None


def _final_track_label(steps, ability, matching):
    if matching != 1 or _FINAL_TRACK_VALUES[ability] is None:
        return _count_label((step + 1 if step is not None else None for step in steps), matching)
    (step,) = steps
    if step is None:
        return "n/a"
    values = _FINAL_TRACK_VALUES[ability]
    value = values[step]
    if values is BANK_MAX_VALUES and value == 50:
        return "All"
    if values is ACTIONS_MAX_VALUES and values.count(value) > 1:
        return f"{value} (lvl {step + 1})"
    return str(value).title()


def _draw_final_scores_by_player(canvas, games):
    matching = len(games)
    score_rows = []
    network_rows = []
    exact = matching == 1
    if games:
        for seat in range(games[0].player_count):
            player = f"Player {seat + 1}"
            components = [
                dict(_seat_fact(game.final_score_breakdowns_by_seat, seat) or ()) for game in games
            ]
            score_rows.append(
                (
                    player,
                    _count_label((_seat_fact(game.final_scores, seat) for game in games), matching),
                    *(
                        _count_label((breakdown.get(key) for breakdown in components), matching)
                        for _, key, _ in _FINAL_SCORE_COLUMNS
                    ),
                )
            )
            tracks = [_seat_fact(game.final_ability_steps_by_seat, seat) for game in games]
            network_rows.append(
                (
                    player,
                    _count_label(
                        (_seat_fact(game.largest_network_sizes_by_seat, seat) for game in games),
                        matching,
                    ),
                    _count_label(
                        (_seat_fact(game.final_keys_by_seat, seat) for game in games), matching
                    ),
                    *(
                        _final_track_label(
                            (track[ability] if track is not None else None for track in tracks),
                            ability,
                            matching,
                        )
                        for ability in range(len(UPGRADE_ABILITIES))
                    ),
                )
            )
    _draw_analysis_table(
        canvas,
        "Final scores by player",
        _player_count_subtitle(matching),
        (("Seat", 100), ("Final VP", 304), *((title, x) for title, _, x in _FINAL_SCORE_COLUMNS)),
        score_rows,
        font_size=32,
    )
    _draw_analysis_table(
        canvas,
        "Final tracks and network by player",
        (
            "Track levels start at 1. Network points are network size times Keys multiplier."
            if exact
            else "Averages of verified track levels (1 = starting level), not colors or capacities."
        ),
        (
            ("Seat", 100),
            ("Network size", 280),
            ("Keys multiplier", 510),
            *(
                (name if exact and name != "Keys" else f"{name} level", x)
                for name, x in zip(UPGRADE_ABILITIES, (770, 970, 1140, 1320, 1510), strict=True)
            ),
        ),
        network_rows,
        top=555,
        font_size=32,
    )


def _outcome_measure_rows(game):
    for seat, (actions, displacements, markers) in enumerate(
        zip(
            game.player_action_counts,
            game.displacement_counts,
            game.player_marker_counts,
            strict=True,
        )
    ):
        yield (
            _seat_fact(game.final_scores, seat),
            _seat_fact(game.largest_network_sizes_by_seat, seat),
            _seat_fact(game.final_controlled_cities_by_seat, seat),
            actions.income,
            actions.placements,
            actions.moves,
            actions.route_claims,
            actions.upgrades,
            actions.paid_actions,
            actions.turns_taken,
            _seat_fact(game.pieces_relocated_by_seat, seat),
            _seat_fact(game.bonus_pieces_relocated_by_seat, seat),
            *displacements,
            markers.activated,
            len(markers.tiles_purchased) if markers.tiles_purchased is not None else None,
        )


def _outcome_mean_label(outcome):
    average = f"{outcome.mean:.1f}" if outcome.mean is not None else "n/a"
    return f"{average} ({outcome.count})"


def _draw_winner_comparison(canvas, comparison):
    rows = tuple(
        (
            metric,
            _outcome_mean_label(winner),
            _outcome_mean_label(other),
        )
        for metric, (winner, other) in zip(_OUTCOME_METRICS, comparison.metrics, strict=True)
    )
    _draw_analysis_table(
        canvas,
        "Winners vs other players",
        "Average per seat (verified seats in parentheses). Co-winners count as winners.",
        (
            ("Metric", 100),
            (f"Winners (seats: {comparison.winner_seats})", 810),
            (f"Other players (seats: {comparison.other_seats})", 1240),
        ),
        rows,
        row_spacing=58,
    )


def _wrap_city_labels(labels, font, width):
    lines = []
    current = ""
    for label in labels:
        combined = f"{current}, {label}" if current else label
        if current and font.size(combined)[0] > width:
            lines.append(current)
            current = label
        else:
            current = combined
    if current:
        lines.append(current)
    return lines


def _final_city_rows(board, game):
    names = {city_code(city): city.name for city in board.cities}
    rows = []
    for index in range(game.player_count):
        offices = _seat_fact(game.final_office_cities_by_seat, index)
        controls = _seat_fact(game.final_controlled_city_codes_by_seat, index)
        office_labels = (
            tuple(
                f"{name} ×{count}" if count > 1 else name
                for name, count in sorted((names.get(code, code), count) for code, count in offices)
            )
            if offices is not None
            else ("n/a",)
        )
        control_labels = (
            tuple(sorted(names.get(code, code) for code in controls))
            if controls is not None
            else ("n/a",)
        )
        rows.append(
            (f"Player {index + 1}", office_labels or ("None",), control_labels or ("None",))
        )
    return rows


def _draw_final_cities(canvas, board, games):
    font = pygame.font.Font(None, 29)
    title = pygame.font.Font(None, 56)
    ink = (34, 31, 30)

    def text(label, x, y, style=font):
        canvas.blit(style.render(label, True, ink), (x, y))

    text("Final cities by player", 100, 80, title)
    if len(games) != 1:
        text("City names are shown for one matching recording.", 100, 152)
        text("For totals or averages, choose Board and moves by player.", 100, 184)
        return
    text(
        "Office counts are shown where a player has more than one in a city. n/a = unverified.",
        100,
        152,
    )
    text("Seat", 100, 204)
    text("Cities with offices", 300, 204)
    text("Cities controlled", 1100, 204)
    y = 245
    for seat, offices, controls in _final_city_rows(board, games[0]):
        left = _wrap_city_labels(offices, font, 780)
        right = _wrap_city_labels(controls, font, 630)
        text(seat, 100, y)
        for x, lines in ((300, left), (1100, right)):
            for line, label in enumerate(lines):
                text(label, x, y + line * 28)
        y += max(len(left), len(right)) * 28 + 14


def render_heat_board(archive, scope, *, view_map, view_seats, metric="displacements"):
    """Draw one board; 'all' in the shared scope never mixes route layouts."""
    board_filter = replace(
        scope,
        map_num=scope.map_num if scope.map_num is not None else view_map,
        player_count=scope.player_count if scope.player_count is not None else view_seats,
    )
    game = create_headless_game(board_filter.map_num, board_filter.player_count, seed=0)
    board = game.selected_map
    display = ScaledDisplay(
        (board.map_width + _SIDEBAR_WIDTH, board.map_height + _FOOTER_HEIGHT),
        "Hansa | Game Analysis",
    )
    canvas = display.canvas
    canvas.fill(TAN)
    if metric not in (
        "displacement_players",
        "board_players",
        "final_scores_players",
        "winner_comparison",
        "final_cities_players",
        "first_upgrades",
        "favour_acquisition",
        "marker_acquisition",
        "prestige_claims",
        "upgrade_progression",
    ):
        draw_upgrades(canvas, board)
        draw_cities_and_offices(canvas, board.cities)
        draw_routes(canvas, board.routes)

    unknown = 0
    if metric == "displacement_players":
        games = [game for game in archive.games if board_filter.matches(game)]
        matching = len(games)
        _draw_player_action_counts(canvas, games)
        rates = ()
        summary = (
            "n/a = not verified; (verified/matching) follows averages based on partial coverage."
        )
    elif metric == "first_upgrades":
        matching, total_seats, counts = archive.first_upgrade_counts(board_filter)
        _draw_first_upgrades(canvas, total_seats, counts)
        rates = ()
        summary = "One first upgrade per seat; no upgrade and unknown are counted separately."
    elif metric == "favour_acquisition":
        matching, unknown, counts = archive.favour_acquisition_counts(board_filter)
        _draw_favour_acquisition(canvas, matching, unknown, counts)
        _draw_player_tile_purchases(
            canvas, [game for game in archive.games if board_filter.matches(game)]
        )
        rates = ()
        summary = (
            "Buy %: offered games. First: first tile bought. Winners: bought by official winners."
        )
    elif metric == "marker_acquisition":
        stats = archive.marker_acquisition_counts(board_filter)
        matching, unknown = stats.matching_games, stats.unknown_games
        _draw_marker_acquisition(canvas, stats)
        _draw_player_marker_counts(
            canvas, [game for game in archive.games if board_filter.matches(game)]
        )
        rates = ()
        summary = (
            f"{stats.total_events} acquired; {stats.winner_events} by official winners. "
            "Replacement draws and permanent effects excluded."
        )
        if matching == unknown:
            summary = "Verified marker acquisition facts are unavailable for this view."
    elif metric == "prestige_claims":
        matching, unknown, counts = archive.prestige_claim_counts(board_filter)
        _draw_prestige_claims(canvas, matching, unknown, counts)
        rates = ()
        summary = "Special prestige only; ordinary route and city-control points excluded."
    elif metric == "upgrade_progression":
        matching, unknown, counts = archive.upgrade_progression_counts(board_filter)
        _draw_upgrade_progression(canvas, matching, unknown, counts)
        _draw_player_upgrades(
            canvas, [game for game in archive.games if board_filter.matches(game)]
        )
        rates = ()
        summary = "Average numbered turn (all seats); marker/automatic upgrades included."
    elif metric == "board_players":
        games = [game for game in archive.games if board_filter.matches(game)]
        matching = len(games)
        _draw_player_board_stats(canvas, games)
        rates = ()
        summary = (
            "Control gains include taking or regaining control; game end uses the verified trigger."
        )
    elif metric == "final_scores_players":
        games = [game for game in archive.games if board_filter.matches(game)]
        matching = len(games)
        _draw_final_scores_by_player(canvas, games)
        rates = ()
        summary = "Recorded final points. Component averages use verified values separately."
    elif metric == "winner_comparison":
        comparison = archive.compare_player_outcomes(
            board_filter, _outcome_measure_rows, metric_count=len(_OUTCOME_METRICS)
        )
        matching, unknown = comparison.matching_games, comparison.unknown_winner_games
        _draw_winner_comparison(canvas, comparison)
        rates = ()
        summary = f"{unknown} matching games have unverified winners. n/a = no verified values."
    elif metric == "final_cities_players":
        games = [game for game in archive.games if board_filter.matches(game)]
        matching = len(games)
        _draw_final_cities(canvas, board, games)
        rates = ()
        summary = "Offices in a city and control of that city are separate."
    elif metric in ("winner_cities", "winner_offices"):
        if metric == "winner_offices":
            matching, unknown, rates = archive.winner_office_rates(board_filter)
            summary = "Share of games with a winner-owned office in each city (not city control)."
            if matching == unknown:
                summary = "Verified office ownership facts are unavailable for this view."
            elif not rates:
                summary = "No winner-owned offices in the verified office records."
        else:
            matching, rates = archive.winner_city_rates(board_filter)
            summary = "Each city shows the share of matching games where a winner controlled it."
            if not rates:
                summary = "No cities were controlled by winners in the matching games."
        city_rates = {code: rate for _, code, rate in rates}
        for city in board.cities:
            rate = city_rates.get(city_code(city), 0)
            if rate:
                bounds = pygame.Rect(city.x_pos, city.y_pos, city.width, city.height)
                pygame.draw.rect(canvas, _HEAT_COLOR, bounds.inflate(8, 8), 2 + round(7 * rate))
    else:
        if metric == "winner_first_routes":
            events = "winner first route actions"
            heat = archive.winner_first_route_activity(board_filter)
        elif metric == "route_arrivals":
            events = "route piece arrivals"
            unknown, heat = archive.route_arrival_activity(board_filter)
        else:
            claims = metric == "claims"
            events = "route claims" if claims else "displacements"
            heat = archive.route_activity(board_filter, claims=claims)
        matching, rates = heat.matching_games, heat.rates
        routes, _ = board_addresses(game)
        for _, route, share in rates:
            for post in board.routes[routes[route]].posts:
                pygame.draw.circle(canvas, _HEAT_COLOR, post.pos, 18 + round(12 * share), 4)
        summary = (
            f"Ring size shows each route’s share of all {events} on this board."
            if rates
            else f"No {events} in the matching games."
        )
        if metric == "winner_first_routes" and rates:
            summary = "Ring share: first ordinary placement or displacement by each winner."
        elif metric == "route_arrivals":
            summary = "Ring share of actual piece arrivals, including moves and forced placements."
            if matching == unknown:
                summary = "Verified route arrival facts are unavailable for this view."
            elif not rates:
                summary = "No route piece arrivals in the matching games with verified facts."
    count_text = f"{matching} of {len(archive.games)} verified games match this view"
    if metric not in (
        "winner_cities",
        "winner_offices",
        "displacement_players",
        "board_players",
        "final_scores_players",
        "winner_comparison",
        "final_cities_players",
        "first_upgrades",
        "favour_acquisition",
        "marker_acquisition",
        "prestige_claims",
        "upgrade_progression",
    ):
        count_text += f"; {heat.total_events} {events}"
    if metric == "winner_offices" and unknown:
        count_text += f"; {unknown} office records unavailable"
    elif metric == "route_arrivals" and unknown:
        count_text += f"; {unknown} route records unavailable"
    count_text += "."
    if matching - unknown == 1:
        count_text += " One-game sample; descriptive only."
    if not matching:
        summary = "No verified games match this view."

    footer = pygame.Rect(0, board.map_height, board.map_width, _FOOTER_HEIGHT)
    pygame.draw.rect(canvas, (34, 31, 30), footer)
    font = pygame.font.Font(None, 29)
    average = archive.average_final_score(board_filter)
    score = f"{average:.1f} points per player" if average is not None else "not available"
    lines = (
        f"Board: map {board_filter.map_num}, {board_filter.player_count} players.",
        count_text,
        f"Average final score: {score}.",
        summary,
        f"Skipped in full scan: {archive.excluded} other exclusions; "
        f"{archive.unfinished} unfinished; {archive.duplicates} duplicates.",
    )
    if rates:
        ranked = sorted(rates, key=lambda item: (-item[2], item[1]))[:3]
        lines += (
            "Highest shares: " + ", ".join(f"{route} {share:.1%}" for _, route, share in ranked),
        )
    for index, line in enumerate(lines):
        canvas.blit(font.render(line, True, (255, 255, 255)), (12, footer.y + 12 + 29 * index))
    return display


def _draw_controls(display, scope, view, opened, archive, options=None):
    canvas = display.canvas
    width, height = canvas.get_size()
    panel = pygame.Rect(width - _SIDEBAR_WIDTH, 0, _SIDEBAR_WIDTH, height)
    canvas.fill((47, 44, 39), panel)
    font = pygame.font.Font(None, 26)
    labels = []
    choices = []

    def label(text, x, y):
        canvas.blit(font.render(text, True, (255, 255, 255)), (x, y))

    if options is None:
        options = _archive_options(archive)
    for index, (field, title, values) in enumerate(options):
        y = 20 + index * 68
        value = view[field] if field in view else getattr(scope, field)
        filter_field = _VIEW_FILTERS.get(field)
        override = getattr(scope, filter_field) if filter_field else None
        label(title, panel.x + 15, y)
        rect = pygame.Rect(panel.x + 15, y + 24, panel.width - 30, 30)
        if override is not None:
            canvas.fill((62, 58, 53), rect)
            selected = next(text for option, text in values if option == override)
            label(f"{selected} (filtered)", rect.x + 8, rect.y + 4)
            continue
        canvas.fill((82, 77, 69), rect)
        selected = next(text for option, text in values if option == value)
        label(selected + "  ▾", rect.x + 8, rect.y + 4)
        labels.append((rect, field))
        if opened == field:
            for offset, (option, text) in enumerate(values, 1):
                choices.append((rect.move(0, offset * rect.height), field, option, text))
    notice_y = 20 + len(options) * 68 + 10
    label("Mission Cards: not verified", panel.x + 15, notice_y)
    label("Promo markers: not verified", panel.x + 15, notice_y + 29)
    for rect, _, _, text in choices:
        canvas.fill((103, 94, 78), rect)
        pygame.draw.rect(canvas, (170, 151, 120), rect, width=1)
        label(text, rect.x + 8, rect.y + 4)
    return labels, choices


def play_view(archive, scope, *, view_map, view_seats, metric="displacements"):
    view = {"view_map": view_map, "view_seats": view_seats, "metric": metric}
    display = render_heat_board(archive, scope, **view)
    opened = None
    options = _archive_options(archive)
    while True:
        labels, choices = _draw_controls(display, scope, view, opened, archive, options)
        display.present()
        event = pygame.event.wait()
        if _closing(event):
            return
        if event.type == pygame.VIDEORESIZE:
            display.resize(event.size)
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            point = display.to_logical(event.pos)
            choice = next((item for item in choices if item[0].collidepoint(point)), None)
            if choice is not None:
                _, field, option, _ = choice
                if field in view:
                    view[field] = option
                else:
                    scope = replace(scope, **{field: option})
                    if (
                        field in ("starter_ap", "starter_m3", "starter_ex")
                        and option is not None
                        and scope.map_num is None
                    ):
                        view["view_map"] = option[0]
                size = display.window.get_size()
                display = render_heat_board(archive, scope, **view)
                display.resize(size)
                opened = None
            else:
                field = next((key for rect, key in labels if rect.collidepoint(point)), None)
                opened = field if field != opened else None


def show_archive_error(message):
    display = ScaledDisplay((700, 220), "Hansa | Game Analysis")
    _paint_status(
        display,
        ["Could not open this HTN archive.", *wrap(message, 65)[:4], "Close this window to retry."],
        font_size=27,
    )
    while True:
        event = pygame.event.wait()
        if _closing(event):
            return
        if event.type == pygame.VIDEORESIZE:
            display.resize(event.size)
            display.present()


def _closing(event):
    return event.type == pygame.QUIT or (
        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
    )


def _paint_status(display, lines, buttons=(), *, font_size=28):
    canvas = display.canvas
    canvas.fill((47, 44, 39))
    font = pygame.font.Font(None, font_size)
    for index, text in enumerate(lines):
        canvas.blit(font.render(text, True, (255, 255, 255)), (18, 16 + 31 * index))
    for rect, text in buttons:
        canvas.fill((85, 76, 62), rect)
        canvas.blit(font.render(text, True, (255, 255, 255)), (rect.x + 12, rect.y + 8))
    display.present()


def choose_scan_size(*, played_archive=False):
    display = ScaledDisplay((620, 165), "Hansa | Choose scan size")
    standard = pygame.Rect(18, 95, 278, 38)
    extended = pygame.Rect(314, 95, 284, 38)
    buttons = (
        (standard, f"Standard (up to {MAX_FILES} HTN)"),
        (extended, f"Extended (up to {MAX_EXTENDED_FILES} HTN)"),
    )
    scope = (
        "Scan the saved-game map and player folders."
        if played_archive
        else "Scan the selected HTN folder."
    )
    while True:
        _paint_status(display, (scope, "Extended scanning may take longer."), buttons)
        event = pygame.event.wait()
        if _closing(event):
            return None
        if event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            return False
        if event.type == pygame.VIDEORESIZE:
            display.resize(event.size)
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            point = display.to_logical(event.pos)
            if standard.collidepoint(point):
                return False
            if extended.collidepoint(point):
                return True


def scan_folder(folder, *, extended, played_archive=False, single_recording=False):
    display = ScaledDisplay((620, 165), "Hansa | Reading HTN archive")
    cancel_rect = pygame.Rect(18, 95, 152, 38)
    cancelled = Event()
    updates = SimpleQueue()

    def worker():
        try:
            archive = read_game_archive(
                folder,
                extended=extended,
                played_archive=played_archive,
                progress=lambda attempted, total: updates.put(("progress", (attempted, total))),
                cancelled=cancelled.is_set,
                **({"single_recording": True} if single_recording else {}),
            )
            updates.put(("complete", archive))
        except Exception as error:
            updates.put(("error", error))

    job = Thread(target=worker)
    job.start()
    message = (
        "Checking the selected recording…" if single_recording else "Checking the selected folder…"
    )
    try:
        while True:
            buttons = () if cancelled.is_set() else ((cancel_rect, "Cancel scan"),)
            _paint_status(display, (message, "Results appear only after the entire scan."), buttons)
            # Handle pending close/clicks before displaying a just-finished result.
            first = pygame.event.wait(50)
            for event in (first, *pygame.event.get()):
                if _closing(event) or (
                    event.type == pygame.MOUSEBUTTONUP
                    and event.button == 1
                    and cancel_rect.collidepoint(display.to_logical(event.pos))
                ):
                    cancelled.set()
                    message = "Stopping after the current file…"
                elif event.type == pygame.VIDEORESIZE:
                    display.resize(event.size)
            while True:
                try:
                    kind, value = updates.get_nowait()
                except Empty:
                    break
                if kind == "progress":
                    if not cancelled.is_set():
                        attempted, total = value
                        message = f"Checked {attempted} of {total} HTN files…"
                    continue
                if cancelled.is_set() or isinstance(value, ArchiveScanCancelled):
                    return None
                if kind == "error":
                    raise value
                return value
    finally:
        cancelled.set()
        job.join()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help=f"HTN folder (up to {MAX_FILES} files) or selected recording"
    )
    parser.add_argument("--map", type=int, choices=(1, 2, 3), dest="map_num")
    parser.add_argument("--players", type=int, choices=(3, 4, 5))
    parser.add_argument("--view-map", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--view-players", type=int, choices=(3, 4, 5), default=3)
    scan = parser.add_mutually_exclusive_group()
    scan.add_argument(
        "--extended", action="store_true", help=f"Allow up to {MAX_EXTENDED_FILES} HTN files"
    )
    scan.add_argument("--choose-scan", action="store_true", help=argparse.SUPPRESS)
    scan.add_argument("--single-recording", action="store_true", help="Open one completed HTN file")
    args = parser.parse_args(argv)
    scope = GameFilter(map_num=args.map_num, player_count=args.players)
    view = {"view_map": args.view_map, "view_seats": args.view_players}
    pygame.init()
    try:
        try:
            if args.single_recording:
                archive = scan_folder(args.archive, extended=False, single_recording=True)
                if archive is None:
                    return
                if not archive.games:
                    if archive.unfinished:
                        raise ValueError("The selected recording is not a completed game.")
                    raise ValueError("The selected recording could not be verified.")
                (game,) = archive.games
                view.update(
                    view_map=game.map_num,
                    view_seats=game.player_count,
                    metric="final_cities_players",
                )
            else:
                if args.archive.is_symlink() or not args.archive.is_dir():
                    raise ValueError("Choose an existing HTN folder, not a symbolic link.")
                played_archive = args.choose_scan and args.archive.name == "played_games"
                extended = args.extended
                if args.choose_scan:
                    extended = choose_scan_size(played_archive=played_archive)
                if extended is None:
                    return
                archive = scan_folder(
                    args.archive, extended=extended, played_archive=played_archive
                )
                if archive is None:
                    return
        except (OSError, ValueError) as error:
            show_archive_error(str(error))
            return
        play_view(archive, scope, **view)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
