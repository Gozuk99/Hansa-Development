"""Collect public game facts from a bounded folder of verified completed HTN."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from stat import FILE_ATTRIBUTE_REPARSE_POINT, S_ISDIR, S_ISREG

from notation.htn import HTNError, parse
from notation.replay import replay
from notation.setup import city_code

MAX_FILES = 30
MAX_EXTENDED_FILES = 120
MAX_ENTRIES = 1000
MAX_BYTES = 256 * 1024


@dataclass(frozen=True)
class CompletedGame:
    map_num: int
    player_count: int
    tiles: bool
    displacements_by_seat: tuple[tuple[int, str, int], ...]  # HTN seat, route, count.
    claims_by_seat: tuple[tuple[int, str, int], ...] = ()
    winner_cities: tuple[str, ...] = ()
    final_scores: tuple[int, ...] = ()  # Ordered by HTN seat (seat 1 first).
    winner_seats: tuple[int, ...] = ()
    ending_seat: int | None = None


@dataclass(frozen=True)
class GameFilter:
    map_num: int | None = None
    player_count: int | None = None
    tiles: bool | None = None

    def __post_init__(self):
        if self.map_num is not None and (
            type(self.map_num) is not int or not 1 <= self.map_num <= 3
        ):
            raise ValueError("Choose an HTN map from 1 to 3.")
        if self.player_count is not None and (
            type(self.player_count) is not int or not 3 <= self.player_count <= 5
        ):
            raise ValueError("Choose 3, 4, or 5 players.")
        if self.tiles is not None and type(self.tiles) is not bool:
            raise ValueError("Use on or off for the tiles filter.")

    def matches(self, game):
        return (
            (self.map_num is None or self.map_num == game.map_num)
            and (self.player_count is None or self.player_count == game.player_count)
            and (self.tiles is None or self.tiles == game.tiles)
        )


@dataclass(frozen=True)
class RouteActivity:
    matching_games: int
    total_events: int
    counts: tuple[tuple[int, str, int], ...]  # Map, route, event count.

    @property
    def rates(self):
        """Each route's share of the selected events on its own map."""
        totals = Counter()
        for map_num, _, count in self.counts:
            totals[map_num] += count
        return tuple(
            (map_num, route, count / totals[map_num]) for map_num, route, count in self.counts
        )


@dataclass(frozen=True)
class GameArchive:
    games: tuple[CompletedGame, ...]
    unfinished: int
    excluded: int
    duplicates: int

    def route_displacements(self, query: GameFilter) -> RouteActivity:
        return self.route_activity(query)

    def route_activity(self, query: GameFilter, *, claims=False) -> RouteActivity:
        matching = 0
        counts = Counter()
        for game in self.games:
            if not query.matches(game):
                continue
            matching += 1
            events = game.claims_by_seat if claims else game.displacements_by_seat
            for _, route, count in events:
                counts[game.map_num, route] += count
        return RouteActivity(
            matching,
            sum(counts.values()),
            tuple((map_num, route, count) for (map_num, route), count in sorted(counts.items())),
        )

    def average_final_score(self, query: GameFilter):
        """Return the mean per player across matching completed games."""
        total = seats = 0
        for game in self.games:
            if query.matches(game):
                total += sum(game.final_scores)
                seats += len(game.final_scores)
        return total / seats if seats else None

    def winner_city_rates(self, query: GameFilter):
        """Return matching games and city control rates, with a denominator per map."""
        games_by_map = Counter()
        city_counts = Counter()
        for game in self.games:
            if query.matches(game):
                games_by_map[game.map_num] += 1
                for city in game.winner_cities:
                    city_counts[game.map_num, city] += 1
        return games_by_map.total(), tuple(
            (map_num, city, count / games_by_map[map_num])
            for (map_num, city), count in sorted(city_counts.items())
        )


def _completed_facts(record, result):
    game = result.game
    displacements = Counter()
    claims = Counter()
    for turn in record.turns:
        for item in turn.items:
            parts = item.text.split()
            if parts[0] in ("Dt", "Dm"):
                displacements[turn.seat, parts[1].partition(".")[0]] += 1
            elif parts[0] == "C":
                claims[turn.seat, parts[1]] += 1
    winners = game.end_the_game()
    return CompletedGame(
        game.map_num,
        len(game.players),
        "EF" in record.headers["Modules"].split("+"),
        tuple((seat, route, count) for (seat, route), count in sorted(displacements.items())),
        tuple((seat, route, count) for (seat, route), count in sorted(claims.items())),
        tuple(
            sorted(
                city_code(city)
                for city in game.selected_map.cities
                if city.determine_controller() in winners
            )
        ),
        ending_seat=record.turns[-1].seat,
        final_scores=tuple(
            score
            for _, score in sorted(
                (result.seat(index), player.final_score)
                for index, player in enumerate(game.players)
            )
        ),
        winner_seats=tuple(
            result.seat(index) for index, player in enumerate(game.players) if player in winners
        ),
    )


def _replay_key(record):
    # Match notation.setup's optional defaults. Retain all other headers rather
    # than guessing whether a distinguishing tag identifies a separate game.
    headers = {"Ruleset": "HTBB-1", "StartSeat": "1", **record.headers}
    # Marker assignments are keyed by route, not by their order in the header.
    headers["Markers"] = " ".join(sorted(headers["Markers"].split()))
    if "Favours" in headers:
        headers["Favours"] = " ".join(headers["Favours"].split())
    return (
        tuple(sorted(headers.items())),
        tuple(
            (turn.number, turn.seat, tuple(item.text for item in turn.items))
            for turn in record.turns
        ),
    )


class ArchiveScanCancelled(Exception):
    """The caller cancelled before a complete archive could be returned."""


def _unlinked_path(path, expected_mode):
    details = path.lstat()
    return expected_mode(details.st_mode) and not (
        getattr(details, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT
    )


def _archive_entries(folder, *, played_archive, check_cancelled):
    inspected = 0

    def entries(directory):
        nonlocal inspected
        for path in directory.iterdir():
            check_cancelled()
            inspected += 1
            if inspected > MAX_ENTRIES:
                raise ValueError(f"Choose a smaller folder with at most {MAX_ENTRIES} entries.")
            yield path

    if not played_archive:
        yield from entries(folder)
        return
    if folder.name != "played_games" or not _unlinked_path(folder, S_ISDIR):
        raise ValueError("Choose the played_games folder, not a link.")

    for map_folder in entries(folder):
        if map_folder.name not in {"map1", "map2", "map3"} or not _unlinked_path(
            map_folder, S_ISDIR
        ):
            continue
        for seat_folder in entries(map_folder):
            if seat_folder.name not in {"3p", "4p", "5p"} or not _unlinked_path(
                seat_folder, S_ISDIR
            ):
                continue
            yield from entries(seat_folder)


def read_game_archive(
    folder, *, extended=False, progress=None, cancelled=None, played_archive=False
) -> GameArchive:
    """Return one verified snapshot, or raise without returning a partial result.

    Played archive mode visits only played_games/map1..3/3p..5p. Progress
    receives (attempted_files, total_files), including excluded and duplicate files.
    Cancellation is checked around each replay, not within a single file.
    """

    def check_cancelled():
        if cancelled is not None and cancelled():
            raise ArchiveScanCancelled("HTN archive scan cancelled.")

    def report(attempted):
        check_cancelled()
        if progress is not None:
            progress(attempted, len(files))
        check_cancelled()

    check_cancelled()
    limit = MAX_EXTENDED_FILES if extended else MAX_FILES
    files = []
    # Refuse oversized folders rather than present a sample as a full-folder result.
    for path in _archive_entries(
        Path(folder), played_archive=played_archive, check_cancelled=check_cancelled
    ):
        if path.suffix.lower() == ".htn":
            files.append(path)
            if len(files) > limit:
                raise ValueError(f"Choose a smaller folder with at most {limit} HTN files.")

    games = []
    unfinished = excluded = duplicates = 0
    seen = set()
    for attempted, path in enumerate(sorted(files)):
        report(attempted)
        try:
            if played_archive:
                readable = _unlinked_path(path, S_ISREG)
            else:
                readable = not path.is_symlink() and path.is_file()
            if not readable:
                excluded += 1
                continue
            with path.open("rb") as source:
                data = source.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                excluded += 1
                continue
            record = parse(data.decode("utf-8-sig"))
            # A valid game and an unsupported lookalike are not interchangeable.
            if record.profile is not None:
                raise HTNError("Experimental replay profiles are not yet supported in analysis")
            result = replay(record)
            key = _replay_key(record)
        except (OSError, UnicodeError, HTNError):
            excluded += 1
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        if not result.game.game_end:
            unfinished += 1
            continue
        games.append(_completed_facts(record, result))
    report(len(files))
    return GameArchive(tuple(games), unfinished, excluded, duplicates)
