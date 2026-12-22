"""Collect public game facts from a bounded folder of verified completed HTN."""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from stat import FILE_ATTRIBUTE_REPARSE_POINT, S_ISDIR, S_ISREG

from game.action_schema import PRESTIGE_VALUES
from map_data.constants import BANK_MAX_VALUES, BOOK_OF_KNOWLEDGE_MAX_VALUES, PRIVILEGE_COLORS
from notation.htn import HTNError, parse
from notation.played_archive import (
    MAX_PROVENANCE_BYTES,
    canonical_played_archive_parent,
    read_played_archive,
)
from notation.replay import replay
from notation.setup import TILES, city_code

MAX_FILES = 30
MAX_EXTENDED_FILES = 120
MAX_ENTRIES = 1000
MAX_BYTES = 256 * 1024
UPGRADE_ABILITIES = ("Actions", "Bank", "Book", "Keys", "Privilege")
FIRST_UPGRADE_LABELS = (*UPGRADE_ABILITIES, "No upgrade", "Unknown")


@dataclass(frozen=True)
class PlayerActionCounts:
    """One player's recorded action counts; None means unverified."""

    income: int | None = None
    moves: int | None = None
    placements: int | None = None
    route_claims: int | None = None
    upgrades: int | None = None
    paid_actions: int | None = None
    turns_taken: int | None = None


@dataclass(frozen=True)
class PlayerMarkerCounts:
    """One player's ordinary marker and Favour facts; None means unavailable."""

    claimed: int | None
    activated: int | None
    unused: int | None
    tile_payment: int | None
    tiles_purchased: tuple[str, ...] | None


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
    winner_first_routes: tuple[tuple[int, str, int], ...] = ()
    starter_markers: tuple[tuple[str, str], ...] | None = None  # Route, marker code.
    offered_tiles: tuple[str, ...] | None = None
    purchased_tiles: tuple[tuple[int, str], ...] | None = None  # HTN seat, tile code.
    # HTN seat order: None in tuple means no upgrade; None for tuple means unavailable.
    first_upgrades: tuple[str | None, ...] | None = None
    # HTN seat, turn, route, acquired marker type; None means unavailable.
    marker_acquisitions: tuple[tuple[int, int, str, str], ...] | None = None
    winner_office_cities: tuple[str, ...] | None = None
    # HTN seat, turn, route, special prestige VP; None means unavailable.
    prestige_claims: tuple[tuple[int, int, str, int], ...] | None = None
    # Turn, acting HTN seat, canonical post address, owning HTN seat.
    route_arrivals: tuple[tuple[int, int, str, int], ...] | None = None
    # HTN seat, turn, replay item number, ability, completed track step.
    upgrade_steps: tuple[tuple[int, int, int, str, int], ...] | None = None
    displacements_received_by_seat: tuple[int, ...] | None = None
    recorded_actions_by_seat: tuple[PlayerActionCounts, ...] | None = None
    # Locally recorded HTN seats, or None when unavailable or conflicting.
    human_seats: tuple[int, ...] | None = None
    # One (activated, unused) pair per HTN seat; None means unavailable.
    marker_uses_by_seat: tuple[tuple[int | None, int], ...] | None = None
    pieces_relocated_by_seat: tuple[int, ...] | None = None
    bonus_pieces_relocated_by_seat: tuple[int, ...] | None = None
    offices_established_by_seat: tuple[int, ...] | None = None
    city_controls_acquired_by_seat: tuple[int, ...] | None = None
    final_offices_by_seat: tuple[int, ...] | None = None
    final_controlled_cities_by_seat: tuple[int, ...] | None = None
    end_trigger_seat: int | None = None
    final_score_breakdowns_by_seat: tuple[tuple[tuple[str, int], ...], ...] | None = None
    largest_network_sizes_by_seat: tuple[int | None, ...] | None = None
    final_keys_by_seat: tuple[int, ...] | None = None
    # Zero-based final track positions, in UPGRADE_ABILITIES order per HTN seat.
    final_ability_steps_by_seat: tuple[tuple[int, ...], ...] | None = None
    # City code and office count; a city can have multiple offices for a seat.
    final_office_cities_by_seat: tuple[tuple[tuple[str, int], ...], ...] | None = None
    final_controlled_city_codes_by_seat: tuple[tuple[str, ...], ...] | None = None

    @property
    def player_marker_counts(self):
        """Separate marker activations from Favour payment and preserve purchase order."""
        claimed = Counter(event[0] for event in self.marker_acquisitions or ())
        purchases = {}
        for seat, code in self.purchased_tiles or ():
            purchases.setdefault(seat, []).append(code)
        rows = []
        for seat in range(1, self.player_count + 1):
            activated, unused = (
                self.marker_uses_by_seat[seat - 1]
                if self.marker_uses_by_seat is not None
                else (None, None)
            )
            tiles = tuple(purchases.get(seat, ())) if self.purchased_tiles is not None else None
            rows.append(
                PlayerMarkerCounts(
                    claimed=claimed[seat] if self.marker_acquisitions is not None else None,
                    activated=activated,
                    unused=unused,
                    tile_payment=2 * len(tiles) if tiles is not None else None,
                    tiles_purchased=tiles,
                )
            )
        return tuple(rows)

    @property
    def recorded_controller(self):
        if self.human_seats is None:
            return "unknown"
        return "human-only" if len(self.human_seats) == self.player_count else "mixed"

    @property
    def upgrades_by_ability(self):
        """Count verified track advances by HTN seat and UPGRADE_ABILITIES order."""
        if self.upgrade_steps is None:
            return None
        counts = Counter((seat, ability) for seat, _, _, ability, _ in self.upgrade_steps)
        return tuple(
            tuple(counts[seat, ability] for ability in UPGRADE_ABILITIES)
            for seat in range(1, self.player_count + 1)
        )

    @property
    def player_action_counts(self):
        """One verified summary row per HTN seat, with independent missing facts."""
        claims = Counter()
        for seat, _, count in self.claims_by_seat:
            claims[seat] += count
        upgrades = self.upgrades_by_ability
        recorded = self.recorded_actions_by_seat
        return tuple(
            replace(
                recorded[seat - 1] if recorded is not None else PlayerActionCounts(),
                route_claims=claims[seat] if recorded is not None or self.claims_by_seat else None,
                upgrades=sum(upgrades[seat - 1]) if upgrades is not None else None,
            )
            for seat in range(1, self.player_count + 1)
        )

    @property
    def displacement_counts(self):
        """One (initiated, received) pair per HTN seat; None means unverified."""
        initiated = Counter()
        for seat, _, count in self.displacements_by_seat:
            initiated[seat] += count
        received = self.displacements_received_by_seat
        return tuple(
            (initiated[seat], None if received is None else received[seat - 1])
            for seat in range(1, self.player_count + 1)
        )


@dataclass(frozen=True)
class GameFilter:
    map_num: int | None = None
    player_count: int | None = None
    tiles: bool | None = None
    starter_ap: tuple[int, str] | None = None
    starter_m3: tuple[int, str] | None = None
    starter_ex: tuple[int, str] | None = None
    offered_tile: str | None = None
    purchased_tile: str | None = None
    recorded_controller: str | None = None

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
        for assignment in (self.starter_ap, self.starter_m3, self.starter_ex):
            if assignment is not None and (
                not isinstance(assignment, tuple)
                or len(assignment) != 2
                or type(assignment[0]) is not int
                or assignment[0] not in (1, 2, 3)
                or not isinstance(assignment[1], str)
                or not assignment[1]
            ):
                raise ValueError("Choose a map and recorded starting marker route.")
        if self.offered_tile is not None and (
            type(self.offered_tile) is not str or self.offered_tile not in TILES
        ):
            raise ValueError("Choose a recorded starting tile.")
        if self.purchased_tile is not None and (
            type(self.purchased_tile) is not str or self.purchased_tile not in (*TILES, "none")
        ):
            raise ValueError("Choose a purchased tile or none.")
        if self.recorded_controller not in (None, "human-only", "mixed", "unknown"):
            raise ValueError("Choose a recorded controller group.")

    def matches(self, game):
        return (
            (self.map_num is None or self.map_num == game.map_num)
            and (self.player_count is None or self.player_count == game.player_count)
            and (self.tiles is None or self.tiles == game.tiles)
            and (
                self.recorded_controller is None
                or self.recorded_controller == game.recorded_controller
            )
            and all(
                assignment is None
                or (
                    game.starter_markers is not None
                    and assignment[0] == game.map_num
                    and (assignment[1], marker) in game.starter_markers
                )
                for assignment, marker in (
                    (self.starter_ap, "AP"),
                    (self.starter_m3, "M3"),
                    (self.starter_ex, "EX"),
                )
            )
            and (
                self.offered_tile is None
                or (game.offered_tiles is not None and self.offered_tile in game.offered_tiles)
            )
            and (
                self.purchased_tile is None
                or (
                    game.purchased_tiles is not None
                    and (
                        game.tiles and not game.purchased_tiles
                        if self.purchased_tile == "none"
                        else any(code == self.purchased_tile for _, code in game.purchased_tiles)
                    )
                )
            )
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
class MarkerAcquisitionStats:
    matching_games: int
    unknown_games: int
    total_events: int
    winner_events: int
    counts: tuple[tuple[int, str, str, int, int], ...]  # Map, route, marker, total, winner.


@dataclass(frozen=True)
class OutcomeMean:
    mean: float | None
    count: int


@dataclass(frozen=True)
class OutcomeComparison:
    matching_games: int
    unknown_winner_games: int
    winner_seats: int
    other_seats: int
    metrics: tuple[tuple[OutcomeMean, OutcomeMean], ...]  # Winners, others.


@dataclass(frozen=True)
class GameArchive:
    games: tuple[CompletedGame, ...]
    unfinished: int
    excluded: int
    duplicates: int

    def compare_player_outcomes(self, query: GameFilter, measure_rows, *, metric_count: int):
        """Average each known numeric metric over matching player-games by official result."""
        matching = unknown = 0
        sizes = [0, 0]
        totals = [[0] * metric_count for _ in sizes]
        counts = [[0] * metric_count for _ in sizes]
        for game in self.games:
            if not query.matches(game):
                continue
            matching += 1
            if not game.winner_seats:
                unknown += 1
                continue
            for seat, row in zip(range(1, game.player_count + 1), measure_rows(game), strict=True):
                group = 0 if seat in game.winner_seats else 1
                sizes[group] += 1
                for metric, value in zip(range(metric_count), row, strict=True):
                    if value is not None:
                        totals[group][metric] += value
                        counts[group][metric] += 1

        def summarize(group, metric):
            count = counts[group][metric]
            return OutcomeMean(totals[group][metric] / count if count else None, count)

        return OutcomeComparison(
            matching,
            unknown,
            sizes[0],
            sizes[1],
            tuple((summarize(0, metric), summarize(1, metric)) for metric in range(metric_count)),
        )

    def route_arrival_activity(self, query: GameFilter):
        """Count actual successful post entries, regardless of the owning player."""
        matching = unknown = 0
        counts = Counter()
        for game in self.games:
            if not query.matches(game):
                continue
            matching += 1
            if game.route_arrivals is None:
                unknown += 1
                continue
            for _, _, address, _ in game.route_arrivals:
                counts[game.map_num, address.partition(".")[0]] += 1
        return unknown, RouteActivity(
            matching,
            counts.total(),
            tuple((*key, count) for key, count in sorted(counts.items())),
        )

    def route_displacements(self, query: GameFilter) -> RouteActivity:
        return self.route_activity(query)

    def route_activity(self, query: GameFilter, *, claims=False) -> RouteActivity:
        field = "claims_by_seat" if claims else "displacements_by_seat"
        return self._route_activity(query, field)

    def winner_first_route_activity(self, query: GameFilter) -> RouteActivity:
        """Count each official winner’s first ordinary placement or displacement."""
        return self._route_activity(query, "winner_first_routes")

    def _route_activity(self, query, field):
        matching = 0
        counts = Counter()
        for game in self.games:
            if not query.matches(game):
                continue
            matching += 1
            for _, route, count in getattr(game, field):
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

    def marker_acquisition_counts(self, query: GameFilter) -> MarkerAcquisitionStats:
        """Count ordinary marker acquisitions per route and type, and by official winners."""
        matching = unknown = 0
        counts, winner_counts = Counter(), Counter()
        for game in self.games:
            if not query.matches(game):
                continue
            matching += 1
            if game.marker_acquisitions is None or (
                game.marker_acquisitions and not game.winner_seats
            ):
                unknown += 1
                continue
            for seat, _turn, route, marker in game.marker_acquisitions:
                key = (game.map_num, route, marker)
                counts[key] += 1
                if seat in game.winner_seats:
                    winner_counts[key] += 1
        return MarkerAcquisitionStats(
            matching,
            unknown,
            counts.total(),
            winner_counts.total(),
            tuple((*key, count, winner_counts[key]) for key, count in sorted(counts.items())),
        )

    def prestige_claim_counts(self, query: GameFilter):
        """Count games claiming each special prestige box, including claims by winners."""
        matching = unknown = 0
        counts, winners = Counter(), Counter()
        for game in self.games:
            if not query.matches(game):
                continue
            matching += 1
            if game.prestige_claims is None or (game.prestige_claims and not game.winner_seats):
                unknown += 1
                continue
            for seat, _turn, _route, value in game.prestige_claims:
                counts[value] += 1
                if seat in game.winner_seats:
                    winners[value] += 1
        return (
            matching,
            unknown,
            tuple((value, counts[value], winners[value]) for value in PRESTIGE_VALUES),
        )

    def favour_acquisition_counts(self, query: GameFilter):
        """Count offered, bought, first bought and winner-bought tiles across matching games."""
        matching = unknown = 0
        offered, bought, first, winners = Counter(), Counter(), Counter(), Counter()
        for game in self.games:
            if not query.matches(game):
                continue
            matching += 1
            if (
                game.offered_tiles is None
                or game.purchased_tiles is None
                or (game.purchased_tiles and not game.winner_seats)
            ):
                unknown += 1
                continue
            offered.update(game.offered_tiles)
            if game.purchased_tiles:
                first[game.purchased_tiles[0][1]] += 1
            for seat, tile in game.purchased_tiles:
                bought[tile] += 1
                if seat in game.winner_seats:
                    winners[tile] += 1
        return (
            matching,
            unknown,
            tuple(
                (tile, offered[tile], bought[tile], first[tile], winners[tile]) for tile in TILES
            ),
        )

    def upgrade_progression_counts(self, query: GameFilter):
        """Counts and average global turn of every completed ability track step."""
        matching = unknown = 0
        totals, winner_totals = Counter(), Counter()
        turns, winner_turns = Counter(), Counter()
        for game in self.games:
            if not query.matches(game):
                continue
            matching += 1
            if game.upgrade_steps is None or (game.upgrade_steps and not game.winner_seats):
                unknown += 1
                continue
            for seat, turn, _item, ability, _step in game.upgrade_steps:
                totals[ability] += 1
                turns[ability] += turn
                if seat in game.winner_seats:
                    winner_totals[ability] += 1
                    winner_turns[ability] += turn
        return (
            matching,
            unknown,
            tuple(
                (
                    ability,
                    totals[ability],
                    turns[ability] / totals[ability] if totals[ability] else None,
                    winner_totals[ability],
                    winner_turns[ability] / winner_totals[ability]
                    if winner_totals[ability]
                    else None,
                )
                for ability in UPGRADE_ABILITIES
            ),
        )

    def first_upgrade_counts(self, query: GameFilter):
        """Count every seat in matching completed games, including no upgrade and unknown."""
        matching = 0
        counts = Counter()
        for game in self.games:
            if not query.matches(game):
                continue
            matching += 1
            if game.first_upgrades is None or len(game.first_upgrades) != game.player_count:
                counts["Unknown"] += game.player_count
            else:
                counts.update(
                    "No upgrade" if ability is None else ability for ability in game.first_upgrades
                )
        return (
            matching,
            counts.total(),
            tuple((label, counts[label]) for label in FIRST_UPGRADE_LABELS),
        )

    def winner_city_rates(self, query: GameFilter):
        """Return matching games and city control rates, with a denominator per map."""
        matching, _, rates = self._winner_city_rates(query, "winner_cities")
        return matching, rates

    def winner_office_rates(self, query: GameFilter):
        """Share of verified games where a winner owns at least one office in each city."""
        return self._winner_city_rates(query, "winner_office_cities")

    def _winner_city_rates(self, query, field):
        unknown = 0
        games_by_map = Counter()
        city_counts = Counter()
        for game in self.games:
            if not query.matches(game):
                continue
            cities = getattr(game, field)
            if cities is None:
                unknown += 1
                continue
            games_by_map[game.map_num] += 1
            for city in cities:
                city_counts[game.map_num, city] += 1
        rates = tuple(
            (map_num, city, count / games_by_map[map_num])
            for (map_num, city), count in sorted(city_counts.items())
        )
        return games_by_map.total() + unknown, unknown, rates


def _track_steps(player):
    return (
        player.actions_index,
        BANK_MAX_VALUES.index(player.bank),
        BOOK_OF_KNOWLEDGE_MAX_VALUES.index(player.book),
        player.keys_index,
        PRIVILEGE_COLORS.index(player.privilege),
    )


def _observe_first_upgrades(game, first_upgrades, *, tracks=None):
    """Record the first actually advanced ability track for each engine seat."""
    if tracks is None:
        tracks = tuple(_track_steps(player) for player in game.players)
    for index, steps in enumerate(tracks):
        if first_upgrades.get(index) is not None:
            continue
        advanced = [ability for ability, step in zip(UPGRADE_ABILITIES, steps, strict=True) if step]
        first_upgrades[index] = (
            None if not advanced else advanced[0] if len(advanced) == 1 else "Unknown"
        )


def _observe_upgrade_steps(game, item, item_number, start_seat, previous, first_upgrades, upgrades):
    """Record completed track steps at the HTN item boundary, without inferring sub-order."""
    tracks = tuple(_track_steps(player) for player in game.players)
    _observe_first_upgrades(game, first_upgrades, tracks=tracks)
    for index, current in enumerate(tracks):
        seat = (index + start_seat - 1) % len(game.players) + 1
        before = previous.get(index, (0,) * len(UPGRADE_ABILITIES))
        for ability, old, new in zip(UPGRADE_ABILITIES, before, current, strict=True):
            upgrades.extend(
                (seat, item.turn, item_number, ability, step) for step in range(old + 1, new + 1)
            )
        previous[index] = current


def _observe_marker_acquisitions(game, item, start_seat, seen, acquisitions):
    """Find actual markers received by the route claimant, not the replacement draw."""
    parts = item.text.split()
    if parts[0] != "C":
        return
    player = game.players[(item.seat - start_seat) % len(game.players)]
    for marker in (*player.bonus_markers, *player.used_bonus_markers):
        if marker not in seen:
            seen.add(marker)
            acquisitions.append((item.seat, item.turn, parts[1], marker.type))


class _BoardObservations:
    """Track board changes that cannot be recovered from final inventories alone."""

    def __init__(self):
        self._seen_offices = set()
        self._controllers = {}
        self._offices_established = Counter()
        self._controls_acquired = Counter()
        self._relocations = Counter()
        self._bonus_relocations = Counter()
        self._observed_item = False
        self._trigger_observed = False
        self._end_trigger_seat = None

    def after_item(self, game, item):
        self._observed_item = True
        text = item.text
        if text.startswith("B EX") or (text.startswith("C ") and (" >" in text or " +GC[" in text)):
            # Standard archive replays start with empty offices. A swap can
            # change city control but cannot add an established office.
            for city in game.selected_map.cities:
                for office in city.offices:
                    owner = office.controller
                    if owner is not None and office not in self._seen_offices:
                        self._seen_offices.add(office)
                        self._offices_established[owner] += 1
                controller = city.determine_controller()
                if controller is not None and controller is not self._controllers.get(city):
                    self._controls_acquired[controller] += 1
                self._controllers[city] = controller
        if not self._trigger_observed and (
            game.game_end or game.game_end_pending_immediate_resolution
        ):
            self._trigger_observed = True
            if text.startswith("C "):
                self._end_trigger_seat = item.seat

    def route_move(self, seat, count, kind):
        counts = self._relocations if kind == "M" else self._bonus_relocations
        counts[seat] += count

    def completed(self, result):
        if not self._observed_item:
            return {}
        game = result.game
        final_offices = {player: Counter() for player in game.players}
        final_controllers = {player: [] for player in game.players}
        final_occupied = set()
        controls_verified = True
        for city in game.selected_map.cities:
            code = city_code(city)
            for office in city.offices:
                if office.controller is not None:
                    final_occupied.add(office)
                    final_offices[office.controller][code] += 1
            controller = city.determine_controller()
            controls_verified &= controller is self._controllers.get(city)
            if controller is not None:
                final_controllers[controller].append(code)
        players = tuple(
            player
            for _, player in sorted(
                (result.seat(index), player) for index, player in enumerate(game.players)
            )
        )
        seats = range(1, len(players) + 1)
        breakdowns = tuple(tuple(player.final_score_breakdown.items()) for player in players)
        scores_verified = all(
            breakdown and sum(points for _, points in breakdown) == player.final_score
            for player, breakdown in zip(players, breakdowns, strict=True)
        )
        networks = []
        for player in players:
            points = player.final_score_breakdown.get("Largest Network Points")
            networks.append(
                points // player.keys
                if scores_verified
                and points is not None
                and points >= 0
                and player.keys > 0
                and not points % player.keys
                else None
            )
        return dict(
            pieces_relocated_by_seat=tuple(self._relocations[seat] for seat in seats),
            bonus_pieces_relocated_by_seat=tuple(self._bonus_relocations[seat] for seat in seats),
            offices_established_by_seat=(
                tuple(self._offices_established[p] for p in players)
                if final_occupied == self._seen_offices
                else None
            ),
            city_controls_acquired_by_seat=(
                tuple(self._controls_acquired[p] for p in players) if controls_verified else None
            ),
            final_offices_by_seat=tuple(final_offices[p].total() for p in players),
            final_controlled_cities_by_seat=tuple(len(final_controllers[p]) for p in players),
            final_score_breakdowns_by_seat=breakdowns if scores_verified else None,
            largest_network_sizes_by_seat=tuple(networks) if scores_verified else None,
            final_keys_by_seat=tuple(p.keys for p in players),
            final_ability_steps_by_seat=tuple(_track_steps(p) for p in players),
            final_office_cities_by_seat=tuple(
                tuple(sorted(final_offices[p].items())) for p in players
            ),
            final_controlled_city_codes_by_seat=tuple(
                tuple(sorted(final_controllers[p])) for p in players
            ),
            end_trigger_seat=self._end_trigger_seat,
        )


def _completed_facts(
    record,
    result,
    *,
    first_upgrades=None,
    marker_acquisitions=None,
    route_arrivals=None,
    upgrade_steps=None,
    displacements_received=None,
    board_observations=None,
):
    game = result.game
    displacements = Counter()
    claims = Counter()
    first_routes = {}
    purchased_tiles = []
    marker_activations = Counter()
    prestige_claims = []
    action_counts = Counter()
    turns_taken = Counter()
    for turn in record.turns:
        turns_taken[turn.seat] += 1
        for item in turn.items:
            parts = item.text.split()
            verb = parts[0]
            # Each verified ordinary item represents one action, not each engine
            # click. Favour purchases forfeit actions; markers and replies are free.
            if verb.startswith("I"):
                action_counts[turn.seat, "Income"] += 1
            elif verb in ("Pt", "Pm", "Dt", "Dm", "M", "C"):
                action_counts[turn.seat, verb[0]] += 1
            if parts[0] in ("Pt", "Pm", "Dt", "Dm"):
                first_routes.setdefault(turn.seat, parts[1].partition(".")[0])
            if parts[0] in ("Dt", "Dm"):
                displacements[turn.seat, parts[1].partition(".")[0]] += 1
            elif parts[0] == "C":
                claims[turn.seat, parts[1]] += 1
                # Additional Trading Post is activated within the claim item.
                if any(part.startswith(">>") for part in parts[2:]):
                    marker_activations[turn.seat] += 1
                reward = next((part for part in parts[2:] if part.startswith("$")), None)
                if reward:
                    value = PRESTIGE_VALUES[int(reward[1:]) - 1]
                    prestige_claims.append((turn.seat, turn.number, parts[1], value))
            elif parts[0] == "F":
                purchased_tiles.append((turn.seat, parts[1][:2]))
            elif parts[0] == "B":
                marker_activations[turn.seat] += 1
    marker_uses = None
    if record.profile is None:
        tile_purchases = Counter(seat for seat, _ in purchased_tiles)
        rows = [None] * len(game.players)
        for index, player in enumerate(game.players):
            seat = result.seat(index)
            activated = marker_activations[seat]
            # The engine's used pile includes markers paid for tiles.
            used = len(player.used_bonus_markers)
            rows[seat - 1] = (
                activated if used == activated + 2 * tile_purchases[seat] else None,
                len(player.bonus_markers),
            )
        marker_uses = tuple(rows)
    recorded_actions = tuple(
        PlayerActionCounts(
            income=action_counts[seat, "Income"],
            moves=action_counts[seat, "M"],
            placements=action_counts[seat, "P"],
            paid_actions=action_counts[seat, "Income"]
            + sum(action_counts[seat, verb] for verb in "MPDC"),
            turns_taken=turns_taken[seat],
        )
        for seat in range(1, len(game.players) + 1)
    )
    winners = game.end_the_game()
    winner_seats = tuple(
        result.seat(index) for index, player in enumerate(game.players) if player in winners
    )
    acquisitions = tuple(marker_acquisitions) if marker_acquisitions is not None else None
    prestige = game.selected_map.specialprestigepoints
    verified_prestige = None
    if prestige is not None:
        owners = {
            (result.seat(game.players.index(box["owner"])), box["value"])
            for box in prestige.circle_data
            if box["owner"] is not None
        }
        recorded = {(seat, value) for seat, _, _, value in prestige_claims}
        if recorded == owners and len(recorded) == len(prestige_claims):
            verified_prestige = tuple(prestige_claims)
    verified_upgrades = None
    if upgrade_steps is not None:
        expected = Counter(
            {
                (result.seat(index), ability): step
                for index, player in enumerate(game.players)
                for ability, step in zip(UPGRADE_ABILITIES, _track_steps(player), strict=True)
            }
        )
        observed = Counter((seat, ability) for seat, _, _, ability, _ in upgrade_steps)
        if observed == expected:
            verified_upgrades = tuple(upgrade_steps)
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
        winner_office_cities=tuple(
            sorted(
                city_code(city)
                for city in game.selected_map.cities
                if any(office.controller in winners for office in city.offices)
            )
        ),
        ending_seat=record.turns[-1].seat,
        route_arrivals=tuple(route_arrivals) if route_arrivals is not None else None,
        upgrade_steps=verified_upgrades,
        displacements_received_by_seat=(
            tuple(displacements_received[seat] for seat in range(1, len(game.players) + 1))
            if displacements_received is not None
            else None
        ),
        recorded_actions_by_seat=recorded_actions,
        prestige_claims=verified_prestige,
        starter_markers=tuple(
            sorted(
                (route, marker[:2])
                for route, marker in (
                    assignment.split("=", 1) for assignment in record.headers["Markers"].split()
                )
            )
        ),
        offered_tiles=tuple(record.headers.get("Favours", "").split()),
        purchased_tiles=tuple(purchased_tiles),
        final_scores=tuple(
            score
            for _, score in sorted(
                (result.seat(index), player.final_score)
                for index, player in enumerate(game.players)
            )
        ),
        winner_seats=winner_seats,
        winner_first_routes=tuple(
            (seat, first_routes[seat], 1) for seat in sorted(winner_seats) if seat in first_routes
        ),
        marker_acquisitions=acquisitions,
        marker_uses_by_seat=marker_uses,
        first_upgrades=(
            tuple(
                first_upgrades[index] for index in sorted(range(len(game.players)), key=result.seat)
            )
            if first_upgrades is not None and len(first_upgrades) == len(game.players)
            else None
        ),
        **(board_observations.completed(result) if board_observations is not None else {}),
    )


def _replay_key(record):
    # Match notation.setup's optional defaults. Retain all other headers rather
    # than guessing whether a distinguishing tag identifies a separate game.
    headers = {"Ruleset": "HTBB-1", "StartSeat": "1", **record.headers}
    # Marker assignments are keyed by route, not by their order in the header.
    headers["Markers"] = " ".join(sorted(headers["Markers"].split()))
    if "Favours" in headers:
        headers["Favours"] = " ".join(headers["Favours"].split())

    def item_key(item):
        text = item.text
        # The replay translator strips optional whitespace inside response parentheses.
        if text.startswith("("):
            return text[:3] + text[3:-1].strip() + ")"
        return text

    return (
        tuple(sorted(headers.items())),
        tuple(
            (turn.number, turn.seat, tuple(item_key(item) for item in turn.items))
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
    folder,
    *,
    extended=False,
    progress=None,
    cancelled=None,
    played_archive=False,
    single_recording=False,
) -> GameArchive:
    """Return one verified snapshot, or raise without returning a partial result.

    Played archive mode visits only played_games/map1..3/3p..5p. Progress
    receives (attempted_files, total_files), including excluded and duplicate files.
    Single-recording mode reads only the selected HTN and any required provenance.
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
    location = Path(folder)
    if single_recording:
        if (
            played_archive
            or location.suffix.lower() != ".htn"
            or not _unlinked_path(location, S_ISREG)
            or any(not _unlinked_path(parent, S_ISDIR) for parent in location.absolute().parents)
        ):
            raise ValueError("Choose one unlinked .htn recording.")
        files = [location]
    else:
        files = []
        # Refuse oversized folders rather than present a sample as a full-folder result.
        for path in _archive_entries(
            location, played_archive=played_archive, check_cancelled=check_cancelled
        ):
            if path.suffix.lower() == ".htn":
                files.append(path)
                if len(files) > limit:
                    raise ValueError(f"Choose a smaller folder with at most {limit} HTN files.")

    games = []
    unfinished = []
    excluded = duplicates = 0
    seen = set()
    canonical_keys = set()
    controller_seats_by_key = {}
    for attempted, path in enumerate(sorted(files)):
        report(attempted)
        try:
            if played_archive or single_recording:
                readable = _unlinked_path(path, S_ISREG)
            else:
                readable = not path.is_symlink() and path.is_file()
            if not readable:
                excluded += 1
                continue
            # Canonical local archive filenames bind the exact trace and rules.
            # Arbitrary imported HTN filenames remain portable records.
            replay_rules = {}
            human_seats = None
            archive_root = path.parent.parent.parent
            archive_parent = canonical_played_archive_parent(path)
            canonical = archive_parent is not None
            if canonical:
                if (
                    not _unlinked_path(path, S_ISREG)
                    or not _unlinked_path(path.with_suffix(".json"), S_ISREG)
                    or any(
                        not _unlinked_path(directory, S_ISDIR)
                        for directory in (path.parent, path.parent.parent, archive_root)
                    )
                ):
                    raise HTNError("Played-game provenance is missing or linked")
            with path.open("rb") as source:
                data = source.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                excluded += 1
                continue
            if canonical:
                _, _, record, indexed, humans, _ = read_played_archive(
                    path, archive_parent, raw=data, max_sidecar_bytes=MAX_PROVENANCE_BYTES
                )
                human_seats = tuple(sorted(humans))
                replay_rules = {
                    "explicit_bonus_end_turn": indexed.explicit_bonus_end_turn,
                    "britannia_rules_version": indexed.britannia_rules_version,
                    "green_city_tribute_rules_version": indexed.green_city_tribute_rules_version,
                    "favour_action_timing_version": indexed.favour_action_timing_version,
                }
            else:
                record = parse(data.decode("utf-8-sig"))
            # A valid game and an unsupported lookalike are not interchangeable.
            if record.profile is not None:
                raise HTNError("Experimental replay profiles are not yet supported in analysis")
            first_upgrades = {}
            previous_steps = {}
            upgrade_steps = []
            route_arrivals = []
            displacements_received = Counter()
            marker_acquisitions = []
            seen_markers = set()
            start_seat = record.headers.get("StartSeat", "1")
            item_number = 0
            board_observations = _BoardObservations()

            def observe(game, item):
                nonlocal item_number
                item_number += 1
                board_observations.after_item(game, item)
                _observe_upgrade_steps(
                    game,
                    item,
                    item_number,
                    int(start_seat),
                    previous_steps,
                    first_upgrades,
                    upgrade_steps,
                )
                _observe_marker_acquisitions(
                    game, item, int(start_seat), seen_markers, marker_acquisitions
                )

            def arrival(turn, actor, address, owner):
                route_arrivals.append((turn, actor, address, owner))

            def displacement(received_seat):
                displacements_received[received_seat] += 1

            result = replay(
                record,
                after_item=observe,
                on_post_entry=arrival,
                on_displacement=displacement,
                on_route_move=board_observations.route_move,
                **replay_rules,
            )
            key = (
                _replay_key(record),
                # Favour timing only changes admission, not successfully replayed facts.
                tuple(
                    sorted(
                        (name, value)
                        for name, value in replay_rules.items()
                        if name != "favour_action_timing_version"
                    )
                ),
            )
        except (OSError, UnicodeError, HTNError, KeyError, TypeError, ValueError):
            excluded += 1
            continue
        if result.game.game_end and human_seats is not None:
            controller_seats_by_key.setdefault(key, set()).add(human_seats)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        if replay_rules:
            canonical_keys.add(key[0])
        if not result.game.game_end:
            unfinished.append(key)
            continue
        final_markers = {
            marker
            for player in result.game.players
            for marker in (*player.bonus_markers, *player.used_bonus_markers)
        }
        games.append(
            (
                key,
                _completed_facts(
                    record,
                    result,
                    first_upgrades=first_upgrades,
                    displacements_received=displacements_received,
                    board_observations=board_observations,
                    route_arrivals=route_arrivals if previous_steps else None,
                    upgrade_steps=upgrade_steps if previous_steps else None,
                    marker_acquisitions=(
                        marker_acquisitions
                        if first_upgrades and seen_markers == final_markers
                        else None
                    ),
                ),
            )
        )
    report(len(files))

    # A portable copy of a verified local transcript does not represent another
    # played game. Keep distinct proven modes, but prefer their explicit history.
    def portable_duplicate(key):
        return not key[1] and key[0] in canonical_keys

    completed = []
    for key, game in games:
        if portable_duplicate(key):
            continue
        known_seats = controller_seats_by_key.get(key, ())
        human_seats = next(iter(known_seats)) if len(known_seats) == 1 else None
        completed.append(replace(game, human_seats=human_seats))
    unfinished_count = sum(not portable_duplicate(key) for key in unfinished)
    duplicates += len(games) - len(completed) + len(unfinished) - unfinished_count
    return GameArchive(tuple(completed), unfinished_count, excluded, duplicates)
