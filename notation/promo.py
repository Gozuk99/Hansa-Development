"""Read-only gameplay replay of the pinned Leo #33 promo proposal."""

from collections import Counter
import re

from game.action_schema import BONUS_MARKER_TYPES, EXCHANGED_BONUS_MARKER_START
from game.game_runner import create_headless_game
from game.invariants import GameInvariantError
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    BonusMarkerInteraction,
    IncomeInteraction,
    PlayerInteraction,
    PostInteraction,
)
from game.turn_state import TurnPhase
from map_data.map_attributes import BonusMarker
from notation.htn import HTNError, PROMO_PROFILE
from notation.replay import _PIECE, _SHAPE, _Translator, _require
from notation.setup import MARKERS, board_addresses, city_code


_PROMOS = {"TR": "Tribute4EstablishingTP", "BL": "BlockTradeRoute", "XB": "ExchangeBonusMarker"}
_MARKERS = {**MARKERS, **_PROMOS}
_GOLD = {"EXg", "M3g", "APg"}


def _pool(text):
    counts = {}
    for item in text.split(","):
        m = re.fullmatch(r"([A-Z][A-Z0-9])([1-9][0-9]?)", item)
        _require(m is not None, "Invalid silver-marker count")
        token, count = m.groups()
        _require(
            token in _MARKERS and token not in counts and int(count) <= 12,
            "Invalid silver-marker count",
        )
        counts[token] = int(count)
    return [_MARKERS[token] for token, count in sorted(counts.items()) for _ in range(count)]


def _entries(text, separator):
    for entry in text.split(separator):
        key, equals, value = entry.partition("=")
        _require(equals and key and value, "Invalid Position assignment")
        yield key, value


class _Promo(_Translator):
    marker_types = _MARKERS

    def __init__(self, headers):
        _require(
            headers["Board"] == "HT-BASE-3"
            and headers["Players"] == "3"
            and headers["Modules"] == "-"
            and headers.get("StartSeat", "1") == "1"
            and headers.get("Ruleset", "HTBB-1") == "HTBB-1"
            and not {"Missions", "Favours"} & headers.keys(),
            "Experimental promo replay supports only three-seat Base games without modules",
        )
        _require(
            not any("promo" in key.lower() for key in headers),
            "Unsupported promo header; the selected profile defines the rules",
        )
        # This read-only experimental profile pins the original turn semantics.
        self.explicit_bonus_end_turn = False
        if "Position" not in headers:
            _require("SilverPool" in headers, "Experimental promo history needs a SilverPool")
            standard = {key: value for key, value in headers.items() if key != "SilverPool"}
            super().__init__(
                standard, None, explicit_bonus_end_turn=False, green_city_tribute_rules_version=0
            )
            self.game.selected_map.configure_bonus_marker_supply(_pool(headers["SilverPool"]))
        else:
            _require(
                not {"SilverPool", "Markers", "StartSeat"} & headers.keys(),
                "Position already supplies the markers and starting seat",
            )
            self.game = create_headless_game(
                1, 3, seed=0, explicit_bonus_end_turn=False, green_city_tribute_rules_version=0
            )
            self.start = 1
            self.routes, self.posts = board_addresses(self.game)
            self.cities = {city_code(city): city for city in self.game.selected_map.cities}
            self.original = {code: list(city.offices) for code, city in self.cities.items()}
            self.extra = {code: [] for code in self.cities}
            self.gold = set()
            self._hydrate_clean_start(headers["Position"])

    def _marker(self, token, owner=None):
        _require(
            len(token) == 3 and token[:2] in _MARKERS and (token.endswith("s") or token in _GOLD),
            "Invalid Position marker",
        )
        marker = BonusMarker(_MARKERS[token[:2]], owner)
        if token in _GOLD:
            self.gold.add(marker)
        return marker

    def _hydrate_clean_start(self, position):
        fields = position.split()
        _require(len(fields) == 17, "Expected 17 HTN-POS fields")
        (
            board,
            modules,
            turn,
            counters,
            pending,
            queue,
            posts,
            offices,
            prestige,
            eastwest,
            seats,
            hands,
            board_markers,
            pool,
            favours,
            missions,
            status,
        ) = fields
        _require(
            (
                board,
                modules,
                counters,
                pending,
                queue,
                posts,
                offices,
                prestige,
                eastwest,
                favours,
                missions,
                status,
            )
            == (
                "HT-BASE-3@1",
                "-",
                "a0+0p0w0s0",
                "-",
                "-",
                "-",
                "-",
                "-",
                "-",
                "-|1=-;2=-;3=-",
                "-",
                "p",
            ),
            "Experimental Position needs a clean Base turn start with no posts, offices, or queue",
        )
        match = re.fullmatch(r"([1-9][0-9]{0,8}):([1-3])", turn)
        _require(match is not None, "Invalid Position turn")
        turn_number, seat = map(int, match.groups())
        _require((turn_number - 1) % 3 + 1 == seat, "Position turn and seat disagree")
        g = self.game
        g.turn_number, g.round_number = turn_number, (turn_number - 1) // 3 + 1
        g.active_player = g.current_player_index = seat - 1
        g.current_player = g.players[seat - 1]
        starting_routes = {route for route in g.selected_map.routes if route.bonus_marker}
        for route in g.selected_map.routes:
            route.bonus_marker = None
            route.has_bonus_marker = False

        players = seats.split(";")
        _require(len(players) == 3, "Expected three player states")
        for n, entry in enumerate(players, 1):
            match = re.fullmatch(rf"{n}:([0-9]{{1,2}})t([0-9]{{1,2}})m:11111:0:0", entry)
            _require(match is not None, "Position needs zero scores and unchanged abilities")
            player = g.players[n - 1]
            player.personal_supply_squares, player.personal_supply_circles = map(
                int, match.groups()
            )
            if player is not g.current_player:
                player.actions_remaining = 0

        hands = list(_entries(hands, ";"))
        _require([key for key, _ in hands] == ["1", "2", "3"], "Expected three marker hands")
        for player, (_, hand) in zip(g.players, hands):
            for token in [] if hand == "-" else hand.split(","):
                _require(
                    token not in {"TRs*", "BLs*"},
                    "Used Tribute and Block belong on a route, not in a marker hand",
                )
                marker = self._marker(token.removesuffix("*"), player)
                owned = player.used_bonus_markers if token.endswith("*") else player.bonus_markers
                owned.append(marker)

        for code, token in _entries(board_markers, ","):
            _require(code in self.routes, "Unknown Position route")
            route = g.selected_map.routes[self.routes[code]]
            if re.fullmatch(r"(?:TR|BL)[1-3]", token):
                owner = g.players[int(token[-1]) - 1]
                tribute = token.startswith("TR")
                owners = route.tribute_owners if tribute else route.block_marker_owners
                _require(owner not in owners, "Repeated Position deployment")
                owner.used_bonus_markers.append(self._marker(token[:2] + "s", owner))
                if tribute:
                    route.establish_tribute_on_route(owner)
                else:
                    route.establish_blocked_route(owner)
            else:
                _require(route.bonus_marker is None, "Repeated collectible on Position route")
                _require(
                    token not in _GOLD or route in starting_routes,
                    "Gold marker must be on a starting bonus-marker route",
                )
                route.bonus_marker = self._marker(token)
                route.has_bonus_marker = True

        _require(
            Counter(marker.type for marker in self.gold)
            == Counter(_MARKERS[token[:2]] for token in _GOLD),
            "Invalid Position gold markers",
        )
        _require(
            sum(bool(route.bonus_marker) for route in g.selected_map.routes) == 3,
            "Expected three collectible markers at turn start",
        )
        for player in g.players:
            committed = sum(
                route.tribute_owners.count(player) + route.block_marker_owners.count(player)
                for route in g.selected_map.routes
            )
            # At this clean boundary the map and offices hold no other pieces.
            player.general_stock_squares = (
                26 - player.locked_ability_traders - player.personal_supply_squares - committed
            )
            player.general_stock_circles = (
                4 - player.locked_ability_merchants - player.personal_supply_circles
            )
        # Only the set of remaining markers is public. Every later draw must be recorded.
        g.selected_map.bonus_marker_pool[:] = _pool(pool)
        validate_loaded_game(g)

    def apply(self, action):
        if isinstance(action, BonusMarkerInteraction):
            self.game.apply_structured_action(action, replay_marker=True)
        else:
            super().apply(action)

    def item(self, text, *, next_is_bonus=False):
        game = self.game
        if game.pending_tribute_income_owners:
            return self._tribute_receipt(text)
        if text.startswith("Pt ") or text.startswith("Pm "):
            return self._placement(text)
        if text.startswith(("B TR", "B BL", "B XB")):
            return self._promo_marker(text)
        super().item(text, next_is_bonus=next_is_bonus)

    def _placement(self, text):
        game = self.game
        verb, address, *extra = text.split()
        _require(
            game.turn_phase == TurnPhase.ACTIONS and not self.post(address).is_owned(),
            "Recorded placement must use an empty post during Actions",
        )
        route, _ = game.post_context(self.posts[address])
        payment = extra[0][4:-1] if extra else ""
        _require(
            len(payment) == len(route.block_marker_owners),
            "Missing or unexpected recorded Block payment",
        )
        action = PostInteraction(self.posts[address], _PIECE[_SHAPE[verb[1]]])
        game.apply_structured_action(action, block_payment=payment)

    def _promo_marker(self, text):
        game = self.game
        marker, argument = text[2:-1].split("[")
        _require(
            game.turn_phase
            in (TurnPhase.ACTIONS, TurnPhase.TURN_COMPLETE, TurnPhase.REPLACE_BONUS_MARKERS),
            "Promo marker cannot interrupt a pending action",
        )
        if marker == "XBs":
            seat, token = argument.split(",")
            target = game.players[int(seat) - 1]
            chosen = next(
                (
                    m
                    for m in target.used_bonus_markers
                    if m.type == _MARKERS[token[:2]] and (m in self.gold) == token.endswith("g")
                ),
                None,
            )
            _require(
                target is not game.current_player and chosen is not None,
                "Recorded Exchange target or marker is unavailable",
            )
            _require(
                not any(
                    m.type == chosen.type and m is not chosen for m in target.used_bonus_markers
                ),
                "Exchange of duplicate marker types is outside this experimental profile",
            )
            _require(
                chosen.type in BONUS_MARKER_TYPES,
                "Exchange of Additional Post is outside this experimental profile",
            )
            self.use_marker(marker)
            self.apply(PlayerInteraction(target.order - 1))
            opponents = [player for player in game.players if player is not game.current_player]
            offset = opponents.index(target) * len(BONUS_MARKER_TYPES)
            self.apply(
                BonusMarkerInteraction(
                    EXCHANGED_BONUS_MARKER_START + offset + BONUS_MARKER_TYPES.index(chosen.type)
                )
            )
            return
        route = game.selected_map.routes[self.routes[argument]]
        self.use_marker(marker)
        for slot, (candidate, _) in enumerate(game._post_catalogue):
            action = PostInteraction(slot, _PIECE["square"])
            if candidate is route and action in game.get_legal_actions():
                self.apply(action)
                return
        raise HTNError("Recorded promo deployment route is unavailable")

    def claim(self, parts):
        route = self.game.selected_map.routes[self.routes[parts[1]]]
        office = next((part for part in parts[2:] if part.startswith(">")), None)
        if office:
            code = office[2:].split(":")[0] if office.startswith(">>") else office[1:]
            city = self.cities[code]
            _require(
                not any(r.tribute_owners and r is not route for r in city.routes),
                "Office triggering Tribute on another route is outside this profile",
            )
            _require(
                all(
                    p.general_stock_squares or p.general_stock_circles for p in route.tribute_owners
                ),
                "Empty-stock Tribute is outside this profile",
            )
        super().claim(parts)

    def _tribute_receipt(self, text):
        owner = self.game.pending_tribute_income_owners[0]
        match = re.fullmatch(r"\(([1-3]):\s*TR(tt|tm|mm|t|m)\)", text)
        _require(
            match is not None and int(match[1]) == owner.order, "Expected recorded Tribute receipt"
        )
        payment = match[2]
        _require(
            len(payment) == min(2, owner.general_stock_squares + owner.general_stock_circles)
            and payment.count("t") <= owner.general_stock_squares
            and payment.count("m") <= owner.general_stock_circles,
            "Invalid Tribute receipt",
        )
        self.apply(IncomeInteraction(payment.count("m")))


def replay_promo(record, *, through_turn, after_item):
    _require(record.profile == PROMO_PROFILE, "Unknown experimental HTN profile")
    try:
        translator = _Promo(record.headers)
        first = translator.game.turn_number
        last = record.turns[-1].number if record.turns else first - 1
        _require(through_turn is None or first - 1 <= through_turn <= last, "Turn outside record")
        turns = tuple(
            turn for turn in record.turns if through_turn is None or turn.number <= through_turn
        )
        return translator.run(turns, after_item)
    except (KeyError, ValueError, GameInvariantError) as error:
        if isinstance(error, HTNError):
            raise
        raise HTNError(str(error)) from error
