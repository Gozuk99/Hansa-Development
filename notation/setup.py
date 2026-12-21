"""HTN v1 board addresses translated to this engine's independent board definitions."""

import re

from game.game_runner import create_headless_game
from game.invariants import validate_game
from notation.htn import HTNError


BOARDS = {
    "HT-BASE-3": (1, (3,)),
    "HT-BASE-45": (1, (4, 5)),
    "HT-EAST": (2, (3, 4, 5)),
    "HT-BRIT-3": (3, (3,)),
    "HT-BRIT-45": (3, (4, 5)),
}
MARKERS = {
    "M3": "Move3",
    "EX": "SwapOffice",
    "DV": "UpgradeAbility",
    "A3": "3Actions",
    "A4": "4Actions",
    "AP": "PlaceAdjacent",
}
TILES = {
    "DA": "DisplaceAnywhere",
    "XA": "+1Action",
    "IT": "+1IncomeIfOthersIncome",
    "DC": "+1DisplacedPiece",
    "CS": "+4PtsPerOwnedCity",
    "AS": "+7PtsPerCompletedAbility",
}
_CODES = {
    "Waren": "WRN",
    "Mismar": "WIS",
    "Mittenberg": "WIT",
    "Braunsberg": "BRN",
    "Breslau": "BRS",
    "Stettin": "STT",
    "Cardiff": "CDF",
    "Canterbury": "CTB",
    "IsleOfMan": "IOM",
    "Carlisle": "CAR",
}
# Conversion only: HTN numbers the restricted posts differently from the engine.
_MERCHANT_SPACES = {
    "DAN-MAL": (4,),
    "MAL-STR": (1, 2),
    "MAL-VIS": (2,),
    "STR-WIS": (1, 2),
    "CAL-CTB": (2,),
    "CAL-SOU": (2, 3),
    "CAR-CHE": (2, 3),
    "CAR-IOM": (2, 3),
    "CON-IOM": (1, 2),
}


def city_code(city):
    return _CODES.get(city.name, city.name[:3].upper())


def board_addresses(game):
    routes = {}
    posts = {}
    slot = 0
    for index, route in enumerate(game.selected_map.routes):
        a, b = map(city_code, route.cities)
        code = "-".join(sorted((a, b)))
        if code in routes:
            raise HTNError(f"Ambiguous route {code}")
        routes[code] = index
        slots = list(range(slot, slot + len(route.posts)))
        slot += len(slots)
        if a > b:
            slots.reverse()
        restricted = _MERCHANT_SPACES.get(code, ())
        if len(restricted) != route.required_circles:
            raise HTNError(f"Merchant post mismatch on {code}")
        for number in range(1, len(route.posts) + 1):
            chosen = next(
                i
                for i in slots
                if bool(game.post_context(i)[1].required_shape) == (number in restricted)
            )
            posts[f"{code}.{number}"] = chosen
            slots.remove(chosen)
    return routes, posts


def _missions(game, header, start, mapping):
    if game.map_num != 1 or mapping is None:
        raise HTNError("Mission IDs need a confirmed Base card mapping (--missions); not guessing")
    deck = game.selected_map.mission_cards
    deck.extend(p.mission_card for p in game.players)
    dealt = set()
    for assignment in header.split():
        if not re.fullmatch("[1-5]=M[1-9]", assignment):
            raise HTNError("Invalid mission assignment")
        seat, card = assignment.split("=")
        seat = int(seat)
        if seat in dealt or seat > len(game.players) or card not in mapping:
            raise HTNError(f"Duplicate seat or unmapped mission {assignment}")
        cities = mapping[card]
        if (
            not isinstance(cities, list)
            or len(cities) != 3
            or not all(isinstance(city, str) for city in cities)
        ):
            raise HTNError(f"Expected three city names for {card}")
        original = next((c for c in deck if sorted(c) == sorted(cities)), None)
        if not original:
            raise HTNError(f"Invalid or duplicate mission {card}")
        deck.remove(original)
        game.players[(seat - start) % len(game.players)].mission_card = original
        dealt.add(seat)
    if len(dealt) != len(game.players):
        raise HTNError("Incomplete mission deal")


def setup(
    headers,
    missions,
    *,
    explicit_bonus_end_turn=False,
    britannia_rules_version=1,
    green_city_tribute_rules_version=1,
):
    if "Position" in headers:
        raise HTNError("HTN-POS starts are not supported; provide the initial setup and history")
    if "SilverPool" in headers:
        raise HTNError("Custom SilverPool is not supported; provide a standard marker pool")
    if headers.get("Ruleset", "HTBB-1") != "HTBB-1":
        raise HTNError("Unsupported HTN ruleset")
    if headers["Board"] not in BOARDS:
        raise HTNError("Unknown HTN board")
    map_num, counts = BOARDS[headers["Board"]]
    if headers["Players"] not in map(str, counts):
        raise HTNError("Player count does not match board")
    count = int(headers["Players"])
    if headers.get("StartSeat", "1") not in map(str, range(1, count + 1)):
        raise HTNError("Invalid StartSeat")
    start = int(headers.get("StartSeat", "1"))
    modules = headers["Modules"]
    if modules not in ("-", "MC", "EF", "MC+EF") or any("promo" in key.lower() for key in headers):
        raise HTNError("Unsupported modules (promo markers are not supported)")
    if "MC" in modules and map_num != 1:
        raise HTNError("Mission Cards are supported only on the Base map")
    if ("EF" in modules) != ("Favours" in headers) or ("MC" in modules) != ("Missions" in headers):
        raise HTNError("Missions/Favours headers do not match Modules")
    game = create_headless_game(
        map_num,
        count,
        seed=0,
        use_mission_cards="MC" in modules,
        use_emperors_favour="EF" in modules,
        explicit_bonus_end_turn=explicit_bonus_end_turn,
        britannia_rules_version=britannia_rules_version,
        green_city_tribute_rules_version=green_city_tribute_rules_version,
    )
    routes, posts = board_addresses(game)
    if "EF" in modules:
        display = headers["Favours"].split()
        if len(display) != count or len(set(display)) != count or not set(display) <= TILES.keys():
            raise HTNError("Invalid Favour display")
        game.tile_pool[:] = [TILES[t] for t in display]
    if "MC" in modules:
        _missions(game, headers["Missions"], start, missions)
    starters = {key for key, i in routes.items() if game.selected_map.routes[i].bonus_marker}
    markers = headers.get("Markers", "").split()
    if len(markers) != 3 or any("=" not in item for item in markers):
        raise HTNError("Expected three starting Markers")
    assignments = dict(item.split("=", 1) for item in markers)
    if assignments.keys() != starters or set(assignments.values()) != {"APg", "M3g", "EXg"}:
        raise HTNError("Invalid starting routes or unsupported markers (no promos)")
    for key, marker in assignments.items():
        route = game.selected_map.routes[routes[key]]
        route.bonus_marker = None
        route.assign_map_new_bonus_marker(MARKERS[marker[:2]])
    validate_game(game)
    return game, start, routes, posts
