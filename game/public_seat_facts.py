"""Public, read-only scoring facts in the game's seat order."""

from collections import Counter

from map_data.constants import CITY_KEYS_MAX_VALUES


def public_seat_facts(game):
    """Return five score facts per seat, without looking at any Mission Cards."""
    britannia = game.calculate_britannia_region_points() if game.map_num == 3 else {}
    controllers = Counter(city.determine_controller() for city in game.selected_map.cities)
    facts = []
    for player in game.players:
        scores = game.projected_score_breakdown(
            player, britannia, include_missions=False, controlled_cities=controllers[player]
        )
        network_points = scores["Largest Network Points"]
        # Every Keys multiplier is positive, so this recovers the count without
        # walking the office network a second time.
        office_count = network_points // player.keys
        next_index = min(player.keys_index + 1, len(CITY_KEYS_MAX_VALUES) - 1)
        keys_delta = office_count * (CITY_KEYS_MAX_VALUES[next_index] - player.keys)
        facts.append(
            (
                office_count,
                network_points,
                keys_delta,
                scores["City Control Points"],
                sum(scores.values()),
            )
        )
    return tuple(facts)
