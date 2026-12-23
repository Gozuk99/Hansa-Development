"""Public, read-only scoring facts in the game's seat order."""

from collections import Counter

from map_data.constants import CITY_KEYS_MAX_VALUES


def public_seat_facts(game):
    """Return five score facts per seat, without looking at any Mission Cards."""
    britannia = game.calculate_britannia_region_points() if game.map_num == 3 else {}
    controllers = Counter(city.determine_controller() for city in game.selected_map.cities)
    network_sizes = game._largest_network_sizes()
    facts = []
    for player in game.players:
        office_count = network_sizes[player]
        scores = game.projected_score_breakdown(
            player,
            britannia,
            include_missions=False,
            controlled_cities=controllers[player],
            largest_network=office_count,
        )
        network_points = scores["Largest Network Points"]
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


def public_facts_and_projected_scores(game):
    """Reuse public scoring facts for reward totals without exposing Mission Cards."""
    facts = public_seat_facts(game)
    totals = tuple(
        values[-1]
        + (
            game.get_mission_card_points(player)
            if game.use_mission_cards and player.mission_card
            else 0
        )
        for player, values in zip(game.players, facts, strict=True)
    )
    return facts, totals
