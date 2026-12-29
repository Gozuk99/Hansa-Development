"""Versioned Eastern Hanseatic League green-city house rule."""

from map_data.constants import DARK_GREEN

GREEN_CITY_OFFICE_CAP = 10
GREEN_CITY_HOUSE_RULE_VERSION = 2


def green_city_cap_enabled(game):
    return (
        game.map_num == 2
        and getattr(game, "green_city_tribute_rules_version", 0) >= GREEN_CITY_HOUSE_RULE_VERSION
    )


def green_city_has_room(game, city):
    """Historical rules remain uncapped; new games allow ten offices per green city."""
    return (
        city.color != DARK_GREEN
        or not green_city_cap_enabled(game)
        or sum(office.controller is not None for office in city.offices) < GREEN_CITY_OFFICE_CAP
    )


def has_green_city_destination(game):
    """Whether any green city can accept another office (independent of supply)."""
    return any(
        city.color == DARK_GREEN and green_city_has_room(game, city)
        for city in game.selected_map.cities
    )


class GreenCityCapacityError(ValueError):
    """A starting position cannot be simulated under the ten-office house rule."""


def green_city_overflow(game):
    return game.map_num == 2 and any(
        city.color == DARK_GREEN and len(city.offices) > GREEN_CITY_OFFICE_CAP
        for city in game.selected_map.cities
    )


def historical_green_city_overflow(game):
    """Old official-rule positions remain intact but cannot be fed to the current NN."""
    return not green_city_cap_enabled(game) and green_city_overflow(game)
