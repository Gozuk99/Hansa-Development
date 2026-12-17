"""Record ordinary HTN marker choices from the actual engine interactions."""

from game.action_schema import (
    ADDITIONAL_TRADING_POST_SLOT,
    BONUS_MARKER_SLOT_BY_TYPE,
    ROUTE_OFFICE_SLOT_START,
    ROUTE_OUTCOME_SLOT_START,
    city_pair_catalogue,
)
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    ControlInteraction,
    PostInteraction,
    RouteInteraction,
)
from map_data.constants import DARK_GREEN
from notation.htn import HTNError
from notation.setup import city_code


class OrdinaryMarkerChoices:
    def __init__(self, game):
        board = game.selected_map
        self.gold = {route.bonus_marker for route in board.routes if route.bonus_marker}
        self.offices = {
            office: f"{city_code(city)}#{index}"
            for city in board.cities
            for index, office in enumerate(city.offices, 1)
        }
        self.extra_counts = {}
        self.marker = None
        self.pickups = []
        self.placements = []

    def color(self, marker):
        return "g" if marker in self.gold else "s"

    def cue(self, game, action, posts):
        """Return None for unrelated actions; strings denote marker interactions."""
        if game.waiting_for_bm_swap_office and isinstance(action, CityInteraction):
            city, slots = city_pair_catalogue(game.selected_map.cities)[
                action.city_interaction_slot
            ]
            addresses = ",".join(self.offices[city.offices[slot]] for slot in slots)
            item = f"B EX{self.color(self.marker)}[{addresses}]"
            self.marker = None
            return item

        if game.waiting_for_bm_move3:
            if isinstance(action, PostInteraction):
                address = posts[action.post_slot]
                if game.post_context(action.post_slot)[1].is_owned():
                    self.pickups.append(address)
                else:
                    self.placements.append(address)
            elif action != ControlInteraction(0):
                raise HTNError("Unsupported Move Three interaction")
            return ""

        if isinstance(action, BonusMarkerInteraction):
            if action.marker_slot == ADDITIONAL_TRADING_POST_SLOT:
                return ""  # AP will be written with its route claim.
            for kind in ("SwapOffice", "Move3"):
                if action.marker_slot == BONUS_MARKER_SLOT_BY_TYPE[kind]:
                    self.marker = next(
                        p for p in game.current_player.bonus_markers if p.type == kind
                    )
                    return ""
        return None

    def finish_move_three(self):
        if not self.pickups or len(self.pickups) != len(self.placements):
            raise HTNError("Unsupported Move Three: expected at least one relocated piece")
        lifts = [f"-{source}" for source in self.pickups]
        lifts += [
            f"+{destination}<{source}"
            for source, destination in zip(self.pickups, self.placements, strict=True)
        ]
        item = f"B M3{self.color(self.marker)}[{','.join(lifts)}]"
        self.marker = None
        self.pickups.clear()
        self.placements.clear()
        return item

    def additional_office_choice(self, game, action):
        if not isinstance(action, RouteInteraction):
            return None
        slot = action.interaction_slot
        route = game.selected_map.routes[action.route_slot]
        player = game.current_player
        if game.waiting_for_bm_place_adjacent:
            endpoint, shape = divmod(slot - ROUTE_OUTCOME_SLOT_START, 2)
            city = route.cities[endpoint]
        elif slot in (ROUTE_OFFICE_SLOT_START, ROUTE_OFFICE_SLOT_START + 1):
            city = route.cities[slot - ROUTE_OFFICE_SLOT_START]
            if city.color != DARK_GREEN and player.player_can_claim_office(
                city.get_next_open_office_color()
            ):
                return None
            shape = 0  # The implicit additional-office resolver uses a square.
        else:
            return None
        marker = next((p for p in player.bonus_markers if p.type == "PlaceAdjacent"), None)
        if marker is None:
            raise HTNError("Expected a held Additional Trading Post marker")
        return city, f" >>{city_code(city)}:{'tm'[shape]}:{self.color(marker)}"

    def note_additional_office(self, city):
        office = city.offices[0]
        if not office.place_adjacent_office or office in self.offices:
            raise HTNError("Additional Trading Post did not create a new office")
        code = city_code(city)
        index = self.extra_counts.get(code, 0) + 1
        self.extra_counts[code] = index
        self.offices[office] = f"{code}#a{index}"
