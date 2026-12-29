# fmt: off
# map_attributes.py
import random

from game.green_city_rules import green_city_cap_enabled, green_city_has_room

from map_data.constants import (
    BLACK,
    BUFFER,
    CIRCLE_RADIUS,
    COLOR_NAMES,
    DARK_GREEN,
    ORANGE,
    PINK,
    PRIVILEGE_COLORS,
    SPACING,
    SQUARE_SIZE,
    STARTING_BONUS_MARKER_TYPES,
    TAN,
    WHITE,
)


class Map:
    STANDARD_BONUS_MARKER_SUPPLY = {
        "PlaceAdjacent": 3,
        "SwapOffice": 2,
        "Move3": 1,
        "UpgradeAbility": 2,
        "3Actions": 2,
        "4Actions": 2,
    }
    PROMO_BONUS_MARKERS = {
        "ExchangeBonusMarker": 2,
        "Tribute4EstablishingTP": 2,
        "BlockTradeRoute": 2,
    }

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else random.Random()
        self.messages_enabled = True
        # This should never change
        self.initial_bonus_types = list(STARTING_BONUS_MARKER_TYPES)
        self.bonus_marker_pool = []
        self.specialprestigepoints = None
        # Prepare the starting bonus markers
        self.assign_bm_pool_default()

    @staticmethod
    def _create_city_upgrade(city, upgrade_type):
        """Create a full-width ability upgrade above its city."""
        return Upgrade(
            city.name,
            upgrade_type,
            city.x_pos,
            city.y_pos - 29,
            width=city.width,
            height=city.height - 30,
        )

    @staticmethod
    def _create_special_prestige_upgrade(city):
        """Create the four-slot prestige upgrade centered above its city."""
        circle_size = CIRCLE_RADIUS * 2
        width = circle_size * 4 + SPACING * 4
        return Upgrade(
            city.name,
            "SpecialPrestigePoints",
            (city.x_pos + (city.width / 2)) - (width / 2),
            city.y_pos - circle_size - (SPACING * 2),
            width=width,
            height=circle_size + SPACING * 2,
        )

    def set_messages_enabled(self, enabled):
        """Enable console messages for interactive games only."""
        self.messages_enabled = bool(enabled)
        for city in getattr(self, "cities", ()):
            city.messages_enabled = self.messages_enabled
        upgrades = list(getattr(self, "upgrade_cities", ()))
        special_prestige = getattr(self, "specialprestigepoints", None)
        if special_prestige is not None:
            upgrades.append(special_prestige)
        for upgrade in upgrades:
            upgrade.messages_enabled = self.messages_enabled
        for route in getattr(self, "routes", ()):
            route.messages_enabled = self.messages_enabled

    def assign_starting_bonus_markers(self):
        # Shuffle the initial bonus types before assigning them.
        self.rng.shuffle(self.initial_bonus_types)

        for route in self.routes:
            if route.has_bonus_marker:
                if self.initial_bonus_types:
                    bm_type = self.initial_bonus_types.pop()
                    route.assign_map_new_bonus_marker(bm_type)
                elif self.messages_enabled:
                    print(
                        "Ran out of initial bonus types to assign for route between "
                        f"{route.cities[0].name} and {route.cities[1].name}"
                    )

    def randomize_starting_bonus_marker_locations(self):
        """Move the three fixed starter markers to seeded, legal routes."""
        starting_markers = [
            route.bonus_marker.type
            for route in self.routes
            if route.bonus_marker is not None
        ]
        if sorted(starting_markers) != sorted(STARTING_BONUS_MARKER_TYPES):
            raise ValueError("Expected the three canonical starting bonus markers")

        for route in self.routes:
            if route.bonus_marker is not None:
                route.bonus_marker = None
                route.has_bonus_marker = False

        legal_routes = [
            route
            for route in self.routes
            if route.permanent_bonus_marker is None
            and route.region not in ("Wales", "Scotland")
            and not route.has_tradesmen()
            and route.has_empty_office_in_cities()
        ]
        if len(legal_routes) < len(starting_markers):
            raise ValueError("Map does not contain enough legal starting bonus-marker routes")

        for route, marker_type in zip(
            self.rng.sample(legal_routes, len(starting_markers)),
            starting_markers,
        ):
            route.assign_map_new_bonus_marker(marker_type)

    def assign_bm_pool_default(self):
        for bm_type, count in self.STANDARD_BONUS_MARKER_SUPPLY.items():
            self.bonus_marker_pool.extend([bm_type] * count)
        self.rng.shuffle(self.bonus_marker_pool)

    def configure_bonus_marker_supply(self, marker_types):
        """Install an explicit twelve-marker supply, including optional promos."""
        marker_types = list(marker_types)
        if len(marker_types) != 12:
            raise ValueError("Bonus-marker supply must contain exactly 12 markers")

        allowed_counts = {
            **self.STANDARD_BONUS_MARKER_SUPPLY,
            **self.PROMO_BONUS_MARKERS,
        }
        for marker_type in set(marker_types):
            if marker_type not in allowed_counts:
                raise ValueError(f"Unknown bonus-marker type: {marker_type}")
            count = marker_types.count(marker_type)
            if count > allowed_counts[marker_type]:
                raise ValueError(
                    f"Too many {marker_type} markers: {count} > {allowed_counts[marker_type]}"
                )

        self.bonus_marker_pool = marker_types
        self.rng.shuffle(self.bonus_marker_pool)

class City:
    def __init__(self, name, x_pos, y_pos, color):
        self.name = name
        self.x_pos = x_pos
        self.y_pos = y_pos
        self.color = color
        self.routes = []
        self.controller = None  # Player controlling the city
        self.offices = []  # List of offices within the city
        self.width = 0
        self.height = 0
        self.midpoint = (0, 0)  # Initialize midpoint with (0, 0)
        self.upgrade_city_type = []
        self.tributed_players = [None, None, None, None]

    def add_route(self, route):
        self.routes.append(route)

    def assign_upgrade_type(self, upgrade_type):
        if upgrade_type not in self.upgrade_city_type:
            self.upgrade_city_type.append(upgrade_type)

    def add_office(self, office):
        self.offices.append(office)

    def update_next_open_office_ownership(self, game, piece_shape=None):
        player = game.current_player
        color = player.color

        for office in self.offices:
            if office.controller is None:
                office.controller = player
                office.owner_piece_shape = piece_shape or office.shape
                office.color = color
                if office.awards_points:
                    player.score += office.awards_points
                break

        if game.map_num == 3 and getattr(game, "britannia_rules_version", 0) == 1:
            player.sync_map3_priv_actions(game)

    def update_city_size_based_on_offices(self):
        num_offices = len(self.offices)
        num_circle_offices = sum(1 for office in self.offices if office.shape == "circle")
        num_square_offices = num_offices - num_circle_offices

        # Calculate the rectangle dimensions based on the actual number of offices
        rect_width = (
            num_circle_offices * (CIRCLE_RADIUS * 2) +  # Total width of circle offices
            num_square_offices * SQUARE_SIZE +  # Total width of square offices
            2 * BUFFER +  # Buffer at the beginning and end
            SPACING*(num_offices - 1)
        )
        rect_height = max(CIRCLE_RADIUS * 2, SQUARE_SIZE) + BUFFER * 2

        self.width = rect_width
        self.height = rect_height
        self.midpoint = (self.x_pos + rect_width / 2, self.y_pos + rect_height / 2)

    def determine_controller(self):
        """Return current city control without mutating cached drawing state."""
        if not self.offices:
            if getattr(self, "messages_enabled", True):
                print(f"ERROR: No offices in {self.name}, therefore no controller.")
            return None

        player_counts = {}
        for office in self.offices:
            if office.controller:
                player_counts[office.controller] = player_counts.get(office.controller, 0) + 1
        if not player_counts:
            return None

        max_count = max(player_counts.values())
        tied = [player for player, count in player_counts.items() if count == max_count]
        if len(tied) == 1:
            return tied[0]

        for office in reversed(self.offices):
            if office.controller in tied:
                return office.controller
        return None

    def get_controller(self):
        self.controller = self.determine_controller()
        return self.controller

    def has_empty_office(self):
        return any(office.controller is None for office in self.offices)

    def has_required_piece_shape(self, player, route):
        """Return whether the route has the piece required by the next office."""
        required_shape = self.get_next_open_office_shape()

        return any(
            post.owner_piece_shape == required_shape and post.owner == player
            for post in route.posts
        )

    def get_next_open_office_shape(self):
        """Return the next open office's shape, or ``None`` if the city is full."""
        for office in self.offices:
            if office.is_open():
                return office.shape
        return None

    def get_next_open_office_color(self):
        """Return the next open office's color, or ``None`` if the city is full."""
        for office in self.offices:
            if office.is_open():
                return office.color
        return None

    def eligible_swap_pairs(self, current_player, game=None):
        pairs = []
        for left_index in range(len(self.offices) - 1):
            left = self.offices[left_index]
            right = self.offices[left_index + 1]
            # By default, do not allow swapping into or from a place-adjacent (extra) office.
            # Exception: green cities on Map2 may allow swaps involving added offices.
            if left.place_adjacent_office or right.place_adjacent_office:
                allow_extra = False
                try:
                    if (
                        game is not None
                        and getattr(game, "selected_map", None) is not None
                        and game.selected_map.__class__.__name__ == "Map2"
                        and self.color == DARK_GREEN
                    ):
                        allow_extra = True
                except Exception:
                    allow_extra = False
                if not allow_extra:
                    continue
            if left.controller is None or right.controller is None:
                continue
            if left.controller is right.controller:
                continue
            if current_player in (left.controller, right.controller):
                pairs.append((left_index, left_index + 1))
        return pairs

    def check_if_eligible_to_swap_offices(self, current_player, game=None):
        return bool(self.eligible_swap_pairs(current_player, game))

    def swap_office_pair(self, current_player, pair, game=None):
        if pair not in self.eligible_swap_pairs(current_player, game):
            return False
        left_index, right_index = pair
        left, right = self.offices[left_index], self.offices[right_index]
        left.controller, right.controller = right.controller, left.controller
        # Older occupied offices can omit the physical shape. Resolve it from
        # the original slot before moving that piece into a differently shaped one.
        left.owner_piece_shape, right.owner_piece_shape = (
            right.owner_piece_shape or right.shape,
            left.owner_piece_shape or left.shape,
        )
        if game is not None and game.map_num == 3 and getattr(game, "britannia_rules_version", 0) == 1:
            current_player.sync_map3_priv_actions(game)
        return True

    def swap_offices(self, current_player, game=None):
        pairs = self.eligible_swap_pairs(current_player, game)
        return bool(pairs and self.swap_office_pair(current_player, pairs[0], game))

    def can_claim_additional_office(self, player, route, shape, game=None):
        standard_offices = [
            office for office in self.offices if not office.place_adjacent_office
        ]
        return (
            bool(standard_offices)
            and (game is None or green_city_has_room(game, self))
            and (
                self.color == DARK_GREEN
                or standard_offices[0].controller is not None
            )
            and any(
                post.owner is player and post.owner_piece_shape == shape
                for post in route.posts
            )
        )

    def claim_office_with_bonus_marker(self, player, shape="square", game=None):
        if game is not None and not green_city_has_room(game, self):
            raise ValueError("Green city has reached the ten-office house-rule limit")
        # Check if the player has the 'PlaceAdjacent' bonus marker and can't claim the next office
        # Use the bonus marker to create a new office to the left of the leftmost office
        new_office = self.create_new_office(player.color, shape)
        new_office.controller = player
        new_office.owner_piece_shape = shape
        new_office.color = player.color
        new_office.place_adjacent_office = True

        if self.color == DARK_GREEN:
            # Keep the printed six-slot city size while preserving every occupied office.
            num_owned_offices = sum(1 for office in self.offices if office.controller is not None)
            if game is not None and green_city_cap_enabled(game):
                self._trim_green_city_unused_slots()
            elif num_owned_offices < 6:
                empty_office = next(
                    office
                    for office in reversed(self.offices)
                    if office.controller is None
                )
                self.offices.remove(empty_office)

        self.update_city_size_based_on_offices()

        place_adjacent_bm = next(
            (bm for bm in player.bonus_markers if bm.type == "PlaceAdjacent"), None
        )
        if place_adjacent_bm:
            # Move the used bonus marker to the used list
            player.used_bonus_markers.append(place_adjacent_bm)
            player.bonus_markers.remove(place_adjacent_bm)

        if getattr(self, "messages_enabled", True):
            print(
                f"{COLOR_NAMES[player.color]} used 'PlaceAdjacent' bonus marker "
                f"to claim a new office in {self.name}."
            )

    def city_is_full(self):
        if self.color == DARK_GREEN:
            # For DARK_GREEN cities, the city is full if any office is occupied
            return any(office.controller is not None for office in self.offices)
        # For other cities, all offices must be occupied to be considered full
        return self.city_all_offices_occupied()

    def city_all_offices_occupied(self):
        return all(office.controller is not None for office in self.offices)

    def create_new_office(self, color, shape="square"):
        # Create a new office to the left of the leftmost office
        new_office = Office(shape, color, awards_points=False)
        self.offices.insert(0, new_office)  # Insert the new office at the beginning of the list
        return new_office

    def _trim_green_city_unused_slots(self):
        """Remove redundant empty slots, never occupied offices, in current Map 2."""
        occupied = sum(office.controller is not None for office in self.offices)
        # Green cities have six display placeholders, but after the sixth
        # office every occupied office is represented by exactly one slot.
        while len(self.offices) > max(6, occupied):
            empty_office = next(
                office for office in reversed(self.offices) if office.controller is None
            )
            self.offices.remove(empty_office)

    def has_office_owned_by(self, player):
        return any(office.controller == player for office in self.offices)

    def claim_green_city(self, game, shape):
        player = game.current_player
        if not player.has_personal_supply(shape) or not green_city_has_room(game, self):
            return False
        rightmost_occupied = max(
            (
                index
                for index, office in enumerate(self.offices)
                if office.controller is not None
            ),
            default=-1,
        )
        target_index = rightmost_occupied + 1
        if target_index >= len(self.offices):
            self.add_office(Office(shape, "WHITE", 0))
        office = self.offices[target_index]
        office.shape = shape
        office.controller = player
        office.owner_piece_shape = shape
        if shape == "square":
            player.personal_supply_squares -= 1
        else:
            player.personal_supply_circles -= 1
        if green_city_cap_enabled(game):
            self._trim_green_city_unused_slots()
        self.update_city_size_based_on_offices()
        return True

class Upgrade:
    def __init__(self, city_name, upgrade_type, x_pos, y_pos, width, height):
        self.city_name = city_name
        self.upgrade_type = upgrade_type
        self.x_pos = x_pos
        self.y_pos = y_pos
        self.width = width
        self.height = height

        self.circle_data = [
            {"color": WHITE, "value": 7, "owner": None},
            {"color": ORANGE, "value": 8, "owner": None},
            {"color": PINK, "value": 9, "owner": None},
            {"color": BLACK, "value": 11, "owner": None}
        ]

    def get_special_prestige_points_for_player(self, player):
        return sum(circle['value'] for circle in self.circle_data if circle['owner'] == player)

    def can_claim_prestige(self, player, value=None):
        player_privilege_index = PRIVILEGE_COLORS.index(player.privilege)
        for circle in self.circle_data:
            circle_color_name = COLOR_NAMES.get(circle["color"])
            if (
                (value is None or circle["value"] == value)
                and
                circle["owner"] is None
                and circle_color_name in PRIVILEGE_COLORS
                and player_privilege_index >= PRIVILEGE_COLORS.index(circle_color_name)
            ):
                return True
        return False

    def claim_prestige(self, player, value):
        if not self.can_claim_prestige(player, value):
            return False
        circle = next(
            circle for circle in self.circle_data if circle["value"] == value
        )
        circle["owner"] = player
        circle["color"] = player.color
        return True

    def claim_highest_prestige(self, player):
        # Log player details and privileges
        messages_enabled = getattr(self, "messages_enabled", True)
        if messages_enabled:
            print(
                f"Player's Color: {COLOR_NAMES[player.color]}, "
                f"Player's Privilege: {player.privilege}"
            )

        player_privilege_color = player.privilege

        # Check if the player's privilege allows claiming the circle
        try:
            player_privilege_index = PRIVILEGE_COLORS.index(player_privilege_color)
        except ValueError:
            if messages_enabled:
                print(
                    f"Player's privilege color {player_privilege_color} not found in "
                    "PRIVILEGE_COLORS."
                )
            return False

        # Check each circle in decreasing order of value
        for circle in sorted(self.circle_data, key=lambda x: x["value"], reverse=True):
            # Log circle details
            if messages_enabled:
                print(f"Checking Circle: {circle}")

            # Map RGB to its string name
            circle_color_name = COLOR_NAMES.get(circle["color"])
            if circle_color_name not in PRIVILEGE_COLORS:
                continue

            # Circle's privilege index
            circle_privilege_index = PRIVILEGE_COLORS.index(circle_color_name)

            if circle["owner"] is None and player_privilege_index >= circle_privilege_index:
                circle["owner"] = player
                # Change the circle color to the player's RGB to indicate ownership
                circle["color"] = player.color
                if messages_enabled:
                    print(
                        "Circle claimed by player. Circle color changed to "
                        f"{COLOR_NAMES[player.color]}."
                    )
                return True
        return False


class Office:
    def __init__(self, shape, color, awards_points=0):
        self.shape = shape  # "circle" or "square"
        self.color = color
        # Ownership changes the drawn color; retain the printed privilege for
        # headless observations and rules explanations.
        self.printed_privilege = color if isinstance(color, str) else None
        self.awards_points = awards_points
        self.controller = None  # Initialize controller as None
        self.owner_piece_shape = None
        self.place_adjacent_office = False
    def is_open(self):
        """Return True if the office is unclaimed."""
        return self.controller is None


class Route:
    def __init__(
        self,
        cities,
        num_posts,
        has_bonus_marker=False,
        permanent_bm_type=None,
        required_circles=0,
        color=WHITE,
        region=None,
    ):
        self.cities = cities
        for city in cities:
            city.add_route(self)
        self.num_posts = num_posts
        self.has_bonus_marker = has_bonus_marker
        self.has_permanent_bm_type = permanent_bm_type
        self.bonus_marker = None
        self.permanent_bonus_marker = None
        self.required_circles = required_circles  # Number of posts that must be circles
        self.color = color
        self.region = region
        self.posts = self.create_posts()
        self.tribute_owners = []
        self.block_marker_owners = []

        if self.has_permanent_bm_type:
            self.assign_map_permanent_bonus_marker(self.has_permanent_bm_type)

    def create_posts(self, buffer=0.12):
        city1, city2 = self.cities
        posts = []
        # Pre-calculate differences for position calculation
        x_diff = city2.midpoint[0] - city1.midpoint[0]
        y_diff = city2.midpoint[1] - city1.midpoint[1]

        for i in range(1, self.num_posts + 1):
            t = buffer + (1 - 2 * buffer) * (i / (self.num_posts + 1))

            # Calculate position based on interpolated values
            pos = (city1.midpoint[0] + t * x_diff, city1.midpoint[1] + t * y_diff)

            # Determine if the post requires a specific shape
            required_shape = "circle" if i <= self.required_circles else None
            posts.append(Post(pos, required_shape=required_shape, region=self.region))

        return posts

    def has_tradesmen(self):
        return any(post.owner is not None for post in self.posts)

    def has_empty_office_in_cities(self):
        city1, city2 = self.cities
        return city1.has_empty_office() or city2.has_empty_office()

    def is_controlled_by(self, player):
        return all(post.owner == player for post in self.posts)

    def assign_map_new_bonus_marker(self, bm_type):
        if not self.bonus_marker:
            self.bonus_marker = BonusMarker(bm_type)
            self.has_bonus_marker = True
        elif getattr(self, "messages_enabled", True):
            print(
                f"Route between {self.cities[0].name} and {self.cities[1].name} "
                "already has a bonus marker assigned"
            )

    def assign_map_permanent_bonus_marker(self, bm_type):
        if not self.bonus_marker:
            self.permanent_bonus_marker = BonusMarker(bm_type)
        elif getattr(self, "messages_enabled", True):
            print(
                f"Route between {self.cities[0].name} and {self.cities[1].name} "
                "already has a bonus marker assigned"
            )

    def contains_a_circle(self):
        return any(post.owner_piece_shape == "circle" for post in self.posts)

    def establish_tribute_on_route(self, player):
        self.tribute_owners.append(player)

    def establish_blocked_route(self, player):
        self.block_marker_owners.append(player)
        for post in self.posts:
            post.blocked_bm = True


class BonusMarker:
    def __init__(self, type, owner=None):
        self.type = type
        self.owner = owner
        self.position = (0, 0)

    def handle_move3(self, game):
        game.waiting_for_bm_move3 = True
        game.current_player.pieces_to_pickup = 3
        if game.interactive_errors:
            print(
                "You can now move up to 3 opponent's pieces. "
                "Click on an opponent's piece to move it."
            )

    def handle_3_actions(self, current_player):
        current_player.grant_actions(3)

    def handle_4_actions(self, current_player):
        current_player.grant_actions(4)


class Post:
    def __init__(self, position, owner=None, required_shape=None, region=None):
        self.pos = position
        self.owner = owner  # This represents the player who owns the post.
        self.owner_piece_shape = None  # This represents the player who owns the post.
        self.circle_color = TAN
        self.square_color = TAN
        self.required_shape = required_shape
        self.region = region
        self.blocked_bm = False

    def reset_post(self):
        self.circle_color = TAN
        self.square_color = TAN
        self.owner = None
        self.owner_piece_shape = None

    def valid_post_to_displace_to(self):
        self.circle_color = WHITE
        self.square_color = WHITE

    def is_owned(self):
        return self.owner is not None

    def can_be_claimed_by(self, shape):
        return self.owner is None and (self.required_shape is None or self.required_shape == shape)

    def claim(self, player, shape):
        if shape == "circle":
            self.circle_color = player.color
            self.square_color = TAN
        else:
            self.square_color = player.color
            self.circle_color = TAN
        self.owner = player
        self.owner_piece_shape = shape
