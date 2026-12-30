# player_attributes.py

from game.income_rules import legacy_bank_all_replay_player_enabled
from game.setup import starting_inventory
from map_data.constants import (
    ACTIONS_MAX_VALUES,
    BANK_MAX_VALUES,
    BOOK_OF_KNOWLEDGE_MAX_VALUES,
    CITY_KEYS_MAX_VALUES,
    COLOR_NAMES,
    PRIVILEGE_COLORS,
    UPGRADE_MAX_VALUES,
    UPGRADE_METHODS_MAP,
)


def valid_region_transition(start_region, target_region):
    if start_region is None:
        return target_region is None
    if start_region in ("Wales", "Scotland"):
        return target_region in (start_region, None)
    return False


def _piece_count(squares, circles, shape):
    if shape == "square":
        return squares
    if shape == "circle":
        return circles
    raise ValueError(f"Unknown piece shape: {shape!r}")


class Player:
    def __init__(self, color, order, messages_enabled=True):
        self.color = color
        self.order = order
        self.messages_enabled = messages_enabled
        self.score = 0  # Initial score
        self.final_score = 0
        self.final_score_breakdown = {}
        # The silver plate to store bonus markers for the end of the turn
        self.bonus_markers = []
        self.used_bonus_markers = []
        self.mission_card = None
        self.tiles = []
        self.holding_pieces = []
        self.pieces_to_pickup = 0
        self.pieces_to_place = 0

        # The available abilities with their starting values
        self.keys_index = 0
        self.keys = 1
        self.privilege = "WHITE"
        self.book = 2
        self.actions_index = 0
        self.actions = ACTIONS_MAX_VALUES[0]
        self.actions_remaining = ACTIONS_MAX_VALUES[0]
        self.actions_at_turn_start = self.actions_remaining
        self.actions_granted_this_turn = 0
        self.consecutive_paid_move_actions = 0
        self.paid_actions_spent_this_turn = 0
        self.paid_move_actions_spent_this_turn = 0
        self.pending_move_claim_route_slots = frozenset()
        self.rewarded_move_focus_route_slots = frozenset()
        # Public engine provenance is separate from training reward bookkeeping.
        self.visible_move_claim_route_slots = frozenset()
        self.visible_move_focus_route_slots = frozenset()
        self.bank = 3

        inventory = starting_inventory(order)
        self.general_stock_squares = inventory.general_stock_squares
        self.general_stock_circles = inventory.general_stock_circles
        self.personal_supply_squares = inventory.personal_supply_squares
        self.personal_supply_circles = inventory.personal_supply_circles

        self.ending_turn = False

        self.brown_priv_count = 0
        self.blue_priv_count = 0
        self.london_priv_count = 0

    def start_turn(self, extra_actions=0):
        if extra_actions < 0:
            raise ValueError("extra_actions cannot be negative")
        self.actions_remaining = self.actions + extra_actions
        self.actions_at_turn_start = self.actions_remaining
        self.actions_granted_this_turn = 0
        self.consecutive_paid_move_actions = 0
        self.paid_actions_spent_this_turn = 0
        self.paid_move_actions_spent_this_turn = 0
        self.pending_move_claim_route_slots = frozenset()
        self.visible_move_claim_route_slots = frozenset()
        self.ending_turn = False

    @property
    def locked_ability_traders(self):
        return (
            len(CITY_KEYS_MAX_VALUES)
            - 1
            - self.keys_index
            + len(ACTIONS_MAX_VALUES)
            - 1
            - self.actions_index
            + len(PRIVILEGE_COLORS)
            - 1
            - PRIVILEGE_COLORS.index(self.privilege)
            + len(BANK_MAX_VALUES)
            - 1
            - BANK_MAX_VALUES.index(self.bank)
        )

    @property
    def locked_ability_merchants(self):
        return len(BOOK_OF_KNOWLEDGE_MAX_VALUES) - 1 - BOOK_OF_KNOWLEDGE_MAX_VALUES.index(self.book)

    def spend_action(self, *, is_move=False):
        if self.actions_remaining <= 0:
            raise RuntimeError(f"Player {self.order} has no actions remaining")
        self.actions_remaining -= 1
        self.paid_actions_spent_this_turn += 1
        self.visible_move_claim_route_slots = frozenset()
        if is_move:
            self.consecutive_paid_move_actions += 1
            self.paid_move_actions_spent_this_turn += 1
        else:
            self.consecutive_paid_move_actions = 0

    def grant_actions(self, count):
        if count < 0:
            raise ValueError("count cannot be negative")
        self.actions_remaining += count
        self.actions_granted_this_turn += count

    def forfeit_remaining_actions(self):
        self.actions_remaining = 0
        self.actions_granted_this_turn = 0

    def refresh_map3_priv_actions(self, game):
        """Reset each city's permission at the start of a new turn."""
        if getattr(game, "britannia_rules_version", 0) == 0:
            # Historical recordings used majority city control and only
            # refreshed regional grants at turn start.
            controllers = {
                city.name: city.get_controller()
                for city in game.selected_map.cities
                if city.name in {"Cardiff", "Carlisle", "London"}
            }
            game.cardiff_priv = controllers.get("Cardiff")
            game.carlisle_priv = controllers.get("Carlisle")
            game.london_priv = controllers.get("London")
            self.brown_priv_count = int(game.cardiff_priv is self)
            self.blue_priv_count = int(game.carlisle_priv is self)
            self.london_priv_count = int(game.london_priv is self)
            return
        game.regional_permissions_spent = frozenset()
        self.sync_map3_priv_actions(game)

    def sync_map3_priv_actions(self, game):
        """Update current ownership without restoring a used permission."""

        # Regional permission belongs to the highest-valued occupied office,
        # not necessarily the player who controls the city for scoring.
        permission_cities = {"Cardiff", "London"}
        if game.map_num == 3 and len(game.players) > 3:
            permission_cities.add("Carlisle")
        permission_owners = {
            city.name: next(
                (
                    office.controller
                    for office in reversed(city.offices)
                    if office.controller is not None
                ),
                None,
            )
            for city in game.selected_map.cities
            if city.name in permission_cities
        }
        game.cardiff_priv = permission_owners.get("Cardiff")
        game.carlisle_priv = permission_owners.get("Carlisle")
        game.london_priv = permission_owners.get("London")

        self.brown_priv_count = int(
            game.cardiff_priv is self and "Cardiff" not in game.regional_permissions_spent
        )
        self.blue_priv_count = int(
            game.carlisle_priv is self and "Carlisle" not in game.regional_permissions_spent
        )
        self.london_priv_count = int(
            game.london_priv is self and "London" not in game.regional_permissions_spent
        )

    def start_move(self):
        # Start a new move by setting pieces to place equal to book value
        self.pieces_to_pickup = self.book
        self.holding_pieces = []
        if self.messages_enabled:
            print(f"Starting move: you can move up to {self.book} pieces.")

    def pick_up_piece(self, post):
        # Pick up a piece from the post if under the limit
        if self.pieces_to_pickup > 0 and post.owner_piece_shape:
            self.holding_pieces.append((post.owner_piece_shape, post.owner, post.region))
            self.pieces_to_pickup -= 1
            if self.messages_enabled:
                region = f" from {post.region} region" if post.region else ""
                print(
                    f"Picked up Player {COLOR_NAMES[post.owner.color]}'s "
                    f"{post.owner_piece_shape}{region}. "
                    f"{self.pieces_to_pickup} moves left."
                )
            post.reset_post()
        else:
            message = (
                "No more pieces can be picked up this turn."
                if self.pieces_to_pickup <= 0
                else "This post is empty."
            )
            if self.messages_enabled:
                print(message)

    def place_piece(self, post, shape):
        if not self.holding_pieces:
            if self.messages_enabled:
                print("No pieces to place.")
            return False

        shape_to_place, owner_to_place, origin_region = self.holding_pieces[0]

        # Check if the post has a specific required shape
        if post.required_shape and post.required_shape != shape:
            if self.messages_enabled:
                print(
                    f"Cannot place a {shape} on this post. "
                    f"This post requires a {post.required_shape}."
                )
            return False

        # Check if the placement is valid based on the regions
        if self.is_valid_region_transition(origin_region, post.region):
            if shape_to_place == shape:
                if self.messages_enabled:
                    print(
                        f"Please place Player {COLOR_NAMES[owner_to_place.color]}'s "
                        f"{shape_to_place}."
                    )
                    print(f"[{self.actions_remaining}] {COLOR_NAMES[self.color]} placed a piece")
                post.claim(owner_to_place, shape_to_place)
                self.holding_pieces.pop(0)
                if self.messages_enabled:
                    print(
                        f"Placed Player {COLOR_NAMES[owner_to_place.color]}'s "
                        f"{shape_to_place} on the board."
                    )
                return True
        else:
            if self.messages_enabled:
                print("Invalid placement: Cannot move piece between incompatible regions.")

        # If the next piece to place is available
        if self.holding_pieces:
            next_shape, next_owner, _ = self.holding_pieces[0]
            if self.messages_enabled:
                print(
                    "The next piece to place must be Player "
                    f"{COLOR_NAMES[next_owner.color]}'s {next_shape}."
                )
        return False

    def is_valid_region_transition(self, start_region, target_region):
        return valid_region_transition(start_region, target_region)

    def finish_move(self):
        # End the move process if no pieces are being held
        if not self.holding_pieces:
            if self.messages_enabled:
                print("Move completed.")
            self.pieces_to_pickup = 0  # Clear the move commitment
            self.pieces_to_place = 0  # Clear the move commitment
        else:
            if self.messages_enabled:
                print("You still have pieces to place. Finish your move.")

    def upgrade_keys(self):
        if self.messages_enabled:
            print("Upgrade Keys called")
        if self.keys < max(CITY_KEYS_MAX_VALUES):
            self.keys_index += 1
            self.keys = CITY_KEYS_MAX_VALUES[self.keys_index]
        else:
            if self.messages_enabled:
                print("City_Keys is already at its maximum level!")

    def upgrade_actions(self):
        # Check if we can upgrade
        if self.actions_index + 1 < len(ACTIONS_MAX_VALUES):
            previous_actions = self.actions  # store the previous value of actions

            self.actions_index += 1
            self.actions = ACTIONS_MAX_VALUES[self.actions_index]

            # Grant the newly unlocked action immediately.
            if self.actions > previous_actions:
                self.grant_actions(1)
        else:
            if self.messages_enabled:
                print("Actions are already at maximum!")

    def upgrade_privilege(self):
        if self.messages_enabled:
            print("Upgrade priv called")
        if PRIVILEGE_COLORS.index(self.privilege) < len(PRIVILEGE_COLORS) - 1:
            self.privilege = PRIVILEGE_COLORS[PRIVILEGE_COLORS.index(self.privilege) + 1]
        else:
            if self.messages_enabled:
                print("Privilege is already at its maximum level!")

    def upgrade_book(self):
        if self.messages_enabled:
            print("Upgrade book called")
        if self.book < max(BOOK_OF_KNOWLEDGE_MAX_VALUES):
            self.book = BOOK_OF_KNOWLEDGE_MAX_VALUES[
                BOOK_OF_KNOWLEDGE_MAX_VALUES.index(self.book) + 1
            ]
        else:
            if self.messages_enabled:
                print("Book_of_Knowledge is already at its maximum level!")

    def upgrade_bank(self):
        if self.messages_enabled:
            print("Upgrade bank called")
        current_index = BANK_MAX_VALUES.index(self.bank)
        if current_index < len(BANK_MAX_VALUES) - 1:
            self.bank = BANK_MAX_VALUES[current_index + 1]
        else:
            if self.messages_enabled:
                print("Bank is already at its maximum level!")

    def perform_upgrade(self, upgrade_type):
        method_name = UPGRADE_METHODS_MAP[upgrade_type.lower()]
        current_value = getattr(self, upgrade_type.lower())
        max_value = UPGRADE_MAX_VALUES.get(upgrade_type.lower())

        if current_value != max_value:
            upgrade_function = getattr(self, method_name)
            upgrade_function()

            if upgrade_type.lower() in ["keys", "privilege", "actions", "bank"]:
                self.personal_supply_squares += 1
            elif upgrade_type.lower() == "book":
                self.personal_supply_circles += 1

            # Bonus-marker upgrades do not spend actions or switch players here.
            return True
        if self.messages_enabled:
            print(
                f"{upgrade_type} is already at its maximum value for player "
                f"{COLOR_NAMES[self.color]}."
            )
        return False

    def has_unlocked_key(self, index):
        return self.keys_index + 1 > index

    def has_unlocked_privilege(self, index):
        return PRIVILEGE_COLORS.index(self.privilege) >= index

    def has_unlocked_book(self, index):
        return self.book > index + 1

    def has_unlocked_action(self, index):
        return self.actions_index >= index

    def has_unlocked_bank(self, index):
        # If the player's bank is 50, then all slots are unlocked
        if self.bank == 50:
            return True
        # For other bank values, compare only if the value at the given index is an integer
        if isinstance(BANK_MAX_VALUES[index], int):
            return self.bank >= BANK_MAX_VALUES[index]
        return False  # For any other cases

    def income_action(self, num_squares=0, num_circles=0, tribute_income=False):
        if num_squares < 0 or num_circles < 0:
            raise ValueError("Income counts cannot be negative")
        total = num_squares + num_circles
        if total == 0:
            raise ValueError("Income must transfer at least one tradesman")
        if num_squares > self.general_stock_squares:
            raise ValueError("Not enough traders in general stock")
        if num_circles > self.general_stock_circles:
            raise ValueError("Not enough merchants in general stock")
        if (
            self.bank == 50
            and not tribute_income
            and not legacy_bank_all_replay_player_enabled(self)
            and (
                num_squares != self.general_stock_squares
                or num_circles != self.general_stock_circles
            )
        ):
            raise ValueError("Bank C Income must take all Traders and Merchants in General Stock")
        if self.bank != 50 and total > self.bank:
            raise ValueError(
                f"Income exceeds Bank capacity: requested {total}, capacity {self.bank}"
            )

        self.general_stock_circles -= num_circles
        self.personal_supply_circles += num_circles
        self.general_stock_squares -= num_squares
        self.personal_supply_squares += num_squares
        if not tribute_income:
            self.spend_action()

    def add_1_income(self, shape):
        if shape == "square" and self.general_stock_squares > 0:
            self.general_stock_squares -= 1
            self.personal_supply_squares += 1
        elif shape == "circle" and self.general_stock_circles > 0:
            self.general_stock_circles -= 1
            self.personal_supply_circles += 1
        else:
            raise ValueError(f"No {shape} is available in general stock")

    def player_can_claim_office(self, office_color):
        """Check if a player can claim an office of the specified color."""
        allowed_office_colors = PRIVILEGE_COLORS[: PRIVILEGE_COLORS.index(self.privilege) + 1]
        return office_color in allowed_office_colors

    def has_general_stock(self, shape):
        return _piece_count(self.general_stock_squares, self.general_stock_circles, shape) > 0

    def has_personal_supply(self, shape):
        return _piece_count(self.personal_supply_squares, self.personal_supply_circles, shape) > 0


class DisplacedPlayer:
    def __init__(self):
        self.reset_displaced_player()

    def reset_displaced_player(self):
        self.player = None
        self.displaced_shape = None
        self.played_displaced_shape = False
        self.use_optional_displaced_shape = False
        self.total_pieces_to_place = 0

    def populate_displaced_player(self, game, player, displaced_shape):
        self.player = player
        self.displaced_shape = displaced_shape
        if self.displaced_shape == "square":
            self.total_pieces_to_place = 2
            if game.OneDisplacedPieceOwner == self.player:
                self.total_pieces_to_place = 3
        elif self.displaced_shape == "circle":
            self.total_pieces_to_place = 3
        else:
            raise ValueError(f"Unknown displaced piece shape: {displaced_shape!r}")

    def all_pieces_placed(self):
        return self.total_pieces_to_place == 0 and self.played_displaced_shape

    def has_general_stock(self, shape):
        return self.player.has_general_stock(shape)

    def is_general_stock_empty(self):
        return self.player.general_stock_squares == 0 and self.player.general_stock_circles == 0

    def has_personal_supply(self, shape):
        return self.player.has_personal_supply(shape)

    def is_personal_supply_empty(self):
        return self.player.personal_supply_squares == 0 and self.player.personal_supply_circles == 0
