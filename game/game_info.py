import random
from collections import Counter

from game.action_codec import DEFAULT_ACTION_CODEC, ActionCodecError
from game.action_execution import execute_action
from game.action_legality import has_usable_turn_end_marker
from game.action_schema import TILE_TYPES
from game.game_actions import InvalidActionError
from game.income_rules import (
    legacy_partial_bank_all_index,
    replay_legacy_bank_all_income,
    legacy_bank_all_replay_enabled,
)
from game.legal_actions import get_legal_actions
from game.setup import validate_game_configuration
from game.structured_actions import ControlInteraction, IncomeInteraction
from game.turn_state import TurnPhase, TurnStateError
from map_data.constants import (
    BLUE,
    COLOR_NAMES,
    GREEN,
    PURPLE,
    RED,
    UPGRADE_MAX_VALUES,
    YELLOW,
)
from map_data.map1 import Map1
from map_data.map2 import Map2
from map_data.map3 import Map3
from player_info.player_attributes import DisplacedPlayer, Player

GAME_END_SCORE = 20
GREEN_CITY_SKIP_INDEX = DEFAULT_ACTION_CODEC.encode(ControlInteraction(0))


def is_recorded_green_city_skip(game, event):
    return type(event) is int and event == GREEN_CITY_SKIP_INDEX and game.green_city_bonus_active


def apply_replay_action(game, index):
    # Replay may represent an optional transition that is not a model action.
    if is_recorded_green_city_skip(game, index):
        game.decline_green_city_bonus()
    elif legacy_partial_bank_all_index(game, index):
        with replay_legacy_bank_all_income(game):
            game.apply_ai_action(index)
    else:
        game.apply_ai_action(index)


class Game:
    def __init__(
        self,
        map_num,
        num_players,
        seed=None,
        interactive_errors=True,
        use_mission_cards=False,
        use_emperors_favour=False,
        bonus_marker_supply=None,
        randomize_starting_bonus_marker_locations=False,
        explicit_bonus_end_turn=True,
        britannia_rules_version=1,
        green_city_tribute_rules_version=2,
    ):
        if type(britannia_rules_version) is not int or britannia_rules_version not in (0, 1):
            raise ValueError("Unsupported Britannia rules version")
        if type(
            green_city_tribute_rules_version
        ) is not int or green_city_tribute_rules_version not in (0, 1, 2):
            raise ValueError("Unsupported green-city rules version")
        if type(explicit_bonus_end_turn) is not bool:
            raise ValueError("Explicit bonus end-turn policy must be boolean")
        validate_game_configuration(map_num, num_players)
        if use_mission_cards and map_num != 1:
            raise ValueError("Mission Cards can only be enabled on map 1")

        self.seed = seed
        self.explicit_bonus_end_turn = explicit_bonus_end_turn
        self.britannia_rules_version = britannia_rules_version if map_num == 3 else 0
        self.green_city_tribute_rules_version = (
            green_city_tribute_rules_version if map_num == 2 else 0
        )
        self.rng = random.Random(seed)
        self.ai_model = None
        self.interactive_errors = interactive_errors
        self.map_num = map_num
        self.use_mission_cards = use_mission_cards
        self.use_emperors_favour = use_emperors_favour
        # Public setup provenance; unknown historical setups are not safe
        # for observer-only route planning.
        # Randomized starter *locations* leave the public starter multiset
        # unchanged. Only an explicit/custom draw supply is unknown here.
        self.route_planning_standard_supply = bonus_marker_supply is None
        self.selected_map = self.assign_map(map_num, num_players)
        self._observation_structure_revision = 0
        self.normal_move_pre_board_snapshot = None
        if randomize_starting_bonus_marker_locations:
            self.selected_map.randomize_starting_bonus_marker_locations()
        self._post_catalogue = tuple(
            (route, post) for route in self.selected_map.routes for post in route.posts
        )
        if bonus_marker_supply is not None:
            self.selected_map.configure_bonus_marker_supply(bonus_marker_supply)
        self.num_players = num_players

        self.players = self.create_players(num_players)
        self.set_interactive_errors(interactive_errors)
        self.current_player_index = 0
        self.current_player = self.players[self.current_player_index]
        self.active_player = self.current_player_index
        self.turn_number = 1
        self.round_number = 1
        self.replace_bonus_marker = 0
        self.pending_bonus_markers = []
        self.bonus_pool_exhausted_during_claim = False

        self.displaced_player = DisplacedPlayer()
        self.waiting_for_displaced_player = False

        self.east_west_completed_count = 0
        self.players_who_completed_east_west = (
            set()
        )  # Track players who have completed the connection

        self.waiting_for_bm_swap_office = False
        self.waiting_for_bm_place_adjacent = False
        self.waiting_for_bm_upgrade_ability = False
        self.waiting_for_bm_move_any_2 = False
        self.waiting_for_bm_move3 = False

        self.waiting_for_bm_exchange_bm = False
        self.pending_exchange_marker = None
        # Publicly revealed, turn-local exchange facts for AI preference only.
        # Exact human legality and replay do not depend on this memory.
        self.observed_exchange_noops = None
        self.exchange_target_player = None
        self.waiting_for_bm_tribute_trading_post = False
        self.waiting_for_bm_block_trade_route = False

        self.waiting_for_bm_green_city = False
        self.waiting_for_place2_from_route = False
        self.pending_route_piece_choices = []
        self.waiting_for_place2_in_scotland_or_wales = False
        self.pending_britannia_place2 = False

        self.tile_to_buy = None
        self.waiting_for_buy_tile_with_bm = False
        self.first_bm_to_spend_on_tile = None
        self.pending_income_favour_owner = None
        self.pending_tribute_income_owners = []

        self.original_route_of_displacement = None
        self.all_empty_posts = []
        self.tile_pool = []
        if self.use_emperors_favour:
            self.initialize_tile_pool()
        self.tile_rects = []

        self.current_full_cities_count = 0

        self.cardiff_priv = None
        self.carlisle_priv = None
        self.london_priv = None
        if map_num == 3 and britannia_rules_version == 1:
            self.regional_permissions_spent = frozenset()

        self.DisplaceAnywhereOwner = None
        self.OneActionOwner = None
        self.OneIncomeIfOthersIncomeOwner = None
        self.OneDisplacedPieceOwner = None
        self.FourPtsPerOwnedCityOwner = None
        self.SevenPtsPerCompletedAbilityOwner = None

        self.game_end = False
        self.game_end_pending_immediate_resolution = False

    def create_players(self, num_players):
        colors = [GREEN, BLUE, PURPLE, RED, YELLOW]
        players = []

        for i, color in enumerate(colors[:num_players]):
            new_player = Player(color, i + 1, messages_enabled=self.interactive_errors)
            new_player.start_turn()

            if self.use_mission_cards:
                self.selected_map.assign_mission_cards(
                    new_player
                )  # Assign a mission card to the player

            players.append(new_player)

        return players

    def set_interactive_errors(self, enabled):
        """Configure interactive console messages for this game and its pieces."""
        self.interactive_errors = bool(enabled)
        self.selected_map.set_messages_enabled(self.interactive_errors)
        for player in self.players:
            player.messages_enabled = self.interactive_errors

    def initialize_tile_pool(self):
        tiles = list(TILE_TYPES)
        self.rng.shuffle(tiles)
        self.tile_pool.extend(tiles[: self.num_players])

    def assign_map(self, map_num, num_players):
        if map_num == 1:
            return Map1(num_players, rng=self.rng)
        if map_num == 2:
            return Map2(rng=self.rng)
        if map_num == 3:
            return Map3(num_players, rng=self.rng)
        return None

    @property
    def route_pieces_before_tribute(self):
        """Set aside the two route pieces before their owner can draw Tribute."""
        return bool(
            self.pending_route_piece_choices
            and self.current_player in self.pending_tribute_income_owners
        )

    @property
    def pending_workflows(self):
        workflows = []
        tribute_response_pending = (
            bool(self.pending_tribute_income_owners) and not self.route_pieces_before_tribute
        )
        if self.waiting_for_displaced_player:
            workflows.append(TurnPhase.DISPLACEMENT)
        if self.waiting_for_buy_tile_with_bm:
            workflows.append(TurnPhase.BUY_TILE_PAYMENT)
        if self.pending_income_favour_owner is not None:
            workflows.append(TurnPhase.INCOME_FAVOUR_RESPONSE)
        if tribute_response_pending:
            workflows.append(TurnPhase.TRIBUTE_INCOME_RESPONSE)
        if self.waiting_for_bm_place_adjacent:
            workflows.append(TurnPhase.PLACE_ADJACENT_ROUTE)
        if self.pending_route_piece_choices and not tribute_response_pending:
            workflows.append(TurnPhase.PERMANENT_ROUTE_PIECE_SELECTION)
        if self.pending_britannia_place2 and not tribute_response_pending:
            workflows.append(TurnPhase.PERMANENT_ROUTE_PIECE_SELECTION)
        if self.replacement_marker_workflow_pending:
            workflows.append(TurnPhase.REPLACE_BONUS_MARKERS)

        bonus_pending = any(
            (
                self.waiting_for_bm_swap_office,
                self.waiting_for_bm_upgrade_ability,
                self.waiting_for_bm_move_any_2,
                self.waiting_for_bm_move3,
                self.waiting_for_bm_exchange_bm,
                self.waiting_for_bm_tribute_trading_post,
                self.waiting_for_bm_block_trade_route,
                self.waiting_for_bm_green_city,
                self.waiting_for_place2_from_route,
                self.waiting_for_place2_in_scotland_or_wales,
            )
        )
        # Tribute precedes placements, but a claimant drawing Tribute must
        # first set aside the pieces promised by Eastern Hanseatic's Place 2.
        if bonus_pending and not tribute_response_pending:
            workflows.append(TurnPhase.BONUS_MARKER_CHOICE)
        elif self.current_player.holding_pieces and not tribute_response_pending:
            workflows.append(TurnPhase.MOVE_PIECES)

        return tuple(workflows)

    @property
    def immediate_pending_workflows(self):
        """Return workflows that must resolve before turn advancement or game end."""
        return tuple(
            workflow
            for workflow in self.pending_workflows
            if workflow != TurnPhase.REPLACE_BONUS_MARKERS
        )

    @property
    def has_pending_immediate_workflow(self):
        """Whether a mandatory in-progress interaction is awaiting resolution."""
        return bool(self.immediate_pending_workflows)

    @property
    def replacement_marker_workflow_pending(self):
        """Whether end-of-turn bonus-marker replacement is currently required."""
        return (
            not self.game_end
            and self.replace_bonus_marker > 0
            and self.current_player.actions_remaining == 0
        )

    @property
    def may_advance_player(self):
        """Whether the active player's turn is complete and may advance."""
        return self.turn_phase == TurnPhase.TURN_COMPLETE and (
            not getattr(self, "explicit_bonus_end_turn", False)
            or self.current_player.ending_turn
            or not has_usable_turn_end_marker(self)
        )

    @property
    def may_finish_game(self):
        """Whether no immediate workflow must resolve before final scoring."""
        return not self.has_pending_immediate_workflow

    @property
    def turn_phase(self):
        if self.game_end:
            return TurnPhase.GAME_OVER
        immediate_workflows = self.immediate_pending_workflows
        if len(immediate_workflows) > 1:
            names = ", ".join(workflow.value for workflow in immediate_workflows)
            raise TurnStateError(f"Conflicting pending workflows: {names}")
        if immediate_workflows:
            return immediate_workflows[0]
        if self.replacement_marker_workflow_pending:
            return TurnPhase.REPLACE_BONUS_MARKERS
        if self.current_player.actions_remaining == 0:
            return TurnPhase.TURN_COMPLETE
        return TurnPhase.ACTIONS

    def advance_turn(self):
        if not self.may_advance_player:
            raise TurnStateError(f"Cannot advance player during phase {self.turn_phase.value}")

        previous_player = self.current_player
        previous_player.ending_turn = False
        previous_player.actions_granted_this_turn = 0
        previous_player.visible_move_claim_route_slots = frozenset()
        self.current_player_index = (self.current_player_index + 1) % len(self.players)
        self.turn_number += 1
        self.observed_exchange_noops = None
        if self.current_player_index == 0:
            self.round_number += 1
        self.current_player = self.players[self.current_player_index]
        extra_actions = 1 if self.OneActionOwner == self.current_player else 0
        self.current_player.start_turn(extra_actions=extra_actions)
        self.active_player = self.current_player_index

        if self.map_num == 3:
            self.current_player.refresh_map3_priv_actions(self)

    def switch_player_if_needed(self):
        if self.may_advance_player:
            self.advance_turn()
            return True
        return False

    def get_legal_actions(self):
        """Return authoritative structured legal interactions."""
        return get_legal_actions(self)

    def mark_observation_structure_changed(self):
        """Invalidate cached observation structure after a rare board-layout change."""
        self._observation_structure_revision = (
            getattr(self, "_observation_structure_revision", 0) + 1
        )

    def capture_normal_move_pre_board_snapshot(self):
        """Freeze route/post occupancy before a normal Move or Move Any 2 starts."""
        if self.normal_move_pre_board_snapshot is not None:
            raise TurnStateError("A normal Move board snapshot is already active")
        self.normal_move_pre_board_snapshot = tuple(
            tuple((post.owner, post.owner_piece_shape) for post in route.posts)
            for route in self.selected_map.routes
        )

    def clear_normal_move_pre_board_snapshot(self):
        self.normal_move_pre_board_snapshot = None

    def ai_action_mask(self):
        """Return the authoritative 768-entry AI action mask."""
        return DEFAULT_ACTION_CODEC.create_mask(self.get_legal_actions())

    def apply_structured_action(self, action, *, block_payment=None, replay_marker=False):
        """Validate and execute one structured interaction."""
        legal = (
            get_legal_actions(self, pre_replacement_marker=True)
            if replay_marker
            else self.get_legal_actions()
        )
        if action not in legal:
            raise InvalidActionError(f"Structured action is not legal: {action!r}")
        execute_action(self, action, block_payment=block_payment)

    @property
    def green_city_bonus_active(self):
        return self.waiting_for_bm_green_city and self.turn_phase is TurnPhase.BONUS_MARKER_CHOICE

    def decline_green_city_bonus(self):
        # Skipping the optional green office is not a model action.
        if not self.green_city_bonus_active:
            raise InvalidActionError("No green-city bonus to skip")
        self.waiting_for_bm_green_city = False
        self.complete_deferred_game_end_if_ready()
        self.switch_player_if_needed()

    def apply_ai_action(self, action_index):
        """Decode and execute one action from the 768-entry AI schema."""
        try:
            action = DEFAULT_ACTION_CODEC.decode(action_index)
        except ActionCodecError as error:
            raise InvalidActionError(str(error)) from error
        self.apply_structured_action(action)

    def _apply_prevalidated_ai_action(self, action_index, legal_action_mask):
        """Execute an AI action already selected from the supplied current mask."""
        try:
            action = DEFAULT_ACTION_CODEC.decode(action_index)
        except ActionCodecError as error:
            raise InvalidActionError(str(error)) from error
        if not 0 <= action_index < len(legal_action_mask) or not bool(
            legal_action_mask[action_index]
        ):
            raise InvalidActionError(
                f"Prevalidated AI action is not enabled in its legal mask: {action_index}"
            )
        execute_action(self, action)

    def ordinary_income_choices(self):
        """Return exact (trader, merchant) quantities for one paid normal Income."""
        player = self.current_player
        if (
            self.game_end
            or self.turn_phase is not TurnPhase.ACTIONS
            or player.actions_remaining <= 0
        ):
            return ()
        if player.bank == UPGRADE_MAX_VALUES["bank"] and not legacy_bank_all_replay_enabled(self):
            total = (player.general_stock_squares, player.general_stock_circles)
            return (total,) if any(total) else ()
        return tuple(
            (traders, merchants)
            for merchants in range(min(player.general_stock_circles, player.bank) + 1)
            for traders in range(min(player.general_stock_squares, player.bank - merchants) + 1)
            if traders or merchants
        )

    def ordinary_income_action_index(self, traders, merchants):
        """Keep the existing indexed action when it records exactly this amount."""
        if (traders, merchants) not in self.ordinary_income_choices() or merchants > 4:
            return None
        player = self.current_player
        if traders == min(player.general_stock_squares, player.bank - merchants):
            return DEFAULT_ACTION_CODEC.encode(IncomeInteraction(merchants))
        return None

    def apply_exact_income(self, traders, merchants, *, hold_turn=False):
        """Do one ordinary Income without changing the AI's fixed action space."""
        if (
            type(traders) is not int
            or type(merchants) is not int
            or (traders, merchants) not in self.ordinary_income_choices()
        ):
            raise InvalidActionError("This Income quantity is not available now")
        player = self.current_player
        player.income_action(traders, merchants)
        self.begin_income_favour_response(player)
        self.complete_deferred_game_end_if_ready()
        if not hold_turn:
            self.switch_player_if_needed()

    def apply_action(self, action_index):
        """Apply one codec-backed action for GUI and manual callers."""
        self.apply_ai_action(action_index)

    def post_context(self, post_slot):
        """Return the permanent route/post pair assigned to one post slot."""
        catalogue = getattr(self, "_post_catalogue", None)
        if catalogue is None:
            # Save files created before the lookup was introduced rebuild it lazily.
            catalogue = tuple(
                (route, post) for route in self.selected_map.routes for post in route.posts
            )
            self._post_catalogue = catalogue
        if not 0 <= post_slot < len(catalogue):
            return None
        return catalogue[post_slot]

    def reset_valid_posts(self):
        for post in self.all_empty_posts:
            post.reset_post()
        self.all_empty_posts.clear()

    def check_brown_blue_priv(self, route):
        if route.region is not None:
            # Check for Wales region
            if route.region == "Wales":
                if not (
                    self.current_player.brown_priv_count > 0
                    or self.current_player.london_priv_count > 0
                ):
                    return False

            # Check for Scotland region
            elif route.region == "Scotland" and not (
                self.current_player.blue_priv_count > 0 or self.current_player.london_priv_count > 0
            ):
                return False
        return True

    def consume_region_privilege(self, route):
        if route.region == "Wales":
            if self.current_player.brown_priv_count > 0:
                self.current_player.brown_priv_count -= 1
                if getattr(self, "britannia_rules_version", 0) == 1:
                    self.regional_permissions_spent |= {"Cardiff"}
            elif self.current_player.london_priv_count > 0:
                self.current_player.london_priv_count -= 1
                if getattr(self, "britannia_rules_version", 0) == 1:
                    self.regional_permissions_spent |= {"London"}
            else:
                raise TurnStateError("No Wales placement permission remains")
        elif route.region == "Scotland":
            if self.current_player.blue_priv_count > 0:
                self.current_player.blue_priv_count -= 1
                if getattr(self, "britannia_rules_version", 0) == 1:
                    self.regional_permissions_spent |= {"Carlisle"}
            elif self.current_player.london_priv_count > 0:
                self.current_player.london_priv_count -= 1
                if getattr(self, "britannia_rules_version", 0) == 1:
                    self.regional_permissions_spent |= {"London"}
            else:
                raise TurnStateError("No Scotland placement permission remains")

    def income_favour_responder(self, income_player):
        """Return the other player who can respond to this Income."""
        owner = self.OneIncomeIfOthersIncomeOwner
        if (
            owner is not None
            and owner is not income_player
            and (owner.general_stock_squares or owner.general_stock_circles)
        ):
            return owner
        return None

    def begin_income_favour_response(self, income_player):
        """Offer the optional income benefit after another player's Income action."""
        owner = self.income_favour_responder(income_player)
        if owner is not None:
            self.pending_income_favour_owner = owner
            self.active_player = owner.order - 1

    def resolve_income_favour(self, shape=None):
        owner = self.pending_income_favour_owner
        if owner is None:
            raise TurnStateError("No Emperor's Favour income response is pending")
        if shape is not None:
            owner.add_1_income(shape)
        self.pending_income_favour_owner = None
        self.active_player = self.current_player_index

    def begin_tribute_income_responses(self, owners):
        self.pending_tribute_income_owners.extend(
            owner for owner in owners if owner.general_stock_squares or owner.general_stock_circles
        )
        if self.pending_tribute_income_owners:
            self.refresh_tribute_income_response()

    def resolve_tribute_income(self, num_circles):
        if not self.pending_tribute_income_owners:
            raise TurnStateError("No tribute income is pending")
        owner = self.pending_tribute_income_owners[0]
        total_available = owner.general_stock_squares + owner.general_stock_circles
        amount = min(2, total_available)
        num_squares = amount - num_circles
        if (
            num_circles < 0
            or num_circles > owner.general_stock_circles
            or num_squares < 0
            or num_squares > owner.general_stock_squares
        ):
            raise TurnStateError("Selected tribute-income composition is unavailable")
        if amount:
            owner.income_action(num_squares, num_circles, tribute_income=True)
        self.pending_tribute_income_owners.pop(0)
        self.refresh_tribute_income_response()
        self.complete_deferred_game_end_if_ready()

    def refresh_tribute_income_response(self):
        if self.route_pieces_before_tribute:
            self.active_player = self.current_player_index
            return
        while self.pending_tribute_income_owners:
            next_owner = self.pending_tribute_income_owners[0]
            if next_owner.general_stock_squares or next_owner.general_stock_circles:
                break
            self.pending_tribute_income_owners.pop(0)
        self.active_player = (
            self.pending_tribute_income_owners[0].order - 1
            if self.pending_tribute_income_owners
            else self.current_player_index
        )

    def complete_deferred_game_end_if_ready(self):
        if not self.game_end_pending_immediate_resolution:
            return
        if self.may_finish_game:
            self.game_end_pending_immediate_resolution = False
            self.check_for_game_end()

    def check_for_east_west_connection(self):
        if self.current_player in self.players_who_completed_east_west:
            return

        east_west_points = (7, 4, 2)
        if self.east_west_completed_count >= len(east_west_points):
            return

        if self.has_east_west_connection(*self.selected_map.east_west_cities):
            awarded_points = east_west_points[self.east_west_completed_count]
            self.current_player.score += awarded_points
            self.east_west_completed_count += 1
            self.players_who_completed_east_west.add(self.current_player)

    def check_if_player_has_matching_offices_in_east_west(self, start_city_name, end_city_name):
        start_city = next(
            (city for city in self.selected_map.cities if city.name == start_city_name), None
        )
        end_city = next(
            (city for city in self.selected_map.cities if city.name == end_city_name), None
        )

        if not start_city or not end_city:
            return False

        return start_city.has_office_owned_by(self.current_player) and end_city.has_office_owned_by(
            self.current_player
        )

    def has_east_west_connection(self, start_city_name, end_city_name, visited=None):
        player = self.current_player
        start = next(
            (city for city in self.selected_map.cities if city.name == start_city_name), None
        )
        if start is None or not start.has_office_owned_by(player):
            return False
        end = next((city for city in self.selected_map.cities if city.name == end_city_name), None)
        if end is None or not end.has_office_owned_by(player):
            return False
        if visited is None:
            visited = set()

        def reaches_end(city):
            if city is end:
                return True
            visited.add(city)
            for route in city.routes:
                for neighbor in route.cities:
                    if neighbor not in visited and neighbor.has_office_owned_by(player):
                        if reaches_end(neighbor):
                            return True
            return False

        return reaches_end(start)

    def get_bonus_marker_points(self, total_bms):
        if total_bms == 1:
            return 1
        if 2 <= total_bms <= 3:
            return 3
        if 4 <= total_bms <= 5:
            return 6
        if 6 <= total_bms <= 7:
            return 10
        if 8 <= total_bms <= 9:
            return 15
        if total_bms >= 10:
            return 21
        return 0

        # 1 initial points
        # 2 fully developed abilities
        # 3 prestige points for total bonus markers collected
        #  1-1, 2or3-3, 4or5-6, 6or7-10, 8or9-15, 10+ - 21
        # 4 specialprestigepoints 7/8/9/11
        # 5 prestige points for cities, 2 per control
        # 6 largest network x key

    def dfs_network_size(self, player, city, visited_cities):
        if city in visited_cities:
            return 0  # This city is already part of the current network

        visited_cities.add(city)
        offices_in_city = sum(1 for office in city.offices if office.controller == player)
        network_size = offices_in_city  # Count the number of offices instead of just the city

        for route in city.routes:
            for connected_city in route.cities:
                if (
                    connected_city != city
                    and connected_city.has_office_owned_by(player)
                    and connected_city not in visited_cities
                ):
                    network_size += self.dfs_network_size(player, connected_city, visited_cities)

        return network_size

    def calculate_largest_network(self, player):
        largest_network = 0
        all_visited_cities = set()

        for city in self.selected_map.cities:
            if city.has_office_owned_by(player) and city not in all_visited_cities:
                visited_cities = set()
                network_size = self.dfs_network_size(player, city, visited_cities)
                largest_network = max(largest_network, network_size)
                all_visited_cities.update(visited_cities)

        return largest_network

    def _largest_network_sizes(self):
        """Count each seat's largest office-weighted component for this position."""
        sizes = {}
        cities_by_player = {player: {} for player in self.players}
        for city in self.selected_map.cities:
            for office in city.offices:
                counts = cities_by_player.get(office.controller)
                if counts is not None:
                    counts[city] = counts.get(city, 0) + 1
        for player, counts in cities_by_player.items():
            largest = 0
            seen = set()
            for city in counts:
                if city in seen:
                    continue
                pending = [city]
                component = {city}
                size = 0
                while pending:
                    current = pending.pop()
                    size += counts[current]
                    for route in current.routes:
                        for neighbor in route.cities:
                            if neighbor in counts and neighbor not in component:
                                component.add(neighbor)
                                pending.append(neighbor)
                seen.update(component)
                largest = max(largest, size)
            sizes[player] = largest
        return sizes

    def projected_score_breakdown(
        self,
        player,
        britannia_region_points=None,
        *,
        include_missions=True,
        controlled_cities=None,
        largest_network=None,
    ):
        """Calculate one player's authoritative score if the game ended now."""
        if britannia_region_points is None:
            britannia_region_points = (
                self.calculate_britannia_region_points() if self.map_num == 3 else {}
            )

        ability_points = 0
        for ability in ["privilege", "book", "actions", "bank"]:
            if getattr(player, ability) == UPGRADE_MAX_VALUES[ability]:
                ability_points += 4
                if self.SevenPtsPerCompletedAbilityOwner == player:
                    ability_points += 3

        total_bms = len(player.bonus_markers) + len(player.used_bonus_markers)
        # During the atomic Exchange workflow, the offered marker is set
        # aside, not yet transferred. Its current owner still owns it for score.
        pending = self.pending_exchange_marker
        if (
            pending is not None
            and pending.owner is player
            and pending not in player.bonus_markers
            and pending not in player.used_bonus_markers
        ):
            total_bms += 1
        special_prestige_points = 0
        if self.selected_map.specialprestigepoints is not None:
            special_prestige_points = (
                self.selected_map.specialprestigepoints.get_special_prestige_points_for_player(
                    player
                )
            )

        if controlled_cities is None:
            controlled_cities = sum(
                city.determine_controller() == player for city in self.selected_map.cities
            )
        city_control_points = controlled_cities * (
            4 if self.FourPtsPerOwnedCityOwner == player else 2
        )

        if largest_network is None:
            largest_network = self.calculate_largest_network(player)

        breakdown = {
            "Initial Points": player.score,
            "Ability Points": ability_points,
            "Bonus Marker Points": self.get_bonus_marker_points(total_bms),
            "Special Prestige Points": special_prestige_points,
            "City Control Points": city_control_points,
            "Largest Network Points": largest_network * player.keys,
            "Britannia Region Points": britannia_region_points.get(player, 0),
        }
        if include_missions and self.use_mission_cards and player.mission_card:
            breakdown["Mission City Points"] = self.get_mission_card_points(player)
        return breakdown

    def projected_scores(self):
        """Return final-score projections in seat order without ending the game."""
        britannia = self.calculate_britannia_region_points() if self.map_num == 3 else {}
        controlled_cities = Counter(
            city.determine_controller() for city in self.selected_map.cities
        )
        network_sizes = self._largest_network_sizes()
        return tuple(
            sum(
                self.projected_score_breakdown(
                    player,
                    britannia,
                    controlled_cities=controlled_cities[player],
                    largest_network=network_sizes[player],
                ).values()
            )
            for player in self.players
        )

    def finalize_end_of_game_points(self):
        britannia = self.calculate_britannia_region_points() if self.map_num == 3 else {}
        for player in self.players:
            breakdown = self.projected_score_breakdown(player, britannia)
            player.final_score = sum(breakdown.values())
            player.final_score_breakdown = breakdown
            if player.final_score < player.score:
                raise TurnStateError(
                    f"Final score for {COLOR_NAMES[player.color]} is below the in-game score"
                )

    def calculate_britannia_region_points(self):
        """Award the Britannia 7/4/2 ladders for Wales and, on 4–5p, Scotland."""
        return self._britannia_region_points(
            include_legacy_hereford=getattr(self, "britannia_rules_version", 0) == 0
        )

    @property
    def legacy_britannia_result(self):
        """An exact historical final result, not scoring under the corrected rules."""
        return (
            self.map_num == 3 and self.game_end and getattr(self, "britannia_rules_version", 0) == 0
        )

    def _britannia_region_points(self, *, include_legacy_hereford=False):
        totals = dict.fromkeys(self.players, 0)
        regions = ["Wales"]
        if self.num_players > 3:
            regions.append("Scotland")

        awards = (7, 4, 2)
        for region in regions:
            cities = self.selected_map.regional_scoring_cities(region)
            if include_legacy_hereford and region == "Wales":
                cities.extend(
                    city
                    for city in self.selected_map.cities
                    if city.name == "Hereford" and city not in cities
                )
            controlled = Counter(city.determine_controller() for city in cities)
            offices = Counter(office.controller for city in cities for office in city.offices)
            standings = [
                (player, controlled[player], offices[player])
                for player in self.players
                if offices[player]
            ]
            standings.sort(key=lambda item: (item[1], item[2]), reverse=True)

            position = 0
            index = 0
            while index < len(standings) and position < len(awards):
                metric = standings[index][1:]
                tied = []
                while index < len(standings) and standings[index][1:] == metric:
                    tied.append(standings[index][0])
                    index += 1
                available = awards[position : min(position + len(tied), len(awards))]
                shared = sum(available) // len(tied)
                for player in tied:
                    totals[player] += shared
                position += len(tied)
        return totals

    def get_mission_card_points(self, player):
        """Score one point per listed city occupied, plus five for controlling all three."""
        if not self.use_mission_cards or not player.mission_card:
            return 0

        mission_cities = [
            city for city in self.selected_map.cities if city.name in player.mission_card
        ]
        occupied = sum(city.has_office_owned_by(player) for city in mission_cities)
        controls_all = len(mission_cities) == len(player.mission_card) and all(
            city.determine_controller() == player for city in mission_cities
        )
        return occupied + (5 if controls_all else 0)

    def check_for_game_end(self):
        self.current_full_cities_count = sum(
            1 for city in self.selected_map.cities if city.city_is_full()
        )

        # Check if the bonus marker pool is empty or any player has reached the score threshold
        end_conditions_met = (
            self.bonus_pool_exhausted_during_claim
            or any(player.score >= GAME_END_SCORE for player in self.players)
            or self.current_full_cities_count >= self.selected_map.max_full_cities
        )

        if end_conditions_met:
            if not self.may_finish_game:
                self.game_end_pending_immediate_resolution = True
                return
            self.current_player.forfeit_remaining_actions()
            # Finalize points before determining the winner
            self.finalize_end_of_game_points()
            self.game_end = True

    def end_the_game(self):
        highest_score = max(player.final_score for player in self.players)
        tied = [player for player in self.players if player.final_score == highest_score]
        if len(tied) <= 1:
            return tied

        least_developed_actions = min(player.actions_index for player in tied)
        tied = [player for player in tied if player.actions_index == least_developed_actions]
        if len(tied) <= 1:
            return tied

        largest_network_score = max(
            player.final_score_breakdown.get("Largest Network Points", 0) for player in tied
        )
        return [
            player
            for player in tied
            if player.final_score_breakdown.get("Largest Network Points", 0)
            == largest_network_score
        ]
