"""Translate HTN choices into validated interactions on a private analysis game."""

import re
from dataclasses import dataclass

from game.action_schema import (
    BONUS_MARKER_PAYMENT_TYPES,
    GREEN_CITY_SLOT_START,
    TILE_TYPES,
    city_pair_catalogue,
    green_city_catalogue,
)
from game.game_actions import InvalidActionError
from game.game_info import Game
from game.game_runner import (
    FAVOUR_ACTION_TIMING_VERSION,
    clear_favour_replay_timing,
    set_favour_replay_timing,
)
from game.invariants import GameInvariantError, validate_game
from game.income_rules import replay_legacy_bank_all_income
from game.loaded_state_validation import validate_loaded_game
from game.structured_actions import (
    AbilityInteraction,
    BonusMarkerInteraction,
    CityInteraction,
    ControlInteraction,
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
    SupplyInteraction,
    TileInteraction,
)
from game.turn_state import TurnPhase
from notation.htn import HTNError, Record
from notation.setup import MARKERS, TILES, city_code, setup

_SHAPE = {"t": "square", "m": "circle"}
_PIECE = {"square": PieceShape.TRADER, "circle": PieceShape.MERCHANT}
_ABILITY = {"A": "Actions", "B": "Bank", "P": "Privilege", "K": "Keys", "L": "Book"}
_PERMANENT = {
    "DP": "+1Priv",
    "M2": "MoveAny2",
    "P2": "Place2TradesmenFromRoute",
    "GC": "ClaimGreenCity",
    "PW": "Place2ScotlandOrWales",
}


def _require(condition, message):
    if not condition:
        raise HTNError(message)


@dataclass(frozen=True)
class Replay:
    game: Game
    start_seat: int

    def seat(self, index):
        return (index + self.start_seat - 1) % len(self.game.players) + 1


class _Translator:
    marker_types = MARKERS
    on_post_entry = None
    on_displacement = None
    on_route_move = None

    def __init__(
        self,
        headers,
        missions,
        *,
        on_post_entry=None,
        on_displacement=None,
        on_route_move=None,
        explicit_bonus_end_turn=None,
        britannia_rules_version=1,
        green_city_tribute_rules_version=1,
        favour_action_timing_version=FAVOUR_ACTION_TIMING_VERSION,
    ):
        self.on_post_entry = on_post_entry
        self.on_displacement = on_displacement
        self.on_route_move = on_route_move
        self.explicit_bonus_end_turn = explicit_bonus_end_turn
        self.game, self.start, self.routes, self.posts = setup(
            headers,
            missions,
            explicit_bonus_end_turn=False
            if explicit_bonus_end_turn is None
            else explicit_bonus_end_turn,
            britannia_rules_version=britannia_rules_version,
            green_city_tribute_rules_version=green_city_tribute_rules_version,
        )
        set_favour_replay_timing(self.game, favour_action_timing_version)
        self.cities = {city_code(c): c for c in self.game.selected_map.cities}
        self.original = {key: list(city.offices) for key, city in self.cities.items()}
        self.extra = {key: [] for key in self.cities}
        self.gold = {r.bonus_marker for r in self.game.selected_map.routes if r.bonus_marker}

    def seat(self):
        return (self.game.active_player + self.start - 1) % len(self.game.players) + 1

    def apply(self, action):
        self.game.apply_structured_action(action)

    def post(self, address):
        if address not in self.posts:
            raise HTNError(f"Unknown space {address}")
        return self.game.post_context(self.posts[address])[1]

    def click(self, address, shape):
        post = self.post(address)
        observer = self.on_post_entry
        if observer is not None:
            before = post.owner
            actor, turn = self.seat(), self.game.turn_number
        try:
            self.apply(PostInteraction(self.posts[address], _PIECE[shape]))
        except InvalidActionError as e:
            raise HTNError(
                f"Engine rejects {shape} on {address} during {self.game.turn_phase.value}"
            ) from e
        if observer is not None and post.owner is not None and post.owner is not before:
            owner = (self.game.players.index(post.owner) + self.start - 1) % len(self.game.players)
            observer(turn, actor, address, owner + 1)

    def place(self, parts):
        game = self.game
        player = game.current_player
        verb, addr = parts[:2]
        post = self.post(addr)
        shape = _SHAPE[verb[1]]
        received_seat = None
        if verb.startswith("P"):
            _require(post.owner is None, "Placement requires an empty post")
        else:
            _require(
                post.is_owned() and post.owner is not player, "Expected an opponent to displace"
            )
            squares = player.personal_supply_squares - int(shape == "square")
            payment = parts[2][1:]
            cost = 1 if post.owner_piece_shape == "square" else 2
            _require(
                len(payment) == cost and payment.count("t") == min(squares, cost),
                "Recorded displacement payment differs from engine payment",
            )
            if self.on_displacement is not None:
                received_seat = (game.players.index(post.owner) + self.start - 1) % len(
                    game.players
                ) + 1
        self.click(addr, shape)
        if received_seat is not None:
            self.on_displacement(received_seat)

    def response(self, text):
        game = self.game
        _require(self.seat() == int(text[1]), "Wrong responding seat")
        body = text[3:-1].strip()
        if body.startswith("IT"):
            _require(
                game.turn_phase == TurnPhase.INCOME_FAVOUR_RESPONSE and len(body) == 3,
                "Unexpected Income Favour response",
            )
            self.apply(TileInteraction("tm-".index(body[2])))
            return
        tokens = iter(body.split())
        for choice in tokens:
            _require(game.turn_phase == TurnPhase.DISPLACEMENT, "Unexpected displacement response")
            _require(choice in ("Rt", "Rm", "At", "Am", "A-"), "Invalid displacement step")
            if choice == "A-":
                self.apply(ControlInteraction(0))
                continue
            addr, _, source = next(tokens).partition("<")
            shape = _SHAPE[choice[1]]
            d = game.displaced_player
            mandatory = not d.played_displaced_shape and d.displaced_shape == shape
            if choice.startswith("R"):
                _require(mandatory, "Wrong or repeated displaced piece")
            elif source:
                src = self.post(source)
                _require(
                    src.owner is d.player and src.owner_piece_shape == shape,
                    "Invalid fallback piece",
                )
                self.click(source, shape)
            elif mandatory:
                self.apply(SupplyInteraction(0))
            elif d.player.holding_pieces or (
                d.is_general_stock_empty() and d.is_personal_supply_empty()
            ):
                raise HTNError("Missing board source for extra displacement piece")
            _require(not self.post(addr).is_owned(), "Response destination is occupied")
            self.click(addr, shape)
        _require(not game.waiting_for_displaced_player, "Incomplete displacement response")

    def move(self, steps, kind="M"):
        # HTN can move one piece twice, or swap in one step. Track identity, not just shape.
        # Realize the net relocation with the engine's pickup-first, FIFO placement workflow.
        game = self.game
        limit = game.current_player.book if kind == "M" else 2
        _require(0 < len(steps) <= limit, "Too many movement steps")
        board = {addr: addr for addr in self.posts if self.post(addr).is_owned()}
        origins = {}
        for step in steps:
            src, dst = step.replace("<>", ">").split(">")
            swap = "<>" in step
            _require(
                src in board and src != dst and (dst in board) == swap,
                "Invalid Move source or destination",
            )
            for addr, target in ((src, dst), (dst, src)) if swap else ((src, dst),):
                original = board[addr]
                piece = self.post(original)
                _require(kind == "M2" or piece.owner is game.current_player, "Cannot move opponent")
                start, end = self.post(addr).region, self.post(target).region
                _require(
                    start == end
                    if kind == "M2" and game.map_num == 3
                    else game.current_player.is_valid_region_transition(start, end),
                    "Invalid region transition",
                )
                _require(
                    self.post(target).required_shape in (None, piece.owner_piece_shape),
                    "Incompatible destination",
                )
                origins[original] = target
            if swap:
                board[src], board[dst] = board[dst], board[src]
            else:
                board[dst] = board.pop(src)
        self.relocate(origins, kind)

    def relocate(self, origins, kind):
        game = self.game
        player = game.current_player
        capacity = player.book if kind == "M" else player.pieces_to_pickup
        observer = self.on_route_move
        if observer is not None:
            actor = self.seat()
        _require(0 < len(origins) <= capacity, "Movement exceeds pickup capacity")
        pieces = []
        for addr, dest in origins.items():
            post = self.post(addr)
            _require(
                post.is_owned() and (kind != "M3" or post.owner is not player), "Invalid pickup"
            )
            pieces.append((dest, post.owner_piece_shape, post.owner))
            self.click(addr, post.owner_piece_shape)
        if kind != "M" and player.pieces_to_pickup:
            self.apply(ControlInteraction(0))
        for addr, shape, owner in pieces:
            post = self.post(addr)
            _require(not post.is_owned(), "Occupied destination")
            self.click(addr, shape)
            _require(
                post.owner is owner and post.owner_piece_shape == shape,
                "Move changed piece identity",
            )

        if observer is not None:
            count = sum(origin != destination for origin, destination in origins.items())
            observer(actor, count, kind)

    def claim(self, parts):
        game = self.game
        code = parts[1]
        index = self.routes[code]
        route = game.selected_map.routes[index]
        ends = list(map(city_code, route.cities))
        reward = next((p for p in parts[2:] if p[0] in "^>$"), "")
        draw = next((p[1:] for p in parts if p.startswith("=")), None)
        permanent = next((p[1:] for p in parts if p.startswith("+")), None)
        pool = game.selected_map.bonus_marker_pool
        _require(
            bool(draw) == bool(route.bonus_marker and pool),
            "Replacement draw missing or unexpected",
        )
        if draw:
            marker = self.marker_types[draw]
            _require(marker in pool, "Recorded marker supply exhausted")
            # Install just the known draw; never consult future turns to rank a position.
            pool.remove(marker)
            pool.append(marker)
        slot = 0
        if reward.startswith(">>"):
            city, piece, color = reward[2:].split(":")
            self.use_marker("AP" + color)
            slot = 3 + 2 * ends.index(city) + int(piece == "m")
        elif reward.startswith(">"):
            slot = 1 + ends.index(reward[1:])
        elif reward.startswith("^"):
            city = reward[3:]
            ability = _ABILITY[reward[1]]
            slot = 3 + 2 * ends.index(city) + self.cities[city].upgrade_city_type.index(ability)
        elif reward.startswith("$"):
            _require(
                any("SpecialPrestigePoints" in c.upgrade_city_type for c in route.cities),
                "Not a prestige route",
            )
            slot = 2 + int(reward[1])
        self.apply(RouteInteraction(index, slot))
        if reward.startswith(">>"):
            self.extra[city].append(self.cities[city].offices[0])
        if permanent:
            _require(
                route.permanent_bonus_marker
                and route.permanent_bonus_marker.type == _PERMANENT[permanent[:2]],
                "Wrong permanent marker",
            )
            self.permanent(permanent)
        elif route.permanent_bonus_marker:
            if game.waiting_for_bm_move_any_2 or game.pending_britannia_place2:
                self.apply(ControlInteraction(0))
            elif game.green_city_bonus_active:
                game.decline_green_city_bonus()
            elif game.immediate_pending_workflows or route.permanent_bonus_marker.type == "+1Priv":
                raise HTNError("Engine cannot decline this permanent marker")

    def permanent(self, token):
        game = self.game
        kind = token[:2]
        if kind == "DP":
            return
        args = token[3:-1].split(",") if len(token) > 2 else []
        if kind == "M2":
            self.move(args, kind)
        elif kind == "GC":
            code, piece = args[0].split(":")
            city = self.cities[code]
            catalogue = green_city_catalogue(game.selected_map.cities)
            occupied = [office for office in city.offices if office.controller is not None]
            self.apply(
                CityInteraction(GREEN_CITY_SLOT_START + catalogue.index((city, _SHAPE[piece])))
            )
            self.extra[code].append(city.offices[len(occupied)])
        else:
            _require(len(args) == 2, "Engine requires two placements")
            placements = [(arg[0], *arg[2:].partition("<")[::2]) for arg in args]
            sources = {source for _, _, source in placements if source}
            before = {a for a in self.posts if self.post(a).owner is game.current_player}
            _require(
                sources <= before and (not sources or kind == "PW"), "Invalid Place Two sources"
            )
            if kind == "P2":
                freed = [piece[0] for piece in game.pending_route_piece_choices]
                for piece, _, _ in placements:
                    _require(
                        _SHAPE[piece] in freed,
                        "Place Two requests more pieces of this shape than the claim freed",
                    )
                    freed.remove(_SHAPE[piece])
            self.apply(IncomeInteraction(sum(p == "m" for p, _, _ in placements)))
            _require(
                sources == {a for a in before if not self.post(a).is_owned()},
                "Different Place Two sources",
            )
            while placements:
                shape = game.current_player.holding_pieces[0][0]
                selected = next(item for item in placements if _SHAPE[item[0]] == shape)
                placements.remove(selected)
                _require(not self.post(selected[1]).is_owned(), "Occupied Place Two destination")
                self.click(selected[1], shape)

    def marker(self, token):
        kind = self.marker_types[token[:2]]
        for marker in self.game.current_player.bonus_markers:
            if marker.type == kind and (marker in self.gold) == (token[2] == "g"):
                return marker
        raise HTNError(f"Seat does not hold {token}")

    def use_marker(self, token):
        marker = self.marker(token)
        # Our engine selects the first matching type; preserve HTN gold/silver identity.
        held = self.game.current_player.bonus_markers
        held.remove(marker)
        held.insert(0, marker)
        self.apply(BonusMarkerInteraction(BONUS_MARKER_PAYMENT_TYPES.index(marker.type)))

    def bonus(self, token):
        game = self.game
        kind = token[:2]
        args = token[4:-1].split(",") if len(token) > 3 else []
        _require(
            kind != "AP" and bool(args) == (kind in {"EX", "DV", "M3"}), "Invalid marker arguments"
        )
        self.use_marker(token[:3])
        if kind == "DV":
            _require(len(args) == 1, "Expected one ability")
            upgrades = [u.upgrade_type for u in game.selected_map.upgrade_cities]
            self.apply(AbilityInteraction(upgrades.index(_ABILITY[args[0]])))
        elif kind == "EX":
            _require(len(args) == 2 and all("#" in arg for arg in args), "Expected two offices")
            code = args[0][:3]
            city = self.cities[code]
            indices = []
            for address in args:
                _require(address[:4] == code + "#", "Cannot swap across cities")
                extra = address[4] == "a"
                slots = self.extra[code] if extra else self.original[code]
                office = slots[int(address[5:] if extra else address[4:]) - 1]
                indices.append(city.offices.index(office))
            catalogue = city_pair_catalogue(game.selected_map.cities)
            self.apply(CityInteraction(catalogue.index((city, tuple(sorted(indices))))))
        elif kind == "M3":
            held = set()
            moves = {}
            for arg in args:
                if arg.startswith("-"):
                    _require(arg[1:] not in held and arg[1:] not in moves, "Repeated pickup")
                    held.add(arg[1:])
                else:
                    dst, src = arg[1:].split("<")
                    _require(src in held, "Move Three origin was not held")
                    held.remove(src)
                    moves[src] = dst
            _require(not held, "Unplaced Move Three pieces")
            self.relocate(moves, "M3")

    def favour(self, token):
        payment = token[3:-1].split(",")
        first, second = map(self.marker, payment)
        if first is second:
            _require(
                sum(
                    m.type == first.type and (m in self.gold) == (first in self.gold)
                    for m in self.game.current_player.bonus_markers
                )
                >= 2,
                "Duplicate marker",
            )
        self.apply(TileInteraction(TILE_TYPES.index(TILES[token[:2]])))
        if self.game.waiting_for_buy_tile_with_bm:
            for name in payment:
                self.use_marker(name)

    def item(self, text, *, next_is_bonus=False):
        game = self.game
        parts = text.split()
        if text.startswith("("):
            return self.response(text)
        if text.startswith("*"):
            if game.turn_phase == TurnPhase.ACTIONS and game.replace_bonus_marker:
                # A recorded replacement confirms the player stopped taking actions.
                game.current_player.forfeit_remaining_actions()
            _require(game.turn_phase == TurnPhase.REPLACE_BONUS_MARKERS, "No replacements pending")
            if not game.current_player.ending_turn:
                self.apply(ControlInteraction(1))
            self.apply(RouteInteraction(self.routes[text[1:]], 0))
            return
        _require(
            game.turn_phase == TurnPhase.ACTIONS
            or (
                text.startswith("B ")
                and game.turn_phase in (TurnPhase.TURN_COMPLETE, TurnPhase.REPLACE_BONUS_MARKERS)
            ),
            f"Unexpected choice during {game.turn_phase.value}",
        )
        if text.startswith("I"):
            squares, circles = re.fullmatch(r"I(?:([0-9]+)t)?(?:([0-9]+)m)?", text).groups("0")
            player = game.current_player
            traders, merchants = int(squares), int(circles)
            # The AI index selects a merchant count and always fills the Bank.
            # Human records may take fewer. Use the same validated player operation.
            # A historic HTN explicitly records its actual quantities.
            # Scope old partial-C support to this replay interaction only.
            with replay_legacy_bank_all_income(game):
                if next_is_bonus and game.turn_phase is TurnPhase.ACTIONS:
                    game.apply_exact_income(traders, merchants, hold_turn=True)
                elif traders == min(player.general_stock_squares, player.bank - merchants):
                    self.apply(IncomeInteraction(merchants))
                else:
                    game.apply_exact_income(traders, merchants)
        elif text[0] in "PD":
            self.place(parts)
        elif text.startswith("M "):
            self.move(parts[1:])
        elif text.startswith("C "):
            self.claim(parts)
        elif text.startswith("B "):
            self.bonus(parts[1])
        elif text.startswith("F "):
            self.favour(parts[1])
        else:
            raise HTNError("Unsupported action")

    def run(self, turns, after_item, before_item=None):
        game = self.game
        for offset, (expected, turn) in enumerate(enumerate(turns, game.turn_number)):
            # HTN ends a turn implicitly. Only a *following* header can prove
            # a voluntary early stop; EOF may be a live, unfinished turn.
            if (
                expected > 1
                and game.turn_number == expected - 1
                and game.turn_phase == TurnPhase.ACTIONS
                and turn.number == expected
                and turn.seat == self.seat() % len(game.players) + 1
            ):
                game.current_player.forfeit_remaining_actions()
                game.switch_player_if_needed()
            _require(
                turn.number == expected
                and game.turn_number == expected
                and not game.game_end
                and turn.seat == self.seat()
                and game.turn_phase == TurnPhase.ACTIONS,
                f"turn {turn.number}, seat {turn.seat}: engine expects turn {game.turn_number}, "
                f"seat {self.seat()} ({game.turn_phase.value})",
            )
            if self.explicit_bonus_end_turn is None:
                # Portable HTN carries actions and turn headers, not a local
                # indexed replay mode. A later explicit bonus item proves that
                # the actor must be allowed to finish the same turn.
                game.explicit_bonus_end_turn = False
            for index, item in enumerate(turn.items):
                if self.explicit_bonus_end_turn is None and any(
                    later.text.startswith("B ") for later in turn.items[index + 1 :]
                ):
                    game.explicit_bonus_end_turn = True
                next_is_bonus = index + 1 < len(turn.items) and turn.items[
                    index + 1
                ].text.startswith("B ")
                try:
                    _require(game.turn_number == turn.number, "Turn already ended")
                    if before_item is not None:
                        before_item(game, item)
                    self.item(item.text, next_is_bonus=next_is_bonus)
                    # HTN has no separate End Turn token. A following numbered
                    # header, not EOF, proves the player finished optional choices.
                    if (
                        index == len(turn.items) - 1
                        and offset + 1 < len(turns)
                        and game.turn_number == turn.number
                        and game.turn_phase == TurnPhase.TURN_COMPLETE
                        and turns[offset + 1].number == turn.number + 1
                        and turns[offset + 1].seat == turn.seat % len(game.players) + 1
                        and ControlInteraction(1) in game.get_legal_actions()
                    ):
                        self.apply(ControlInteraction(1))
                except (
                    ValueError,
                    KeyError,
                    IndexError,
                    StopIteration,
                    InvalidActionError,
                    RuntimeError,
                ) as error:
                    raise item.error(str(error) or "Invalid selection") from error
                if after_item is not None:
                    after_item(self.game, item)
            try:
                validate_game(game)
            except GameInvariantError as error:
                raise HTNError(f"turn {turn.number}: {error}") from error
        try:
            validate_loaded_game(game)
        except GameInvariantError as error:
            raise HTNError(f"Invalid imported position: {error}") from error
        return Replay(game, self.start)


def replay(
    record: Record,
    *,
    through_turn=None,
    missions=None,
    after_item=None,
    before_item=None,
    on_post_entry=None,
    on_displacement=None,
    on_route_move=None,
    explicit_bonus_end_turn=None,
    britannia_rules_version=1,
    green_city_tribute_rules_version=1,
    favour_action_timing_version=FAVOUR_ACTION_TIMING_VERSION,
) -> Replay:
    """Replay a prefix on a fresh game; optionally observe verified post arrivals.

    on_post_entry receives (turn, acting HTN seat, post address, owning HTN seat).
    It is supported for standard replay only, and never receives source pickups.
    on_displacement receives the displaced HTN seat after each successful Dt or Dm.
    on_route_move receives (acting HTN seat, number of pieces with a different final post,
    kind) for each successful M, M2, or M3 relocation.
    """
    if record.profile is not None:
        if on_route_move is not None:
            raise HTNError("Route-movement observation is unavailable for experimental profiles")
        if on_displacement is not None:
            raise HTNError("Displacement observation is unavailable for experimental profiles")
        if on_post_entry is not None:
            raise HTNError("Post-entry observation is unavailable for experimental profiles")
        if before_item is not None:
            raise HTNError("Pre-item observation is unavailable for experimental profiles")
        from notation.promo import replay_promo

        return replay_promo(record, through_turn=through_turn, after_item=after_item)
    if through_turn is not None and not 0 <= through_turn <= len(record.turns):
        raise HTNError("Turn outside record")
    translator = _Translator(
        record.headers,
        missions,
        on_post_entry=on_post_entry,
        on_displacement=on_displacement,
        on_route_move=on_route_move,
        explicit_bonus_end_turn=explicit_bonus_end_turn,
        britannia_rules_version=britannia_rules_version,
        green_city_tribute_rules_version=green_city_tribute_rules_version,
        favour_action_timing_version=favour_action_timing_version,
    )
    try:
        return translator.run(record.turns[:through_turn], after_item, before_item)
    finally:
        clear_favour_replay_timing(translator.game)
