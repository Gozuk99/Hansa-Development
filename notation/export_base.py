"""Prototype exporter for complete, supported standard turns."""

from game.action_codec import DEFAULT_ACTION_CODEC, ActionCodecError
from game.action_schema import (
    BONUS_MARKER_SLOT_BY_TYPE,
    GREEN_CITY_SLOT_START,
    ROUTE_OUTCOME_SLOT_START,
    green_city_catalogue,
)
from game.game_runner import create_headless_game, set_favour_replay_timing
from game.income_rules import replay_legacy_bank_all_income
from game.structured_actions import (
    AbilityInteraction,
    BonusMarkerInteraction,
    CityInteraction,
    ControlInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
    SupplyInteraction,
)
from game.turn_state import TurnPhase
from notation.export_favours import FavourChoices, favour_state, set_initial_favours
from notation.export_markers import OrdinaryMarkerChoices
from notation.htn import HTNError, parse
from notation.recorded_action import (
    apply_recorded_action,
    exact_income_counts,
    is_recorded_green_city_skip,
)
from notation.replay import _ABILITY, replay
from notation.setup import BOARDS, MARKERS, board_addresses, city_code

# Standard starter (gold) markers never grant extra actions.
_ACTION_GRANT_MARKERS = {
    BONUS_MARKER_SLOT_BY_TYPE["3Actions"]: "A3s",
    BONUS_MARKER_SLOT_BY_TYPE["4Actions"]: "A4s",
}


def _claim_reward(route, slot):
    if slot == 0:
        return ""
    if slot <= 2:
        return f" >{city_code(route.cities[slot - 1])}"
    outcome_slot = slot - ROUTE_OUTCOME_SLOT_START
    if any("SpecialPrestigePoints" in city.upgrade_city_type for city in route.cities):
        return f" ${outcome_slot + 1}"
    endpoint, upgrade = divmod(outcome_slot, 2)
    city = route.cities[endpoint]
    ability = next(
        letter for letter, name in _ABILITY.items() if name == city.upgrade_city_type[upgrade]
    )
    return f" ^{ability}@{city_code(city)}"


def _displacement_response(game, action, posts, source):
    """Record placement, including any explicitly selected optional supply or board piece."""
    if action == ControlInteraction(0):
        return "A-"
    if not isinstance(action, PostInteraction):
        raise HTNError("Unsupported displacement response")
    displaced = game.displaced_player
    shape = action.shape.value[0]
    mandatory = (
        not displaced.played_displaced_shape
        and not displaced.use_optional_displaced_shape
        and displaced.displaced_shape == {"t": "square", "m": "circle"}[shape]
    )
    if source is not None:
        return f"A{shape} {posts[action.post_slot]}<{source}"
    return f"{'R' if mandatory else 'A'}{shape} {posts[action.post_slot]}"


def _cycle_steps(cycle, can_relocate):
    for index, pivot in enumerate(cycle):
        destinations = cycle[index + 1 :] + cycle[:index]
        piece = pivot
        for destination in destinations:
            if can_relocate and not (
                can_relocate(piece, pivot, destination)
                and can_relocate(destination, destination, pivot)
            ):
                break
            piece = destination
        else:
            return [f"{pivot}<>{destination}" for destination in destinations]
    raise HTNError("Unsupported Move: no legal HTN swaps reproduce this rotation")


def _move_item(
    pickups, placements, *, can_relocate=None, interleaved=False, omit_paid_returns=False
):
    """Write pickup-first relocations as steps on a progressively updated board."""
    pairs = tuple(zip(pickups, placements, strict=True))
    # A paid Move still costs one action when some picked-up pieces return to
    # their own posts. HTN records its actual relocations; the archive keeps
    # the exact original interactions. Never omit a wholly stationary Move,
    # or apply this normalization to permanent-marker movement.
    if omit_paid_returns:
        pairs = tuple((source, dest) for source, dest in pairs if source != dest)
        if not pairs:
            raise HTNError("Unsupported Move: every piece returned to its original post")
    if interleaved and (
        len(set(pickups)) != len(pickups)
        or len(set(placements)) != len(placements)
        or not {source for source, _ in pairs}.isdisjoint(dest for _, dest in pairs)
    ):
        raise HTNError("Unsupported interleaved Move: pickup and destination posts overlap")
    pending = dict(pairs)
    steps = []
    while pending:
        for source, destination in pending.items():
            if destination not in pending:
                steps.append(f"{source}>{destination}")
                break
            if source != destination and pending[destination] == source:
                steps.append(f"{source}<>{destination}")
                break
        else:
            # One cycle may have several equivalent swap orders. The first
            # origin is not always a legal intermediate stop for every piece.
            source = next(iter(pending))
            cycle = [source]
            destination = pending.pop(source)
            if source == destination:
                raise HTNError("Unsupported Move: returning a piece to its original post")
            while destination != source:
                cycle.append(destination)
                destination = pending.pop(destination)
            steps.extend(_cycle_steps(cycle, can_relocate))
            continue
        del pending[source]
        # Only a swap can still have a pending source at its destination.
        pending.pop(destination, None)
    return "M " + " ".join(steps)


_PERMANENT_WORKFLOWS = {
    "ClaimGreenCity": ("waiting_for_bm_green_city",),
    "MoveAny2": ("waiting_for_bm_move_any_2",),
    "Place2TradesmenFromRoute": ("pending_route_piece_choices", "waiting_for_place2_from_route"),
    "Place2ScotlandOrWales": (
        "pending_britannia_place2",
        "waiting_for_place2_in_scotland_or_wales",
    ),
}


class _PermanentClaim:
    """Collect exact choices that HTN writes beside a single route claim."""

    def __init__(self, claim, marker):
        self.claim = claim
        self.marker = marker
        self.suffix = ""
        self.pickups = []
        self.placements = []
        self.sources = []

    def pending(self, game):
        return any(getattr(game, flag) for flag in _PERMANENT_WORKFLOWS[self.marker])

    def capture(self, game, action, posts):
        if isinstance(action, CityInteraction) and self.marker == "ClaimGreenCity":
            city, shape = green_city_catalogue(game.selected_map.cities)[
                action.city_interaction_slot - GREEN_CITY_SLOT_START
            ]
            piece = "m" if shape == "circle" else "t"
            self.suffix = f" +GC[{city_code(city)}:{piece}]"
        elif isinstance(action, IncomeInteraction) and self.marker in {
            "Place2TradesmenFromRoute",
            "Place2ScotlandOrWales",
        }:
            if self.marker == "Place2ScotlandOrWales":
                return [
                    (slot, post.owner_piece_shape)
                    for slot in sorted(posts)
                    if (post := game.post_context(slot)[1]).owner is game.current_player
                ]
        elif isinstance(action, PostInteraction) and self.marker != "ClaimGreenCity":
            post = game.post_context(action.post_slot)[1]
            address = posts[action.post_slot]
            if self.marker == "MoveAny2":
                (self.pickups if post.owner else self.placements).append(address)
            else:
                shape = game.current_player.holding_pieces[0][0]
                piece = "m" if shape == "circle" else "t"
                source = self.sources.pop(0) if self.sources else None
                placement = f"{piece}@{address}"
                if source is not None:
                    placement += f"<{source}"
                self.placements.append(placement)
        elif not (
            action == ControlInteraction(0)
            and (self.marker in {"MoveAny2", "ClaimGreenCity"} or game.pending_britannia_place2)
        ):
            raise HTNError(f"Unsupported follow-up for permanent marker {self.marker}")
        return None

    def after_selection(self, game, previous_posts, posts):
        removed = [
            (slot, shape)
            for slot, shape in previous_posts
            if game.post_context(slot)[1].owner is None
        ]
        held = game.current_player.holding_pieces
        self.sources = [None] * (len(held) - len(removed))
        for shape, _, _ in held[len(self.sources) :]:
            source = next((piece for piece in removed if piece[1] == shape), None)
            if source is None:
                raise HTNError("Could not match a Britannia placement to its board source")
            removed.remove(source)
            self.sources.append(posts[source[0]])

    def item(self):
        if self.marker == "MoveAny2" and self.pickups:
            steps = _move_item(self.pickups, self.placements).split()[1:]
            self.suffix = f" +M2[{','.join(steps)}]"
        elif self.placements:
            kind = "P2" if self.marker == "Place2TradesmenFromRoute" else "PW"
            self.suffix = f" +{kind}[{','.join(self.placements)}]"
        return self.claim + self.suffix


def _seat(owner):
    return owner.order if owner is not None else None


def _public_outcome(game):
    board = game.selected_map
    return {
        "turn": (game.turn_number, game.active_player, game.current_player_index, game.turn_phase),
        "posts": tuple(
            (_seat(post.owner), post.owner_piece_shape)
            for route in board.routes
            for post in route.posts
        ),
        "offices": tuple(
            tuple((_seat(office.controller), office.owner_piece_shape) for office in city.offices)
            for city in board.cities
        ),
        "stocks": tuple(
            (
                player.general_stock_squares,
                player.general_stock_circles,
                player.personal_supply_squares,
                player.personal_supply_circles,
            )
            for player in game.players
        ),
        "players": tuple(
            (
                player.score,
                player.actions_remaining,
                player.actions_index,
                player.book,
                player.bank,
                player.keys_index,
                player.privilege,
                tuple(marker.type for marker in player.bonus_markers),
                # HTN orders the two public Favour payments canonically.
                tuple(sorted(marker.type for marker in player.used_bonus_markers))
                if game.use_emperors_favour
                else tuple(marker.type for marker in player.used_bonus_markers),
            )
            for player in game.players
        ),
        "markers": (
            tuple(
                route.bonus_marker.type if route.bonus_marker else None for route in board.routes
            ),
            tuple(game.pending_bonus_markers),
            len(board.bonus_marker_pool),
        ),
        "favours": favour_state(game),
        "region permissions": tuple(
            (player.brown_priv_count, player.blue_priv_count, player.london_priv_count)
            for player in game.players
        ),
        "east-west connections": tuple(sorted(map(_seat, game.players_who_completed_east_west))),
        "prestige": tuple(
            _seat(space["owner"])
            for space in (
                board.specialprestigepoints.circle_data if board.specialprestigepoints else ()
            )
        ),
    }


def _export_outcome(game, *, paid_move=False):
    outcome = _public_outcome(game)
    if paid_move:
        outcome["paid actions"] = tuple(
            (player.paid_actions_spent_this_turn, player.paid_move_actions_spent_this_turn)
            for player in game.players
        )
    return outcome


def export_base_game(record, *, initial_favours=None):
    """Translate a complete existing ReplayRecord; no write, mutation, or partial result."""
    if (
        record.map_num not in {1, 2, 3}
        or record.use_mission_cards
        or record.bonus_marker_supply is not None
    ):
        raise HTNError("Export requires a fresh standard game with a standard marker pool")
    game = create_headless_game(
        record.map_num,
        record.num_players,
        record.seed,
        use_emperors_favour=record.use_emperors_favour,
        explicit_bonus_end_turn=record.explicit_bonus_end_turn,
        britannia_rules_version=record.britannia_rules_version,
        green_city_tribute_rules_version=record.green_city_tribute_rules_version,
    )
    set_favour_replay_timing(game, record.favour_action_timing_version)
    if initial_favours is not None:
        set_initial_favours(game, initial_favours)
    route_slots, post_slots = board_addresses(game)
    routes = {slot: address for address, slot in route_slots.items()}
    posts = {slot: address for address, slot in post_slots.items()}
    markers = {name: letter for letter, name in MARKERS.items()}
    board = next(
        board
        for board, (map_num, counts) in BOARDS.items()
        if map_num == record.map_num and record.num_players in counts
    )
    starters = " ".join(
        f"{routes[slot]}={markers[route.bonus_marker.type]}g"
        for slot, route in enumerate(game.selected_map.routes)
        if route.bonus_marker
    )
    ordinary_markers = OrdinaryMarkerChoices(game)
    favours = FavourChoices(game, ordinary_markers.color)
    modules = "EF" if record.use_emperors_favour else "-"
    headers = [
        '[Spec "0.1.0-draft"]',
        f'[Board "{board}"]',
        '[BoardVersion "1"]',
        f'[Players "{record.num_players}"]',
        f'[Modules "{modules}"]',
        '[StartSeat "1"]',
        f'[Markers "{starters}"]',
    ]

    if favours.header is not None:
        headers.append(favours.header)

    permanent = None
    turns = {}
    responses = []
    displacement_source = None
    outcomes = []
    pickups = []
    pickup_shapes = {}
    placements = []
    interleaved_move = False
    for number, index in enumerate(record.action_trace, 1):
        if game.game_end:
            raise HTNError(f"Decision {number} comes after game end")
        exact = exact_income_counts(index)
        try:
            action = IncomeInteraction(exact[1]) if exact else DEFAULT_ACTION_CODEC.decode(index)
        except ActionCodecError as error:
            raise HTNError(f"Invalid action index at decision {number}: {index}") from error
        skipped_green = is_recorded_green_city_skip(game, index)
        if isinstance(action, IncomeInteraction):
            with replay_legacy_bank_all_income(game):
                if exact and exact not in game.ordinary_income_choices():
                    raise HTNError(f"Exact Income at decision {number} is not legal")
                if exact is None and action not in game.get_legal_actions():
                    raise HTNError(f"Decision {number} is not legal")
        elif not skipped_green and action not in game.get_legal_actions():
            raise HTNError(f"Decision {number} is not legal")
        phase = game.turn_phase
        turn = game.turn_number
        actor = game.current_player
        item = ""
        previous_posts = None
        moving_three = game.waiting_for_bm_move3
        additional_office = None
        favour_choice = favours.before_action(game, action)
        marker_item = (
            ordinary_markers.cue(game, action, posts)
            if permanent is None and favour_choice is None
            else None
        )
        displacing = False
        response_seat = game.active_player + 1
        if favour_choice is not None:
            pass  # Emit the purchase/reply only after applying the actual choice.
        elif permanent is not None:
            previous_posts = permanent.capture(game, action, posts)
        elif marker_item is not None:
            item = marker_item
        elif isinstance(action, BonusMarkerInteraction):
            # Develop Ability is written together with the subsequent ability choice.
            if action.marker_slot != BONUS_MARKER_SLOT_BY_TYPE["UpgradeAbility"]:
                token = _ACTION_GRANT_MARKERS.get(action.marker_slot)
                if token is None:
                    raise HTNError(f"Unsupported bonus marker at decision {number}")
                item = f"B {token}"
        elif phase is TurnPhase.TURN_COMPLETE and action == ControlInteraction(1):
            pass  # HTN records the turn boundary implicitly.
        elif phase == TurnPhase.REPLACE_BONUS_MARKERS:
            if isinstance(action, RouteInteraction):
                item = "*" + routes[action.route_slot]
            elif action != ControlInteraction(1):
                raise HTNError(f"Unsupported replacement choice at decision {number}")
        elif phase == TurnPhase.DISPLACEMENT:
            try:
                if action == SupplyInteraction(0):
                    # The following A placement records this same-shape supply choice.
                    pass
                elif (
                    isinstance(action, PostInteraction)
                    and game.post_context(action.post_slot)[1].owner
                ):
                    if displacement_source is not None:
                        raise HTNError(
                            "HTN requires placing one board-source piece before picking up another"
                        )
                    displacement_source = posts[action.post_slot]
                else:
                    responses.append(
                        _displacement_response(game, action, posts, displacement_source)
                    )
                    displacement_source = None
            except HTNError as error:
                raise HTNError(f"Decision {number}: {error}") from error
        elif phase == TurnPhase.MOVE_PIECES:
            post = game.post_context(action.post_slot)[1]
            if post.owner is actor:
                if placements:
                    interleaved_move = True
                source = posts[action.post_slot]
                pickups.append(source)
                pickup_shapes[source] = post.owner_piece_shape
            else:
                placements.append(posts[action.post_slot])
        elif game.waiting_for_bm_upgrade_ability and isinstance(action, AbilityInteraction):
            ability = game.selected_map.upgrade_cities[action.ability_slot].upgrade_type
            code = next(letter for letter, name in _ABILITY.items() if name == ability)
            item = f"B DVs[{code}]"
        elif phase not in (TurnPhase.ACTIONS, TurnPhase.PLACE_ADJACENT_ROUTE):
            raise HTNError(f"Unsupported {phase.value} at decision {number}")
        elif isinstance(action, PostInteraction):
            post = game.post_context(action.post_slot)[1]
            owner = post.owner
            if owner is actor:
                source = posts[action.post_slot]
                pickups.append(source)
                pickup_shapes[source] = post.owner_piece_shape
            else:
                displacing = owner is not None
                verb = "D" if displacing else "P"
                item = f"{verb}{action.shape.value[0]} {posts[action.post_slot]}"
        elif isinstance(action, RouteInteraction):
            route = game.selected_map.routes[action.route_slot]
            additional_office = ordinary_markers.additional_office_choice(game, action)
            reward = (
                additional_office[1]
                if additional_office
                else _claim_reward(route, action.interaction_slot)
            )
            item = f"C {routes[action.route_slot]}{reward}"
            if route.bonus_marker and game.selected_map.bonus_marker_pool:
                item += " =" + markers[game.selected_map.bonus_marker_pool[-1]]
            if route.permanent_bonus_marker and not route.bonus_marker:
                marker = route.permanent_bonus_marker.type
                if marker == "+1Priv":
                    item += " +DP"
                elif marker in _PERMANENT_WORKFLOWS:
                    permanent = _PermanentClaim(item, marker)
                    item = ""
                else:
                    raise HTNError(f"Decision {number}: Unsupported permanent marker {marker}")
        elif not isinstance(action, IncomeInteraction):
            raise HTNError(f"Unsupported choice at decision {number}")

        squares, circles = actor.general_stock_squares, actor.general_stock_circles
        if isinstance(action, IncomeInteraction):
            apply_recorded_action(game, index)
        elif skipped_green:
            game.decline_green_city_bonus()
        else:
            game.apply_structured_action(action)
        if additional_office:
            ordinary_markers.note_additional_office(additional_office[0])
        if favour_choice is not None:
            item = favours.after_action(game, actor, favour_choice)
        elif permanent is not None:
            if previous_posts is not None:
                permanent.after_selection(game, previous_posts, posts)
            if not permanent.pending(game):
                try:
                    item = permanent.item()
                except HTNError as error:
                    raise HTNError(f"Decision {number}: {error}") from error
                permanent = None
        elif moving_three and not game.waiting_for_bm_move3:
            item = ordinary_markers.finish_move_three()
        elif marker_item is None and phase == TurnPhase.MOVE_PIECES and not actor.holding_pieces:

            def can_relocate(origin, source, destination):
                source_post = game.post_context(post_slots[source])[1]
                destination_post = game.post_context(post_slots[destination])[1]
                return destination_post.required_shape in (
                    None,
                    pickup_shapes[origin],
                ) and actor.is_valid_region_transition(source_post.region, destination_post.region)

            try:
                item = _move_item(
                    pickups,
                    placements,
                    can_relocate=can_relocate,
                    interleaved=interleaved_move,
                    omit_paid_returns=True,
                )
            except HTNError as error:
                raise HTNError(f"Decision {number}: {error}") from error
            pickups.clear()
            pickup_shapes.clear()
            placements.clear()
            interleaved_move = False
        elif displacing:
            paid = "t" * (actor.general_stock_squares - squares)
            paid += "m" * (actor.general_stock_circles - circles)
            item += " -" + paid
        elif phase == TurnPhase.DISPLACEMENT and not game.waiting_for_displaced_player:
            item = f"({response_seat}: {' '.join(responses)})"
            responses.clear()
        elif isinstance(action, IncomeInteraction):
            taken = (
                (squares - actor.general_stock_squares, "t"),
                (circles - actor.general_stock_circles, "m"),
            )
            item = "I" + "".join(f"{count}{shape}" for count, shape in taken if count)
        if (
            not item
            and action == ControlInteraction(1)
            and phase is TurnPhase.TURN_COMPLETE
            and game.turn_number != turn
            and outcomes
        ):
            outcomes[-1] = _export_outcome(game, paid_move="paid actions" in outcomes[-1])
        if item:
            turns.setdefault(turn, [f"{turn}. {actor.order}:"]).append(item)
            outcomes.append(_export_outcome(game, paid_move=item.startswith("M ")))

    if not game.game_end:
        raise HTNError("Prototype export requires a complete game")
    text = "\n".join(headers + [""] + [" ".join(items) for items in turns.values()]) + "\n"
    expected_outcomes = iter(outcomes)

    def verify_item(position, item):
        expected = next(expected_outcomes, None)
        actual = _export_outcome(
            position, paid_move=expected is not None and "paid actions" in expected
        )
        if expected != actual:
            differences = ", ".join(
                name
                for name, value in actual.items()
                if expected is None or expected[name] != value
            )
            raise item.error(f"Exported replay differs in {differences}")

    imported = replay(
        parse(text),
        after_item=verify_item,
        explicit_bonus_end_turn=record.explicit_bonus_end_turn,
        britannia_rules_version=record.britannia_rules_version,
        green_city_tribute_rules_version=record.green_city_tribute_rules_version,
        favour_action_timing_version=record.favour_action_timing_version,
    ).game
    if next(expected_outcomes, None) is not None:
        raise HTNError("Exported HTN did not replay every recorded outcome")
    if (
        not imported.game_end
        or tuple(p.final_score for p in imported.players)
        != tuple(p.final_score for p in game.players)
        or [p.order for p in imported.end_the_game()] != [p.order for p in game.end_the_game()]
    ):
        raise HTNError("Exported HTN did not reproduce the finished game")
    return text
