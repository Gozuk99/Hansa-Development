"""Bounded setup teaching from actual retained pieces and useful paid claims.

Neither board scores nor immediate reward vectors are modified.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace

from game.action_groups import ACTIONS_BY_INDEX
from game.britannia_place_two import plan_britannia_place_two
from game.structured_actions import (
    ControlInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase

CAP = 25.0  # Existing flat defensive-route scale; not another game reward.
REWARD_ATTRIBUTION_PROTOCOL = (
    "immediate-linked-setup-v2+protected-development-move3-v1+q-smoothl1-beta1000-v1"
)
LEGACY_REWARD_ATTRIBUTION_PROTOCOL = "legacy-reward-to-go"


@dataclass(frozen=True)
class SetupToken:
    owner: int
    shape: str
    kind: str
    paid_id: int
    rows: tuple[int, ...]


def occupant(post):
    return (post.owner.order - 1, post.owner_piece_shape) if post.owner else (None, None)


def voluntary_placement_destination(action, legal_indices, contexts, *, allow_decline=False):
    """A genuinely chosen destination, not a compulsory or equivalent click.

    Ordinary interchangeable route posts count once per piece shape; maritime
    posts keep their physical shape/location distinctions. A legal decline is
    a real alternative after the mandatory displaced piece has been placed.
    """
    if not isinstance(action, PostInteraction) or action.post_slot >= len(contexts):
        return False
    if contexts[action.post_slot][2].owner is not None:
        return False  # Board fallback pickups cannot earn a destination token.
    destinations = set()
    for index in legal_indices:
        alternative = ACTIONS_BY_INDEX[index]
        if (
            allow_decline
            and isinstance(alternative, ControlInteraction)
            and alternative.control_slot == 0
        ):
            return True  # Legal finish/decline, not another destination.
        if not isinstance(alternative, PostInteraction) or alternative.post_slot >= len(contexts):
            continue
        route_slot, route, post = contexts[alternative.post_slot]
        if post.owner is None:
            location = alternative.post_slot if getattr(route, "required_circles", 0) else None
            destinations.add((route_slot, location, alternative.shape))
            if len(destinations) > 1:
                return True
    return False


def voluntary_displacement_destination(action, legal_indices, contexts):
    return voluntary_placement_destination(action, legal_indices, contexts, allow_decline=True)


def marker_place2_sources(game, action):
    """Observe the exact selected pair before the engine consumes sources."""
    if game.turn_phase is not TurnPhase.PERMANENT_ROUTE_PIECE_SELECTION or not isinstance(
        action, IncomeInteraction
    ):
        return None
    if game.pending_britannia_place2:
        selected = plan_britannia_place_two(game, action.merchant_count)
        return tuple((shape, post) for shape, _, post in selected) if selected else None
    if game.pending_route_piece_choices:
        # The pieces just returned by the claimed Map2 route are now in
        # stock, not existing board occupants. Match the resolver's ordering.
        selected = []
        for shape, count in (
            ("circle", action.merchant_count),
            ("square", 2 - action.merchant_count),
        ):
            pieces = [piece for piece in game.pending_route_piece_choices if piece[0] == shape]
            if len(pieces) < count or any(
                piece[1] is not game.current_player for piece in pieces[:count]
            ):
                return None
            selected.extend((shape, None) for _ in range(count))
        return tuple(selected)
    return None


class SetupTracker:
    def __init__(self, contexts):
        self.contexts = contexts
        self.routes = {p: r for r, _, p in contexts}
        self.mapped_routes = {p: route for _, route, p in contexts}
        self.tags = {}
        self.forced = {}
        self.last_claim_forced = 0
        self.last_claim_eligible = False
        self.holding = deque()
        self.move_before = None
        self.move_tags = {}
        self.move_initial = None
        self.cross = []
        self.pending_kick = None
        self.response_holding = deque()
        self.response_initial = None
        self.permanent_initial = None
        self.permanent_before = None
        self.permanent_holding = deque()
        self.permanent_cross = []
        self.place2_initial = None
        self.place2_actor = None
        self.place2_before = None
        self.place2_sources = deque()
        self.place2_destinations = []

    def before(
        self,
        action,
        phase,
        actor,
        index,
        context,
        starts,
        progress,
        filler,
        *,
        response_choice=False,
        response_from_board=False,
        permanent_progress=False,
        permanent_known_start=False,
        permanent_choice=False,
        place2_sources=None,
        place2_progress=False,
        place2_choice=False,
    ):
        if phase is TurnPhase.DISPLACEMENT and self.response_initial is None:
            self.response_initial = index
        p = context[2] if context else None
        previous = occupant(p) if p is not None else None
        if permanent_progress and permanent_known_start and self.permanent_initial is None:
            self.permanent_initial = index
            self.permanent_before = Counter(
                (r, occupant(q)[1]) for r, _, q in self.contexts if occupant(q)[0] == actor
            )
            self.permanent_holding.clear()
            self.permanent_cross.clear()
        if place2_sources is not None and len(place2_sources) == 2:
            self.place2_initial = index
            self.place2_actor = actor
            self.place2_before = Counter(
                (r, occupant(q)[1]) for r, _, q in self.contexts if occupant(q)[0] == actor
            )
            self.place2_sources = deque(
                (shape, origin, self.tags.get(origin)) for shape, origin in place2_sources
            )
            self.place2_destinations.clear()
        tags = ()
        forced = 0
        if isinstance(action, RouteInteraction) and phase in (
            TurnPhase.ACTIONS,
            TurnPhase.PLACE_ADJACENT_ROUTE,
        ):
            tags = tuple(
                self.tags[q]
                for r, _, q in self.contexts
                if r == action.route_slot
                and q in self.tags
                and self.tags[q].owner == actor
                and occupant(q) == (actor, self.tags[q].shape)
            )
            forced = sum(
                r == action.route_slot
                and self.forced.get(q) == occupant(q)
                and occupant(q)[0] == actor
                for r, _, q in self.contexts
            )
        if starts:
            self.move_before = Counter(
                (r, occupant(q)[1]) for r, _, q in self.contexts if occupant(q)[0] == actor
            )
            self.move_tags = {q: t for q, t in self.tags.items() if t.owner == actor}
            self.move_initial = index
            self.holding.clear()
            self.cross.clear()
        return (
            p,
            previous,
            tags,
            actor,
            index,
            phase,
            starts,
            progress,
            filler,
            forced,
            response_choice,
            response_from_board,
            permanent_progress,
            permanent_choice,
            place2_progress,
            place2_choice,
        )

    def after(
        self,
        saved,
        *,
        spent,
        normal_complete,
        equivalent,
        beneficial,
        response_complete,
        equivalent_claim_tags=None,
        permanent_complete=False,
        place2_complete=False,
    ):
        (
            p,
            old,
            claim_tags,
            actor,
            index,
            phase,
            starts,
            progress,
            filler,
            forced,
            response_choice,
            response_from_board,
            permanent_progress,
            permanent_choice,
            place2_progress,
            place2_choice,
        ) = saved
        self.last_claim_eligible = bool(beneficial and spent)
        self.last_claim_forced = forced if self.last_claim_eligible else 0
        now = occupant(p) if p is not None else None
        if p is not None and old != now:
            self.forced.pop(p, None)
            if phase is TurnPhase.DISPLACEMENT and now[0] == actor:
                self.forced[p] = now
            prior = self.tags.pop(p, None)
            response_restore = False
            if phase is TurnPhase.DISPLACEMENT:
                if old[0] == actor and now[0] is None:
                    self.response_holding.append((p, old))
                elif old[0] is None and now[0] == actor and response_from_board:
                    # A fallback may relocate an already-boarded piece rather
                    # than create one. Only known real cross-route changes
                    # count; a reordering/return or loaded unknown origin does not.
                    if not self.response_holding:
                        response_restore = True
                    else:
                        origin, original = self.response_holding.popleft()
                        response_restore = original != now or self.routes[origin] == self.routes[p]
            if (
                place2_progress
                and self.place2_initial is not None
                and self.place2_actor == actor
                and old[0] is None
                and now[0] == actor
                and self.place2_sources
            ):
                shape, origin, token = self.place2_sources.popleft()
                if shape == now[1]:
                    if origin is not None and self.routes[origin] == self.routes[p]:
                        # Same strategic route restoration is not a new lesson.
                        if token is not None and (
                            origin is p or not getattr(self.mapped_routes[p], "required_circles", 0)
                        ):
                            self.tags[p] = token
                    elif place2_choice and not filler:
                        self.place2_destinations.append(
                            (
                                p,
                                SetupToken(
                                    actor, shape, "permanent_place", self.place2_initial, (index,)
                                ),
                            )
                        )
            elif permanent_progress and self.permanent_initial is not None:
                # MoveAny2 can mix owners. Pair all actual FIFO pickups/drops,
                # but only the actor's own retained route setup may earn a share.
                if old[0] is not None and now[0] is None:
                    self.permanent_holding.append((p, old, prior, index, permanent_choice))
                elif old[0] is None and now[0] is not None and self.permanent_holding:
                    origin, previous, token, pickup, pickup_choice = (
                        self.permanent_holding.popleft()
                    )
                    if previous == now and now[0] == actor:
                        if self.routes[origin] == self.routes[p]:
                            if token is not None and (
                                origin is p
                                or not getattr(self.mapped_routes[p], "required_circles", 0)
                            ):
                                self.tags[p] = token
                        elif pickup_choice and permanent_choice and not filler:
                            self.permanent_cross.append(
                                (
                                    p,
                                    SetupToken(
                                        actor,
                                        now[1],
                                        "permanent_move",
                                        self.permanent_initial,
                                        (pickup, index),
                                    ),
                                )
                            )
            elif (
                phase is TurnPhase.DISPLACEMENT
                and old[0] is None
                and now[0] == actor
                and response_choice
                and not response_restore
                and not filler
            ):
                # Credit the defender's own free choice only when the actual
                # retained destination contributes to a useful paid claim.
                self.tags[p] = SetupToken(
                    actor, now[1], "response", self.response_initial, (index,)
                )
            elif (starts or progress) and self.move_initial is not None:
                if old[0] == actor and now[0] is None:
                    self.cross = [(dest, t) for dest, t in self.cross if dest is not p]
                    self.holding.append((p, old, prior, index, filler))
                elif old[0] is None and now[0] == actor:
                    if self.holding:
                        origin, previous, token, pickup, pickup_filler = self.holding.popleft()
                        # Engine uses FIFO; never guess if shape/owner proof is missing.
                        if previous == now:
                            if self.routes[origin] == self.routes[p]:
                                # Non-maritime slots are interchangeable, but
                                # a real maritime slot change is not a restoration.
                                route = self.mapped_routes[p]
                                if token is not None and (
                                    origin is p or not getattr(route, "required_circles", 0)
                                ):
                                    self.tags[p] = token
                            elif not pickup_filler and not filler:
                                rows = tuple(sorted({self.move_initial, pickup, index}))
                                self.cross.append(
                                    (p, SetupToken(actor, now[1], "move", self.move_initial, rows))
                                )
            elif phase is TurnPhase.ACTIONS and now[0] == actor and old[0] != actor and not filler:
                kind = "place" if old[0] is None else "displace"
                token = SetupToken(actor, now[1], kind, index, (index,))
                if kind == "place" and spent:
                    self.tags[p] = token
                elif kind == "displace":
                    self.pending_kick = (p, token)
        # A Displace installation occurs before the payer's action is spent;
        # only confirm it after the defender response really completes.
        if response_complete:
            self.response_holding.clear()
            self.response_initial = None
            if self.pending_kick is not None:
                q, token = self.pending_kick
                if occupant(q) == (token.owner, token.shape):
                    self.tags[q] = token
                self.pending_kick = None
        if normal_complete and self.move_initial is not None:
            if spent and not self.holding:
                if equivalent:
                    # Same semantic position: preserve old route/shape tokens,
                    # assigning interchangeable same-route posts with no new lesson.
                    self.tags = {q: t for q, t in self.tags.items() if t.owner != actor}
                    unmatched = []
                    for q, t in self.move_tags.items():
                        if occupant(q) == (t.owner, t.shape):
                            self.tags[q] = t
                        else:
                            unmatched.append((q, t))
                    for q, t in unmatched:
                        for r, _, dest in self.contexts:
                            if (
                                r == self.routes[q]
                                and not getattr(self.mapped_routes[q], "required_circles", 0)
                                and dest not in self.tags
                                and occupant(dest) == (actor, t.shape)
                            ):
                                self.tags[dest] = t
                                break
                else:
                    # Cross-route changes only count to the extent that the paid
                    # Move really increased the destination's own shape count.
                    after = Counter(
                        (r, occupant(q)[1]) for r, _, q in self.contexts if occupant(q)[0] == actor
                    )
                    gains = after - self.move_before
                    for dest, t in self.cross:
                        key = (self.routes[dest], t.shape)
                        if gains[key] > 0 and occupant(dest) == (actor, t.shape):
                            self.tags[dest] = t
                            gains[key] -= 1
            self.move_initial = None
            self.move_before = None
            self.holding.clear()
            self.cross.clear()
            self.move_tags = {}
        if permanent_complete:
            if self.permanent_initial is not None and not self.permanent_holding:
                after = Counter(
                    (r, occupant(q)[1]) for r, _, q in self.contexts if occupant(q)[0] == actor
                )
                gains = after - self.permanent_before
                for dest, token in self.permanent_cross:
                    key = (self.routes[dest], token.shape)
                    if gains[key] > 0 and occupant(dest) == (actor, token.shape):
                        self.tags[dest] = token
                        gains[key] -= 1
            self.permanent_initial = None
            self.permanent_before = None
            self.permanent_holding.clear()
            self.permanent_cross.clear()
        if place2_complete:
            if (
                self.place2_initial is not None
                and self.place2_actor == actor
                and not self.place2_sources
            ):
                after = Counter(
                    (r, occupant(q)[1]) for r, _, q in self.contexts if occupant(q)[0] == actor
                )
                gains = after - self.place2_before
                for dest, token in self.place2_destinations:
                    key = (self.routes[dest], token.shape)
                    if gains[key] > 0 and occupant(dest) == (actor, token.shape):
                        self.tags[dest] = token
                        gains[key] -= 1
            self.place2_initial = None
            self.place2_actor = None
            self.place2_before = None
            self.place2_sources.clear()
            self.place2_destinations.clear()
        # Compulsory relocate/other markers receive no voluntary token. Any
        # consumed, overwritten, or otherwise missing piece loses its provenance.
        for q, t in tuple(self.tags.items()):
            if occupant(q) != (t.owner, t.shape):
                del self.tags[q]
        for q, origin in tuple(self.forced.items()):
            if occupant(q) != origin:
                del self.forced[q]
        if not beneficial or not spent:
            return ()
        groups = defaultdict(set)
        kinds = {}
        if equivalent_claim_tags is not None:
            # The observed source was already the same legal upgrade; its
            # retained pieces, not the gratuitous transfer, earned the claim.
            claim_tags = equivalent_claim_tags
        for t in claim_tags:
            groups[t.paid_id].update(t.rows)
            kinds[t.paid_id] = t.kind
        return tuple(
            (paid_id, kinds[paid_id], tuple(sorted(rows)))
            for paid_id, rows in sorted(groups.items())
        )


def allocate_linked_credits(decisions):
    """Allocate one bounded claim pool across distinct setup choices, then eligible rows."""
    amounts = defaultdict(float)
    credited_claims = 0
    for claim_idx, claim in enumerate(decisions):
        if not claim.setup_claim_receipts:
            continue
        groups = []
        for paid_id, kind, rows in claim.setup_claim_receipts:
            valid = tuple(
                i
                for i in rows
                if 0 <= i < claim_idx
                and decisions[i].acting_player_index == claim.acting_player_index
                and not decisions[i].scripted_filler
                and decisions[i].local_training_target is None
            )
            if valid:
                groups.append(valid)
        if not groups:
            continue
        credited_claims += 1
        for rows in groups:
            per_row = CAP / len(groups) / len(rows)
            for i in rows:
                amounts[i] += per_row
    return dict(amounts), credited_claims


def linked_credits(decisions):
    return allocate_linked_credits(decisions)[0]


def apply_linked_credit(decisions, amounts=None):
    if amounts is None:
        amounts = linked_credits(decisions)
    return tuple(
        replace(x, reward_to_go=x.reward_to_go + amounts[i]) if i in amounts else x
        for i, x in enumerate(decisions)
    )
