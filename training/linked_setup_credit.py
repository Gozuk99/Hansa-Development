"""Bounded setup teaching from actual retained pieces and useful paid claims.

Neither board scores nor immediate reward vectors are modified.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace

from game.structured_actions import PostInteraction, RouteInteraction
from game.turn_state import TurnPhase

CAP = 25.0  # Existing flat defensive-route scale; not another game reward.
REWARD_ATTRIBUTION_PROTOCOL = "immediate-linked-setup-v2"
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

    def before(self, action, phase, actor, index, context, starts, progress, filler):
        p = context[2] if context else None
        previous = occupant(p) if p is not None else None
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
        return (p, previous, tags, actor, index, phase, starts, progress, filler, forced)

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
    ):
        p, old, claim_tags, actor, index, phase, starts, progress, filler, forced = saved
        self.last_claim_eligible = bool(beneficial and spent)
        self.last_claim_forced = forced if self.last_claim_eligible else 0
        now = occupant(p) if p is not None else None
        if p is not None and old != now:
            self.forced.pop(p, None)
            if phase is TurnPhase.DISPLACEMENT and now[0] == actor:
                self.forced[p] = now
            prior = self.tags.pop(p, None)
            if (starts or progress) and self.move_initial is not None:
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
        if response_complete and self.pending_kick is not None:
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
        # Forced relocate/marker/other actions receive no voluntary token. Any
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
    """Allocate one bounded claim pool across distinct paid actions, then eligible rows."""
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
