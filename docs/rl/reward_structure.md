# Reinforcement-Learning Rewards and Credit Assignment

## Decision

Training uses score-derived rewards after every selected interaction and winner-only rewards after final scoring. The shared model remains frozen while a game is active. Training normally uses effective batches of up to 256 sampled decisions; fresh trajectories instead use up to four effective batches, and generated early trajectories sample across eight chronological sections. The default sampled-decision cap is 1,024 for mid/late/end games and 4,096 for fresh or generated early games. Unfinished no-replacement-route and action-limit trajectories do not train; retained diagnostics do not authorize an optimizer update or terminal winner credit. Evaluation games never update the model.

Representative sampling keeps every pickup and placement from a selected normal
Move or permanent Move Any 2 workflow together. Grouping keeps every interaction
that produced the outcome in the same sample. An undo of a paid normal Move
does not itself give the entire Move a negative training target; it is recorded,
and a separate final-placement preference can teach a different finish.
Paid normal-Move workflows begin without terminal credit. They regain it only
when the next non-Move paid action claims a route completed by their
uninterrupted same-turn Move chain **and the claim has a realized useful
outcome**, using the same useful-claim gate as a delayed retained Move claim.
Only workflows that contributed to that route through a changed destination
still occupied at Move completion regain credit. A pointless claim, an inert
permanent claim without a realized benefit, or an isolated additional office
does not restore winner credit merely because it follows a Move immediately.
Actual score, upgrade, marker and other reward deltas and the claim's own
terminal eligibility remain unchanged.
A transient visit or identical restoration is not a contribution; a retained
shape change can be. Permanent Move Any 2 does not use this restriction.
When a saved Move has already started placing pieces or lacks its original
snapshot, only the visible continuation is grouped. Its unknown earlier
pickups and destinations do not earn inferred movement or terminal credit.

Authoritative projected scoring provides the main reward signal. A smaller set of
explicit training-only rewards and penalties supplements it where score changes
alone do not describe efficiency or short-term progress. These adjustments do
not alter game rules or scoring.

## Primary Objective, Placement, and Player Count

The primary objective is to win. A winner's terminal reward scales with final
prestige, so winning with a stronger score is better than winning with a weaker
score. Second through fifth place receive no placement reward; they retain only
their legitimate decision rewards. This avoids teaching the model to settle for
second place instead of pursuing a possible win.

The engine applies the rulebook tie-breakers before training identifies the
winner. If those tie-breakers still leave shared winners, every remaining winner
receives the winner terminal reward. Reward constants are identical in three-,
four-, and five-player games; player count changes the competitive environment,
not the value of a prestige point.

## Authoritative Projected Prestige

After each selected interaction, training compares the acting player's projected final prestige total with the value immediately before the interaction.

The projection uses the same calculation as final scoring:

- current in-game prestige, including gold-coin offices and East-West awards;
- four points for each completed non-Keys ability;
- Emperor's Favour additions to completed abilities and controlled cities;
- the current bonus-marker set score;
- printed Coellen/special-prestige values;
- two points per controlled city;
- current largest-network size multiplied by Keys;
- Mission Card projection;
- Britannia regional projection; and
- every other category included by authoritative final scoring.

The immediate reward for a decision is:

```text
100 × (projected score after the decision - projected score before the decision)
```

This naturally produces positive or negative rewards. Examples include:

- gold-coin office: `+100`;
- East-West: `+700`, `+400`, or `+200`;
- completing an ability: normally `+400`;
- gaining city control: normally `+200`;
- losing city control: normally `-200`;
- bonus-marker reward: `100 ×` the change in the marker-set score;
- special-prestige space: `100 ×` its printed value; and
- network, mission, Britannia, or Emperor scoring: `100 ×` the projected change.

If one interaction changes several categories, its reward is the net projected-score change. Opponents' score losses do not become an extra denial reward for the acting player.

## Neutral Actions

The following receive no automatic base reward merely for being performed.
Specific results can still earn the focused training rewards or penalties
documented below:

- Income;
- normal Move;
- displacement or being displaced;
- Move 3;
- Swap Office;
- Block Route;
- buying Emperor's Favour; and
- blocking or denying an opponent.

They still receive a reward when their completed interaction changes the acting player's authoritative projected score. For a tile purchase, the actual buyer's projected-score delta is attributed once to the observed tile choice. If the payment resolves immediately, that delta is already on the correct choice. If a separately selected bonus-marker payment resolves the purchase, the delta is transferred from the final payment decision to the initiating choice only when the purchase is observed to succeed. An incomplete or unobserved purchase receives no invented credit; the transfer does not change official scoring.

### Income efficiency

Income has no positive reward merely for being performed. During training, a
normal Income decision receives a configurable penalty for any unused finite
Bank capacity, whether the player chooses a smaller legal mix or General Stock
contains too few pieces:

```text
-income_penalty_scale × (Bank capacity - pieces received) / Bank capacity
```

The default scale is `100`. A full-capacity Income has no penalty, and Bank
`C/all` has no unused-capacity penalty because ordinary Income now offers
only the exact legal choice that takes every available Trader and Merchant.
Finite Bank choices and their penalties are unchanged. Explicit historical
partial C quantities are replay-only and are not current training labels. The adjustment
belongs only to that Income decision and does not change Income legality, piece
movement, or any other decision’s learning target.

### Current training-only adjustments

The current trainer also applies these deliberately shaped signals:

- Up to `+50` for a +3 Actions marker or `+75` for a +4 Actions marker,
  proportional to the granted paid actions actually used, excluding a
  verified stationary or strategically equivalent normal Move. Actual capacity
  is consumed unchanged; the parallel reward ledger uses ordinary capacity
  first, then observed marker grants in activation order, so wasting ordinary
  actions cannot manufacture dependence on a marker. A grant that supplies no
  eligible extra action gets neither this bonus nor winner credit. The exact
  redundant pre-win Place/clear or Income proof may also refund its explicitly
  named paid units from this reward ledger after the real identical win; the
  virtual last eligible slots are rolled back without restoring actual capacity
  or altering their local penalties. Other paid actions and the scoring rewards
  remain separate.
- An extra `+75` when Swap Office actually moves the acting player’s square
  from a printed square office to an adjacent, higher-Privilege printed circle
  office held by an opponent. Added offices do not qualify. Ordinary score
  changes still count separately.

- `+50` for a paid route claim, before subtracting prestige awarded to opponents.
  The paid Additional Trading Post claim also qualifies; free marker activation
  and replacement-marker placement do not;
- Completing or concentrating pieces on a route during Move is tracked, but
  does not itself earn the historical +50/−50 route or +10 focus bonuses;
- `+250` when the player's next paid action usefully claims a route the preceding
  Move made newly claimable. Filling multiple routes still awards the combination
  once, and any intervening paid action, including completed displacement,
  forfeits it. A pointless claim receives no combination reward. Neither does
  an unusable permanent marker alone, or an isolated Additional Trading Post
  office with no other benefit. A connected office (even in a smaller network),
  real upgrade, points, usable marker effect or other qualifying benefit can
  earn the combination. A narrowly verified whole-route transfer from an
  already legal upgrade to another otherwise identical claim of that same
  upgrade city (equal endpoint points, no marker, region, or other movement)
  does not earn the combination or Move winner credit when claimed as the next
  paid action. Verified free +3/+4 action-budget grants or ordinary Move3
  workflows proven to leave strategic occupancy and public resources/scoring
  unchanged may intervene without invalidating the proof; other interactions
  conservatively clear it.
  The original contributing placements retain their bounded claim-linked credit;
  no new penalty applies. Different upgrades, actual extra points, delayed
  claims or uncertain transfers are not covered by this proof. Also withhold
  only the extra combination bonus if the Move accomplished exactly one net
  same-shape transfer (even with padded or equivalent land-post restorations)
  and an ordinary legal placement of that shape could already have completed
  the same route in one action. Real multi-piece moves, scarce compatible supply,
  taxed, regional, maritime or special-marker routes, and intervening effects
  that change the comparison are exempt. Actual useful-claim rewards, linked
  setup credit and otherwise eligible winner credit remain. The behavioral
  conversion count records the useful immediate Move-to-Claim even when this
  optional bonus is withheld; the separate reward-awarded count records payout.
  Existing single-piece conversion metrics still count nominal pickups;
- `-250` when a paid route claim gives the acting player no office, upgrade,
  bonus marker, actual/projected points, or permanent marker. A route with a
  permanent marker remains exempt even if its effect cannot be used. An actual
  Keys track advance counts even if the multiplier stays the same;
- one flat `+25` for a verified new defensive action against the next player:
  a displacement that disrupts their already completed valuable route, or a
  normal Move placement that leaves a blocker on their otherwise fully
  controlled route. The latter requires a legal, useful claim after one
  compatible Place or Move in a simulated unblocked position. No speculative
  Income, subsequent marker uses or general strategic value are assumed.
  Credit belongs to the original paid displacement choice or the retained
  blocking placement (shared across qualifying placements within a single
  Move), never to the opponent's mandatory response or an unrelated final
  placement. A proved equivalent sole final upgrade reachable on another
  ready or equally cheap route is not denied. Inert maxed +1 Privilege with
  no other useful claim has no denial value. Different scores, usable markers,
  offices, genuine second upgrades and future office access remain protected.
  An actually legal ordinary office joining previously separate network
  components counts as a valuable bridge; an equivalent surviving bridge
  suppresses the denial bonus. The existing once-per-blocker/threatened-player/route ledger
  prevents repeated removal and restoration from farming this reward; a
  genuine claim by the threatened player resets the corresponding threat.
  This does not add a base reward or penalty for Place or Displace;
- no stand-alone reward merely for adding pieces to a route through Place or
  Displace; useful retained setup can earn the bounded claim-linked pool below;
- `+25` for the piece released by each actual Privilege, Book, Actions, or
  Bank upgrade, including the final step. Non-final steps also receive a
  game-progress-scaled future-use reward (see below);
- `+25` for each actual Keys track advance, including the `2 → 2` step and a
  free Upgrade Ability marker. No bonus applies without an advance. Existing
  network scoring is separate: `100 ×` the increase in projected network points;
- a hard local `-500` target on normal-Move initiation when only one piece can
  legally be picked up, except for an immediate undo. When another pickup
  remains after the first pickup,
  premature placements instead participate in a semantic-family ranking loss:
  every semantic remaining pickup is trained toward at least `1.0` Q above
  every semantic premature placement, with auxiliary weight `1.00`. This rule
  applies only after exactly one pickup. After two or more pickups, while
  effective Move capacity and another legal pickup remain, the best remaining
  semantic pickup is trained `1.0` Q above every premature placement with
  auxiliary weight `0.50`. Neither lesson is a reward or TD target;
- a workflow-local additive `-100` for moving only two pieces when the player's
  Book permits at least three and at least three legal pickups were available,
  and `-200` for a second consecutive Move when
  Book permits at least four. These adjustments modify only the offending
  Move's calculated return and do not enter the reward stream for earlier
  decisions;
- an undo of a paid normal Move (restoring the same owners and shapes, or
  rearranging equivalent non-maritime posts without changing their owner/shape
  totals) is recorded but does not itself replace the normal future-reward
  target. Maritime posts remain distinct. During training, the selected final
  placement participates in a separate preference loss only if one piece
  remains in hand, no legal additional pickup remains, and a legal
  non-restoring placement is available. The best non-restoring finish is
  trained toward at least `1.0` Q above the selected restoration, with
  auxiliary weight `0.25`. This is not a reward, does not punish earlier
  pickups, and is skipped when the final placement has no such alternative;
- an observed ordinary Move 3 marker workflow that ends with the same owners
  and shapes (including equivalent non-maritime post rearrangements) receives
  no winner terminal credit on its activation or subsequent interactions.
  Actual immediate rewards are preserved and no new penalty applies. Maritime
  posts remain distinct. A genuine relocation retains normal eligibility;
- a local `-1,000` target for a permanent Move Any 2 workflow that restores
  the same owners and shapes or equivalent non-maritime posts;
- a local `-1,500` target for the third and every subsequent consecutive
  completed normal Move. A different normal action or a new turn resets the
  sequence;
- a local `-500` target for every normal Move workflow in a completed turn when
  the player spent at least two actions and every paid action was Move. Any
  other paid action prevents this whole-turn penalty. This and the consecutive
  Move penalties still apply to undoing normal Moves; and
- `-500` for the player responsible for leaving no legal route on which to place
  a required replacement bonus marker.

These are training signals, not Hansa prestige. They are tested separately from
the authoritative score projection.

## Terminal Rewards

After final scoring:

- each eventual winner receives `100 ×` that winner's final total score;
- non-winners receive no terminal reward;
- the player whose decision triggered game end receives another `+150` only if that player is an eventual winner; and
- triggering game end while losing gives no terminal bonus.

The winner reward uses the full official final score, independently of already
recorded projected-score rewards. Earlier score rewards are not subtracted.
For example, an ending winner on 44 official points receives `4400 + 150 = 4550`.

Normal decisions retain their own immediate rewards and eligible terminal rewards.
A losing player keeps legitimate immediate rewards for each action even though
their terminal reward is zero. Paid normal-Move workflow interactions retain
only their own immediate rewards and receive terminal credit only through the
verified Move-to-Claim rules above. Later ordinary rewards or penalties do
not flow into an earlier Move, whether useful or pointless. Permanent Move
Any 2 restoration retains its negative local target.

## Per-Decision Credit Assignment

Every `TrainingDecision` records:

- the acting player's visible observation;
- the training legal-action mask;
- the selected action index;
- the acting player;
- the game turn containing the decision;
- the projected-score reward delta for every player caused by that interaction;
- the acting player's immediate reward delta;
- an optional workflow-local movement target;
- an optional workflow-local additive movement adjustment;
- whether the decision may inherit terminal credit;
- the assigned policy tier and selection metadata; and
- the discounted reward-to-go calculated after the game.

Paid action counts come from the original turn owner's counter, not the remaining
actions. A free terminal response can forfeit unused actions without spending
one; the last mandatory displacement response charges the original turn owner.

The full reward vector records rewards for every seat, including passive score
deltas for diagnostics. For example, Green claiming a route may award Blue a
point. Blue’s recorded delta is not assigned to an earlier Blue decision, nor
is it treated as Green’s reward. Any explicit penalty already charged to Green
on that claim remains Green’s immediate training reward. The two verified
workflow-local exceptions assign the existing defensive reward to the actual
displacer or blocking placement, and an actual tile purchase's own score delta
to the observed purchase choice instead of the payment response. These are
exact receipt-based assignments, not general backward propagation. Official
scores, winners and total reward amounts are unchanged by the reassignment.

Only the winner terminal reward is propagated backward. Training discounts
each seat’s terminal credit once per own turn; an eligible decision’s target
is:

```text
target = acting player's immediate reward + discounted winner terminal reward
```

A decision ineligible for terminal credit uses its own immediate reward only.
A final contiguous sequence of score-neutral Tribute stock responses receives no
winner credit when the game is already pending its end and the last response
completes it. Live Tribute responses and those enabling a subsequent scoring
choice (such as a Green City office) remain eligible; no immediate reward or
penalty changes.
All interactions within a player turn have the same terminal discount; other
players’ decisions cannot receive or replace that terminal credit. Gamma is
`0.99` by default, stored in the training configuration and checkpoint.
Ordinary immediate rewards and penalties never propagate backward, including
within the same turn. The explicitly verified workflow receipts described above
attach a result only to the action responsible for it. Thus a losing Place (+0),
Place (+0), Claim (+450) sequence has base targets `0, 0, 450`; if the same
player wins and eligible terminal credit is `2,000` at that turn, the base
targets are `2,000, 2,000, 2,450`. The bounded useful-claim setup pool described
below is then allocated to verified actual retained contributors.
Verified demonstration ranking preferences are unchanged and their return
targets follow this same rule. Existing checkpoints may resume without a
schema migration; previously recorded losses and reward-to-go averages are
not directly comparable across the objective change.

After normal reward-to-go is calculated, small Move-efficiency penalties are
added only to the offending grouped workflow's target. Explicitly flagged hard
movement mistakes instead replace that workflow's calculated target. Neither
kind changes any other workflow’s target, so earlier productive non-Move
decisions keep their own immediate score and terminal credit. Normal Move still uses
the narrower Move-to-claim terminal-credit rule above.

## Worked Route Example

These examples are immediate training rewards, before eligible terminal credit:

| Claim outcome | Calculation | Reward |
| --- | --- | ---: |
| Plain claim with no office, upgrade, marker, or points | `+50 − 250` | `−200` |
| Same pointless claim after Move | `+50 − 250`; no combination reward | `−200` |
| Unusable permanent marker, no other gain, including after Move | `+50`; no penalty or combination reward | `+50` |
| Same unusable permanent marker with one opponent endpoint point | `+50 − 100` | `−50` |
| Useful office claim gaining 3 projected points immediately after Move | `+300 + 50 + 250` | `+600` |
| Paid Keys advance `2 → 2`, no points gained | `+50 + 25` | `+75` |
| Paid Keys `2 → 3`, 8 connected offices, 0/1/2 opponent points awarded | `+800 + 25 + 50 − (0/100/200)` | `+875 / +775 / +675` |
| Same `2 → 3` Keys advance using a free Upgrade Ability marker | `+800 + 25` | `+825` |

Unless stated, assume no extra gains, opponent prestige, or Move-to-Claim bonus.
If a plain pointless claim awards Blue one point, Red receives `+50 − 250 − 100 = −300`.
Blue's `+100` stays in Blue's event ledger and official score, not Red's
learning target or an unrelated Blue decision. If Red later wins, Red's
eligible winner reward can still flow back to that earlier sacrifice. A paid
normal Move receives terminal credit only under the retained-contribution
rule, independently of the immediate combination reward.

## Known Reward Risks

Shaped rewards make early learning easier, but they can also be exploited. A
model could repeatedly pursue small placement, route, movement, or upgrade
rewards while reducing its chance of winning. Large penalties can similarly make
the model avoid a strategically correct sacrifice. Training therefore evaluates
fixed games by win rate, final score, and game length in addition to loss. A
falling loss alone is not evidence that the policy is improving.

Reward leakage is controlled by recording a reward vector for every interaction,
using only the acting player’s immediate reward (including the verified
same-player workflow receipts), and maintaining separate terminal credit for
each player. Opponent rewards never enter another player’s
learning target. Explicit penalties, such as giving an opponent prestige during
a route completion, remain part of the acting player’s immediate reward.

## Safety and Testing

Tests must verify:

- every former `Player.reward` mutation is removed or disabled;
- projected scoring and final scoring share one implementation;
- each scoring category produces its exact `100 × prestige` delta;
- neutral actions remain neutral when projected score does not change;
- negative projected changes produce negative rewards;
- terminal rewards go only to winners;
- the end-game trigger bonus goes only to a triggering winner;
- losing players retain legitimate immediate rewards;
- ordinary rewards and penalties remain local, even within a turn;
- passive score/reward deltas remain in the event ledger without general reassignment;
- verified displacement/Move defense credit belongs only to its actual causal
  choice and cannot be collected repeatedly from the same threat;
- a no-op ordinary Move 3 loses only winner eligibility, not its actual immediate rewards;
- successful observed deferred tile purchases transfer the exact score delta once,
  without multiplying rewards or crediting bonus-marker selection;
- action markers earn their existing cap only with actual full consumption;
  partial consumption receives proportional credit and unused markers receive none;
- forced upgrade ranking distinguishes a verified useless claim on the same
  route from genuinely productive alternative claims;
- only eligible terminal credit propagates, and never between seats;
- interactions within one player turn do not discount each other;
- gamma is configurable and checkpointed; and
- model weights do not change during an active game.


### Sliding development and Move3 acquisition (protected-development-move3-v1+q-smoothl1-beta1000-v1)

Determine the fraction of future game remaining from whichever public ending
condition is closest: highest live VP out of 20, replacement bonus markers
remaining out of 12, or full cities relative to the map's completion limit.
Use the smallest remaining fraction, clamped to zero through one. Do not sum
the three deductions or look at the hidden order or types of replacement markers.

For each actual Actions, Bank, Book or Privilege advance, the released piece
receives a fixed +25. The total flat reward for a non-final first Actions
upgrade is 600 at the opening, 550 when half the game remains, and 25
at the end, with a straight line between those milestones. Other non-final
advances use 450, 400, and 25. Final steps earn only the released-piece
reward beyond their actual projected points. Maxed or unchanged tracks receive
nothing from the ability reward.

An ordinary Move3 acquired from a paid route claim receives another 50
multiplied by the same fraction, in addition to its normal marker acquisition
value. Both starting and replacement Move3 markers use the same visible-marker
rule: no extra payout for activation, exchange, failed claims, or a marker that
did not actually move into the claimant's inventory.

Snapshot the fraction before the action. If the action starts game termination,
the future-use portions become zero; actual piece, VP, marker, ordinary claim,
and terminal rewards stay intact. Keys and game rules are unchanged. No special
city bonus is introduced: actual high-value office and regional point gains
already remain in their ordinary projected-score reward.

### Claim-linked setup credit (immediate-linked-setup-v2)

One useful actual paid route claim may add a +25 **learning-only** pool split
among distinct prior voluntary setup workflows that installed pieces still present
on that claimed route. The pool is divided again within a contributing Move's
actual pickup/placement interactions, a displacement response's genuinely
chosen retained destinations, an observed own-piece cross-route permanent
MoveAny2 workflow, or actual chosen permanent Place2 destinations, not
multiplied by pieces or aliases. Moving opponents'
pieces can remain strategically useful without creating own-claim setup credit.
Merely
being displaced, a compulsory equivalent location, and a source selector or
restoration do not qualify; accepting an optional extra piece instead of a
legal decline can qualify if its actual destination survives until the claim.
Consumed, displaced, or moved-away pieces cannot credit their earlier placement.
Compulsory responses, speculative deferred permanent effects, maxed upgrade-only
claims (even actual VP on those routes still keeps its ordinary reward), scripted
filler, and existing hard local targets receive no linked pool. No Income credit
is implied. Distinct genuine claims may each allocate a pool to their own
retained contributions from a single Move. A clearly useless route claim does
not inherit winner terminal credit itself; eligible useful claims and purposeful
winning end triggers retain it. A narrow exception also withholds winner credit
from a voluntary, consecutive ordinary Place sequence that fills a previously
empty plain route, clears it without any benefit or other legal claim outcome,
and then immediately wins via an independent claim already legal before that
sequence. Replaying the independent claim must produce identical final score
breakdowns and winners. No new penalty is added; a useful alternative office or
upgrade, marker, real VP, regional complication, earlier setup, or interleaved
action is outside this proof. A playable free marker or other legal enabling
option also defeats the proof, since it could make the filled route useful.
One ordinary paid Income immediately followed by an independent already-legal
winning claim uses the same exact replay proof. When the Income was never
needed and no Favour, marker, or other intervening action occurred, it loses
only winner credit, not its existing finite-Bank penalty. Ordinary projected score and immediate penalties
are not changed by this teaching mechanism.
