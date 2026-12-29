# Opt-in search-assisted teaching experiment

The original SAVE-style planner in `save_search.py` remains isolated. The
teacher uses bounded same-turn comparisons with the existing model; it is not
full AlphaZero, Gumbel AlphaZero, SAVE or graph search.

To keep the same upgrade-demonstration curriculum and continue the existing
checkpoint, from the repository root:

```
python tools/run_curriculum_training.py --upgrade-demonstration --iterations 500 --batch 100 --search-teaching
```

Without `--search-teaching`, the ordinary run remains unchanged. The flag
requests at most 200 independent generated positions following each batch of
ordinary games. It optionally accepts a smaller number for isolated tests.
Keep normal checkpoint/playable/CSV integrity checks; use a separate cloud or
disposable checkpoint when experimenting, and preserve a completed baseline
before enabling the teacher on valuable weights.

Search has a cooperative 180-second wall-clock budget including generation,
rollouts and optimization, with a ten-second learning reserve. Individual
positions get up to five seconds, generation checks the deadline between
single attempts, and each rollout branch is capped at 100 interactions. No
more positions start after the budget or the existing scheduled cutoff.
One indivisible generation, inference or optimizer operation may exceed its
deadline; a late update is rolled back rather than retained. The report shows
actual elapsed time, attempted and skipped positions, accepted comparisons,
margin changes and whether an update was applied.

Each selected training-only position compares the highest-ranked semantic
action group against up to three alternate legal groups (including a direct
route claim if available). Candidate and baseline use matched public-consistent
sampled marker worlds, and the actual active actor including displacement or
other responses. Continuations obey the ordinary training full-pickup scaffold.
A preference must show a sole terminal win, or a clear realized score-and-margin
gain or lasting upgrade without loss in score, margin, other upgrades, reusable
merchants, unused bonus marker capabilities or durable tiles. The comparison
must agree under a greedy policy pair and two independently sampled top-two
policy pairs. Failed, censored, unsupported or inconclusive comparisons do not
teach either a reward or a penalty. Nonterminal superiority is a conservative
same-turn heuristic, not proof of better long-term gameplay.

Up to 10% of the requested positions (20 of 200) are eligible for a
longer comparison, rotating the randomly selected slots each batch. Existing
same-turn improvements still take precedence. If none exists, one candidate
that genuinely gains an upgrade, office, marker or prestige while giving an
opponent actual VP and worsening projected score or margin may be considered.
The same three fresh paired confirmations must all reproduce the investment
and demonstrate a sole win or higher projected score AND better margin after
the current turn, intervening opponents' turns, and the original actor's
next complete turn. No game-end loss, missing outcome, or speculative
investment qualifies. All original resource guards remain: a useful merchant
office or prestige claim that consumes a scarce merchant can still be rejected.
The same five-second position limit, branch interaction limit, batch deadline
and learning reserve apply. Reports separate accepted same-turn and longer
trade-off lessons and incomplete/unconfirmed longer comparisons.

Only confirmed better-vs-baseline pairs teach the existing Q head with a
group-average relative-ranking loss. There are no fabricated rewards, modified
terminal targets, or changes to the shadow policy head. At most one optimizer
step is allowed; nonfinite tensors, regressions in confirmed margins (beyond
roundoff tolerance), failed updates or late updates restore both model and Adam.
The ordinary game's rows and matching partial checkpoint/playable model are
saved first. Teacher results stay in memory during evaluation, then publish
with the existing completed checkpoint/playable/CSV backup. If interrupted
before evaluation completes, only the optional uncommitted lesson is lost, and
the ordinary verified partial checkpoint retains its absolute game cursor.

No changes to engine rules, normal reward amounts, ordinary curriculum
distribution, model architecture, fixed evaluation suite, or the original
SAVE planner. The experiment teacher tests are included in the standard complete test suite.
They can also be run separately using
`python -m unittest discover -s experiments/tests -v`.

### Targeted setup and final-placement teaching (opt-in)

Add `--targeted-search-teaching` to the existing upgrade-demonstration command
with `--search-teaching`. The unchanged command does not capture positions or
use this experimental mode. Within the same requested positions and cooperative
180-second teacher budget, up to 40 of 200 positions may use actual normal Move
final-placement witnesses and up to 20 may use actual upgrade setup witnesses.
Unused targeted slots remain available to the existing generated-board teacher.

Only completed ordinary training trajectories publish witnesses, with per-cell
caps and duplicate tactical comparisons suppressed. No evaluation or human
archive enters this pool. A final placement must be the model's highest-ranked
exact restoration; the alternative must legally complete and actually claim a
useful route with a verified benefit. A setup witness supplies only the first
paid setup action leading to a proved upgrade within the current and next own
turn. Later actions and opponents still use the ordinary model without any
forced demonstration suffix. Each accepted comparison needs three fresh paired
confirmations and existing outcome/resource/terminal safeguards. All accepted
pairs share the existing single optional Q update and model/Adam rollback.

The bounded witness pool is temporary during a batch. Restarting from ordinary
partial progress may discard those optional examples, rather than replaying
uncertain or evaluation records. The completed receipt reports captured,
attempted, refused and accepted lessons. This tests a way to learn better
decisions; a preference improvement alone does not establish stronger gameplay.

### Human game teaching (opt-in)

Add `--human-teaching` to the existing `--upgrade-demonstration` command (with
or without `--search-teaching`). After ordinary batch training and before
evaluation, the runner can compare actual winning human decisions against the
model's highest-ranked legal alternative. It updates the Q head, not gameplay
rewards, and saves the outcome with the ordinary completed batch checkpoint.
This is demonstration learning; winning does not establish that every human
decision was optimal.

Games saved via **Save for learning** remain permanently in
`training_data/generated/training/played_games`. A per-batch deterministic
sample of up to 3 verified games contributes at most 8 decisions each,
distributed across chronological quarters and action families. No archive
is consumed or deleted and later batches may revisit games. Choices already
ranked first, policy-masked choices, normal Move continuation choices, forced
choices, exact Income events without a model label, losing human seats and AI
seats are not taught. Equivalent post actions use group-average Q comparisons.
The separate cooperative 30-second budget bounds gathering and one optimizer
step; this is not a hard timeout for an individual replay or tensor operation.
Long archives (over 2,000 interactions), oversized files, unsupported/corrupt
archives, and reserved evaluation origins are skipped rather than altering
their recorded history. A failed or nonfinite update restores both model and
optimizer. An uninterrupted successful batch records its separate receipt;
an interrupted pre-evaluation update is not durable and can be replayed from
the saved ordinary training progress. No training behavior changes unless
the new flag is supplied.

Completed desktop games that cannot be represented by portable HTN can be archived as
SHA-bound `*.exact` files. The full legal interaction history is verified against the
finished game, retained unchanged, and eligible for the same human-winner teaching
limits; these files are not HTN and cannot be used as portable notation.
