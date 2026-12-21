# Model evaluation and promotion design

This is a design for [#5](https://github.com/Gozuk99/Hansa-Development/issues/5),
not authorization to train, run a benchmark, or replace a model.

## Evaluation protocol

1. Freeze the candidate, the immediately previous checkpoint, and the current
   champion as separate, read-only artifacts; identify each by SHA-256. Compare
   candidate versus champion first, and versus previous as a regression check.
   If previous and champion hashes match, run the matchup only once. Use
   selected milestones or a frozen random/legal or simple rule-based baseline
   as diagnostics, not as substitutes for the champion.
2. Use the same full starting position, map, player count, optional modules,
   selection configuration, and action seed in each paired matchup. Run both
   seat assignments: alternate candidate/opponent by seat, then swap all seats
   on the same position. Each model gets each seat once, with equal aggregate
   seats even in odd-player games. Seats play independently, not as teams.
   Hold the seed fixed within a pair; if retrying a genuine infrastructure
   failure, repeat both mirrors and log the original failure and new seed.
   Do not retry a model's illegal action or stalled game into a better result.
3. Use identical frozen, zero-epsilon selection rules on both sides. Start
   with deterministic greedy semantic-Q (T0) for repeatability. If the intended
   difficulty uses sampling, predeclare that deployed mode as the promotion
   test and pair its action seeds too. Keep T0 and sampled results separate.
   Never backpropagate or update model, optimizer, or policy in evaluation.
4. Keep v11 as development monitoring: it has fresh and prepared positions for
   all nine map/player-count cells and is already used by training. For
   promotion, lock a separate holdout manifest before tuning or selecting the
   challenger. Use all three maps and 3, 4, and 5 players; include ordinary
   starts and natural midgame positions from disjoint seed families. Include
   optional modules in supported combinations, as predeclared slices rather
   than swapping them between mirrors. Keep fixtures and seed families apart
   from training and v11, and do not tune on promotion results.
5. Budget **27 pairs / 54 games per opponent** for a development pilot (three
   pairs per map/player-count cell), and **216 pairs / 432 games per opponent**
   for an initial promotion test (24 pairs per cell). These are planning sizes,
   not guarantees of statistical power or a single free runtime. Use resumable
   batches and predeclare the sample size; if evidence
   is inconclusive, do not keep checking after each batch. Register a new,
   separately budgeted confirmation test before collecting additional results.

Record the exact engine revision, dependency/device settings, model hashes,
manifest hash and file hashes, map and modules, state/action seeds, assignment,
retry/limit settings, result, and completion status. Save an action-trace
digest or replay for debugging. Keep incomplete rows and final state references
where available. A rejected, stalled, or timed-out game is not a normal result.

## Measures and decision

- **Primary:** within each game, split one win equally among tied winning seats.
  Sum the credits by model. Average over the two swapped games to get one
  candidate win share per pair; the neutral share is 50%. Report its difference
  from 50%, sample size, and 95% confidence interval by resampling pairs within
  map/player-count strata (cluster repeated seeds from one starting position).
  Report by opponent, map, player count, seat, and optional-module slice.
- **Secondary:** use midranks for tied places, with normalized rank
  `(players - midrank) / (players - 1)` when pooling player counts. Report average
  final score and paired candidate-minus-opponent mean score per seat, sliced
  by map/player count; raw scores are not a reliable primary cross-map metric.
  A multiplayer Elo-style rating depends on the pool and assumptions and is
  optional context, not a promotion gate. Training loss measures optimization,
  not strength.
- **Reliability:** count planned and completed games and whole pairs separately.
  Compare scores and wins only on completed pairs, and disclose failures
  separately by seed and configuration. Report invalid actions, stalls/limits,
  and mean, median, and max turns (and interactions separately). In the
  lineage head-to-head CSV, `average_actions` uses only completed pairs with
  both interaction counts recorded. Timeouts and failures are counted
  separately. The action cap
  is a safety net, not a detector for repeated states or no meaningful progress.
- **Example launch gates, agreed before testing:** the champion matchup's
  confidence interval must exclude zero improvement and its point improvement
  must be at least five percentage points in candidate win share. Require all
  planned games to finish without invalid actions or stalls. Block material
  regression against the previous checkpoint, in any map/player-count slice,
  or in game length using tolerances written into the run plan before play.
  Sparse or uncertain slices warrant review, not a claim of improvement.
  If a guardrail fails or the interval is inconclusive, retain the champion.

## Checkpoint lifecycle and #11 status

`latest` and `previous` describe candidate lineage, not approval. `champion`
and accepted milestone artifacts are immutable. Save an evaluation report
before any promotion. An independent reviewer checks fixture coverage, replay
and paired metrics; the owner explicitly approves changing the champion
reference. Archive the previous champion and keep a rollback reference. A
curriculum stage advance, successful checkpoint export, or favorable dashboard
number cannot authorize promotion.

Existing lineage tooling already discovers and hashes archived models,
mirrors seats on fixed starts, offers T0 and T5 separately, and records wins,
scores, timeouts, and failure reasons. The fixed v11 suite and replay records
are useful for monitoring. The paired report already gives score-based
normalized midranks, paired per-seat score margins and official winner credit
from saved lineage rows. New runs can report recorded player turns from
verified pair receipts; older turns remain unknown. The paired report gives a
descriptive 95% percentile interval for current-model win share (4,000 resamples
from a fixed local random seed). Resample whole completed mirrored pairs,
grouping shared recorded state seeds within each map/player-count combination;
retain the original combination weights and weight each sampled fixture
equally within its combination. If any represented combination has fewer than
two known seed clusters, or the resampling distribution is constant, the
interval is unavailable. Plain reports describe
available completed pairs only; distinct recorded seeds do not prove distinct
board contents or independence. Incomplete registered holdouts suppress
performance metrics and the interval. This is not a promotion decision or a
guarantee of statistical power. The report does not reconstruct rules-based
finishing placement. For a separately prepared holdout, invoke it with
`--holdout-manifest PATH` to verify the lineage suite fingerprint, the nine
map/player-count combinations, v11 seed/save disjointness, and completed
mirrors. This checks coverage of the registered manifest, not sample size,
prior training exposure, or model promotion.

With the current lineage evaluator, standard fixed evaluation uses the
curriculum's retry rules. Failed attempt diagnostics are kept under
`standard_failures/<model>/` in the run folder. Fresh interaction-limit rows
are retained as unfinished: the model summary excludes them from win rates,
but includes their recorded interactions and timeout counts. Repeated failures
that produce no row are not in these row-based totals.

Head-to-head evaluation keeps failed-attempt files in
`head_to_head_failures/attempt-*/attempt.json`, with a last-board save when
possible. Dead ends and missing replacement routes retry both mirrors on the
same board with a new action seed. Interaction-limit rows are retained as
unfinished; the pair does not count toward the completed-pair performance
metrics. Other engine exceptions, including rejected actions, abort rather
than retrying. The CLI counts captured failed attempts by reason, including
earlier retries that later succeeded. An empty or unreadable diagnostics folder
does not establish that all games completed without errors. These retries and
counts are monitoring behavior, not evidence that the proposed promotion
protocol above was satisfied.

[#11](https://github.com/Gozuk99/Hansa-Development/issues/11)
still needs a registered holdout run and independent baseline, rules-based
placement, richer regression views,
meaningful-progress/repetition telemetry, comprehensive provenance,
and an owner-approved champion process. The interaction cap and evaluator
diagnostics are not proof that all of those requirements are implemented.

Acceptance for the first implementation: compare identical frozen weights
under distinct IDs on a small mirrored fixture subset. Verify equal aggregate
seat exposure, 50% paired win share, matching seeds and terminal results, and
no model mutation. Add fixtures for a tied finish and an incomplete mirror;
the former must split credit and the latter must block a promotion claim.
No acceptance run is performed by this design.
