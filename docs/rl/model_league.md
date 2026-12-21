# Historical-opponent league design

This proposed design is tracked in [issue #6](https://github.com/Gozuk99/Hansa-Development/issues/6).
It does not enable league training, run comparisons, or modify checkpoints.
The latest checkpoint remains the only learner. A historical opponent is
training variety, not a better model or a promotion candidate.

## Opponents and learning

- Keep current-only self-play as the default. In a future opt-in pilot, start
  with 80% current-only games and 20% games with one frozen historical seat.
  Every other seat uses the current model and keeps its existing exploration
  and training behavior. An empty compatible pool leaves current-only play.
- Give half the historical draws to the newest eligible prior checkpoint
  and half uniformly to older eligible milestones. If one group is empty,
  use the other; do not put the champion or any past winner ahead of the
  current learner. Sample across ordinary curriculum starts rather than
  reserving historical opponents for one map or phase.
- Cycle the historical seat through every position within each supported
  player count. Seed the mixture, checkpoint selection, and seat rotation
  independently from game setup. Pin the pool membership and weights for a
  batch; record artifact hashes, selection settings, seeds, and seat ownership.
  Resume with that same pool and cursor or stop explicitly if they cannot be
  reconstructed. Changes to pool membership take effect at a batch boundary.
- Load historical replicas for inference only. Their weights, buffers,
  artifacts, and optimizer state must not change. Their actions still shape
  the game, but only decisions made by current-model seats can enter training
  targets or gradients. Use a negative test proving no older seat can add
  samples; verify old hashes after the pilot.

## Retention and eligibility

Use a small pool of released inference artifacts: the immediately previous
compatible snapshot plus up to three distinct milestone snapshots from
different stages. Deduplicate by SHA-256. Keep the immutable champion,
approved milestones, and checkpoints referenced by a reproducibility or
rollback record separate from disposable pool slots. Rotating a slot removes
it from sampling, not from disk. Propose deletion only for unreferenced
duplicates or scratch candidates after confirming a recovery copy and getting
owner approval; no automatic deletion.

Admit only trusted, checksum-verified artifacts whose action and observation
schemas and architecture the current inference loader supports. Use a legacy
artifact only with an explicit tested migration into a separate inference
copy, never an in-place rewrite or silent warm start. Record the migration and
both hashes. Missing or incompatible candidates are skipped before the batch
with reasons. A missing artifact from an already pinned batch blocks exact
resume; do not silently substitute a different opponent.

## Rollout and rollback

1. **Dry-run rostering:** no training. Test repeatable sampling and seat
   balance for 3, 4, and 5 players, empty/incompatible pools, duplicate hashes,
   and interrupted resume. Verify the default path produces unchanged rosters.
2. **Small opt-in pilot:** only after the above and owner authorization.
   Keep candidate outputs isolated. Predeclare a game budget, compare learning-
   seat coverage, illegal actions, completion, and runtime against the current-
   only workflow, and stop if any frozen weights change. Any future experiment
   requires owner-started local training; cloud training is not in scope.
3. **Assess before expanding:** older styles may broaden strategy exposure and
   reveal blind spots, but may also teach obsolete exploits, reduce learner
   samples, slow rollouts, or overfit to a tiny pool. Reassess with a separate
   frozen-challenger holdout under the [evaluation and promotion design](model-evaluation-promotion.md).
   League wins do not establish improvement and cannot change the champion.
   If the pilot regresses, turn the option off and resume the known-good
   current-only run. Keep the pilot's report and artifacts for diagnosis.
