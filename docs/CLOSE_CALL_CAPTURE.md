# Close-call capture and review

Run the collector on already-saved, trusted `.hansa` positions from a clean
checkout. Saved-position scoring never plays a choice or modifies training or
the fixed evaluation suite. Supply **only your own trusted model and trusted saves**:
their loaders are not sandboxed. Keep the model file unchanged while the
collector runs. Passing `--trusted-mature-model` is your
explicit approval of the checkpoint's maturity; the collector does not infer
maturity from uncalibrated predictions or an arbitrary model number.

```text
python tools/capture_close_calls.py my-late-position.hansa --trusted-mature-model my-mature-model.pth --engine-revision YOUR_FULL_GIT_SHA --max-q-gap 2 --top 3 --output training_output/close-calls
```

With these settings, the top three distinct choices pass when the best minus
third-best mean raw Q is **at most 2**. With `--top 2`, the comparison is to the
runner-up. Q is a model return estimate in its training units, **not a percent
or win probability**. Threshold 2 is illustrative, not calibrated. Use
`--min-best-q` if you have a calibrated minimum value. Every legal choice is
scored without sampling or noise; engine-recognized aliases are averaged and
each alias retains its structured action and its own `raw_q` from that same
inference pass. The group mean determines the rank and top gap. Previously
saved captures may have group means only; repeats do not rewrite discovery.

The collector only inspects nonterminal normal action phases. A position must be
within the configured gap of the engine's score goal (`--score-gap`, default 4),
the actual map's full-city limit (`--city-gap`, default 1), or marker-pool
exhaustion (`--markers-remaining`, default 2). A low pool is an indicator, not a
guarantee the next action ends the game.

Each capture contains the intact `position.hansa` plus `capture.json` with the
ranked legal groups, thresholds, model hash, supplied engine revision and source
context. The revision is recorded as supplied; run from a clean checkout and
pass its actual revision. Use one writer per directory and a different
directory to rescore positions with another model or different thresholds.
The validated payload hash ignores header timestamps and deduplicates exact
snapshots; it does not normalize strategic equivalence. An eligible duplicate
increments `encounter_count` without rescoring or replacing the original
discovery. Existing records without a count start at one.
Within one capture command, passing the same position with different display
message settings also counts as a repeat after the first copy was saved or
matched to an exact existing capture.
Score and random state differences still count as different positions. The
collector does not scan earlier captures to compare message settings. To count
a repeat against an earlier capture with different message settings, add
`--match-capture state-FULL_STATE_HASH` to the normal capture command. Use the
name of one trusted capture folder inside `--output`. Only that earlier
position is checked; the original save and discovery details stay intact.

The collector works in input order, examining at most `--max-inputs` (default
50) and retaining at most `--max-states` captures (default 20). At capacity it
still counts eligible repeats within that input budget, but neither scores nor
saves new positions. Invalid inputs or existing records are skipped and
reported; a nonzero exit reports at least one failure.
The JSON summary also reports the average Q gap and counts by map, player
count, reason, and top-two action types for newly saved positions only. Repeats
and skipped positions don't count. A saved position can count under more than
one late-game reason; if nothing was saved, the average is `null`.

To see an existing capture in plain English without a model:

```text
python tools/capture_close_calls.py --show-capture review-only-close-calls/state-FULL_STATE_HASH
```

Use a trusted capture folder created by this tool. The display reads only
`capture.json` and `position.hansa` in that folder. It shows the turn, why the
position was late, the top choices and their raw Q gap, and the recorded
move if the capture includes one. It prints the verified saved-position hash.
For replay captures, it also prints the recorded archive hash, replay position
(`--after-interactions`), and exact action index when available. These details
come from the capture; this view does not open the source archive, score new
moves, or change files.

To inspect a known replay decision instead, substitute
`--evaluation-record game-N-ID.json.gz --after-interactions N` for the save
argument. `N=0` selects the starting position; other values select the position
before interaction N+1. Keep the evaluation archive's original `starts/`
directory alongside its batch directories. This mode first replays the whole
game to verify terminal scores and winners, then reconstructs just the selected
position. Unfinished, corrupt, and Mission Card games are rejected; full saves
would reveal hidden cards. The capture adds the archive SHA-256, start SHA-256,
and interaction offset, plus the action index actually played at that point.
The existing caps, late-position filter, and dedup
still apply. Keep captures outside training and the fixed evaluation suite.

If you do not know which step to inspect, run
`python tools/capture_close_calls.py --evaluation-record game-N-ID.json.gz --list-late-steps`.
This verifies the same completed replay and prints up to `--max-inputs` late-game
positions in replay order, without loading a model or saving any positions.
Use a listed `after_interactions` number for capture. A listing shows proximity
to game end, not model uncertainty.

To find close calls without saving positions, repeat `--evaluation-record`
for the trusted archives you want to inspect. For example:

```text
python tools/capture_close_calls.py --evaluation-record game-1.json.gz --evaluation-record game-2.json.gz --list-close-steps --trusted-mature-model mature.pth --max-q-gap 2 --top 3 --max-archives 2 --max-inputs 10
```

The summary counts archives checked and rejected, positions scored, and close
calls. At most the first ten eligible positions per verified archive are scored
in this example, including non-matches. For each archive and overall,
`positions_skipped_at_limit` counts additional eligible positions in verified
archives that were not scored, not rejected archives or ineligible positions.
If any were skipped, zero close calls means none were found in the scored
positions, not in the entire replay.
Increase `--max-inputs` to score more. Rejected archives are reported without hiding
successful results and give a nonzero exit status. Sources are unchanged.
Each close call shows the move that was actually played, its rank among legal
choices, and its own raw Q score, even when it falls outside the requested top
choices. The group's mean Q can differ from the exact move's Q. The verified
final scores and winning seats come from the recorded game only; they do not
predict what would have happened after an alternative move.

To save just one result, copy its archive path, `archive_sha256`, and
`after_interactions` offset into the capture command. The hash check stops if
the file changed since you selected it. For example, if game 1 lists offset 7:

```text
python tools/capture_close_calls.py --evaluation-record game-1.json.gz --after-interactions 7 --expected-archive-sha256 ARCHIVE_SHA256_FROM_LIST --trusted-mature-model mature.pth --engine-revision YOUR_FULL_GIT_SHA --max-q-gap 2 --top 3 --output review-only-close-calls
```

To save several close calls for review in one pass, use completed
evaluation archives with:

```text
python tools/capture_close_calls.py --save-close-steps --evaluation-record game-1.json.gz --evaluation-record game-2.json.gz --trusted-mature-model mature.pth --engine-revision YOUR_FULL_GIT_SHA --max-q-gap 2 --max-archives 2 --max-inputs 10 --max-states 6
```

This checks up to two archives and scores up to ten eligible positions per
archive, keeping at most six total captures, including those already in
`training_output/review_only_close_calls`. The report separates positions
saved, repeats, invalid saves
and close calls skipped because storage was full. Once full, scanning
continues within the scoring limit and repeats can still update counts.
Each saved position keeps the source archive and action, with no second
model evaluation. This mode cannot write to the training or evaluation
datasets, and its source metadata blocks import into managed practice.
It takes completed evaluation archives, not HTN files.

By default, captures are saved in archive and replay order, so an early archive
can fill the review folder before a closer decision in a later archive. Add
`--prefer-closest` to save by the smallest gap between the model's top two
raw scores across the archives in the same run, breaking ties toward the later
replay step. With that flag, `--max-inputs` limits scoring to the latest
eligible positions in each archive. `--top` and `--max-q-gap` still determine
qualification: `--top 3` filters first versus third, while save priority uses
first versus second. Qualifying snapshots are temporarily staged, not scored
twice. Existing captures are not replaced; when the folder is full, repeats
still count but no new positions are saved.

Use `--max-new-per-archive 3` with `--save-close-steps` to retain at most
three new captures from each exact source archive (identified by its SHA-256)
in this invocation, including byte-identical copies of an archive. The
default has no separate per-archive save limit. This does not alter the
`--max-inputs` scoring limit or the total stored `--max-states` limit. With
`--prefer-closest`, the new-save cap applies after sorting. Repeated positions
still update encounter counts without consuming a new-save allowance.
The report's `archive_cap_skipped` counts otherwise eligible new captures
skipped only by this extra limit; `cap_skipped` still counts the total-storage
limit. Existing captures remain unchanged apart from eligible encounter counts.

Duplicate positions keep the source and move from their first capture. The
batch review command uses the fixed review folder above; pointing it at the
same position in a different replay does not replace its source.

To see the saved board without playing it or loading a model, open that
capture's trusted `position.hansa` in the desktop inspector:

```text
python hansa_game.py --inspect-save training_output/review_only_close_calls/state-FULL_STATE_HASH/position.hansa
```

The window shows the saved turn, acting seat, and phase. It never plays a move
or saves anything. Close it to leave the position unchanged. The normal
**Load Saved Game** menu item still resumes live play.

Keep this review directory separate from holdout inputs and training datasets.

No in-training capture, automatic maturity estimation, optional-module
counterfactuals, replay branching, HTN corpus ingestion, or rollout evaluation
is part of this workflow.
