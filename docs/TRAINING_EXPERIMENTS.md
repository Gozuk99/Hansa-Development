# Training experiments and diagnostics

These optional workflows use isolated copies or read-only tools. For ordinary training, the dashboard, and checkpoint recovery, start with the [training guide](../training/README.md). None of these experiments belongs in the fixed evaluation suite or replaces your playable model automatically.

## Paired Map 2 openings

From the project folder, run:

```sh
python tools/generate_training_states.py --map2-opening-practice
```

This creates an untracked `training_data/generated/map2-opening-practice/`
folder and never overwrites it. Four four-player Map 2 setups each have one
shared start and six follow-up saves: after one paid action, after two
paid actions, and after the first round, for both Income and placement.
The manifest records both opening action indices, legal prefixes, and file
checksums. Copy every value in its `excluded_seeds` into the private holdout
plan's `excluded_seeds`. The holdout builder uses the plan's list and does
not read this practice manifest automatically.

Follow-up saves teach responses, not the opening already on the board. To
exercise the opening itself, try this isolated in-memory developer experiment.
It verifies the exact **before-action** save against the manifest and keeps
the model unchanged until both games finish. Use only a trusted scratch copy
of a compatible checkpoint:

```python
import hashlib
import json
from pathlib import Path

from training.self_play import SelfPlayTrainer

folder = Path("training_data/generated/map2-opening-practice")
start = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["starts"][0]
position = folder / start["file"]
if hashlib.sha256(position.read_bytes()).hexdigest() != start["sha256"]:
    raise RuntimeError("The practice starting save does not match the manifest")
trainer = SelfPlayTrainer.from_checkpoint(Path("practice-input.pth"))
rng = trainer.rng.getstate()
pair = {}
for opening in ("income", "placement"):
    trainer.rng.setstate(rng)
    pair[opening] = trainer.collect_game(
        position, map2_practice_first_action=start[opening]
    )

if not all(game.completed for game in pair.values()):
    raise RuntimeError("Both games must finish before training")
for opening, game in pair.items():
    print(opening, game.final_scores, game.winner_indices)
trainer.update_model(tuple(pair.values()))
```

Both games start with the same model, board and policy RNG. Later draws
can differ as their legal choices diverge. The trace includes the forced
move, but the game does not report it as the model's choice. Normal moves
and winner rewards still apply. Practice is not accepted in evaluation.
This update is in memory only. It bypasses the curriculum runner's CSV,
batch, and evaluation tracking. Do not save, overwrite, promote, or resume
a production model from this experiment. A real training run needs a
separate, verified path that records this practice lineage.

## Opening placement preference

To try the opening preference, copy **all three files** from the **same
completed batch backup** into a separate experiment folder:
`training_checkpoint.pth`, `results.csv`, and `hansa_nn_model.pth`.
The backup folder also contains `metadata.json`; leave the original backup
intact so the command can verify all three copies. Don't use the live
checkpoint, results, or playable model.

```powershell
python tools/run_curriculum_training.py --checkpoint opening-test/training_checkpoint.pth --csv opening-test/results.csv --playable-model opening-test/hansa_nn_model.pth --learn-opening-placement --opening-backup training_output/backups/batch_0902 --iterations 500 --batch 1
```

Replace `batch_0902` with the backup you copied. Keep the same curriculum
settings as the original run (for example, use the same `--batch-size`,
seed, exploration percentages, and promotion settings if you changed their
defaults). To resume the experiment, keep specifying the same three
experiment files but omit both `--learn-opening-placement` and
`--opening-backup`. The setting stays enabled in the experiment's checkpoint.
The default run is unchanged.

The first-round mask still applies. On each seat’s first normal choice in a
fresh training game, the experiment gives a small amount of feedback when
Income scores at or above either of the two highest-ranked legal placement
choices. Equivalent posts count as one choice. The placement scores are used
as a reference, not as labels for good routes. The experiment does not force
an Income move, change game rewards, or add feedback to later turns.

Test a candidate on new opening boards with Income legal and check regular
evaluation results before replacing your playable model.

## Mixed fresh and saved position training

This is a separate, opt-in experiment. It does not change ordinary training
or replace the app's playable model. One batch plays 250 fresh games across
the nine map/player-count combinations, then plays two games from each of
125 saved positions. It runs the usual evaluation afterward.

### Start with a verified backup and 125 practice saves

1. Copy `training_checkpoint.pth`, `results.csv`, and `hansa_nn_model.pth`
   from **one completed batch backup** into a new folder such as `mixed-test`.
   Don't copy directly from the live training directory. Leave the original
   backup intact; it contains `metadata.json` used to verify the copies.
2. Make a JSON file containing the 125 practice-save paths in the order you
   want to try them. Paths may be absolute or relative to the JSON file.
   These must be active managed practice saves under
   `training_data/generated/training`, not ordinary saves or review-only
   evaluation captures. Each save must have its original integer setup seed.
   Choose only one position per map, player count and setup seed, even if the
   board changes between turns. Cover all nine map/player-count combinations.
   A manual game without a recorded seed cannot be used in this mixed run,
   but can still be used for standalone practice if its source is known not
   to be evaluation. The planner rejects duplicates and starts from the fixed
   evaluation suite and the suite selected by `--evaluation-suite`; it does not
   discover other private suites automatically. Keep all other evaluation
   positions out of the list too. The
   [early Move to Claim generator](../training_data/README.md) can save at
   most 108 boards per run (12 per map/player-count combination), and it
   may find fewer. Use non-overlapping seed ranges on additional runs or
   include other eligible practice saves to reach 125 distinct positions.
3. From the repository folder, use the same curriculum settings as the
   original run. For example, replacing `batch_0902` with your actual backup:

   ```powershell
   python tools/run_curriculum_training.py --checkpoint mixed-test/training_checkpoint.pth --mixed-positions mixed-positions.json --mixed-backup training_output/backups/batch_0902 --iterations 500 --batch 1
   ```

The experiment writes only beside its copied checkpoint. Don't pass `--csv`
or `--playable-model`; it uses the two other files you copied. Add
`--disable-evaluation-sleep` if you do not want the scheduled sleep check.

### Resume or recover mixed training

For a normal resume after the batch finishes, use the same command and
same ordered JSON list but leave out `--mixed-backup`. The checkpoint
pins that list, the save contents, and the evaluation suite contents. Use a
new experiment to try a different pool. If an AI-found close call in the pinned
list is retired (even under another stage label), the mixed run stops rather
than substituting a different board. Choose a new experiment with an eligible
position list to continue practice.

Both games in a saved pair start on the same board with the same random
seed, making the first- and second-ranked distinct choices respectively.
Neither game is used unless both finish. The progress log and CSV identify
the pairs actually used. If bounded retries cannot finish both games, the
experiment stops rather than substituting a different board or a fresh game.
Don't resume a half-finished batch. Copy all three files from the last
verified completed backup (the original backup if none finished) into a
**new** experiment folder and use the first-run command with that backup
and the same positions list.

## Two-action winning witnesses

`training.near_term_win.generate_near_term_win(seed, capacity=4, player_count=3)`
builds one standalone position for three to five players. It defaults to the
Base map; pass `map_num=2` for Eastern Hanseatic League or `map_num=3` for
Britannia. In score mode, players start tied at 19 points. Three players is the
default. The function uses the balanced generator, ordinary stock and movement
setup, and a bounded seeded search. The input seed is reproducible; some seeds or capacity choices can
exhaust the search and report `StateGenerationError`. A short known fixture is
`generate_near_term_win(14_000_042, max_attempts=2)`.

The result includes a valid pre-Move game, the target route slot, and a list of
action-codec indices that prove a legal win. The proof applies the normal Move
and Claim interactions on a copy. It rejects a position unless the actor wins
outright on the 20-point trigger after exactly two paid actions, and the starting
position offers Income as an alternative. In the known fixture the Move uses two
pieces even though capacity is four. The fixture game can be saved with
`game.persistence.save_game`; it is not mutated while checking the proof.

The proof is a generator acceptance check, **not a training label, reward, or
requirement to follow the same route**. This workflow does not modify the trainer,
existing curriculum, fixed evaluation suites, or any model. It does not claim
a shortest possible win or exhaustive coverage.
Leave it outside live training until movement readiness has been checked against
the latest trusted checkpoint.

For an optional harder witness, pass `include_upgrade_distractor=True`.
The Python option itself does not save or select any files.

The generator stages one different ordinary route from the acting player's
existing stock. It must offer a real ability upgrade that spends one paid
action without ending the game. In marker or full-city examples, claiming
that route may award another player points; the trial proves that it still
does not end the game. Score-mode alternatives use uncontrolled endpoints.
The original two-action win is replayed again and must still give the same
official winner. Starting projected scores remain unchanged.

This option uses seeded route selection and may reject more seeds when no
suitable upgrade exists. It does not guarantee equal seat or route coverage,
and does not model every possible late-game board. The default witnesses,
normal curriculum, rewards and evaluation suites are unchanged.


### Save verified endgame examples for later review

From the repo root, explicitly save one proven endgame position into the
separate managed near-term win folder:

```powershell
python tools/generate_training_states.py --near-term-win-practice --map 1 --players 3 --scenario near_completed_cities --seed 8
```

This mode always includes the upgrade distractor. Choose an explicit map,
player count, seed and one of `near_score`, `near_bonus_markers`, or
`near_completed_cities`. Set `--count` to 1–5 to try successive requested
seeds with a bounded search. It verifies every start and rejects repeated
actual setup seeds or known evaluation origins before saving anything.
Pass `--held-out-suite PATH` for each extra private evaluation suite (the
directory containing its manifest). The command always checks the fixed suite.

The JSON report lists exact saved paths, requested and actual setup seeds,
and acting seats. Saves are under
`training_data/generated/training/near_term_wins/mapN/Np/end-….hansa`,
with embedded proof metadata for diagnostics. Exact repeats reuse the existing
managed save. No model is loaded or changed, no training starts, and no
files are added to the evaluation suite.

**These are engine-legal wins, not verified training-ready boards.** The normal-Move training restriction can require further legal pickups
before placement, up to effective capacity. Ordinary curriculum disables the
older General Stock Move-initiation gate; a standalone checkpoint can still
enable it. See [training policy](../training/README.md#training-policy-tiers). The generator keeps valid
partial-capacity examples rather than forcing maximum movement. Check movement
readiness before any practice run. Existing Move→Claim and other practice
pools never select these new endgame examples automatically. When ready,
choose the exact saved paths explicitly; there is no pool option for them.

The table lists proven fixtures, not generator success rates. Each succeeds with
`max_attempts=1`; the acceptance tests replay the proof through the normal engine.

| Seed | Players | Move capacity | Pieces moved | Route slot | Acting seat |
|---:|---:|---:|---:|---:|---:|
| 56 | 3 | 2 | 2 | 6 | 1 |
| 11 | 3 | 3 | 3 | 8 | 1 |
| 17 | 4 | 4 | 2 | 27 | 3 |
| 20 | 5 | 4 | 3 | 33 | 3 |
| 5 | 3 | 5 | 3 | 14 | 2 |

All score-mode examples start tied at 19 board points, and their projected
final scores are within three points of each other. The Move5 example moves
three pieces with capacity for five.

For the bonus-marker ending, pass
`ending_condition=EndingCondition.NEAR_BONUS_MARKERS`. The supply pile is empty,
but three collectible markers remain on routes. This form accepts only positions
where the actor is tied or behind on projected final points and cannot immediately
claim a marked route. The proof requires a real win in two paid actions with no
player reaching 20 and no completed-city ending. Seed 10, three players, Move4 and
`max_attempts=1` proves a three-piece Move then Claim from one projected point behind.
Removing that route’s marker prevents the ending even if the same Move and Claim
are made. This witness remains separate from both training and the fixed evaluation
and holdout suites.

For the full-city ending, pass
`ending_condition=EndingCondition.NEAR_COMPLETED_CITIES`. With seed 8, three
players, Move4, and `max_attempts=1`, seat 3 starts tied for the projected lead
at 27 points. Move three squares onto Minden–Paderborn, then claim the last
office in Minden. The tenth full city ends the game and seat 3 wins 29–26–25.
Taking only points on the same route does not end the game. No player reaches
20 on the board and the bonus-marker pile is not the trigger. This is a
development practice position, not part of training or a holdout evaluation.

The following examples use three players, Move4, and `max_attempts=1`:

| Map | Ending | Seed | Route |
|---|---|---:|---|
| Eastern Hanseatic League | Score | 20 | Kulm–Elbing |
| Eastern Hanseatic League | Bonus markers | 0 | Braunsberg–Allenstein |
| Eastern Hanseatic League | Full cities | 5 | Brandenburg–Berlin-Cölln |
| Britannia | Score | 2 | Conway–Montgomery (Wales) |
| Britannia | Bonus markers | 88 | Coventry–Nottingham |
| Britannia | Full cities | 30 | Coventry–Cardiff |

These are verified examples, not a guarantee for every seed.

### Positions the existing training rules allow

These score-finish starts also work with the older self-play Move filter
and full-pickup scaffold. Use the given player count and Move capacity with
`max_attempts=1`:

| Map | Seed | Players | Move capacity |
|---|---:|---:|---:|
| Base | 11 | 3 | 3 |
| Eastern Hanseatic League | 8,000,098 | 4 | 4 |

For Britannia, the current-rule regression uses seed 14,884,596, three players,
Move4 and `max_attempts=1`. The generator proves the winning line, but the
collector test first transfers the actor's eight general-stock squares to
personal supply (leaving two circles), preserving the total stock and board.
Do not treat the unmodified generated seed as a training-ready start.

The trainer test supplies the known line to check that its normal move choices
allow it and its normal scoring credits only the winner. This is not evidence
that a model can find the line. Other examples above prove game legality only;
the legacy standalone Move-initiation gate can hide the first pickup when
stock is high, unlike ordinary curriculum training.

For a separate practice run after movement is ready, save only the starting
board with `save_game(witness.game, path)` and pass those trusted starts to
`SelfPlayTrainer.train(starting_states, episodes=...)`. Do not pass the proof
actions to a training policy. This path is opt-in, does not add anything to the
regular curriculum or holdout, and rejects an unfinished game. A resumed
trainer requires its recorded training sources, so use an explicitly prepared
practice run rather than changing the source list of an existing run.

### Review a saved game

Run this from the project folder with a trusted evaluation replay:

```sh
python tools/report_endgame_conversion.py PATH_TO_TRUSTED_GAME.json.gz
```

The report says whether the starting player won outright on that turn within
two paid actions. It counts from the saved position, not from the beginning of
the turn. If the turn changed, the paid-action count is unavailable. An
unfinished game never counts as a win. This reads an existing replay without
loading a model, training, or starting another game.

#### Check learned pickup versus placement preferences

This local check uses four Base-map practice positions: two score finishes, one
bonus-marker finish, and one full-city finish. In each, the player sees both a
pickup and a placement when they still need another piece, and again when they
already hold enough. The check asks how the model ranks those options with the
ordinary legal moves available. It does not let the historical training scaffold
hide the placements.

Ordinary training now also keeps those legal pickup and placement choices
visible. The unconditional auxiliary lesson that every further pickup is
preferable to placing has been retired along with the default scaffold; its
historical mask-state and continuation-ranking sample metrics are therefore
zero/no samples (fractions blank), not evidence of deterioration. The old
schema remains readable. Compare actual Move capacity used, completion and
claim conversion, and both halves of these fixed readiness checks instead.
A one-piece Move is no longer hard-targeted merely because only one pickup is
available; the existing two-piece utilization penalty compares the number
moved against effective legal capacity rather than nominal Book capacity.

Use a trusted, frozen model file and its previously verified SHA-256:

```sh
python tools/check_move_readiness.py --trusted-model PATH --expected-sha256 SHA256
```

The report prints the counts for pickup and placement separately (four decisions
each). It shows ties and the difference between the model’s best pickup and
best placement scores. A positive difference favors pickup. The positions are
built and verified in memory; the model and saved games are not changed.

The expected choices describe one proven winning line. A different move can
also be good. This check does not play the model’s choices, measure a win rate,
or decide whether to start training. It is not a holdout evaluation.

#### Review a batch

To review all archived games from one batch:

```sh
python tools/report_endgame_conversion.py --batch PATH_TO_ARCHIVE/batch-7
```

The batch report keeps outright conversions, completed games that did not
convert, and unfinished games separate. Its rate is conversions divided by
completed archived games. If none completed, there is no rate. The report does
not count games for which no replay was saved, or establish that every starting
position offered a two-action win.

For a pinned synthetic endgame suite, see [the holdout preparation guide](rl/prepare-evaluation-holdout.md).
Pass its manifest and fingerprint with `--manifest` and `--suite-sha256`.
The locked batch includes a breakdown by the intended ending condition in
the manifest, not the actual trigger achieved in the replay. Older manifests
without this label are grouped as `unknown`. Each group has a completed-game
denominator, misses, conversions and unfinished games; its rate is absent
if any of its games are unfinished. The overall locked rate remains absent
if any game in the batch is unfinished. A different legal winning sequence
still qualifies for conversion.

The test suite also checks two cases around a close finish. A route claim can
give a rival a point and still win on the game’s tiebreak. A green-city follow-up
is free but must resolve before a game can be counted as finished.

## Optional learning from avoidable Move undos

This experiment is off by default. It does not block Moves, change ordinary
game rewards, or punish a necessary final restoration. During training, it
marks only the initial pickup of a completed paid Move that restores the
exact board, when an already-legal direct Place at that initial decision
would have filled the last empty post of a route (with at least two paid
actions remaining). The model is taught to rank the wasted pickup below
the best such Place. This is a limited preference, not proof that the Place
is strategically best: a different productive Move can share the same initial
pickup. It does not directly increase the alternative Place's Q-value.
The ordinary discounted return, final-placement preference,
and existing repeated/all-Move penalties are unchanged.
This experiment applies only to ordinary generated self-play. Standalone
saved-position practice, forced Map 2 openings, mixed-position runs, and
evaluation do not use this lesson. Keep dedicated regional Move→Claim
practice separate from this experiment.

Use copies of a verified completed training checkpoint, matching results CSV,
and playable model in a separate run directory. With the same copy layout as
the [opening-upgrade experiment](#compare-an-opening-upgrade-experiment), start the experiment with:

```powershell
python tools/run_curriculum_training.py --checkpoint experiments/undo.pth --learn-avoidable-move-undos --undo-backup "PATH_TO_VERIFIED_COMPLETED_BACKUP" --iterations 500 --batch 1 --disable-evaluation-sleep
```

The copied model and results must be in `experiments/undo.pth.run/` unless
explicitly supplied. The checkpoint remembers the experiment on resume.
`avoidable_move_undo_candidates` counts qualifying initial decisions in each
completed training game, not the number sampled for model updates. Existing
historical rows, disabled runs and evaluation rows leave this field blank.
A count of zero means the narrow lesson had no qualifying event, not that
every Move was useful. Compare against the unchanged fixed evaluation before
judging whether the lesson helps.

## Compare an earlier and newer model

Use trusted playable snapshots from completed backups, not files being updated
by a running trainer. This copies both, plays the fixed comparison suite, and
does not train or replace either model. From the repo root:

```powershell
$old = Read-Host "Path to earlier completed backup's hansa_nn_model.pth"
$new = Read-Host "Path to newer completed backup's hansa_nn_model.pth"
$compare = "training_output/model-compare-$(Get-Date -Format 'yyyyMMdd-HHmmssfff')"
New-Item -ItemType Directory -Path "$compare/archive/prior" -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath $old "$compare/archive/prior/hansa_nn_model.pth" -ErrorAction Stop
Copy-Item -LiteralPath $new "$compare/candidate.pth" -ErrorAction Stop
python tools/evaluate_model_lineage.py --archive "$compare/archive" --current-model "$compare/candidate.pth" --output "$compare/results"
if ($LASTEXITCODE -ne 0) { throw "Comparison did not finish; review the diagnostics." }
$run = (Get-ChildItem -LiteralPath "$compare/results" -Directory | Select-Object -First 1).FullName
python tools/report_paired_evaluation.py "$run/game_details.csv" --archive prior --mode T0
python tools/report_paired_evaluation.py "$run/game_details.csv" --archive prior --mode T5
```

The default schedules 324 games across the fixed 54-position suite (108
standard and 216 mirrored head-to-head; retries may add work). Report T0 and
T5 separately. In a complete mirrored comparison, 0.50 is even win share;
shared official victories split credit. A missing pair is not a loss. For an
independent promotion comparison, use a separately prepared
[holdout](rl/prepare-evaluation-holdout.md) with the same suite and manifest
for both models; the familiar fixed suite alone is monitoring evidence, not
an independent holdout.

## Compare an opening-upgrade experiment

Normal training already gives +250 for an intermediate step on most upgrade
tracks and +400 for the first Actions upgrade. It does not need this experiment
to learn upgrades. To see what the current model already prefers, run:

```powershell
python tools/review_opening_upgrades.py --model hansa_nn_model.pth --map 2 --players 4 --seed 124
python tools/review_opening_upgrades.py --model hansa_nn_model.pth --position "PATH_TO_MANAGED_UPGRADE_CLAIM_SAVE.hansa"
```

These read-only commands show the legal Income or upgrade choices and where
they rank by raw Q. The policy logit is a second model output, not a win
probability. The review shows what ranks first without playing a move. It does
not predict which move HARD will sample; training can also apply its opening
rules and exploration.

Start both runs from the same verified completed-batch backup. Each needs its
own copy of all three matching files, as shown below. Choose a new experiment
folder and leave the source untouched. Use the same game budget, seed, and
evaluation suite. Keep the checkpoint's original curriculum settings if they
were customized; the commands below show the default settings.

```powershell
$source = "path/to/verified-completed-batch-backup"
New-Item -ItemType Directory -Path experiments -ErrorAction Stop
foreach ($arm in "control", "upgrade") {
    $run = "experiments/$arm.pth.run"
    New-Item -ItemType Directory -Path $run -ErrorAction Stop
    Copy-Item "$source/training_checkpoint.pth" "experiments/$arm.pth"
    Copy-Item "$source/results.csv", "$source/hansa_nn_model.pth" $run
}
```

Then run the two comparisons:

```powershell
python tools/run_curriculum_training.py --checkpoint experiments/control.pth --iterations 500 --batch 1 --seed 124 --disable-evaluation-sleep
python tools/run_curriculum_training.py --checkpoint experiments/upgrade.pth --iterations 500 --batch 1 --seed 124 --disable-evaluation-sleep --opening-upgrade-bonus 25
```

Only an actual, non-capping ability upgrade from claiming a route on a seat's
first three turns can qualify. Each seat can qualify once per fresh training
game. The extra credit goes to official winners only, after a game finishes,
and follows the existing sequence discount. An Income, placement, office,
marker or unsuccessful upgrade alone earns no experimental credit. Pass the
same flag again if you resume the experimental copy.

For the comparison, use a [separate holdout](rl/prepare-evaluation-holdout.md)
with fresh and midgame starts that neither run was trained on. Use the fresh
starts to judge the opening and the midgame starts to check for regressions.
The existing evaluator compares the two models with mirrored seats. Put the
control playable model in its own subfolder of an otherwise empty archive:

```powershell
New-Item -ItemType Directory experiments/control-archive/control
Copy-Item experiments/control.pth.run/hansa_nn_model.pth experiments/control-archive/control/
python tools/evaluate_model_lineage.py --archive experiments/control-archive --current-model experiments/upgrade.pth.run/hansa_nn_model.pth --evaluation-suite "PATH_TO_PRIVATE_HOLDOUT_FOLDER" --output experiments/paired-results
```

Replace the quoted placeholders with your actual paths. For the paired report,
follow [the holdout reporting instructions](rl/prepare-evaluation-holdout.md#3-use-the-same-files-for-evaluation).

Compare official win rates on complete mirrored pairs. Also check how many
pairs finished; report incomplete pairs rather than treating them as losses.
Earlier upgrades alone do not make the candidate better. This workflow does
not replace or promote your main model.
