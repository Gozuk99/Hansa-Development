# Curriculum Self-Play Training

Curriculum training writes checkpoint format version 7. Compatible version 5
and 6 training checkpoints can be migrated through the existing loader;
unsupported formats are rejected. Use only artifacts from trusted sources.

The model and training-checkpoint loaders recognize the documented observation
versions 1–5, including their exact sizes and schema fingerprints. Compatible
older inputs are expanded to the current observation version 6, with zeros in
new input columns and corresponding optimizer moments. The next save records
version 6; unrelated schema mismatches remain rejected.

## Start or resume training

Run from the repo root. This trains on the computer running the command.
The bare command below starts or resumes ordinary training only. For a focused
run, use the same focused command in the section below.

```powershell
python tools/run_curriculum_training.py
```

- **Start:** The ordinary automatic-path command bootstraps the wider model
  only from a verified completed native expanded-owner backup. With no source
  backup, it stops instead of initializing fresh weights. See the default
  wider model section below. An explicit custom checkpoint can still start a
  separate historical experiment.
- **Resume:** Run the same command with the same settings and output paths.
  Weights and optimizer state come from the completed `--checkpoint`, not
  `--playable-model`. For current checkpoints, an existing results CSV must
  match and is appended to. If it is missing, ordinary training creates a
  new CSV using the same completed checkpoint and playable model. For legacy
  files without a CSV hash, confirm they came from the same run. Never resume
  a half-finished batch.
  See [Recover an interrupted run](#recover-an-interrupted-run).
- **Start separately:** Choose a new checkpoint path to keep your existing run
  unchanged. The ordinary runner puts its default CSV and playable output in
  `<checkpoint filename>.run/` beside the checkpoint. A fresh run uses that
  playable file if present; if `--playable-model` was omitted and the isolated
  file is absent, it falls back to the project's default playable model.
  An explicit `--playable-model` is both the playable output path and the
  fresh-run seed if the file exists. A missing explicit seed initializes a new
  model, so check the path before starting.

  ```powershell
  python tools/run_curriculum_training.py --checkpoint training_output/experiment/checkpoint.pth
  ```

The default is one batch of five completed learning games, followed by fixed evaluation games that do not update the model. Use `--iterations` for completed learning games per batch and `--batch` for the number of batches. Use `--help` for other settings.

The default run writes its checkpoint in `training_output/expanded_owner_wide/` and its results and playable model in the adjacent `training_checkpoint.pth.run/` folder. It does not call Codex, OpenAI, or any external AI service.

Progress is printed as each training and evaluation game finishes, followed by
the latest loss and the locations of the playable model and results file.
Fixed evaluation and training share the configured Top-K pool sizes (by default,
2, 4, 6, 8, and 10). Fixed evaluation rotates its own tier roster and turns off
epsilon, the extra chance to choose a random move. For Swap Office, both use
the same current AI filter. Results from before that filter are not a direct
comparison of model strength.

New training and evaluation use current game rules, including optional bonus
markers after paid actions and corrected Britannia permissions and scoring.
Existing model weights and the 54 fixed evaluation boards remain usable;
older evaluation records replay under their recorded rules. An old Britannia
position midway through a turn cannot be converted safely for new training.
Use a saved position at the start of a turn instead. Results across the old
and current rules are not a like-for-like measure of improvement.

### Open the training dashboard

To open the dashboard for the default run, run this from the repository root:

```powershell
python tools/chart_training_results.py --open
```

Without path options it reads the verified wider run’s
`training_output/expanded_owner_wide/training_checkpoint.pth.run/results.csv`
and writes `results_chart.html` alongside it; it does not start training or
search for the newest run.

For a separate run (including a version-6 model experiment), pass the exact
CSV path from your training command's `--csv` option. If you omitted that option
on an ordinary custom-checkpoint run, use `<checkpoint filename>.run/results.csv`.
Choose a separate chart output in the same folder as that CSV. For example,
replace `model-v6-YOUR-RUN` with the folder used by your current run:

```powershell
python tools/chart_training_results.py --input "training_output/model-v6-YOUR-RUN/results.csv" --output "training_output/model-v6-YOUR-RUN/results_chart.html" --open
```

When you specify `--input` without `--output`, the chart is written beside that
CSV, so it does not replace the default run's chart. Use the run's actual CSV,
not a backup copy. For the canonical-post trial:

```powershell
python tools/chart_training_results.py --input training_output/expanded_owner_post_symmetry/training_checkpoint.pth.run/results.csv --open
```

The main chart defaults to Fresh training games. Change the dropdowns to view
other starting stages, fixed evaluation, individual maps, player counts or
metrics. Each point is a batch average (median for loss); dashed lines show a
straight trend across batches. Tier score and win tables have their own scope.
Detailed upgrade and movement diagnostics are collapsed below.

**Model and results history** shows the source and available model/reward
versions. The default is the latest comparable version. To view an older
version, pass its key (e.g. `--representation 2:2:0:legacy`).
`--representation all` shows mixed history but disables the main trend lines.
No CSV rows are changed. Rerun the command to include new games.

### Try the new model inputs without replacing your model

To migrate a trusted Hansa model with **observation version 5**, choose a new
file in an existing folder on a drive that supports hard links (such as NTFS).
This changes the observation version to 6, not the training checkpoint format.
A training checkpoint must already use format version 7 to use this tool.

```powershell
python tools/migrate_observation_v6.py "PATH_TO_V5.pth" "NEW_PATH_TO_V6.pth"
```

The copy keeps all old weights and any saved training progress, including the
optimizer state. The new inputs start with zero weights, so the copy starts
with the same predictions before the choice filters. The command never
overwrites the source or an existing destination and does not start training.
This explicit copy is optional: the current desktop and trainer loaders can
also load compatible v5 files directly and expand their new inputs in memory.
The schema-checking tool checks for an exact current schema, so it reports
an unmigrated v5 file as incompatible even when these loaders can migrate it.
For a training checkpoint, copy both `results.csv` and `hansa_nn_model.pth`
from the same completed batch backup into your separate experiment folder.
The playable file may still use the old compatible observation version; it
is not used as the training seed when resuming a checkpoint. When ready to
resume, pass `--checkpoint` pointing to the converted checkpoint and `--csv`
and `--playable-model` pointing to those separate copies. If omitted, the
ordinary runner looks for `results.csv` and `hansa_nn_model.pth` inside
`<checkpoint filename>.run/` beside the converted checkpoint. A new completed
recovery backup requires all three files; a missing playable file is not
created from the checkpoint. Converting the checkpoint does not make a
different CSV match. Keep the original checkpoint, CSV, playable model and
source-state files for recovery and review.

Making this copy does not change the desktop model. A separate curriculum run
writes its playable model as learning groups finish, to
`<checkpoint filename>.run/hansa_nn_model.pth` by default. This is not a
best-model promotion decision. Desktop AI seats and
Suggest Move use the verified default wider playable, not the newest arbitrary
copy or a training checkpoint. Keep the current desktop model while testing.
For a trusted historical export, launch with explicit `--model PATH`;
an open game keeps its loaded model.

To review one finished evaluation game without loading the model or training,
pass its recorded game file to:

```powershell
python tools/review_evaluation.py "PATH_TO_GAME.json.gz" --claim-summary
```

For each seat, this counts paid claims whose chosen route offered both an
office and an upgrade, and shows what was chosen and the official city-control
and network points. It does not count routes the player skipped or imply that
any one choice caused the final score.

The model learns only after a game reaches a rules-defined ending. A game that
ends on the last allowed interaction counts; an unfinished timeout, deadlock,
or aborted game supplies no training decisions or updates. Failed attempts are
diagnostic only. Generated training retries the slot with a new seed, then
uses a fresh board in the same map/player cell if necessary. The run stops
only if the bounded recovery attempts also fail or an unexpected error occurs;
it never counts an unfinished game as completed. Training uses one 256-decision update per sampled
block: mid, late, and end games use at most four blocks (1,024 decisions),
while fresh and generated early games use at most 4,096 decisions. CSV coverage columns record the
trajectory and sampled decision counts. Early
samples are spread across eight chronological sections, targeting 512 decisions
from each section. Unused section capacity is redistributed without splitting movement
workflows or exceeding 4,096 decisions. The final decision and the strongest
immediate rewards or workflow-local penalties are retained across those samples.
Normal
Move and permanent Move Any 2
pickups and placements are sampled together. A paid normal Move undo is recorded,
not automatically penalized as a whole workflow; a separate final-placement
preference can teach a different finish. A permanent Move Any 2 no-change workflow
and the third or subsequent consecutive normal Move still receive local negative targets. A turn that spends at least
two paid actions entirely on normal Move gives each of those Move workflows a
local negative target. The small same-route concentration reward can be earned
only once per player and route until that route is claimed. Paid normal-Move
workflows do not inherit terminal credit by default. When the next non-Move
paid action usefully claims a route completed by an uninterrupted same-turn
Move chain, every Move in that chain that contributed to the claimed route
regains terminal credit. The same realized-benefit gate applies to immediate
and delayed retained Move claims; an unproductive claim does not regain
winner credit simply because it follows a Move immediately. Actual score,
upgrade, marker and other reward deltas remain unchanged.
Immediate movement rewards still apply; small normal-Move efficiency
penalties adjust only their offending grouped workflow target. Permanent
Move Any 2 retains its existing local penalties; only a proven exact or
semantically unchanged workflow loses winner terminal eligibility.
`--batch-size` controls how many collected
learning trajectories pass between disk saves. After each save group (five
learning games by default), the runner saves its
recovery data, exports the playable model, and adds those games to the CSV. It
saves the final recovery information and evaluation rows after the suite, but
does not rewrite the unchanged playable model.

On Windows, training uses the [SDG&E TOU-DR1 super off-peak schedule](https://www.sdge.com/super-off-peak-residential)
in Pacific time:

- Weekdays: midnight–6 AM and 10 AM–2 PM. No new batch starts after 5:30 AM
  until 10 AM. An active batch pauses at the next safe work boundary at 6 AM
  and resumes at 10 AM. The computer stays awake during this wait.
- Weekends and tariff holidays: midnight–2 PM, without a morning pause.
- Every day: no new batch starts after 1:30 PM. Finish and save the final
  batch, including evaluation, then request system sleep. If the batch takes
  longer than expected, it may finish past 2 PM; this is intentional.
- Launching in a gap waits for the next eligible start rather than starting
  work immediately. Waiting does not count as game or learning execution time.
  A pause does not change any game, optimizer state, or checkpoint counters.

The morning boundary is cooperative: it does not interrupt an individual
engine action, generator attempt, GPU operation, or atomic checkpoint write
already in progress. The existing `--disable-evaluation-sleep` flag bypasses
both scheduled pauses and final system sleep; other platforms remain
unscheduled. A finite requested batch count still ends normally when finished
before the final cutoff. Waking after the final system sleep does not
automatically restart training.

The default generated training cycle shuffles 20 starts: 10 fresh (50%),
0 early, 3 mid (15%), 4 late (20%), and 3 end (15%). Fresh starts already cover
opening play; the separate early profile remains available for generated
fallback evaluation if the fixed manifest is missing.
Training generates each start from its seed. Fixed evaluation reuses the
committed boards without learning from them. Existing saved practice boards
are used only when you opt in to practice on them.

By default, 5% of Fresh, Early, and Mid games, 50% of Late games, and all End
games turn off the extra random draw from all legal choices for every seat.
Each tier still samples its Top-K choices with `1 / sqrt(rank)` weighting.
Focused games use the same percentages for their own starting stage. The
percentages can be changed from the curriculum runner CLI.
During round one of a fresh training game, each seat can place pieces but
cannot take Income or start a Move. Only the last seat can start a
displacement. Displacement responses and legal route claims still work.
The extra restriction ends in round two. It does not change game rules,
desktop AI, fixed evaluation, or practice from saved positions.

Ordinary curriculum does not block Move merely because General Stock is high.
The older standalone training setting can filter Move initiation at a
configured stock threshold (default three pieces), falling back if otherwise
no action would remain. This is separate from the intentional normal-Move
training restriction: after a pickup and before any placement, training
hides placements whenever another legal pickup remains and the effective
Move capacity (the lesser of Book and the legal pickup count at the start)
has not been reached. It applies at every such pickup depth, including in
saved-position practice, not just the first. Once there are no legal
additional pickups, placement can proceed. Fixed curriculum evaluation and
desktop play do not apply this training-only pickup restriction.

Fresh positions use canonical new-game setup, including seeded optional modules,
marker supplies, and randomized legal locations for the three fixed starter-marker
types. The CSV records each maturity so results can be compared separately.
The single `run` field identifies maturity, normal or zero-epsilon training,
and the active fixed evaluation set. Optional `scenario` text retains only
strategic detail that is not already encoded in `run`.
Early positions retain nine to twelve bonus markers in supply while all three
route markers remain in play.
Fresh positions choose standard, full-promo, and random-mix draw supplies with
equal probability. Fresh Map 1 positions enable mission cards 50% of the time,
and every fresh position independently enables Emperor's Favour 50% of the time.
Developed positions retain their existing 50/25/25 marker-supply split and Map 1
40/60 mission-card split.
Early-game rows use the single `early` label and do not prepare a score,
bonus-marker, or completed-city ending condition. Midgame rows use `score_focus`,
`bonus_marker_focus`, or `completed_city_focus`; only late/end rows use `near_*`
condition labels. Generated mid/late/end learning positions prepare routes
exactly one post short: one of two,
two of three, or three of four posts. Automatic training focuses do not add an
opponent blocker to that final post, so the model must place the missing piece
before it can claim the route.
The version 11 fixed evaluation suite contains 27 Mid/Late/End positions
and 27 Fresh positions, retaining the earlier scenario definitions and seeds
on the corrected boards. There is one Fresh game for every map, supported
player count, and bonus-marker setup. Fresh evaluation begins from
the untouched initial position with deterministic optional modules. CSV `run`
values identify `evaluation_mid_late_end` versus `evaluation_fresh`, and the
dashboard provides a shared filtered view for both evaluation sets.

Keep the same `--evaluation-suite` directory, manifest and board files when
resuming a run if you want comparable results. The checkpoint and results CSV
are checked against each other, not against the evaluation suite.
If the manifest is missing, the runner warns and uses newly generated
evaluation boards (suite version 0) instead of the fixed 54. The generated
boards can differ between batches. A suite version and size are labels, not
proof that the underlying boards are identical.

In balanced curriculum starts, a player can start with points only if they
control a city or own a spent special prestige/bonus-VP circle.
Every map/player-count combination deliberately covers default,
all-promotional, and mixed bonus-marker supplies. Map 1's nine Fresh positions
include four with mission cards and five without.
End-relative labels such as `two_decisions_before`, `one_round_before`, and
`immediate_finish` are reserved for end-focused training or fixed evaluation
positions.

For example, `--batch 10 --iterations 100` runs ten batches. Each batch contains
100 learning games followed by the 54 fixed test-only games, for 1,000 learning
games and 540 test-only games total.

If the early training profile is enabled, it uses a 15,000-interaction limit;
other training games and fixed or fallback evaluation games remain capped at
10,000. Action counts and completion reasons show whether an early training
game finished during the extra 5,000 interactions or still timed out at
15,000. Curriculum-stage advancement considers
invalid actions, unfinished games, fixed-state evaluation completion, Tier 1
performance, and rolling loss. The Tier 1 comparison splits one win among
official co-winners; other players get no credit. An exact tie is not an
advantage. Unfinished games do not train the model. The default run keeps
diagnostic files under `training_data/failures/`.

Any unfinished evaluation attempt blocks stage advancement, even if a retry
later succeeds. `--minimum-evaluation-completion` is kept for checkpoint
compatibility and does not relax this requirement.

Generated training retries an unsuccessful game slot with a new generated start and
seed. After the normal attempt group, it tries a second group with independent
seeds, then an ordinary Fresh setup in the same map/player cell. With the default
retry limit this allows up to 18 attempts. The failed attempt does not update the
model or appear as a completed training row. Fixed evaluation retries dead ends and missing replacement
routes on the same board with a different action seed, up to two retries
(or fewer with a lower `--retry-limit`). A developed-state interaction limit
is also retried; a Fresh-state interaction limit is retained as an unfinished
evaluation row. If every attempt fails without a retained row, that fixed
position stays in the suite for the next batch, but no row is added for it.

For a separate checkpoint, failure diagnostics are saved under
`<checkpoint filename>.run/failures/`, even when an explicit CSV path is used.
Each saved attempt has `diagnostics.json` (run type, seeds, retry number and
failure kind) and `action_trace.json`. The starting board is copied when
available; the latest board is saved when possible, with save errors recorded.
`interaction_limit` means the interaction safety cap was reached, not necessarily
an illegal action. `no_replacement_route` means a required replacement bonus
marker had no legal destination. Failure files count recorded attempts, not
unique games: later retries can finish. Exhausted retry groups also record their
attempted seeds and reasons in `retry-group-*/diagnostics.json`. Progress and
unexpected runner errors are saved to per-run logs under `training_logs/` beside
the run's `states/` directory; no additional command is needed.

New training and evaluation rows record `starting_turn`, `ending_turn` and
`turn_count`. Turns count player handoffs after the saved starting position,
plus the terminal turn when the game finishes. A retained unfinished game
counts only completed handoffs, not an unfinished final turn. Older rows
without these values remain unknown. The dashboard's average turns chart uses
completed games with recorded turn counts and shows the known/total coverage.
Training can be filtered by map, player count and recorded starting phase;
compare like starts because later positions naturally have fewer turns left.
Turns are distinct from paid actions and individual interactions (such as
several clicks in one Move).

By default, runs collect only generation, play, and learning times. Pass
`--detailed-profiling` to record nine more timings from the game's action loop.
If you turn profiling off again, earlier detailed timings stay in `results.csv`
and new rows leave those columns blank.

For a separate ordinary curriculum run, pass `--full-income-square-green-city`
with a non-default `--checkpoint`. The mixed-position experiment and
opening-placement learning cannot use this option. Self-play still decides
whether to take Income, but a paid ordinary Income choice takes the full
available amount. After
Malmö–Visby, self-play uses a square for the green office or skips the bonus if
no legal square is available. A forced skip is replayable but is not a move
the model trains on. The separate checkpoint remembers this choice. Existing
runs, fixed evaluation, and other bonus markers keep their original rules.

For the opt-in lesson, see [Optional learning from avoidable Move undos](../docs/TRAINING_EXPERIMENTS.md#optional-learning-from-avoidable-move-undos).

## Focused training: 250 regular + 250 focused games

The optional focused curriculum generates 250 ordinary games and 250 targeted
positions per batch, with the same shared model and fixed evaluation after each
batch. Targeted positions cover early upgrades, useful Move→Claim decisions,
network/Keys decisions at varied network sizes, competing Merchant/Trader
offices with varied Merchant supply, and Britannia regional moves.
All nine map/player combinations are represented. Positions are generated on
demand and checked for an available useful choice under the actual training
mask. The witness is not a forced model move. Only completed games train; this
does not automatically select manually saved or close-call practice positions.

The same training script and default files can be used. For the first switch
to focused training, begin with a verified **completed ordinary** backup
matching the current checkpoint, model, and results CSV. From the repository root:

```powershell
python tools/run_curriculum_training.py --focused-curriculum --iterations 500 --batch 100 --disable-evaluation-sleep
```

The script finds a matching completed backup in the usual training folders and
checks all three files before training. If no unique match is found, specify its
folder with `--focused-backup`. No new model or experiment folder is required. The current run
continues from the same history and optimizer; separate custom paths remain
supported. Normal backup retention keeps the newest two completed batches.

After your first completed focused batch, use the same command to resume.
An existing matching CSV is appended to; a missing CSV is created. Neither
case resets the learned weights or optimizer state from the completed checkpoint.

The saved full-Income and square-only green-office policy is retained. A
verified completed focused v2 checkpoint resumes under v3 automatically,
without changing the model, origin, held-out evaluation or command. Focused
v1 and mixed or unfinished checkpoints cannot resume under this schedule;
use a verified completed compatible backup instead. Do not combine this profile with mixed,
opening-preference, opening-upgrade or avoidable-Move-undo experiments.
Change `--batch` to adjust the number of 500-game training and evaluation cycles.

## Upgrade demonstration training

From a verified completed checkpoint, use the same trainer and model:

```powershell
python tools/run_curriculum_training.py --upgrade-demonstration --iterations 500 --batch 100 --disable-evaluation-sleep
```

Each 500-game batch targets 450 randomized Actions, Bank, Book, Privilege or Keys demonstrations and 50 ordinary games (30 unchanged ordinary games, plus 10 forced and 10 autonomous prepared openings). An exhausted demonstration can be replaced by an ordinary Fresh game of the same map/player count; the log and CSV identify the actual game. Demonstrations begin at genuine fresh, early, mid, late or end positions. They prove a legal Place, Move or Displace sequence followed by the intended upgrade; then the AI plays the remaining game normally. A smaller set of developed positions offers two different legal upgrades; the first is demonstrated and the other is available for autonomous choice. Both choices' original rankings are recorded. Only completed games update the model. The learner's scripted decisions receive a relative preference lesson against unrelated choices, not other valid upgrade routes or invented game rewards; other scripted players are context only. All actual game rewards and the ordinary AI-played suffix are unchanged. The held-out evaluation games are unforced. For generated Britannia End near-score training boards, the permitted projected-score spread is eight points instead of three; the same maturity and raw-score profile remain, and fixed evaluation and other maps retain the original tolerance.

Move demonstrations now prefer two real donor-to-vacancy transfers to complete the target route in one paid Move, rather than one transfer padded with temporary pickups. Both actual donor pickups and useful drops are taught; any remaining capacity-filling restorations and fresh donor staging are context only. A one-hole fallback must prove no direct legal Place can fill the vacancy. Fresh setups replay actual legal actions from an unmodified empty board; later generated boards conserve unlocked stock. The existing map, seat, stage, ability and approach allocation is unchanged.

Prepared openings remain genuine Fresh starts: no offices, upgrades, scores, or bonus markers are granted to players by generation. Each player has a distinct, randomly selected full route whose designated claim is proven legal and beneficial by the engine. Pieces come only from already unlocked stock; maritime shape requirements and regional permission rules still apply. Every 500-game scheduling block covers all nine map/player cells in both prepared modes without changing the original 450 demonstration slots or the total ordinary maturity distribution. In forced mode, a seat takes its designated claim only on its first own normal decision if the claim is still legal and genuinely beneficial; intervening play may invalidate it. Autonomous mode forces nothing. Income is masked only during round one of these prepared games; legal placement, movement, displacement and claims remain available, and all normal choices resume in round two. Real claim rewards are unchanged, no extra optimizer passes are added, and completed designated claims are retained within the existing sample cap. The results CSV records the actual first choices, original ranks, goals and forced status separately from independent earned-upgrade telemetry. Historical rows remain blank. The persisted prepared-opening origin keeps the schedule deterministic across completed runs; an interrupted run starts a newly anchored full batch so its planned mix remains 20 per 500. If independent-seed retries are exhausted, an explicitly labeled ordinary Fresh fallback keeps training running but does not count as a completed prepared lesson. These are deliberately different starting boards, so overall training averages include the changed mix; compare autonomous prepared choices separately using the new CSV details.


Keys examples target networks of two or three offices in fresh/early starts and a bell-shaped range of two to seven in later starts. Actual office ownership, connectivity, regional access and maritime shapes are validated. The CSV records each taught step's original rank, Q estimate and Top-K eligibility; a batch summary compares matched groups with the previous completed batch (baseline, improved, unchanged or mixed, or worse). It measures learning the demonstrated decisions, not a guarantee of better play. One-choice steps do not count toward ranking improvement.

The existing checkpoint, playable model and matching results CSV are retained. Do not combine this option with focused, mixed, opening or undo experiments. A missing CSV follows the ordinary completed-checkpoint workflow. To return to the ordinary curriculum, omit the option after a completed batch.

## Practice from saved positions

See [Save Game and Load Saved Game](../README.md#run-the-interactive-game)
for the normal save locations. During your human player’s normal-action phase (not during a pending workflow or after game end), click **Use for training**
and choose fresh, early, mid, late, or end to make a separate practice copy.
This does not start training.

Managed practice positions live under `training_data/generated/training/`.
Choose a source folder, then `map1`–`map3`, then `3p`–`5p`. The save
filename starts with its selected stage (fresh, early, mid, late or end).

| Source folder | What is stored |
| --- | --- |
| `manual/` | Positions you saved for training |
| `close_calls/` | New close calls from verified imported human games; older captures may remain |
| `upgrade_claims/` | Generated positions one claim away from an ability upgrade |
| `move_claims/` | Generated Move→Claim practice positions |
| `near_term_wins/` | Explicitly selected endgame witnesses |
| `retired/` | Inactive practice saves, preserved but not selected |
| `played_games/` | Completed HTN + JSON archives, not practice starts |

For example, `manual/map2/4p/early-….hansa` is a Map 2, four-player early
practice position. The stage is a saved label, not an inferred maturity.
Tiles, promo markers and mission cards are stored with the position rather
than nested folders. Select known flags with `--setting tiles=true`,
`--setting promo_markers=false` or `--setting mission_cards=false`; unknown
settings do not count as on or off. The existing `--pool all` selects only
manual and close-call positions. Upgrade and Move→Claim each have their own
pool; near-term witnesses require exact saved paths.

Keep fixed evaluation under `training_data/generated/evaluation/`, review-only
captures under `training_output/review_only_close_calls/`, and paired Map 2
opening fixtures under `training_data/generated/map2-opening-practice/`.
These are not managed practice pools. Temporary curriculum states are cleaned
up after each batch. The main model, checkpoint and results CSV stay separate.
See [Training experiments](../docs/TRAINING_EXPERIMENTS.md) for the mixed
training plan and optional practice commands.

### Archive games you played

After a supported recorded desktop game finishes, click **Save for learning**
to keep its verified HTN under
`training_data/generated/training/played_games/mapN/Np/`. A local JSON file
pairs that HTN's checksum and setup seed with the human seats actually used in
the game. It also records the original engine action order, action schema, and
starting Emperor's Favour tiles, when present.
Repeated clicks do not create another copy. Distinct setup seeds or engine
action orders stay separate even if the portable HTN text matches. The archive
excludes all-AI games and known fixed evaluation setups. It does not infer
human seats from names or imported replays. Supported games started with this
version keep their move log through **Save Game** and **Load Saved Game**.
Older saves still play, but a move history that was never recorded cannot be
recovered.

**Export HTN** still opens the usual file picker. The new archive does not
start training, feed recorded moves into the current trainer, or put games in
the separate saved-position or evaluation folders.

### Check recorded moves before training

From the repo root, run this with an actual finished game saved with
**Save for learning**:

```powershell
python tools/audit_played_archive.py "training_data/generated/training/played_games/map2/3p/YOUR-GAME.htn"
```

A custom human Income amount is replayed so later positions stay exact. It
does not create an AI-action example when the model has no matching action ID.


Choose up to 20 specific HTN files. Each needs the matching JSON file beside
it. The command verifies the original moves in completed standard games, with
or without Emperor's Favour, and counts choices made by human seats that
officially won. It skips forced moves. If you keep additional evaluation
suites, pass `--held-out-suite "path/to/suite"` once for each suite (the
folder containing `manifest.json`, not the file itself) so those games are
excluded. This only prints a report. It does not train the model
or change the files.

### Compare choices on your PC

From the repo root, choose one or more trusted local practice positions by
filename, or select from the active practice folders by map, player count,
stage, or game settings. This example picks up to four matching positions:

```powershell
python tools/train_saved_positions.py --checkpoint training_output/curriculum/training_checkpoint.pth --output training_output/practice/map2-candidate.pth --pool all --map 2 --players 4 --stage late --setting tiles=true --limit 4
```

Without map, player, stage or setting filters, `--pool` rotates across the available
map/player combinations, then stored stage labels within each, using `--seed` for
repeatable selection. Change the seed for a different order or selection. Explicit
filters keep their deterministic matching order. Stage filters match the saved
label, not an inferred game maturity; generated upgrade-claim practice uses the
`mid` label even if its actual turn is earlier or later.

The practice run tries the checkpoint's top two distinct legal opening choices
(`--choices 3` tries three) from the same board and same starting action seed.
After the first choice, weighted Top-K plays the rest of the game. The choices
are compared and used for learning only if every game in that comparison finishes
under the rules. The command writes a new candidate model, not a replacement for
your playable model or resumable checkpoint.

The practice command checks the fixed evaluation fixtures' original setup
seeds before loading the training model, even if a board was re-saved under
another name. Clicking **Use for training** only saves a practice copy; it does
not establish that the game is separate from evaluation. For each extra frozen
eval suite, use `--held-out-suite PATH`, passing the folder with `manifest.json`.
Only use a save whose original game is known to be separate from evaluation;
without its original setup seed, the check cannot establish this. If an eval game
suggests a useful practice scenario, capture a similar position from a different
game rather than training on the eval game.

### Collect and retire close calls

Collect new difficult positions only from completed imported games you know
were played entirely by humans. Use `--trusted-human-htn` and explicitly choose
your mature model. Training/evaluation games and unverified native snapshots
cannot create close calls; manual saved-position practice remains separate.
See [Close-call capture and review](../docs/CLOSE_CALL_CAPTURE.md) for commands,
provenance and limits. The collector scores the bounded set of late positions,
saves smallest raw Q gaps first, and skips already-retired exact copies without
blocking the remaining inputs.

Preview which AI-found close-call positions have a clear top move under two
models, without changing any files:

```powershell
python tools/retire_resolved_close_calls.py PATH_TO_POSITION.hansa --models MODEL_A.pth MODEL_B.pth --min-gap MARGIN
```

Use a positive raw Q-score margin for `MARGIN`. Both model files must have
different hashes, agree on the best legal action group, and exceed or meet
that margin over the next-ranked group. Raw Q is not a probability. Agreement
between two supplied frozen models does not establish shared training-run
provenance or prove training caused it. Add `--apply` only to move eligible
positions to the retired folder, without deleting them. The tool does not alter
models, manual saves, archived evaluation positions or review-only captures.

You can also explicitly retire one managed practice position yourself:

```powershell
python tools/capture_close_calls.py --retire-practice PATH_TO_POSITION.hansa
```

A bigger gap between model scores does not retire a save automatically.
The two-model tool only accepts AI-found close calls; your manual picks stay
available until you choose to retire them. Retiring an AI-found close call
also excludes copies of the exact same saved payload under other stage labels.
Automatic practice selection skips those copies; explicitly selecting one fails
rather than silently training it. Existing files are not moved or deleted by
this check; you can still explicitly retire an ineligible copy if desired.

## Recover an interrupted run

The runner stages a verified recovery snapshot after each completed training and
evaluation batch. The newest two `training_output/backups/batch_XXXX/` directories
hold independent copies of the training checkpoint, full results CSV, playable
model, and a hash manifest. The checkpoint binds the exact CSV bytes; matching
batch numbers alone do not prove the files go together. The last completed
snapshot remains available if training or a newer backup is interrupted.
Ordinary custom checkpoint paths use `<checkpoint filename>.run/backups/`.
Mixed-position experiments use `backups/` beside the experiment checkpoint.

Upgrade-demonstration training saves completed games with the matching report
checksum. After an interruption, rerun the same command to keep the saved
weights and begin a new batch; the interrupted batch has no evaluation. If the
results CSV is intentionally absent, a new report is created. An older unbound
partial upgrade-demonstration checkpoint may be recovered only after moving the
old CSV away and verifying the matching weights, previous completed backup, and
recorded starting-state hashes. The original partial weights are preserved.

Other incomplete checkpoints, or mismatched recovery files, still require a
verified completed backup. For the default wide run, stop training and
restore the matching checkpoint, CSV and playable model from the same verified
wide backup to their original wide paths, preserving `trial_origin.json`.
Do not restore legacy or narrow files to the wide directory. Historical
explicit checkpoint paths retain their original recovery behavior.

For custom output paths, keep the originals and copy all three files from the
newest verified completed snapshot to new paths. Pass those paths as
`--checkpoint`, `--csv`, and `--playable-model` with the same curriculum
settings. For mixed-position experiments, follow the recovery steps
in [Try 250 fresh games and 250 games from saved positions](../docs/TRAINING_EXPERIMENTS.md#resume-or-recover-mixed-training)
instead; that mode does not accept `--csv` or `--playable-model`.
The error identifies a compatible snapshot when one is available. You can also
verify a trusted directory without restoring it:

```powershell
@'
from training.curriculum import verify_completed_backup
print(verify_completed_backup("training_output/backups/batch_0001"))
'@ | python -
```

The `game_XXXX/` snapshots taken every 100 completed training games remain as
milestone exports, not resumable checkpoint-and-CSV pairs. The newest ten
milestones are retained separately. Legacy checkpoints lack an exact CSV binding
and aren't promoted to verified recovery snapshots until a new batch completes.
Before the first upgraded write, the runner preserves any existing checkpoint,
playable model, and results CSV in a separate `legacy_batch_XXXX/` directory. An
intentional new CSV can still start at batch one. If the copy fails or the backup
directory holds different files, the runner stops before writing training progress.
This copy preserves bytes,
but does not establish that the legacy files belong together. Confirm their
provenance before restoring them to new paths; the verifier does not accept
legacy copies as verified recovery snapshots.
Manual model releases belong under `releases/` and are never created or rotated.

## Training policy tiers

Every game randomly assigns a policy tier to each seat. All tiers use the same
shared model; a tier changes only how broadly it explores the model's legal
action rankings.

| Tier | Top-k pool | Epsilon |
| --- | ---: | ---: |
| 1 | 2 | 0.05 |
| 2 | 4 | 0.10 |
| 3 | 6 | 0.20 |
| 4 | 8 | 0.35 |
| 5 | 10 | 0.35 |

Three-player training games use tiers 1 and 2 plus one uniformly selected tier
from 3, 4, and 5. Four-player training games use tiers 1, 2, and 3 plus either
4 or 5, selected at random. Five-player training games use all five tiers.
The roster is reshuffled across seats for each training game. Fixed evaluation
uses tiers 1/3/5 for three players, 1/2/4/5 for four, and all five tiers for
five players.

An epsilon choice is uniform across the available policy choices. Otherwise, the tier's
Top-K semantic choices are sampled by model rank with normalized `1 / sqrt(rank)`
weights. For normal piece
placement and Move placement, equivalent empty posts on one non-maritime route are
treated as one choice for both ranked and random selection. After that route and
piece shape are chosen, one of its equivalent posts is selected. Training applies
the result to the whole equivalent group. Matching pieces on one non-maritime
route are likewise one pickup or displacement-target choice. Different owners,
piece shapes, displacement replacement shapes, maritime posts, and finish
controls remain distinct. The engine's legal-action mask and 768 action numbers
are unchanged. AI Swap choices normally move the acting player’s office to the
right. Humans and raw reviews still have all legal choices. If a Swap is already
pending and only a leftward choice is legal, the AI can finish it. Move 3 uses
the same grouping for matching opponent pieces and equivalent destination posts.
Tier 5 explores more broadly than the stronger tiers without choosing uniformly
from every legal interaction.
After a staged workflow begins, follow-up interactions use bounded exploration
instead of the normal tier epsilon. With two legal choices, the best and second
choices receive 60% and 40%. With three or more, selection is 40% best, 20%
second, 15% third, and 25% uniformly random among legal choices. A forced single
choice is selected directly. This applies to Move, displacement, bonus-marker
resolution, route completion, and other multi-interaction workflows.
The tier definitions and player-count subsets are part of `TrainingConfig` and
are saved in the checkpoint.

## Current learning signal

Each interaction records `100 ×` the acting player's change in authoritative projected final prestige. After the game, winners receive another `100 ×` their final score, and a player who both triggers game end and wins receives `+150`.

Each actual Keys track advance earns `+25`, independently of the existing
projected network scoring. See [reward details and examples](../docs/rl/reward_structure.md#worked-route-example).

A normal Income action also receives a proportional negative reward when the
player lacks enough pieces in General Stock to use their full finite Bank
capacity. Full-capacity Income and Bank `C/all` receive no penalty. The default
penalty scale is `100` and is stored in `TrainingConfig` and the checkpoint.
The curriculum CLI does not expose a flag for changing this scale.

Training uses each acting decision’s own immediate reward plus eligible
discounted winner terminal credit. Only terminal credit propagates backward generally;
ordinary rewards and penalties stay on the decision that earned them. A verified
beneficial paid route claim can additionally teach its actual retained voluntary
setup actions using one bounded +25 training target pool (not prestige). Other
players’ deltas remain in the event ledger and official scoring without
reassignment. Gamma is applied once each time the player begins another turn,
not between interactions within a turn. Gamma defaults to `0.99`, is stored in
`TrainingConfig` and the checkpoint, and has no curriculum CLI flag. Existing
checkpoints can resume, but historical loss and reward-to-go averages reflect
the objective used when recorded and should not be directly compared.

The linked pool is split across unique actual contributing paid Place,
Displace (attacker's installed piece), Move, voluntary retained displacement
response, observed own-piece permanent MoveAny2 and chosen permanent Place2
destination workflows, and then their
eligible interactions. A free response only
earns a share when its actual meaningful destination survives to the useful
claim, never simply because the player was displaced. Multiple chosen drops
from one response share one contribution. Own cross-route permanent MoveAny2
pickups/drops share one contribution when they actually supply the claimed
route; opponent pieces, no-op restorations and unknown loaded origins never
earn that credit. Permanent Place2 credits only genuinely chosen retained free
destinations, grouped as one workflow; activation, source selection and
compulsory equivalent placements do not earn extra credit. For example, Place, Place, opponent blocks, then Displace
and Claim: each retained setup action receives +25/3. If the two original
pieces instead moved to a different route, normally only the actual contributing
Move receives credit on that route. A proved equivalent, unnecessary transfer
between already claimable identical upgrade outcomes keeps the original source
setup credit instead when the next paid action claims the destination. Verified
free +3/+4 action-budget grants and ordinary Move3 workflows with unchanged
strategic occupancy and public resources/scoring may intervene; other
interactions conservatively clear that proof. A claim consumes its tokens, so later unrelated
claims cannot reuse them. Different genuine claims may each allocate their own
+25 pool when one Move supplied both routes. Same-route interchangeable posts
retain existing tokens without new credit; maritime slots remain distinct.
There is no new Income, compulsory relocation, speculative permanent effect,
scripted filler, hard-target, or useless/maxed-only claim bonus. The existing
Move→Claim bonus is suppressed for the proved redundant upgrade transfer or a
verified one-net-piece Move that does not save a paid action over ordinary
same-shape Place. The latter retains its actual useful conversion, linked setup
credit and eligible winner credit; payout counts are separate. The actual
claim's rewards and scoring still count. A clearly useless paid claim itself receives no winner terminal
credit; actual own gains, opponent score loss, actual deferred permanent gains,
and the successful game-ending winner claim retain it. Additional Trading Post
activation receives winner credit only if its matching paid office claim has
an observed useful outcome. The permanent Place2 workflows settle pending
claim credit only after both destination placements are resolved, never just
from selecting their source pieces. Declining Britannia Place2 earns no winner
credit for the skipped placement itself; actual immediate claim gains are unchanged.
Declining the initial permanent MoveAny2 without picking up a piece likewise
receives no winner credit for that control action. Ending pickup selection
after choosing a piece, or changing real ownership/shape positions (own, rival,
or mixed), retains existing useful movement credit. The marker temporarily set
aside during Exchange is still owned by its original player until the exchange
resolves and counts once for projected score. Exchanging an Exchange marker for
another Exchange marker leaves the strategic holdings unchanged and grants no
winner credit to those clicks; a completed exchange for a different marker
retains the existing winner credit. A first same-type exchange can legitimately reveal
an opponent's previously hidden used-marker types. AI selection preserves it
and records only facts from the completed reveal until this turn ends. A repeat
same-type choice is avoided only if another marker is available after reveal;
previously proved Exchange-only targets are avoided only when another target
exists, and activation is omitted only when every public candidate target is
proved Exchange-only and there is another legal action. A real exchange or
turn handoff clears the memory; a changed public marker count invalidates its
observation. Human and exact replay legality is unchanged; model/optimizer/input
sizes and historical save loading are unchanged, and the policy protocol is
identified as `observed-exchange-loop-v1` for subsequent results. A paid normal Move
proven stationary or strategically equivalent still consumes its actual action,
but cannot increase the +3/+4 marker-use reward. A parallel eligible-capacity
ledger spends ordinary actions first and then actual grants in order, so burning
ordinary capacity cannot falsely earn marker credit for an already affordable
claim. The existing exact pre-win closed Place/clear or Income proof now
also refunds only its explicitly identified paid waste slots from the virtual
marker-use tally once the identical direct win is verified. Actual spent
capacity, local penalties, and the real winning claim are unchanged. Useful
movement, displacement, upgrades, income and other paid actions retain the
normal marker-use rules.

Current training checkpoints and new result/archive rows identify
`reward_attribution_protocol=immediate-linked-setup-v2+protected-development-move3-v1+q-smoothl1-beta1000-v1`.
Each genuine Actions, Bank, Book and Privilege advance earns +25 for its
released piece. Non-final advances also earn a future-use reward, scaled by
the closest public game-ending condition before the action. Including the
piece, the first Actions advance receives 600 at the opening, 550 halfway,
and 25 at the end; other non-final advances receive 450, 400, and 25.
The reward changes linearly between those milestones. A paid route claim that
actually acquires an ordinary Move3 receives up to +50, linearly scaled by the remaining fraction.
Future-use credit stops when the game-ending action is resolved. Keys, real
VP, office, ordinary marker and terminal rewards are unchanged. Prior rows
labeled `immediate-linked-setup-v1`, `immediate-linked-setup-v2` or
`immediate-linked-setup-v2+early-development-v1` retain their original labels. Missing historical
values are labeled `legacy-reward-to-go` in reporting. Historical rows remain
unchanged apart from metadata/header migration; their old four-part chart keys
remain valid. The runner resumes existing checkpoints with model weights, Adam
moments, RNG, counters and observation/output dimensions unchanged, using the
new reward rule on subsequent completed games. Linked-pool count and total
appear on new training rows only. Results can be compared as separate reward
cohorts; the small cloud pilot established attribution correctness, not
superior playing strength.

The Q return loss uses SmoothL1 with beta 1000 (previously 1). A return error
below 1000 now changes the gradient in proportion to the error; larger errors
still have a bounded gradient. Actual reward targets and Q predictions remain in
their original units. Ordinary returns, verified demonstration returns and
the reported trajectory Q loss use the same formula. Ranking and shadow-policy
losses, optimizer settings and checkpoint dimensions are unchanged. The loss
values before and after this change are not directly comparable. Resuming an
older checkpoint clears only the incompatible rolling promotion-loss window;
already comparable windows are retained on subsequent resumes. Model weights,
optimizer state, counters and historical results remain unchanged. Improvement
in playing strength must be measured separately.

### Experimental same-turn route planning

Add `--route-planning` to a training command to test bounded Move-to-Claim
planning and early-game goal teaching. It is **off by default**. This is an
action-selection and learning experiment, not a new game reward, network
architecture, or gameplay rule. The normal Q model and rewards remain in use. The planner checks a concrete legal same-turn sequence moving
at full capacity and claiming a beneficial route against the selected action
and its deterministic greedy-Q continuation for two paid actions. It does not
replace a currently available useful upgrade, and rejects incomparable
scoring or resource tradeoffs. This is not a proof against every possible
future opponent response. The planner uses known standard draw supplies
(including visible randomized starter locations); it falls back on custom or
unknown marker supplies and unresolved private effects. Deterministic
operation limits bound each proof (four candidate routes, 512 assignment
nodes, 32 clones, four candidate-score calls and 24 rival interactions).
A 0.5-second wall-time fail-safe can also fall back under load.
Random exploration and prescribed demonstration actions are preserved.
The existing full-Income/square-green-office policy remains in effect
during ordinary training and every planner proof. Keep the planner separate
from optional opening/undo experiments and mixed curriculum.

The adaptive part is limited to genuine Fresh starts (turn 1, initial scores
and abilities, empty routes and offices), during each player's first ten
turns. In eligible training decisions the teacher picks from a bounded,
legal public-board candidate set. Random epsilon choices and scripted
demonstrations are not replaced. After a completed game, real teacher choices
with multiple alternatives teach the existing policy head with a separate
candidate-imitation loss. The ordinary Q targets still use actual game rewards.

Evaluation normally does **not** use teacher choices. It can select from the
same public candidate set using the learned policy head, provided the
checkpoint records actual adaptive teacher updates. Otherwise it falls back to
ordinary selection and the independent same-turn planner. This still measures
an assisted candidate-selection policy, not pure Q-only play. An explicit
internal teacher-evaluation option is for benchmarks only, not this command.
Use disposable checkpoint copies for comparisons. When continuing a checkpoint that used planning, explicitly
supply `--route-planning` again, or use `--no-route-planning` to return to
ordinary play. A policy change requires a completed batch (or a checkpoint
without curriculum history), not a partially saved batch. An older planner-only
checkpoint also needs this boundary before the adaptive policy can resume.
Neither switch clears model weights or historical results.

CSV and evaluation records identify the planner protocol and actual adaptive
mode: `teacher` (eligible teacher-assisted play), `learned` (learned candidate
selection), `fallback` (eligible Fresh start without verified adaptive
learning), or `off` (other starts or disabled policy). The mode identifies the
policy available in that game; the attempts and choice counters show how many
times it was actually used, even if zero. Teacher labels are per-game counts;
the training CSV also records cumulative teacher optimizer updates, samples
learned, and the last separate teacher loss. Planner and adaptive wall times
are reported separately. The dashboard keeps ordinary, older planner-only,
teacher-assisted and learned/fallback/off adaptive cohorts distinct; choose
the desired `--representation` key for comparison. Planned and adaptive
choices are not ordinary top-ranked Q choices.
A successful planned claim verifies the action sequence, not stronger play
or faster NN learning. Human/desktop play, recorded-game replay and teaching rules
are not changed by this flag. It is not enabled in desktop practice.

Training progress reports games, wins, selection counts, average selected rank,
average immediate reward, and average reward-to-go by assigned tier rather than
by seat.

For the optional paired opening-upgrade comparison and read-only preference
checks, see [Training experiments](../docs/TRAINING_EXPERIMENTS.md#compare-an-opening-upgrade-experiment).

### Britannia model-side slot alignment

Model layout 2 ignores absolute turn and round counters on every map (the
engine and recorded observations still retain them). It also aligns common
Britannia three-player city, route and post slots
with the larger board. The exclusive Carlisle–Newcastle route uses otherwise
unused slots. Ordinary action indices, masks, saved boards, replay traces and
training targets remain engine-native; scores are converted back to that
order by the model. Dynamic city-pair (office swap) actions remain native
because inserting an Additional Trading Post changes the pair catalogue.
City office contents, route restrictions and marker types still represent
the actual board, not those of the larger variant.

This changes neither the 4,869 observation values nor 768 output scores.
Older standalone models retain layout 1 for historical inference. Starting training from an older playable seed or resuming an older training
checkpoint selects layout 2, retaining every learned
parameter and Adam optimizer slot. Predictions can initially change on all maps due to the counter suppression;
three-player Britannia also sees the slot change; further learning is necessary, and the change does not
guarantee stronger play. The model layout is recorded in new checkpoint,
playable model, training CSV and evaluation record metadata. Historical
rows without a layout use layout 1; the fixed evaluation boards are unchanged.
Use a layout-aware runtime for new layout-2 checkpoints, not an older checkout
that predates this metadata.

### Historical narrow expanded-owner input trial

Explicitly select the historical native narrow trial:

```powershell
python tools/run_curriculum_training.py --upgrade-demonstration --search-teaching --human-teaching --narrow-owner-input --iterations 500 --batch 100
```

The first launch creates `training_output/expanded_owner_input/` from the latest
verified completed canonical backup (`training_output/backups/batch_.../`).
It refuses a missing or damaged latest backup, rather than guessing or resetting
the model. It copies the historical results, records source hashes and batch
number in `trial_origin.json`, and leaves the canonical checkpoint, root playable
model, results, and backups untouched. The same command resumes the isolated
trial; remove the flag to resume the production wider model. Trial results, model, logs
and backups are inside `training_checkpoint.pth.run/`; no automatic promotion.
The results column `owner_input_version` distinguishes scalar (1) from expanded (2).

The engine still produces 4,869 features and uses the same legal action mask and
rules. After Britannia slot alignment, 1,241 scalar relative-owner fields become
five independent owner flags (all zero for empty); other features, piece shapes,
all hidden layers, and both output heads stay unchanged. Internal input width
becomes 9,831; the already-masked turn and round counters are omitted internally. Initial weights are mathematically prediction-preserving (subject
to floating-point rounding). Adam history is deliberately reset **only for
the widened first-layer weight matrix**, since independent columns cannot
recover distinct moments from the old scalar. All other parameters and their
optimizer moments and steps are retained. This is an experiment, not a guarantee
of stronger play.


### Optional canonical-post input trial

After an expanded-owner batch has completed with its verified backup, compare
interchangeable non-maritime post inputs in a separate experiment:

```powershell
python tools/run_curriculum_training.py --upgrade-demonstration --search-teaching --human-teaching --expanded-owner-input --canonical-posts --iterations 500 --batch 100
```

The first launch creates `training_output/expanded_owner_post_symmetry/` from the
latest verified completed backup in the existing expanded-owner trial's
`training_checkpoint.pth.run/backups/` folder. It refuses an absent, incomplete,
damaged or wrong-representation source instead of falling back to the scalar
model. It copies the results history, preserves every existing expanded model
parameter and Adam moment, and records the verified source hashes in
`trial_origin.json`. Neither the original scalar run nor the existing expanded
trial is modified. Use `--narrow-owner-input` instead of `--expanded-owner-input --canonical-posts` to continue the existing narrow expanded run.

Only the model representation changes: the engine keeps its exact 4,869 raw
features, physical post/action indices, legal masks, rewards, saves and HTN
records. Within a non-maritime route, current post occupancy and its pre-Move
snapshot are sorted together; scores are remapped back to native interactions.
Identical observable post tuples share a mean score, while maritime post
positions, route identities, held piece order and route-level marker selectors
remain distinct. Both the Q and policy heads use the same mapping, and the
expanded model retains its 9,831 internal inputs.

Checkpoint metadata and the results/evaluation record field
`post_symmetry_version` distinguish native (0, including older models) and
canonical posts (1). This is an explicit experiment, not an automatic upgrade
of historical or active models. Old weights are not generally invariant to the
new representation, so initial predictions may change; verify isolated gameplay
and training measurements before promotion. No additional reward is awarded.

### Default wider native owner model and historical trials

The wider model keeps the existing 9,831 expanded owner inputs and
768-action Q and policy outputs. Its hidden widths are 6,144 / 3,072 /
1,536 (86,366,208 trainable parameters), compared with the narrow model's
2,048 / 1,024 / 1,024 (24,858,112 parameters). Widening retains original
weight slices and warm Adam moments, with independent initialized hidden
rows and zero connections back into the old units and both heads. Added
connections may learn immediately; new moment slots start at zero under
the same existing parameter step counters. Initial preservation does not
establish greater playing strength, and memory/time costs are higher.

The ordinary automatic-path CLI now resumes the wide model in place:

```powershell
python tools/run_curriculum_training.py --upgrade-demonstration --search-teaching --human-teaching --iterations 500 --batch 100
```

The existing `--expanded-owner-input` flag uses the same production wide model
when no historical trial flag is supplied. The original receipt, wide weights,
Adam state, CSV, counters and output paths remain intact. No trial lifetime cap
applies to ordinary production commands. Other standard automatic curricula use
the same wide path; a checkpoint with an incompatible curriculum profile fails
with the required mode rather than selecting narrow weights. Explicit custom
`--checkpoint` paths remain historical/separate paths. If the wide directory
is missing, bootstrap only from the newest verified completed native expanded
backup. If the directory is partial, invalid, or no source backup exists, stop
and restore the verified artifacts; no silent fresh model or root model fallback.
Desktop games, current charts, and model comparisons use the verified wide
playable/results by default. A fresh install can play all-human; use explicit
`--model` or `--current-model` for historical checkpoints, and `--input` for
historical charts.

For a separately pinned experiment, use the existing native expanded-owner completed backup, explicitly pin
its batch number, and opt in with `--expanded-owner-input --wide-owner-input
--wide-source-batch N`. The experiment creates a distinct
`training_output/expanded_owner_wide` directory, copies the verified
matching CSV, and leaves the source backup and native trial untouched. For
a separate code worktree, `--wide-source-backups PATH` may point to the
original repository's unlinked
`expanded_owner_input/training_checkpoint.pth.run/backups` directory;
the wide output is beside the source, and the original evaluation suite
and human archives remain read-only. Native posts are mandatory. The
experiment caps its lifetime at five batch numbers including interrupted
batches; never silently widens an existing model or starts fresh.
Existing explicit trial commands remain limited. Use `--narrow-owner-input
--upgrade-demonstration` to explicitly resume the historical native narrow
trial; older loaders and explicit model comparisons retain their original schemas.

### Independently earned ability upgrades

Completed-game CSV rows record `earned_upgrades_by_seat` as an array ordered
by player seat, each containing five counts in Actions, Bank, Book, Privilege,
Keys order. These are positive track-index advances actually executed during
the game, including bonus-marker upgrades and duplicate displayed Actions/Keys
steps. Generated starting tracks, scripted demonstrations (including filler),
and forced practice first actions are not counted. A maxed track does not count.
Missing telemetry on old or unfinished rows remains blank (unknown), never zero.

### Coach and game-progress diagnostics

The results CSV distinguishes the route-planning protocol from the actual adaptive
mode (teacher, learned, fallback, or off). The dashboard's model selection includes
all modes for that version; use its game, stage, and coach filters for like-for-like
comparisons. Bonus-marker filters separate standard, mixed, and all-promo pools.
Old rows without recorded values remain unknown.

A split-Move recovery can fill one useful route and use remaining Book capacity
on other meaningful positions. The engine verifies the complete legal sequence
and claim before committing. East–West goals consider alternate paths and held
or visible Place Adjacent markers. The coach also considers merchant availability,
special prestige, the current player's own mission and the extra-action tile.
Held Move3 and extra-action markers can fund verified same-turn claim sequences.
Additional plans cover inspectable permanent Move2, ability-release and Place Adjacent
workflows, regional access, and a winning Swap Office claim. Defensive priorities
are conditional on an actual immediate threat and legal responses.
The coach compares the benefit with ordinary legal claims and preserves a marker
when spending it is not worthwhile. Imminent Bank payback is limited to usable
stock before the turn ends; actual maxed-ability points and released pieces are
unchanged. These are planning estimates, not changes to neural training rewards.
The updated planning protocol can resume completed earlier checkpoints without
changing weights or optimizer state; it cannot silently change a partial batch.

Completed-game rows record newly earned East–West awards and special prestige,
new tiles, mission-point changes, and the longest consecutive fully observed
claimless and all-Move player-turn streaks. Generated starting awards are excluded;
unfinished games do not contribute these measures.


The HTML results chart reports measured totals, per-player-game averages,
per-batch trends, and starting-stage, tier and seat breakdowns separately for
training and fixed evaluations. This is observational only: rewards, masks,
selection, training losses, and checkpoint/model schemas are unchanged.
