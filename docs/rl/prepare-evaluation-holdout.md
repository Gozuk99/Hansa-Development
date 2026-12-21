# Prepare a private evaluation holdout

This command makes fresh and midgame test positions from games played by
Hansa's built-in rules-based player. It does not load models or train.
These are not human games and do not prove what past models saw.

## 1. Write down the plan

Keep your plan and output outside any folder used for training. Record the
engine commit (run `git rev-parse HEAD` in a clean checkout), a game action
cap, and a list of fixtures. Each fixture needs a unique name, map number,
player count, and setup seed. Leave out `round` for a fresh start or specify
`round` of at least 2 for a midgame position. Include both kinds for each
pair of map (1–3) and player count (3–5). Reserve these seeds for evaluation
only. Put known training/import seeds in `excluded_seeds`; the command
also checks against the bundled monitoring suite.

Example plan shape only (replace placeholders and fill in all 18 or more
fixtures; do not reuse seeds):

```json
{
  "engine_revision": "FULL_ENGINE_COMMIT",
  "max_actions": 5000,
  "excluded_seeds": [],
  "fixtures": [
    {"name": "base-3-fresh", "map_num": 1, "player_count": 3, "seed": "PRIVATE_SEED"},
    {"name": "base-3-mid", "map_num": 1, "player_count": 3, "seed": "OTHER_PRIVATE_SEED", "round": 3}
  ]
}
```

## 2. Build and lock the files

```text
python tools/prepare_evaluation_holdout.py PRIVATE_PLAN.json NEW_PRIVATE_FOLDER
```

The output folder must not already exist, but its parent folder must exist.
Each source game must finish normally and replay to the same final scores.
The command saves either the untouched
setup or the first clean turn boundary in the declared round. It writes
the manifest only after all positions pass. If it stops before that,
no suite is ready to use; leave any partial files out of evaluation.

The command prints a suite SHA-256. Have an independent reviewer record
the plan and this digest in a dated, read-only record before selecting a
candidate. Keep the existing files; do not regenerate them in place.

## 3. Use the same files for evaluation

Before playing matches, record the frozen model hashes, opponents, mode,
and decision rules. Run `tools/evaluate_model_lineage.py` with
`--evaluation-suite NEW_PRIVATE_FOLDER` and no head-to-head limit. Then
report the saved results:

```text
python tools/report_paired_evaluation.py LINEAGE_RUN/game_details.csv --archive ARCHIVE_NAME --mode T0 --holdout-manifest NEW_PRIVATE_FOLDER/manifest.json
```

Use the opponent's `archived_model` value from the CSV as `ARCHIVE_NAME`.
Choose `T0` or `T5` to match the games you want to report. Use
`game_details.csv`, `run_config.json`, and the holdout suite from the same
run. Keep the CSV and config together; don't combine rows from different runs.

Compare the registered suite digest with `evaluation_suite_sha256` in
`run_config.json`. The command also checks the digest against the holdout
files. Look for `"coverage_complete": true` in the report; a successful
command alone does not mean the comparison is complete. This flag covers the
supplied manifest, not the mix of starting positions. Check
`manifest_phase_coverage.complete` to confirm the manifest labels at least
one fresh and one played-midgame position for each map and player count.
Unlabeled starts are listed separately and don't prove phase coverage.

`missing_states` lists starts with no recorded results for the selected
opponent and mode. `incomplete_pairs_by_reason` shows why other pairs
could not be counted. An `unknown` reason means the CSV does not establish
that a game finished.

`by_seat_position` compares the models when each controls the same seat.
The sample count is the number of complete mirror pairs containing that seat;
seats 4 and 5 may have fewer samples in mixed-player-count reports. Win credit
is split between official co-winners, and a positive score margin favors the
current model.

For an incomplete holdout, `null` in the score and win metrics means the
report withheld those numbers, not that they were zero. Without
`--holdout-manifest`, performance averages use only completed pairs.
The report still counts incomplete pairs, but cannot check that all
planned pairs are present.

New lineage runs store optional turn receipts under `turn_records/`, tied to
both mirror rows, persisted run nonce, and the run's config/model-discovery
files. Keep this folder and the separate `turn_receipt_run_nonce` file with
the CSV and other run files. A fresh run has a distinct nonce even with
identical settings.
`completed_pair_turns` reports completed player handoffs after the saved
start (including a handoff of a partially played starting turn), plus turns
including the final turn that ended the game.
The final turn need not spend every available action. Displacement and other
responses during the same player turn do not count as another turn. Timeout
handoffs are reported separately. Older runs without a nonce and missing
receipts are unavailable, not zero; a locked report with missing receipts
withholds turn averages.
These are counters, not a new turn limit. Existing failure diagnostics count
recorded engine-rejected attempts separately from invariant errors, dead ends
and timeouts; they do not establish the total number of historical rejections.

Note gaps in historical exposure; this step alone does not authorize
promoting a model.

## Optional: lock synthetic endgame positions

This is separate from the played-game holdout above. It creates synthetic
positions with a legal two-action win. It doesn't
train a model or tell you whether it can find that line. Don't use this
folder for training or as the played-game holdout.

Use a plan with the engine commit and one or more known witness seeds.
Leave out `round` and `max_actions`. For example, on the engine revision
where this Britannia witness was verified:

```json
{
  "engine_revision": "REPLACE_WITH_FULL_ENGINE_COMMIT",
  "fixtures": [
    {"name": "britannia-5p", "seed": 960072672, "map_num": 3, "player_count": 5}
  ]
}
```

```text
python tools/prepare_evaluation_holdout.py ENDGAME_PLAN.json NEW_PRIVATE_FOLDER --synthetic-endgame
```

Each fixture may specify `ending_condition`: `near_score` (the default),
`near_bonus_markers`, or `near_completed_cities`. The generator proves
that exact ending through normal engine actions. For example, Base 3p
seeds 10 and 8 respectively are known bonus-marker and full-city witnesses.
Both the manifest and metadata record the intended condition.

The command tries each seed once and stops rather than silently replacing a
missing witness. In the example, the scheduled seed is 960072672 and the
actual setup seed is 961072675. The manifest records both, plus the starting
seat. The command checks every requested start and its actual setup\nbefore creating the folder. If writing later fails and there is no\nmanifest, the folder isn’t ready. The paired holdout report rejects\nthese synthetic endgame positions.

Record the printed `Suite SHA-256` before running or collecting replays.
The checksum covers the manifest entries and order and the contents of
every listed save and metadata file. It doesn't cover later replays,
a model, or its choice of moves. Keep the same files when using the
optional locked endgame report.
