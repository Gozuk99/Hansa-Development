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

The folder must not already exist. Each source game must finish normally
and replay to the same final scores. The command saves either the untouched
setup or the first clean turn boundary in the declared round. It writes
the manifest only after all positions pass. If it stops before that,
no suite is ready to use; leave any partial files out of evaluation.

The command prints a suite SHA-256. Have an independent reviewer record
the plan and this digest in a dated, read-only record before selecting a
candidate. Keep the existing files; do not regenerate them in place.

## 3. Use the same files for evaluation

Before playing matches, record the frozen model hashes, opponents, mode,
and decision rules. Run `tools/evaluate_model_lineage.py` with
`--evaluation-suite NEW_PRIVATE_FOLDER` and no head-to-head limit. Run
`tools/report_paired_evaluation.py` with `--holdout-manifest` pointed at
that folder's manifest. Require the registered digest and complete mirrored
coverage. Note gaps in historical exposure; this preparation step alone
does not authorize promoting a model.
