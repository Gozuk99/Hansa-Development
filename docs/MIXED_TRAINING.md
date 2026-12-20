# Try 250 fresh games and 250 games from saved positions

This is a separate, opt-in experiment. It does not change ordinary training
or replace the app's playable model. One batch plays 250 fresh games across
the nine map/player-count combinations, then plays two games from each of
125 saved positions. It runs the usual evaluation afterward.

## Start with a verified backup and 125 practice saves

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

## Resume or recover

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
