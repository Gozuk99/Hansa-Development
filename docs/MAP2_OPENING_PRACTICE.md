# Try paired Map 2 openings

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

## Teach placement without playing Income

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
