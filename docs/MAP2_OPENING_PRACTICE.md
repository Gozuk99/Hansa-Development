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
