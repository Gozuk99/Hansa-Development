# Training States

Curriculum training generates deterministic, playable positions covering all three maps, supported player counts, end conditions, strategic focuses, and optional modules. These are deliberately varied board positions, not reconstructed game histories.

Temporary learning positions are written beneath `training_output/curriculum/states/`. The runner removes old batches automatically so these files do not accumulate indefinitely.

The permanent evaluation suite is organized as:

```text
generated/evaluation/<map-player-scenario>/<scenario>/map_<number>/<player-count>_players/
```

Each position has an exact `.hansa` save and a searchable `.json` summary. The evaluation manifest records the fixed suite used to compare model versions consistently.

Version 11 uses the corrected Base and East boards and the five-piece second Bank level. It keeps the same 54 scenario definitions and seeds. Compare checkpoints on the same suite version, since recreating a saved position with corrected rules can change its starting board. New learning positions already use the engine's current board definitions.

Reproduce the fixed evaluation suite in a separate empty output directory with:

```powershell
python tools/generate_training_states.py --eval --seed 1000000000 --output training_data/generated/rebuilt-v11
```

Run training with:

```powershell
python tools/run_curriculum_training.py --iterations 100 --batch 5
```

The same generation request and seed produce the same state identity. Every saved state is checked with the engine and save-file validators, loaded again, and revalidated before use.

## Practice claiming an upgrade

To generate two example positions per map and player count:

```powershell
python tools/generate_training_states.py --upgrade-claim-practice --count 2
```

These standard-rule boards come from legal play. Each has a full route the
active player can claim for an ability upgrade in one action. The save records
the seat, route, upgrade, and moves leading to that position. Use `--map 3` or
`--players 4` to narrow the batch, or `--seed 2` to look for different examples.

The generator only saves positions under `generated/training/upgrade_claims/`.
It does not start training, change checkpoints, or add the boards to evaluation.
When you choose to train, use `--pool upgrade_claims` with
`tools/train_saved_positions.py`. The existing `--pool all` still means manual
and close-call positions only. Claiming is not forced; the model still chooses
among legal moves and learns only from finished games.

## Practice moving to claim a route

`python tools/check_move_claim_pairs.py` checks three example boards without
loading a model or saving anything. On each board, both Moves start with the
same pickup. One opens a claim on the next paid action; the other doesn't.

Add `--save-practice` to save three separate early positions, one on each
map. To use them, explicitly select `--pool move_claims` with
`tools/train_saved_positions.py`. These positions are not in `--pool all`
or evaluation. The trainer still tries the model's own top choices; it
doesn't force the recorded Move or Claim. Use different boards to measure
whether this skill carries over to positions the model hasn't practiced.
