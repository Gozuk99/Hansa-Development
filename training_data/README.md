# Training States

Curriculum training generates deterministic, playable positions covering all three maps, supported player counts, end conditions, strategic focuses, and optional modules. These are deliberately varied board positions, not reconstructed game histories.

Temporary learning positions are written beneath `training_output/curriculum/states/`. The runner removes old batches automatically so these files do not accumulate indefinitely.

The permanent evaluation suite is organized as:

```text
generated/evaluation/<map-player-scenario>/<ending-condition>/map_<number>/<player-count>_players/
generated/evaluation/fresh_game/map_<number>/<player-count>_players/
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

By default, the generator saves `mid-….hansa` positions with embedded practice
metadata (no separate JSON file) under
`training_data/generated/training/upgrade_claims/mapN/Np/`. With
`--output PATH`, it writes under `PATH/training/upgrade_claims/` instead.
It does not start training, change checkpoints, or add the boards to evaluation.
When you choose to train, use `--pool upgrade_claims` with
`tools/train_saved_positions.py`. The existing `--pool all` still means manual
and close-call positions only. Claiming is not forced; the model still chooses
among legal moves and learns only from finished games.

## Practice moving to claim a route

`python tools/check_move_claim_pairs.py` checks three example boards without
loading a model or saving anything. On each board, both Moves start with the
same pickup. One opens a claim on the next paid action; the other doesn't.

To generate and save new early practice boards, run:

```sh
python tools/check_move_claim_pairs.py --save-practice --seed 921800 --count 1
```

`--count` is the maximum per map and player count (1–12). Each board starts
from a new game and uses only legal placements and turn endings. Nothing has
scored before the saved decision, and generation stops by round 3. The JSON
lists any map/player combinations where the search found too few positions.
Use a different seed range for new practice boards. Pass
`--held-out-suite PATH` with the suite directory containing `manifest.json`
to protect an additional evaluation suite.

To generate Britannia regional Move→Claim practice, use the same generator:

```powershell
python tools/check_move_claim_pairs.py --save-practice --britannia-regional --seed 922800 --count 1
```

This opt-in mode first earns a Cardiff or Carlisle office through legal play,
then prepares a Move→Claim involving Wales or Scotland. It covers Wales to
Wales or England for all three player counts, and Scotland to Scotland or
England for four and five players (three-player Britannia has no Scotland
routes). `--count` is the maximum per supported transition and player count.
The positions have zero board points and no Actions upgrades, but getting
permission can take more than three rounds (bounded at round 8).
They are labeled early by score, with the actual round and regional setup
recorded in embedded metadata. When a legal but wrong-country pickup exists,
its index and original target vacancy are recorded only after verifying that
the immediate drop after that pickup is masked.
Each regional example has Book 2 and zero general stock at the saved start.
Both proof branches pick up two pieces before placing either, matching the
current training pickup scaffold and normal Move gate. The productive branch
fills the target and claims next; the comparison branch does not create a
claim. These are verified legal choices, not forced training decisions or a
promise that the model will select them. A custom checkpoint with a Move gate
that blocks even zero-stock positions may still hide the first pickup.

The boards are saved under `training_data/generated/training/move_claims/`.
From the repository folder, practice only on that pool with:

```powershell
python tools/train_saved_positions.py --pool move_claims --limit 18 --checkpoint training_output/backups/batch_XXXX/training_checkpoint.pth --output training_output/practice/move-claim-candidate.pth
```

Replace `batch_XXXX` with a completed backup folder and choose a new output
filename for each run. This writes a separate playable candidate. The
`all` pool and evaluation are unchanged.

The pool can include older boards. To practice only on the boards listed
by this generator run, replace `--pool move_claims --limit 18` with the exact quoted
file paths from the generator's JSON `saved` list, separated by spaces.
For example:

```powershell
python tools/train_saved_positions.py "PATH_TO_FIRST_SAVE.hansa" "PATH_TO_SECOND_SAVE.hansa" --checkpoint training_output/backups/batch_XXXX/training_checkpoint.pth --output training_output/practice/move-claim-candidate.pth
```

The two example traces start with the same pickup and then put the piece
in different places. The trainer compares the model's distinct first
interactions, not those two scripted destinations. Even a completed
practice run does not prove the model learned where to place the piece.
Measure improvement on separate, unseen boards.

For separate two-action endgame examples with a competing upgrade choice, see
[near-term win practice generation](../docs/TRAINING_EXPERIMENTS.md#save-verified-endgame-examples-for-later-review)
for the separate command and its training-readiness limitations.

### Read a saved close-call report

```text
python tools/capture_close_calls.py --show-capture "PATH_TO_STATE_FOLDER"
```

Choose one trusted `state-...` capture folder containing `capture.json` and
`position.hansa`. The report shows the top alternatives, their raw score gap
and saved cutoff (if recorded), and the move actually played (if captured
from a replay). It does not load or run a model.
