# Hansa Teutonica

A Python implementation of Hansa Teutonica with desktop play, deterministic
self-play, and reinforcement-learning agents.

The current priority is game-engine correctness. The project is not intended to
provide online multiplayer. Reinforcement-learning quality, position
evaluation, and suggested moves come after the rules and game lifecycle are
reliable.

## Current Capabilities

- Deterministic game creation from a map, player count, optional modules, and
  seed.
- Three-to-five-player games on the base, Eastern Hanseatic League, and
  Britannia maps. Two-player rules are intentionally out of scope.
- A Pygame New Game menu with every active seat defaulting to Human.
- Independently configurable Human, Easy, Medium, Hard, and
  Impossible ("Magnus") seats.
- Optional Mission Cards on Map 1 and optional Emperor's Favour tiles on every
  map.
- Standard bonus markers by default, with optional seeded or manually selected
  standard/promo replacement supplies.
- A legal-action-driven game window and a deterministic headless runner.
- Exact saved-game restoration from the New Game menu and compact,
  schema-validated action replay for deterministic headless games.
- Automated engine, configuration, rendering, and complete-game tests.

## Requirements

- Python 3.11
- Runtime dependencies from `requirements-ci.txt`
- Development and validation tools from `requirements-dev.txt`

Install dependencies in a virtual environment:

```console
python -m pip install -r requirements-ci.txt -r requirements-dev.txt
```

## Run the Interactive Game

```console
python hansa_game.py
```

The New Game menu configures the map, player count, controller for each seat,
Mission Cards, Emperor's Favour tiles, and replacement bonus-marker supply
before constructing the game. It can also load an exact `.hansa` saved game.
Press Enter to start or Escape to close the menu.

By default, desktop AI play, suggested moves and HTN review use the verified
wide playable model in `training_output/expanded_owner_wide/training_checkpoint.pth.run/`. To test the isolated canonical-post model without
copying or promoting it, launch the game with its explicit playable path:

```powershell
python hansa_game.py --model training_output/expanded_owner_post_symmetry/training_checkpoint.pth.run/hansa_nn_model.pth
```

The selected file is checked before opening the menu, and the window title
shows the model path. Loaded saves use the selected model for AI decisions;
the save still contains the original board, not a copy of the weights.
The selection applies only to that desktop session. Omit the flag to return
to the verified wide model.

To inspect a trusted save without resuming the game or loading a model:

```console
python hansa_game.py --inspect-save "PATH_TO_SAVE.hansa"
```

The inspector also opens finished Britannia saves recorded under older rules,
without changing their saved scores.

In a Git checkout, **Save Game** starts in the project's `saves/` folder,
even if you launch from another folder. Git ignores these saves. You can
choose another folder in the save dialog. If the project folder isn't
available for saving, the dialog starts in your usual user save folder.
**Load Saved Game** still starts in your user save folder. To reopen a project
save, browse to the project's `saves/` folder. Existing files aren't moved.

Choose **Game Analysis** to explore completed HTN recordings in a local folder,
or **Single recording** to open one finished game directly. The read-only window
has heat maps and tables, with filters for the board, player count, game source
and recorded setup. See [Game Analysis](notation/README.md#game-analysis) for
the available views, supported recordings and scan limits.

**Ask about games** answers “How many completed games?” and “How often did
player 2 win?” for a local folder you select. Player 2 means HTN seat 2, not
a named player or an AI model. Outright and shared wins are reported separately.
Only supported `.htn` records that replay to game over are counted. Records
with matching moves and headers count once: explicitly writing the default
ruleset or starting seat, or listing the same starting markers in another order,
does not make a new record. Other header differences still count separately.
The answer reports unfinished, unsupported, oversized (over 256 KiB), and
duplicate records as exclusions.
Choose an ordinary folder or the app's `played_games` folder, with at most
30 HTN files and 1,000 total entries. Only the app archive's map and
player-count subfolders are scanned. Native saved games and training results
are not included.

AI seats need the verified default wide model or an explicit trusted
`--model PATH`. The model is not bundled; without one, choose Human seats. Only open model and training
checkpoints from sources you trust. Schema checks do not make an unknown
checkpoint safe.

Importing `hansa_game` does not open a window, train a model, or save a
checkpoint.

### Game Controls

- **Income**: choose a Trader and Merchant mix that fills your Bank, or take everything if your General Stock has less.
- Route post: left-click to place/displace with a Trader (square); right-click
  for a Merchant (circle).
- Controlled-route city: left-click to claim an office; right-click to complete
  the route without claiming an office (endpoint controllers still score).
- Drawn upgrade or Special Prestige box: left-click the desired upgrade or
  prestige value.
- Malmö–Visby permanent bonus: left-click an eligible green city to place a
  Trader (square) from Personal Supply, or click **Skip Bonus**. The app skips
  the bonus automatically if no square placement is legal.
- Displacement: left-click to place a displaced Trader and right-click to place
  a displaced Merchant. After placing the displaced piece, use **Finish
  Displacement** when optional pieces are unavailable or declined. Additional
  pieces may use any shape available from the current stock/supply source that
  fits a nearest legal post.
- Click a choice button for bonus markers, payments, or other prompts. Click End Turn when it appears.

Ordinary clicks use the engine’s legal actions and the same 768-entry codec
as AI and headless play. Live desktop play offers only full Income choices;
older exact Income records still replay. When routes or outcomes share a
location, the click position selects among them.

The score panel is always visible. Click a player to see their breakdown.
It shows each seat's projected
score from public information. Press the seat number to inspect its breakdown.
Hidden Mission Card points are excluded until the official final totals are
available. The left sidebar stays visible. A new game starts at 1.0 per player.
In outlook mode, 1.0 is an even share and values total the player count before
rounding, not win probabilities. A found current-turn win or completed game
shows projected or official final points respectively. With no estimate, it
shows `…` while computing or `—` when unavailable.

**Suggested moves** automatically lists up to three distinct legal choices for
human decisions when a trusted model is available. Equivalent posts on
a route count as one choice, scored by averaging their finite model scores. The
suggestion names the best-scored post in that group. Model preference is a share
across all scored choices, not a chance of winning. It uses a fixed scale of
10 raw Q units, so equal scores have equal shares and the three shown need not
add up to 100%.


## Run a Deterministic Headless Game

```console
python run_headless_game.py --map 2 --players 3 --seed 124
```

This is a rules test, not a neural-network simulation. It uses a seeded
legal-action baseline that favors finishing the game; it does not load or
train the model or run the desktop's tactical outlook.

Optional setup modules are disabled unless explicitly requested:

```console
python run_headless_game.py --map 1 --players 3 --seed 124 --mission-cards --emperors-favour
```

Mission Cards are valid only on Map 1. Emperor's Favour may be enabled on any
map. Promo markers are never included by default; provide an explicit
12-marker replacement supply by repeating `--bonus-marker TYPE` exactly twelve
times. The three fixed starting markers remain separate.

The same configuration and seed should produce the same action trace and final
scores. See `run_headless_game.py --help` for all available options.

## Project Tools

- `tools/run_curriculum_training.py` runs the current self-play training and
  fixed evaluation workflow.
- [Open the training dashboard](training/README.md#open-the-training-dashboard)
  to view results from an existing training CSV.
- `tools/generate_training_states.py` creates the fixed evaluation suite or
  individual deterministic debugging states.
- `tools/check_schema_compat.py` checks whether a saved game or model matches
  the current action and observation schemas.
- `tools/audit_headless_games.py` checks legal-action agreement and deterministic
  completion across maps, player counts, and seeds.
- `tools/validate_pr.py` runs the repository validation suite.

## Review a curriculum evaluation

The training CLI saves each accepted evaluation trace under
`evaluation_records/batch-<batch#>/game-<game#>-<checksum>.json.gz`.
With the default checkpoint, `evaluation_records` is beside the results CSV,
even when `--csv` changes its location. An ordinary custom `--checkpoint`
keeps records under `<checkpoint filename>.run/evaluation_records` beside that
checkpoint, even if `--csv` points elsewhere. A mixed-position experiment keeps
`evaluation_records` in the experiment folder beside its checkpoint and CSV.
Use the numbers in the results CSV. Keep the shared `evaluation_records/starts/`
folder with those files: each distinct starting save is archived once, including
the exact marker supply and in-progress position. These are **trusted local
files only**, not portable HTN, clipboard data or public game positions.

To review the latest evaluation from the default run in PowerShell (replace
the directory on the `Get-ChildItem` line for a separate run):

```powershell
$record = Get-ChildItem training_output/curriculum/evaluation_records -Recurse -Filter 'game-*.json.gz' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
python tools/review_evaluation.py $record.FullName
python tools/review_evaluation.py $record.FullName --step 0 --top 5
```

The first Python command replays the recorded interactions and verifies scores
and winners without loading a model. The second uses the model to rank up to
five distinct legal next choices at the starting position without applying one.
`--step N` stops after N interactions (a Move can take several). Q scores
come from the verified default wide playable or a trusted `--model PATH`,
not necessarily the original evaluator. Neither command trains the model.
Post numbers follow this engine's route order.

For read-only game-length diagnostics, use the same tool on one record or a
batch/archive directory (no model loaded and no training):

```powershell
python tools/review_evaluation.py $record.FullName --summary
python tools/review_evaluation.py training_output/curriculum/evaluation_records --summary
```

The summary distinguishes player turns from interactions, tracks claimless
runs and recurring same-seat route layouts, counts legal claim opportunities
when choosing Move or another action, and reports first observed Actions upgrades.
The archive summary groups by batch, suite, model layout, owner input, canonical posts,
action-selection protocol, run, map, player count and completion
status. Unfinished observations are lower bounds, not finished game lengths.
Returning a piece to an earlier route is not increased total board presence.
These are diagnostics, not judgments that every Move instead of a Claim was wrong.

Fresh records start at setup; generated scenarios start at their saved
position. A retained interaction-limit game is marked unfinished. Training
games, discarded retries and separate lineage runs are not archived here.
Use `--no-evaluation-records` to disable recording. Archive write failures
are logged without stopping the batch.

## Validation

Run the same deterministic validation used by pull requests:

```console
python tools/validate_pr.py
```

It parses every Python file, runs Ruff lint and formatting checks, and executes
the complete `unittest` suite including SAVE and human teaching. Tests use
disposable data and do not modify ongoing training or live model files.

To run only the test suite:

```console
python tools/run_complete_tests.py
```

Pull requests run the equivalent checks through
`.github/workflows/pull-request-validation.yml`. Independent Codex review is
advisory and runs outside GitHub Actions, so CI requires no OpenAI API key,
creates no OpenAI API billing, and never auto-merges.

## Architecture and Rules

- [Documentation map](docs/README.md): play, training, implementation contracts,
  rule references, and future plans.
- [AI observation design](docs/observation-schema-design.md): 4,869 input
  values (version 6); two model output heads each retain 768 action slots.
- [Official rules](docs/hansa-teutonica-big-box-rulebook.md),
  [FAQ](docs/Hansa_Teutonica_FAQ_v5.md), and
  [promo bonus-marker rules](docs/BigBoxPromoBonusMarkers.md).

`GameConfiguration` is the reusable boundary for validated setup. The game
engine owns state, legal-action masking, and mutation. The drawing layer renders
that state, maps user input to currently legal action indices, and does not own
rules legality.

## Development Priorities

1. Complete and verify game rules and turn structure.
2. Keep deterministic setup, action application, and complete-game tests green.
3. Expand save/replay coverage for unusual in-progress workflows.
4. Add batch alternate-outcome
   simulation from saved positions.
5. Improve reinforcement-learning observations, rewards, models, evaluation,
   and suggested moves.
6. Improve statistics and presentation.

The long-term goal is a dependable engine that can generate and reproduce game
positions, complete games through self-play, and train AI opponents without
coupling game rules to the GUI or model implementation.
