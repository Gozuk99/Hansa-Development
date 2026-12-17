# Hansa Teutonica

A Python implementation of Hansa Teutonica intended to support deterministic
self-play and, eventually, reinforcement-learning agents.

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

**Ask about games** accepts typed questions about completed games in a local
folder you select. Ask how many games finished, how often an HTN seat won, or
how often it won after upgrading or without upgrading Actions, Keys, Book,
Privilege, or Bank. For example: “How often did Player 3 win without upgrading Keys?”
The win rate uses only completed games with that seat and any requested upgrade
filter. Player numbers mean HTN seats, not named players or AI models.
Outright and shared wins are reported separately. Temporary bonus actions do
not count as upgrades. The box does not answer unrestricted questions.
Only supported `.htn` records that replay to game over are counted. Records
with matching moves and headers count once: explicitly writing the default
ruleset or starting seat, or listing the same starting markers in another order,
does not make a new record. Other header differences still count separately.
The answer reports unfinished, unsupported, oversized (over 256 KiB), and
duplicate records as exclusions.
Choose a folder with at most 30 HTN files and 1,000 total entries; subfolders,
saved games, and training archives are not scanned.

AI seats need a trusted `hansa_nn_model.pth` in the project folder. The model
is not bundled; without it, choose Human seats. Only open model and training
checkpoints from sources you trust. Schema checks do not make an unknown
checkpoint safe.

Importing `hansa_game` does not open a window, train a model, or save a
checkpoint.

### Game Controls

- Route post: left-click to place/displace with a Trader (square); right-click
  for a Merchant (circle).
- Controlled-route city: left-click to claim an office; right-click to complete
  the route without claiming an office (endpoint controllers still score).
- Drawn upgrade or Special Prestige box: left-click the desired upgrade or
  prestige value.
- Displacement: left-click to place a displaced Trader and right-click to place
  a displaced Merchant. After placing the displaced piece, use **Finish
  Displacement** when optional pieces are unavailable or declined. Additional
  pieces may use any shape available from the current stock/supply source that
  fits a nearest legal post.
- Legal-action browser: Up/Down selects an action and Enter applies it.
- Press `E` to finish the turn when End Turn is legal.

All GUI moves come from `Game.get_legal_actions()` and use the same 768-entry
codec and structured-action executor as AI and headless play. When multiple
routes or outcomes share a location, the click position selects among them;
every legal choice is also available in the action browser.

Press `P` to toggle the optional score panel. It shows each seat's projected
score from public information. Press the seat number to inspect its breakdown.
Hidden Mission
Card points are excluded until the official final totals are available. AI win
odds are not available; the panel does not interpret move scores as probabilities.

**Suggest Move** lists up to three legal actions. Model preference is a relative
share across all legal actions with finite Q scores, not a chance of winning.
It uses a fixed softmax scale of 10 raw Q units, so equal scores have equal
shares and the three shown need not add up to 100%.


## Run a Deterministic Headless Game

```console
python run_headless_game.py --map 2 --players 3 --seed 124
```

Optional setup modules are disabled unless explicitly requested:

```console
python run_headless_game.py --map 1 --players 3 --seed 124 \
  --mission-cards --emperors-favour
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
- `tools/chart_training_results.py` turns the training CSV into the interactive
  HTML dashboard.
- `tools/generate_training_states.py` creates the fixed evaluation suite or
  individual deterministic debugging states.
- `tools/check_schema_compat.py` checks whether a saved game or model matches
  the current action and observation schemas.
- `tools/audit_headless_games.py` checks legal-action agreement and deterministic
  completion across maps, player counts, and seeds.
- `tools/validate_pr.py` runs the repository validation suite.

## Review a curriculum evaluation

The training CLI saves each accepted evaluation trace beside the CSV under
`evaluation_records/batch-<batch#>/game-<game#>-<checksum>.json.gz`.
Use the numbers in the results CSV. Keep the shared `evaluation_records/starts/`
folder with those files: each distinct starting save is archived once, including
the exact marker supply and in-progress position. These are **trusted local
files only**, not portable HTN, clipboard data or public game positions.

To review the latest evaluation in PowerShell:

```powershell
$record = Get-ChildItem training_output/curriculum/evaluation_records -Recurse -Filter 'game-*.json.gz' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
python tools/review_evaluation.py $record.FullName
python tools/review_evaluation.py $record.FullName --step 0 --top 5
```

The first command prints the interactions and verifies scores and winners.
The second shows five legal next choices from the start without playing one.
`--step N` stops after N interactions (a Move can take several). Q scores
come from the current local model or a trusted `--model PATH`, not necessarily
the original evaluator. Post numbers follow this engine's route order.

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
the complete `unittest` suite. Tests do not begin training or save model
checkpoints.

To run only the test suite:

```console
python -m unittest discover -s tests -v
```

Pull requests run the equivalent checks through
`.github/workflows/pull-request-validation.yml`. Independent Codex review is
advisory and runs outside GitHub Actions, so CI requires no OpenAI API key,
creates no OpenAI API billing, and never auto-merges.

## Architecture and Rules

- [Action schema](docs/action-schema-v2.md)
- [AI observation design](docs/observation-schema-design.md)
- [Reward structure](docs/rl/reward_structure.md)
- [Shared-model architecture](docs/rl/shared_model_architecture.md)
- [Training guide](training/README.md)
- [New Game configuration](docs/NEW_GAME_CONFIGURATION.md)
- [Drawing architecture](docs/DRAWING_ARCHITECTURE.md)
- [Rules compliance matrix](docs/RULES_COMPLIANCE_MATRIX.md)
- [Big Box rulebook](docs/hansa-teutonica-big-box-rulebook.md)
- [Official FAQ](docs/Hansa_Teutonica_FAQ_v5.md)
- [Promo bonus-marker rules](docs/BigBoxPromoBonusMarkers.md)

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
