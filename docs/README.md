# Documentation map

Choose the guide for your task. Commands belong in their user guide; engine
contracts and future design decisions belong in their own reference. Git and
pull requests preserve implementation history.

## Play or train

- [Project README](../README.md): launch the desktop, use game controls and run checks.
- [Training guide](../training/README.md): run/resume local training, evaluate,
  review results, practice from saved positions and recover interrupted runs.
- [Training experiments](TRAINING_EXPERIMENTS.md): optional opening, mixed-position
  and near-term win practice workflows.
- [Close-call capture](CLOSE_CALL_CAPTURE.md): inspect and save close model decisions
  without training or changing the fixed evaluation suite.
- [HTN and Game Analysis](../notation/README.md): game recording, replay,
  archive compatibility and available statistics.
- [Training data layout](../training_data/README.md): organize generated and
  trusted practice positions separately from evaluation.

## Develop and verify

- [Development guidelines](Examples.md): concise coding and test examples.
- [Action schema](action-schema-v2.md), [observation design](observation-schema-design.md),
  and [shared model](rl/shared_model_architecture.md): compatibility, input/output
  and model ownership.
- [Rewards](rl/reward_structure.md): current credit assignment and safety constraints.
- [Evaluation and promotion](rl/model-evaluation-promotion.md) and
  [holdout setup](rl/prepare-evaluation-holdout.md): model comparison and evaluation isolation.
- [New Game configuration](NEW_GAME_CONFIGURATION.md) and [drawing architecture](DRAWING_ARCHITECTURE.md):
  boundaries between the engine, UI and AI.
- [Rules compliance matrix](RULES_COMPLIANCE_MATRIX.md): rule implementation and test coverage.

## Decisions and roadmap

- [Future strategy analytics](FUTURE_STRATEGY_ANALYTICS.md): unanswered questions,
  proposed evidence, heatmaps, flexible queries and controlled comparisons.
- [Historical-opponent league design](rl/model_league.md): future design proposal,
  not an enabled training mode.

## Official references (unchanged)

- [Big Box rulebook](hansa-teutonica-big-box-rulebook.md)
- [Official FAQ](Hansa_Teutonica_FAQ_v5.md)
- [Promo bonus-marker rules](BigBoxPromoBonusMarkers.md)
