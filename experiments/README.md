# Isolated search-assisted teaching experiment

**Do not merge into main or point this experiment at active training files.**
The original SAVE-style planner in `save_search.py` is unchanged.
The new teacher does not implement full AlphaZero, Gumbel AlphaZero, SAVE or graph search.

To use the existing upgrade curriculum in an isolated experiment, copy the
matching completed checkpoint to `training_output/search-test/training_checkpoint.pth`,
and copy its matching playable model and results CSV into
`training_output/search-test/training_checkpoint.pth.run/` (names
`hansa_nn_model.pth` and `results.csv`). Run from the repository root:

```
python tools/run_curriculum_training.py --upgrade-demonstration --iterations 500 --batch 100 --checkpoint training_output/search-test/training_checkpoint.pth --search-teaching
```

The optional number after `--search-teaching` reduces its default 100 independent
positions for smoke tests (0 disables it). The existing run path, weights, game
rules, ordinary training rewards and fixed evaluation suite are not modified.
Search uses a separate seed schedule; unsupported or unsuccessful generation
attempts are reported, not replaced by invented lessons.

Each position compares the best current legal semantic action group with up to
three explored alternatives, including a direct route claim if available.
Independent paired rollouts use the existing model for the actual active player
(e.g. the displaced player), sampled standard hidden marker inventory, and stop
after the current player's complete turn or game end. A candidate must show a
clear immediate scoring advantage, a realized upgrade without lower projected
score or margin, or a genuine terminal win. Three independent paired confirmation
samples must agree; incomplete or dubious outcomes produce no lesson.
This is a conservative heuristic, not a proof of globally best strategy; it may
miss useful future setup and defensive moves. Nonstandard hidden information
currently fails closed. Search is bounded by a cooperative five-second deadline
per position, up to 100 interactions per branch (at most ten branches); board
generation is separately bounded to 50 attempts per requested position.

Only accepted better-vs-baseline comparisons teach the existing Q head, using
a group-averaged ranking loss with no invented numerical reward-to-go. One
bounded optimizer step follows the batch's 500 ordinary games and precedes the
existing matched checkpoint/playable/CSV save and ordinary evaluation. The run
prints accepted/rejected counts, time, and whether taught Q margins improved.
This is an experimental measurement, not evidence yet of better unaided play.
