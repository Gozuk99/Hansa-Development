# Compare two Map 2 openings with the same frozen model

Compare trader-only Income with a predeclared legal placement for Player 1's
first action on standard Map 2 with four players. Each seed gives two games
from the same setup. After the forced choice, all four players use the same
frozen Hard policy, with the same starting random stream per seat in both
games. Later moves can differ because the board changed.

```text
python tools/compare_map2_opening.py --model FROZEN_MODEL.pth --model-sha256 CHECKPOINT_SHA256 --placement-action 0 --seed 124 --seed 125
```

Use a trusted checkpoint and record its SHA-256, engine revision, and planned
seeds before running. Action 0 is the trader placement at the first indexed
post (Lubeck–Mismar in the standard board used by the test). The benchmark
does not quietly substitute another placement if the chosen action is illegal.

The JSON report lists both final scoreboards and actual winners. Tied winners
split one win. Score and win differences use only completed pairs; if either
branch hits the action cap, that pair is excluded from both averages and remains
visible in the completion counts. A higher score difference does not itself
prove a better opening; plan enough fresh seeds and examine uncertainty.

This is evaluation only. It doesn't use training exploration, change rewards,
train a model, or ban Income. The two sample seeds are for checking the tool,
not proving that either decision is stronger.
