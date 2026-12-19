# Save the closest decisions from finished replays

Add `--prefer-closest` to `--save-close-steps` to spend each replay's
scoring budget on its latest eligible decisions. Among the positions
actually scored, new saves go to the smallest gap between the top two
choices, breaking ties toward the later replay step.

`--top` and `--max-q-gap` still decide which positions qualify. For
example, `--top 3` filters by first versus third, while save priority
uses first versus second. The command temporarily stages the qualifying
snapshots before saving them; it does not score them twice.

Existing captures are not replaced. Repeats still count when storage is
full. Without the option, the command keeps the original replay order.
