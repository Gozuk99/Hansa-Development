# Check whether the model knows when to pick up more pieces

This local check uses four Base-map practice positions: two score finishes, one
bonus-marker finish, and one full-city finish. In each, the player sees both a
pickup and a placement when they still need another piece, and again when they
already hold enough. The check asks how the model ranks those options with the
ordinary legal moves available. It does not let the training scaffold hide the
placements.

Use a trusted, frozen model file and its previously verified SHA-256:

```sh
python tools/check_move_readiness.py --trusted-model PATH --expected-sha256 SHA256
```

The report prints the counts for pickup and placement separately (four decisions
each). It shows ties and the difference between the model’s best pickup and
best placement scores. A positive difference favors pickup. The positions are
built and verified in memory; the model and saved games are not changed.

The expected choices describe one proven winning line. A different move can
also be good. This check does not play the model’s choices, measure a win rate,
or decide whether to start training. It is not a holdout evaluation.
