# Two-action winning witness (#71 pilot)

`training.near_term_win.generate_near_term_win(seed, capacity=4, player_count=3)`
builds one standalone Base-map position for three to five players tied at 19
points. Three players remains the default. It uses the
balanced generator, ordinary stock and movement setup, and a bounded seeded
search. The input seed is reproducible; some seeds or capacity choices can
exhaust the search and report `StateGenerationError`. A short known fixture is
`generate_near_term_win(14_000_042, max_attempts=2)`.

The result includes a valid pre-Move game, the target route slot, and a list of
action-codec indices that prove a legal win. The proof applies the normal Move
and Claim interactions on a copy. It rejects a position unless the actor wins
outright on the 20-point trigger after exactly two paid actions, and the starting
position offers Income as an alternative. In the known fixture the Move uses two
pieces even though capacity is four. The fixture game can be saved with
`game.persistence.save_game`; it is not mutated while checking the proof.

The proof is a generator acceptance check, **not a training label, reward, or
requirement to follow the same route**. This pilot does not modify the trainer,
existing curriculum, fixed evaluation suites, or any model. It does not claim
other maps, other end triggers, a shortest possible win, or exhaustive coverage.
Leave it outside live training until movement readiness has been checked against
the latest trusted checkpoint.

The table lists proven fixtures, not generator success rates. Each succeeds with
`max_attempts=1`; the acceptance tests replay the proof through the normal engine.

| Seed | Players | Move capacity | Pieces moved | Route slot | Acting seat |
|---:|---:|---:|---:|---:|---:|
| 56 | 3 | 2 | 2 | 6 | 1 |
| 11 | 3 | 3 | 3 | 8 | 1 |
| 17 | 4 | 4 | 2 | 27 | 3 |
| 20 | 5 | 4 | 3 | 33 | 3 |

Move5 remains allowed by the search but has no verified fixture here.
