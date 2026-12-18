# Two-action winning witness (#71 pilot)

`training.near_term_win.generate_near_term_win(seed, capacity=4, player_count=3)`
builds one standalone Base-map position for three to five players. In the
default score mode, they start tied at 19 points. Three players remains the default. It uses the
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
other maps, a shortest possible win, or exhaustive coverage.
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

For the bonus-marker ending, pass
`ending_condition=EndingCondition.NEAR_BONUS_MARKERS`. The supply pile is empty,
but three collectible markers remain on routes. This form accepts only positions
where the actor is tied or behind on projected final points and cannot immediately
claim a marked route. The proof requires a real win in two paid actions with no
player reaching 20 and no completed-city ending. Seed 10, three players, Move4 and
`max_attempts=1` proves a three-piece Move then Claim from one projected point behind.
Removing that route’s marker prevents the ending even if the same Move and Claim
are made. This witness remains separate from both training and the fixed evaluation
and holdout suites.

For the full-city ending, pass
`ending_condition=EndingCondition.NEAR_COMPLETED_CITIES`. With seed 8, three
players, Move4, and `max_attempts=1`, seat 3 starts tied for the projected lead
at 27 points. Move three squares onto Minden–Paderborn, then claim the last
office in Minden. The tenth full city ends the game and seat 3 wins 29–26–25.
Taking only points on the same route does not end the game. No player reaches
20 on the board and the bonus-marker pile is not the trigger. This is a
development practice position, not part of training or a holdout evaluation.

## Review a saved game

Run this from the project folder with a trusted evaluation replay:

```sh
python tools/report_endgame_conversion.py PATH_TO_TRUSTED_GAME.json.gz
```

The report says whether the starting player won outright on that turn within
two paid actions. It counts from the saved position, not from the beginning of
the turn. If the turn changed, the paid-action count is unavailable. An
unfinished game never counts as a win. This reads an existing replay without
loading a model, training, or starting another game.

To check how a model ranks pickups versus placements, see the
[move readiness check](MOVE_READINESS_CHECK.md).

To review all archived games from one batch:

```sh
python tools/report_endgame_conversion.py --batch PATH_TO_ARCHIVE/batch-7
```

The batch report keeps outright conversions, completed games that did not
convert, and unfinished games separate. Its rate is conversions divided by
completed archived games. If none completed, there is no rate. The report does
not count games for which no replay was saved, or establish that every starting
position offered a two-action win.
