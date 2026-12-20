# Two-action winning witness (#71 pilot)

`training.near_term_win.generate_near_term_win(seed, capacity=4, player_count=3)`
builds one standalone position for three to five players. It defaults to the
Base map; pass `map_num=2` for Eastern Hanseatic League or `map_num=3` for
Britannia. In score mode, players start tied at 19 points. Three players is the
default. The function uses the balanced generator, ordinary stock and movement
setup, and a bounded seeded search. The input seed is reproducible; some seeds or capacity choices can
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
a shortest possible win or exhaustive coverage.
Leave it outside live training until movement readiness has been checked against
the latest trusted checkpoint.

For an optional harder witness, pass `include_upgrade_distractor=True`.
The Python option itself does not save or select any files.

The generator stages one different ordinary route from the acting player's
existing stock. It must offer a real ability upgrade that spends one paid
action without ending the game. In marker or full-city examples, claiming
that route may award another player points; the trial proves that it still
does not end the game. Score-mode alternatives use uncontrolled endpoints.
The original two-action win is replayed again and must still give the same
official winner. Starting projected scores remain unchanged.

This option uses seeded route selection and may reject more seeds when no
suitable upgrade exists. It does not guarantee equal seat or route coverage,
and does not model every possible late-game board. The default witnesses,
normal curriculum, rewards and evaluation suites are unchanged.


### Save verified endgame examples for later review

From the repo root, explicitly save one proven endgame position into the
separate managed near-term win folder:

```powershell
python tools/generate_training_states.py --near-term-win-practice --map 1 --players 3 --scenario near_completed_cities --seed 8
```

This mode always includes the upgrade distractor. Choose an explicit map,
player count, seed and one of `near_score`, `near_bonus_markers`, or
`near_completed_cities`. Set `--count` to 1–5 to try successive requested
seeds with a bounded search. It verifies every start and rejects repeated
actual setup seeds or known evaluation origins before saving anything.
Pass `--held-out-suite PATH` for each extra private evaluation suite (the
directory containing its manifest). The command always checks the fixed suite.

The JSON report lists exact saved paths, requested and actual setup seeds,
and acting seats. Saves are under
`training_data/generated/training/near_term_wins/mapN/Np/end-….hansa`,
with embedded proof metadata for diagnostics. Exact repeats reuse the existing
managed save. No model is loaded or changed, no training starts, and no
files are added to the evaluation suite.

**These are engine-legal wins, not verified training-ready boards.** Current
training scaffolding can hide early placement until more pieces are picked
up, and older checkpoint settings can hide Move. The generator keeps valid
partial-capacity examples rather than forcing maximum movement. Check movement
readiness before any practice run. Existing Move→Claim and other practice
pools never select these new endgame examples automatically. When ready,
choose the exact saved paths explicitly; there is no pool option for them.

The table lists proven fixtures, not generator success rates. Each succeeds with
`max_attempts=1`; the acceptance tests replay the proof through the normal engine.

| Seed | Players | Move capacity | Pieces moved | Route slot | Acting seat |
|---:|---:|---:|---:|---:|---:|
| 56 | 3 | 2 | 2 | 6 | 1 |
| 11 | 3 | 3 | 3 | 8 | 1 |
| 17 | 4 | 4 | 2 | 27 | 3 |
| 20 | 5 | 4 | 3 | 33 | 3 |
| 5 | 3 | 5 | 3 | 14 | 2 |

All score-mode examples start tied at 19 board points, and their projected
final scores are within three points of each other. The Move5 example moves
three pieces with capacity for five.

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

The following examples use three players, Move4, and `max_attempts=1`:

| Map | Ending | Seed | Route |
|---|---|---:|---|
| Eastern Hanseatic League | Score | 20 | Kulm–Elbing |
| Eastern Hanseatic League | Bonus markers | 0 | Braunsberg–Allenstein |
| Eastern Hanseatic League | Full cities | 5 | Brandenburg–Berlin-Cölln |
| Britannia | Score | 2 | Conway–Montgomery (Wales) |
| Britannia | Bonus markers | 88 | Coventry–Nottingham |
| Britannia | Full cities | 30 | Coventry–Cardiff |

These are verified examples, not a guarantee for every seed.

### Positions the existing training rules allow

These score-finish starts also work with the default self-play Move filter
and scaffold. Use the given player count and Move capacity with
`max_attempts=1`:

| Map | Seed | Players | Move capacity |
|---|---:|---:|---:|
| Base | 11 | 3 | 3 |
| Eastern Hanseatic League | 8,000,098 | 4 | 4 |
| Britannia | 9,000,106 | 3 | 4 |

The trainer test supplies the known line to check that its normal move choices
allow it and its normal scoring credits only the winner. This is not evidence
that a model can find the line. Other examples above prove game legality only;
the training Move filter can hide the first pickup when stock is high.

For a separate practice run after movement is ready, save only the starting
board with `save_game(witness.game, path)` and pass those trusted starts to
`SelfPlayTrainer.train(starting_states, episodes=...)`. Do not pass the proof
actions to a training policy. This path is opt-in, does not add anything to the
regular curriculum or holdout, and rejects an unfinished game. A resumed
trainer requires its recorded training sources, so use an explicitly prepared
practice run rather than changing the source list of an existing run.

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

For a pinned synthetic endgame suite, see [the holdout preparation guide](rl/prepare-evaluation-holdout.md).
Pass its manifest and fingerprint with `--manifest` and `--suite-sha256`.
The locked batch includes a breakdown by the intended ending condition in
the manifest, not the actual trigger achieved in the replay. Older manifests
without this label are grouped as `unknown`. Each group has a completed-game
denominator, misses, conversions and unfinished games; its rate is absent
if any of its games are unfinished. The overall locked rate remains absent
if any game in the batch is unfinished. A different legal winning sequence
still qualifies for conversion.

The test suite also checks two cases around a close finish. A route claim can
give a rival a point and still win on the game’s tiebreak. A green-city follow-up
is free but must resolve before a game can be counted as finished.
