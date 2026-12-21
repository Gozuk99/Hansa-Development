# Close-call capture and review

Capture difficult late-game decisions only from completed, imported games
you know were played entirely by humans. The importer proves a legal replay,
not who played it: `--trusted-human-htn` is your explicit human-source
attestation. Known local mixed/AI desktop archives are rejected. Training and
evaluation games and unverified native snapshots cannot create new close calls.

From the repository root:

```powershell
python tools/capture_close_calls.py --trusted-human-htn "PATH_TO_HUMAN_GAME.htn" --trusted-mature-model "PATH_TO_MODEL.pth" --engine-revision YOUR_FULL_GIT_SHA --max-q-gap 2
```

Repeat `--trusted-human-htn` to choose multiple files. The full HTN replay must
finish legally before any model is opened or any position saved. Standard
games and Emperor's Favour are supported; Mission Cards require the confirmed
ID-to-city mapping via `--missions PATH`. Missing mappings and unsupported
notation/profiles are rejected rather than guessed.

The collector considers normal-action positions just before a real recorded
human item, using the map's score, city and marker end-condition counters.
`--score-gap`, `--city-gap` and `--markers-remaining` configure eligibility.
The latest `--max-inputs` eligible positions per game are considered, up to
`--max-archives` games; at most `--max-states` new close calls are saved,
smallest top-gap first. Ties prefer the later recorded item.

The mature model is explicitly chosen, evaluated without noise, and not
trained. `--top 2` compares best versus second-best distinct legal choices;
`--top 3` compares best versus third-best. Raw Q is a model return estimate,
not a probability. Threshold 2 is illustrative, not calibrated. Every legal
candidate and its raw score are saved, including aliases. `--min-best-q`
optionally sets a minimum best value. The human's actual item is recorded as
provenance, not a forced training label.

Verified positions are stored under
`training_data/generated/training/close_calls/mapN/Np/late-….hansa`. Each
contains the native reconstructed state, validation fingerprint, all candidate
scores, model and engine identifiers, source HTN SHA-256, turn, seat, item
number, line/column and recorded human item. No source file, model, manual
position or evaluation suite is modified. Exact repeats keep original
discovery metadata; retired copies stay retired and do not consume the cap.

Portable HTN does not record original RNG or deck order. The importer uses a
synthetic replay seed and reconstructs recorded draws. A captured position is
a valid reconstructed board, not an exact prediction of the original game's
unseen future. The original setup seed is unknown unless verified by local
indexed archive provenance; the reconstructed seed is recorded separately.
Standalone saved-position practice can use these verified starts; the
mixed curriculum's seed-based origin rules can reject multiple imported
positions. Do not claim imported positions prove fixed-suite disjointness on
their own. Check additional private holdout suites with `--held-out-suite PATH`.

## Existing capture reports

Older capture folders remain readable without creating new positions:

```powershell
python tools/capture_close_calls.py --show-capture "PATH_TO_STATE_FOLDER"
```

The viewer reads and validates the saved position and capture record, without
loading a model or replaying the source. Existing evaluation-archive listing
commands remain diagnostic and read-only; they cannot save new close calls.
Manual saved positions stay a separate workflow. For previewing or retiring
AI-found close-call positions, see [Collect and retire close calls](../training/README.md#collect-and-retire-close-calls).
