# Retire a resolved close-call practice position

Use two trusted, frozen playable models from different practice batches and
the paths to the specific AI-found `close_calls` positions. For example, to
preview with a required top-two score gap of 2 raw Q units:

```sh
python tools/retire_resolved_close_calls.py PATH_TO_POSITION.hansa --models EARLIER.pth LATER.pth --min-gap 2
```

The preview does not change files. Each model must prefer the same distinct
legal choice, and each raw Q gap must meet the chosen threshold. Raw Q is
not a probability. The tool reports agreement between the supplied models;
it does not prove they came from the same run or that training caused it.

Add `--apply` to move eligible positions under `retired/`. No position is
deleted. This does not change any model file, manual saves, archived
evaluation positions, or the separate review-only captures.
