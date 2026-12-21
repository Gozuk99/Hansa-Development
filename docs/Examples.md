# Examples

For developers and coding agents. Prefer correct, readable Hansa code over
speculation, duplication or unnecessary abstractions.

## Think before coding

- Identify the intended behavior, scope and constraints. Check the current
  engine, tests and documentation before guessing. Ask when an unresolved
  choice would materially change the result; otherwise state the assumption
  and proceed.
- Example: "Make training faster" is not permission to change hardware or the
  model. Measure the actual slow simulation stage, change only that stage, and
  compare identical games and outcomes. Report component speedups separately
  from overall training throughput.

## Simplicity first

- Reuse the existing owner of game rules, legal actions, state and model
  inference. Do not create a second implementation for the desktop when the
  engine already handles it.
- Example: shared route legality belongs in one engine function, not separate
  masking, drawing and simulation formulas. Keep the drawing layer a view.
- Introduce a new class or abstraction only if it solves a real need. Avoid
  speculative features/configuration, excessive comments, or generic machinery
  for a single call. Keep imports clear and prefer a straightforward function.
  Add complexity only when an actual requirement needs it.

## Focus changes

- Match project style; avoid unrelated formatting or behavior changes. Remove
  imports, helpers and files made obsolete by a change. Remove pre-existing
  dead code when the task specifically calls for it and its absence is verified.
- Example: changing a bonus marker should not modify unrelated route rendering.
  Preserve older replay and save compatibility unless an intentional schema
  change is explicitly required. Never change the official rules documents.

## Verify results

- Define an observable result: reproduce bugs with focused tests, implement the
  fix, then run regression tests. Break multi-step changes into independently
  verifiable steps. For refactors verify exact behavior before and
  after; for optimizations benchmark the same workload with matching outputs.
- Example: if a route claim can fail to advance, test the legal mask, action
  application, points, supply, ownership and next phase together. Include
  relevant map/player-count variants rather than duplicating the same test.
- Optimize or remove tests only if their unique coverage is preserved. Keep
  full-game completion checks distinct from focused rule checks.
- Group related changes in one clear PR with a meaningful title, exact results,
  and no unsupported claims. Only merge after the required checks pass.

The original examples apply the same lessons outside Hansa: before a data export,
check scope, privacy, destination, format and volume; distinguish latency,
throughput and perceived speed before optimizing search. A discount calculation
does not need a strategy class; preference storage does not need unrequested
migrations or event systems. An empty-email validator fix or upload log should
not rewrite unrelated code. Diagnose authentication by a reproducible failure;
implement rate limits with separately verified steps; test duplicate-score
sorting with a reproducible tie-order assertion before changing tie handling.

See the [documentation map](README.md) for architecture and rule contracts.
