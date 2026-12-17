# Local action history foundation

Python callers can opt in with `history = GameHistory.start(game)` from
`game.action_history`. Normal games and training do not start recording.
Both the manual and AI action entry points record accepted interactions in
the existing codec. Each decision identifies the turn owner, the actual
responding seat, and the phase before the action. One paid action may need
several of these decisions.

The recorder captures the attach position, every 15 completed player turns
since attachment, and the final position. Bonus-marker and displacement
responses do not count as turns. `history.restore(n)` returns a separate
position after the first `n` decisions, replaying from the closest snapshot.
This is board replay, not continuation of an AI controller or its RNG.

The recorder does not enter `.hansa` saves, and loading an ordinary game will
not attach one. Snapshot checksums verify the private snapshot bytes, not
semantic equivalence of arbitrary positions. This foundation has no portable
history file, viewer, or per-turn semantic hash yet.
