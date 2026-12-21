# New Game Configuration

`GameConfiguration` is the reusable boundary between the interface and game
initialization. The Pygame menu edits presentation-only `NewGameMenuState`, then
builds and validates one immutable configuration before any `Game` is created.

## Configuration Flow

1. `hansa_game.py` opens `NewGameMenu`.
2. The menu dynamically hides Mission Cards unless Map 1 is selected.
3. Every active player seat defaults to `Human`; each seat can independently
   select Easy, Medium, Hard, or Impossible ("Magnus").
4. Manual Emperor's Favour selection requires exactly one distinct tile per
   player. Random mode uses the seeded engine selection.
5. A custom bonus-marker supply remains off by default. Random mode creates a
   legal seeded standard/promo mix; manual mode selects all twelve exact marker
   copies from the complete standard-and-promo pool. The three fixed starting
   markers remain separate.
6. `GameConfiguration.create_game()` validates the complete selection, creates
   the engine, applies manual pools, and attaches controller metadata to each
   player.
7. `GameWindow` submits ordinary actions from the engine's legal-action mask.
   Right-clicking a controlled route's city scores the route, left-clicking
   claims an office, and left-clicking a drawn upgrade box selects that upgrade.
   The Malmö–Visby green-office skip is a separate recorded control.
   After all paid actions, usable free bonus markers remain available.
   Click **End Turn** to begin any owed replacements; the last replacement
   ends the turn. With no marker decision or replacements, the turn advances
   automatically.
8. **Load Saved Game** restores an exact validated `.hansa` game, including
   in-progress workflows and controller configuration. Older saved games
   retain their original turn and regional rules. Older finished Britannia
   games open as clearly labeled, read-only historical results rather than
   being silently rewritten to current scores.

Invalid configurations raise `ValueError` before game construction. This keeps
validation testable without opening a Pygame window and gives future maps or
optional modules one place to add their constraints.

## AI Difficulty

The default top-k thresholds are stored in `AI_DIFFICULTY_TOP_K`:

| Difficulty | Ranked legal choices in a new game |
| --- | ---: |
| Easy | 6 |
| Medium | 4 |
| Hard | 2 |
| Impossible ("Magnus") | 1 |

Equivalent legal clicks count as one choice, just as in training evaluation.
The model's average score for each group sets its rank. Easy, Medium and Hard
sample within the shortlist using the same inverse-square-root rank weights,
then choose a legal click in the selected group. Magnus still picks the
highest-scoring individual legal move, with no random draw. Desktop does not
apply training-only restrictions or epsilon exploration, but it filters ordinary
Income to full Bank capacity or all available stock and Malmö–Visby green-office
placements to squares only. The separate skip is not scored by the model.

An old save keeps the shortlist sizes it stored, including custom sizes. For
example, the old default Hard shortlist is still 5 in those saves; a new Hard
game starts with 2. Saved board state, random state and recorded replay actions
are unchanged, but future AI moves use this picker. Training behavior and
model weights do not change.
