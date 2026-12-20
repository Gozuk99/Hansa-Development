# Drawing Architecture

The Pygame layer presents the game and passes player choices to the engine.
Ordinary actions must appear in `Game.get_legal_actions()` and use the central
768-entry codec. Live desktop play filters normal Income choices to full
Bank capacity or all available stock. The Malmö–Visby permanent bonus offers
square office placements only, plus a separate recorded skip control that is
not scored by the model. Replays can still apply older exact Income splits
through `Game.apply_exact_income()`.

## Responsibilities

- `drawing/new_game_menu.py` edits presentation-only setup state and creates one
  validated `GameConfiguration`.
- `drawing/scaled_display.py` owns the resizable physical window, fixed logical
  canvas, letterboxing, and physical-to-logical pointer translation.
- `drawing/action_ui.py` asks the central codec to decode indices, then translates
  structured actions and `TurnPhase` values into human-readable choices and
  prompts. It does not own action ranges or legality.
- `drawing/drawing_utils.py` renders maps, writing desks, markers, tiles, scores,
  and phase-specific buttons. A render pass returns `DrawLayout` hitboxes and
  does not store them on `Game`, `Player`, `Board`, or marker objects.
- `drawing/game_window.py` owns the frame loop, mouse controls, display
  shortcuts, AI turn scheduling, and submission of moves to the engine.

## Rules-Sensitive Presentation

- Mission cards appear only on the active human player's writing desk. A human
  viewer never sees an AI-controlled player's private card.
- The replacement bonus-marker supply displays its remaining count, not its
  shuffled face-down contents.
- Opponents' used bonus markers display only face-down counts. Their types become
  selectable only through legal choices while resolving the promotional
  Exchange Bonus Marker.
- End Turn is clickable only when the codec's End Turn control is legal.
- Income interactions `576–580` describe ordinary Income, Tribute income, or
  mandatory two-piece selection according to the current `TurnPhase`.
- Tile interactions `640–645` describe purchases or the optional Income Favour
  response. Tile payment reuses bonus-marker interactions `592–600` because the
  player is selecting physical markers they own.
- Replacement routes, office claims, upgrades, Special Prestige values,
  Additional Trading Posts, and bonus-marker workflows have descriptive labels.

## Interaction Conventions

- Route posts: left-click Trader; right-click Merchant.
- Controlled-route city: left-click office; right-click to complete the route
  without claiming an office.
- Drawn upgrade box: left-click the desired ability or Special Prestige value.
- When several controlled routes meet at one city, clicking toward a route
  selects that route.
- When an upgrade graphic contains several choices, such as Actions/Bank in
  Waren or the four Special Prestige values, each drawn choice is its own
  left-click target.
- If several completed routes can develop the same ability, click the side of
  the ability box nearest the route's other city. Each legal adjacent route is
  assigned a reachable section of the box.
- Use the mouse to play. The score panel is always visible: click a row or
  press a seat number to select the breakdown. The outlook bar stays visible
  on the left.

The numbered action encoding remains an engine/RL compatibility boundary. New UI
controls should use `action_label()`, the legal mask, and returned `DrawLayout`
hitboxes instead of duplicating action legality.
