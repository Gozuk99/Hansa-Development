# Export a completed game

Start a fresh Base, East, or Britannia game and choose **Export HTN…** after it
ends. This makes a review record, not a `.hansa` continuation save. The terminal
runner can also export supported games:

```console
python run_headless_game.py --map 1 --players 3 --seed 124 --export-htn game.htn
python tools/import_htn.py game.htn
```

Before saving, the exporter replays the HTN and checks the public board after
every item, then verifies the official scores and winners. It never overwrites a
file.

- Standard bonus markers record the actual moves, office choices, and upgrades.
  East and Britannia permanent markers record the exact city or posts chosen.
- Ordinary moves can include rotations when the HTN swaps are legal. Supported
  displacement replies preserve optional pieces and one-at-a-time board pickups.
- Emperor’s Favour records the initial public tile display, the two markers
  paid for each purchase, and the chosen Income replies. In a new game, paying
  for a tile ends the buyer’s turn immediately. Use `--emperors-favour` to enable
  the module in the terminal.

The exporter stops rather than guess when the draft cannot express the recorded
choice. Examples include a paid Move that puts a piece back without moving it,
zero-piece Move Three, consecutive board pickups before either placement, and a
Favour response that the local game never offered. It does not export unfinished
games, Mission Cards, promo markers, randomized starting marker locations, or
future hidden draws. For ordinary Moves that mix pickups and placements, the
exporter also refuses moves where any starting post is reused as a destination.

A resumed game can be exported once finished if its save contains a verified
move history. Older saves without that history can still be played, but cannot
be exported. Exact indexed histories preserve their original turn, Britannia,
and Favour timing rules. Portable HTN imports use current Britannia and Favour
rules and the recorded turn order. No new notation syntax is required.

# Import a game for analysis

The desktop importer and the normal CLI mode replay standard bonus markers.
For the narrow, read-only Promo CLI option, see **Experimental Promo replay**
below. This does not affect normal gameplay.

Run from the project root with the project Python environment. Use **HTN text**
with the initial setup and moves so far, not a screenshot or a site's prose log.
The importer builds a separate game in memory. It does not contact a server,
save a game, train, or play a suggestion.

```powershell
python tools/import_htn.py game.htn --top 5
Get-Clipboard -Raw | python tools/import_htn.py - --top 5
python tools/import_htn.py game.htn --through-turn 5 --top 3
```

Try copying just this example to the clipboard:

```text
[Spec "0.1.0-draft"]
[Board "HT-BASE-3"]
[BoardVersion "1"]
[Players "3"]
[Modules "-"]
[StartSeat "3"]
[Markers "BRE-OSN=EXg GOS-HIL=M3g LUN-PER=APg"]

1. 3: Pt GOT-QUE.1 Pm GOT-QUE.2
2. 1: I1t
3. 2: I1t
4. 3: M GOT-QUE.1<>GOT-QUE.2
```

This leaves seat 3 with one action. The output uses HTN seats and post
addresses. A response can belong to someone other than the turn owner.
`--top` ranks **next legal interactions**, not whole turns or win probabilities.
It uses the local `hansa_nn_model.pth`; only use `--model` with a trusted checkpoint.
Omit `--top` for replay alone. A finished game shows local scores and winners.

## Graphical review

Run `python hansa_game.py`, select **Import HTN**, paste the example above
or open a file, then choose **Review board**. Leave the turn blank for the
latest position, or enter a turn number (0 for setup). For mission games use
**Mission IDs JSON** to select the same mapping as the CLI.

Opening an app recording from `played_games` uses its verified stored rules.
Paste, edit, or open a portable copy to review under normal importer rules.

- Left / Right: step by recorded turn. Home / End: setup / latest.
- `[` / `]`: step through the selected turn's recorded HTN items, including
  grouped responses. Item 0 shows the board at the start of that turn.
- Click a suggestion or use Up / Down to highlight its post or route.
  A choice like Income has no location. Nothing is played.
- The white outline and **TO ACT** identify who makes the next choice,
  including out-of-turn responses. The colors are local; seat numbers
  come from the record. Finished games show final scores instead of suggestions.
- Escape or **Menu** returns to the launcher. To refresh a live record,
  import the updated text again.

## Scope

- Targets Leo Balan's [HTN draft](https://github.com/leobalan/hansa-teutonica-notation/blob/1a363d4c96b7509e2c3892c39f75012f3e04745b/SPEC.md)
  (0.1.0-draft, board version 1, HTBB-1). The normal importer supports
  standard starts on Base, East, and Britannia for 3–5 players. It does not
  accept Promo markers or HTN-POS snapshots.
- Mission games need `--missions cards.json`: a JSON object mapping each dealt
  ID to its three city names using the spellings in `map_data/map1.py`. The
  draft doesn't establish which card is M1, M2, etc. Don't use shuffled deck order.
- To inspect a single Base-game record with unknown or missing Mission Card
  assignments, run `python tools/import_htn.py game.htn --board-only`. This
  replays the public moves and lists occupied office cities, but cannot verify
  mission points, final scores, or winners. It does not suggest moves or write
  a save. A confirmed mapping is still required for ordinary replay.
- Stop at a complete item, including immediately after a displacement awaiting
  its response. A following turn header confirms an early voluntary end.
  `--through-turn 0` means setup. The whole file must parse, but replay only
  consumes choices and replacement draws through the requested turn. The
  remaining hidden draw order is unknown; this isn't a continuation save.
- Moves are translated into pickup-first interactions preserving piece identity.
  Partial Income in replays uses the validated exact stock transfer, without
  changing the AI's fixed Income indices. Live desktop choices take full Income.
  Desktop saves and learning
  archives with a partial choice preserve its exact trader and merchant counts.
  Those choices are replayed for context, but are not turned into AI-action labels. When the record and local rules disagree, inspect the reported
  choice; don't assume either engine is necessarily correct. This is not a
  conformance validator or an independent verification of final scores.

Use `python tools/import_htn.py path/to/folder` to check the `.htn` files
directly in that folder. It does not scan subfolders. A blocked file gives the
check a nonzero exit status; a valid in-progress replay does not. The upstream
notation checkout isn't needed for normal use.

## Experimental Promo replay

For a single file using the pinned Leo #33 proposal, run:

```console
python tools/import_htn.py game.htn --experimental-profile leo-33@9993af87d43a530469b28a2f39c19f328e258eab
```

This option reads three-player Base records with [Leo's pinned promo proposal](https://github.com/Gozuk99/hansa-teutonica-notation/tree/9993af87d43a530469b28a2f39c19f328e258eab),
without Mission Cards or Emperor's Favour. Supply the original setup and full
move history, including required draws, or a supported clean start-of-turn
HTN-POS with empty map and office spaces, unchanged upgrades, no scores and no
pending choices. The importer does not reconstruct the hidden marker order,
guess missing payments, or extrapolate unsupported transfer cases (e.g.
Tribute from another route or empty stock, or exchanging identical types).
This CLI-only inspection mode cannot export, suggest live moves or serve as a
normal save or training input.

The pinned upstream fixtures `test/scenarios/promo-mixed.htn` and
`test/scenarios/promo-resume.htn` are in-progress records, not completed-game
or winner tests. Their upload license accompanies the fixtures.

### Game Analysis

Choose **Game Analysis** from the New Game menu and select a local HTN folder.
A Standard folder scan allows up to 30 HTN files; choose Extended to allow up
to 120. An ordinary folder reads only its own HTN files. To analyze the app's
saved games together, choose `played_games` and confirm the scan size. Only the
known map and player-count folders are scanned, not deeper subfolders. App archives
use their paired JSON files to verify the recording and replay rules.
Cancel waits for the current replay and does not show partial results.

Folder analysis starts with **Displacements**. Choose **Single recording**
instead to open one original HTN directly at **Final cities by player**,
without choosing a scan size. Both views are read-only.

**Actions by player** shows each seat's Income, Move, ordinary placements,
route claims, upgrades, paid actions, turns taken and displacements initiated
and received. One matching game gives
event counts; multiple give per-game averages over verified facts. Income and
Move count paid actions only, not bonus-marker effects or individual pickups.
A claim can also earn an upgrade; response placements do not add displacements.
Unverified counts are shown as n/a. Choose **Route claims** to show
which routes were completed instead. Each ring shows that route's share of
all selected events on the displayed map and player count, not the chance of
the event in a particular game. **Route piece arrivals** includes actual
post entries in the verified replay: placements, displacements, Move, marker
moves and forced response placements. It counts arrivals, not pickups or route
claims, and counts the replayed net relocations rather than textual swap legs.
The share is over all arrivals in matching games with verified route facts;
unavailable records are reported separately. **Winner city control** shows how often an
official winner controlled each city at the end, out of all matching games.
If the game has co-winners, either winner can count, once per city per game.
**Winner office ownership** highlights each city where any official winner
owned at least one office at game end, whether or not the winner controlled
that city. The share uses matching games with verified office facts; unavailable
records are reported separately. Multiple offices or co-winners in the same
city count once per game. This includes additional and green-city offices.
**Winner first route action** counts the first ordinary placement or displacement
by each official winner, once per winner. Co-winners count separately; seats
without a recorded ordinary placement/displacement do not contribute. Rings show
the share of these first actions, not win probabilities or the effect of choosing
a route. Forced responses and other board interactions are not counted in this view.
**First upgrades** shows a table instead of a route heat map. It counts each seat's
first completed ability upgrade, including marker-granted upgrades, across the
matching games on the displayed map and player count. Each seat contributes
once, including non-winners. **No upgrade** means a verified seat never advanced
an ability; **Unknown** means the upgrade facts are unavailable or their first
order is ambiguous. Shares use all matching seats as the denominator, not just
those who upgraded. **Upgrade progression** shows the number and average numbered turn in the game
(counting all seats) for every completed ability track step, and the corresponding counts and
averages for official winners. A Keys step counts even if its displayed multiplier
stays the same. Multiple upgrades at one item boundary share the recorded turn;
no order is inferred. Games with no upgrades contribute zero and unavailable
facts are reported separately. The lower table shows each player's completed
track steps for all five abilities, including free and automatic upgrades.

**Board and moves by player** separates offices established from taking or
regaining control of cities, and displays final offices and controlled cities.
Paid and bonus Moves count distinct pieces whose final post changed, not
pickups or returns to the starting post. Game-end triggers are verified from
the claim that started the end, not inferred from the last turn; n/a means
unverified.
**Final scores by player** separates final victory points by scoring category,
with largest network size, Keys multiplier and final ability tracks. For multiple
games, track levels are averaged rather than colors or capacities. Score details
come from the verified replay's own rules, including historical scoring.
**Winners vs other players** compares averages per player-game, counting all
official co-winners. Each average shows how many verified player-games
contributed; unknown values and games with unverified winners are excluded.
Game Analysis describes the recorded games; it does not establish what causes wins.
One contributing game is flagged as a descriptive sample, not a trend.
**Final cities by player** lists each seat’s office cities (with counts for
multiple offices) and controlled cities when one recording matches. For several
games, use **Board and moves by player** for counts and averages.
Choose a map analysis layer to return to the map.
**Tile acquisition** shows each Favour tile's offered-game count, bought-game
count, and buy percentage among games where it was offered. First counts games
where the tile was bought first; Winners counts purchases by any official winner,
including co-winners. Games with no purchase are included when the tile was
available. An unoffered tile has no buy percentage, and unavailable tile facts
are reported separately. With one matching game, purchase order is shown as recorded. With
multiple games, the lower table shows each player’s average number of tiles bought
over verified games.
**Marker acquisition** counts ordinary bonus markers actually received,
by marker type, and the subset acquired by official winners (including
co-winners). Games without acquisitions contribute zero; unavailable facts
are reported separately. Replacement draws, permanent route effects, and
unsupported Promo profiles do not count as acquisitions. The lower
table shows ordinary markers claimed, used for effects, unused at finish, and
paid for tiles by player. Tile payments are not counted as effects. One matching
game gives counts; multiple give averages over verified facts. Unverified counts
show n/a.
**Extra VP claims** shows how many matching games had each of the four
special prestige boxes (7, 8, 9 or 11 VP) claimed, and how many claims were
made by official winners. Claims come from verified HTN route rewards and
must match the final box owners. Ordinary route points and office or city
control points are not prestige claims. Verified games with no prestige claim
count as zero; unavailable facts are reported separately.
The footer also shows the average final score per player for the displayed
board and all active filters. Switching layers or changing filters does
not rescan the folder.
Portable copies with matching moves and headers count once. A verified app
recording takes precedence over a matching portable copy; distinct verified
rules modes are kept separate.
The tiles filter means the Emperor's Favour module was enabled, not that a
player bought a tile.

**Game source** uses verified app recordings' controller settings. **Human only**
means all seats were set to Human. **Mixed** means some seats were set to Human
and others to AI. Portable HTN and recordings with conflicting controller
settings appear under **Unknown**.
Starting marker filters select the recorded type and route on the three canonical
starter locations. Randomized starter locations are not supported here. A
starting tile filter means a tile was offered at setup; a purchased tile filter
means the completed record shows an actual purchase. **None bought** counts
Favour-enabled games with no recorded purchase, not games with Favour disabled
or unavailable setup facts.
Mission Card and experimental promo replays are not counted in this view.
**Ask about games** remains a separate feature that accepts the same canonical
`played_games` root or an ordinary folder. Game Analysis opens no model or external service.
