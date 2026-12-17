# Future Strategy Analytics

Status: living design specification; documentation only

Intended use: after the current shared model is frozen
Non-goal: changing training, evaluation, game rules, rewards, action selection, or model behavior

## 1. Purpose

This document specifies a future analysis system for answering a question that win rate alone cannot answer:

> What strategy did the frozen Hansa neural network actually learn?

The intended system should reveal conditional preferences, spatial priorities, timing, interaction patterns, scoring plans, and multiplayer adaptations. It should support board heatmaps, ranked alternatives, conditional tables, complete-game studies, controlled probes, and counterfactual rollouts across the configurations represented by the engine.

This is not an analysis of the current checkpoint. Every strategy named below is a question or hypothesis to test, not a claim that the model exhibits that behavior.

The design has four governing principles:

1. Prefer a small number of rich, reusable records over hundreds of bespoke counters.
2. Collect strategy data in dedicated post-training runs whenever possible.
3. Distinguish what the model prefers from what happened and from what actually caused a better outcome.
4. Always condition frequencies on opportunity: an action cannot be interpreted without knowing whether it was legal and what alternatives were available.

## 2. Why most of this should wait until the model is frozen

Adding broad telemetry to active training would increase storage, code surface, runtime, and the chance of changing seeded behavior. It would also collect exploratory and scaffold-influenced behavior when the primary question is what the final network learned.

A frozen checkpoint permits analysis without contaminating learning:

- The same checkpoint can be queried repeatedly on matched states.
- Tier-1 decisions and raw Q values can be separated from epsilon and Top-K sampling.
- States can be cloned and varied one factor at a time.
- Rich logging can be enabled only in dedicated analysis runs.
- Full games can be replayed, inspected, or discarded without affecting training RNG or optimizer state.
- New derived metrics can be computed from durable event records instead of requiring another training run.

Massive training telemetry should therefore be explicitly avoided. The existing training CSV should not become the strategy database. A small aggregate that directly protects run health may still belong in training; a rich description of every strategic decision generally does not.

## 3. Repository vocabulary and strategic surface

Future tooling should use engine terminology and stable identifiers rather than labels inferred from rendered board text.

### 3.1 Core board and player concepts

- The engine supports Map 1 (Hanseatic League/base), Map 2 (Eastern Hanseatic League), and Map 3 (Britannia) with 3, 4, or 5 players. Map 1 and Britannia have player-count-specific 3-player versus 4–5-player geometry; the Eastern map uses one supported layout.
- A map contains `City`, `Route`, `Post`, `Office`, and `Upgrade` objects.
- Route posts can require a Trader (`square`) or Merchant (`circle`) and can belong to a Map 3 region.
- Offices have a printed piece shape and privilege color. The privilege progression is White, Orange, Pink, Black.
- The upgrade tracks are `keys`, `privilege`, `book`, `actions`, and `bank`. The code calls the income-capacity track **Bank**; analyses may display “Bank (Bags)” for readers familiar with the board-game label, but persisted data should use `bank`.
- The Book track governs normal Move capacity. Effective Move capacity can be lower than the nominal Book value when fewer pieces are legally movable.
- Seats are ordered player indices. Relative positions should be expressed cyclically as previous player, next player, second previous, and second next, with the meaning changing naturally in 3-, 4-, and 5-player games.

### 3.2 Actions and workflows

The encoded action space has schema version 2 and 768 action indices. Raw indices should be decoded before analysis. The structured action families are:

- `PostInteraction`
- `RouteInteraction`
- `IncomeInteraction`
- `BonusMarkerInteraction`
- `TileInteraction`
- `CityInteraction`
- `AbilityInteraction`
- `SupplyInteraction`
- `PlayerInteraction`
- `ControlInteraction`

Strategic analysis should normally operate on semantic actions or semantic families, not raw aliases. Important workflows include:

- placing a piece on an open post;
- displacing an opposing piece and resolving the displaced-piece workflow;
- Income;
- normal paid Move, including multi-piece pickup and placement;
- completing a route and choosing among an office, an upgrade, points, or special endpoint outcomes when legal;
- acquiring, selecting, using, exchanging, or replacing a bonus marker;
- buying or resolving an Emperor's Favour tile;
- permanent-bonus-marker workflows;
- Map 3 regional placement workflows;
- ending a turn and resolving immediate or pending game end.

Internal phases include `ACTIONS`, `DISPLACEMENT`, `MOVE_PIECES`, `BONUS_MARKER_CHOICE`, `BUY_TILE_PAYMENT`, `INCOME_FAVOUR_RESPONSE`, `TRIBUTE_INCOME_RESPONSE`, `PLACE_ADJACENT_ROUTE`, `PERMANENT_ROUTE_PIECE_SELECTION`, `REPLACE_BONUS_MARKERS`, `TURN_COMPLETE`, and `GAME_OVER`. Decision records must retain the phase because identical-looking actions can have different strategic meaning in different workflows.

### 3.3 Standard and promotional bonus markers

The encoded marker vocabulary includes:

- `SwapOffice`
- `Move3`
- `UpgradeAbility`
- `3Actions`
- `4Actions`
- `ExchangeBonusMarker`
- `Tribute4EstablishingTP`
- `BlockTradeRoute`
- `PlaceAdjacent` where the engine uses it as an additional-marker/payment workflow

Analysis must distinguish marker acquisition, inventory, use, replacement, and denial. It must also distinguish the value of a marker from the value of the route on which it happened to appear.

### 3.4 Permanent bonus markers and map-specific mechanics

Map 2 contains permanent routes for:

- `MoveAny2`
- `+1Priv`
- `ClaimGreenCity`
- `Place2TradesmenFromRoute`

Map 3 contains permanent routes for:

- `MoveAny2`
- `Place2ScotlandOrWales`

Map 3 also has Wales and, for 4–5 players, Scotland regional play, with Isle of Man participating in regional end-game scoring. These mechanics should not be folded into generic route claims because permissions, strategic incentives, and scoring differ.

### 3.5 Missions, tiles, and optional configuration

- Mission cards are supported only on Map 1. Each current card identifies three cities; scoring is one point per listed city occupied plus five points for controlling all three.
- Emperor's Favour is optional. Its current tile types are `DisplaceAnywhere`, `+1Action`, `+1IncomeIfOthersIncome`, `+1DisplacedPiece`, `+4PtsPerOwnedCity`, and `+7PtsPerCompletedAbility`.
- Promotional marker supply is optional and can be random or manually selected.
- Starting bonus-marker locations can be randomized.
- Emperor's Favour tile selection can be random or manual.
- Player controls expose Easy, Medium, Hard, and Magnus configurations, but model-strategy extraction should primarily use the frozen shared model under Tier-1 semantics rather than mixing difficulty sampling into preference claims.

### 3.6 Scoring and game end

The authoritative projected/final score breakdown currently contains:

- Initial Points (the in-game score accumulated before final scoring);
- Ability Points;
- Bonus Marker Points;
- Special Prestige Points;
- City Control Points;
- Largest Network Points;
- Britannia Region Points on Map 3;
- Mission City Points when Map 1 missions are enabled.

Initial Points must be decomposed by future event logging if analyses need to distinguish office claims, route points, east–west connection awards, or other in-game scoring events. The final breakdown alone cannot reconstruct those sources.

The implemented game-ending conditions are:

- bonus-marker pool exhaustion during a claim;
- any player reaching at least 20 in-game points;
- the map's maximum number of full cities being reached.

Tie-breaking uses final score, then the least-developed Actions track, then Largest Network Points. Analysis of deliberate game ending must use projected final scores and tie-break state, not only the visible in-game score.

## 4. Analysis methods and evidence classes

Every report should label its evidence source. Multiple methods may answer the same question at different confidence levels.

### 4.1 Frozen-model probing

Construct valid states, obtain the original legal mask, collapse semantic aliases, and query Q values or Tier-1 rankings. Vary one factor while holding the rest constant. This is best for conditional preference and sensitivity, but Q differences are not automatically calibrated outcome differences.

Examples:

- Actions versus Book when both upgrades are legal;
- office A versus office B after the same route completion;
- place versus displace on matched routes;
- use a marker now versus retain it;
- end the game versus take a non-ending action.

### 4.2 Post-training evaluation games

Run many games from the frozen checkpoint with analysis-only recording. Use balanced maps, player counts, seats, configurations, and seeds. This is best for natural frequency, strategy mixtures, score composition, and long-run interactions.

### 4.3 Replay and trajectory analysis

Preserve complete action/event sequences and derive behavior afterward. This is essential for sequences such as Move → Claim, displacement recovery, previous-player interference, and plan pivots. A raw action trace is useful only if accompanied by every setup/configuration field required to reconstruct the game.

### 4.4 State snapshots

Capture exact states at periodic or triggered decisions. Snapshots support later Q inspection, new derived features, visualization, and counterfactual branching. Trigger examples include first upgrade opportunity, route completion, displacement, marker use, an available end-game trigger, and a change in projected leader.

### 4.5 Simple aggregate telemetry

Use only when a compact count or sum is sufficient and the opportunity denominator is also available. Final placement counts, score totals, and marker inventories are plausible aggregates. Strategic claims about choices usually require richer records.

### 4.6 Counterfactual analysis

Clone a valid state, choose alternate legal semantic actions, and compare downstream outcomes under common random numbers and a declared rollout policy. This is the strongest available approach for estimating causal strategic value, though it still depends on rollout assumptions and variance.

### 4.7 Availability labels

The catalog uses these exact labels:

- `Already derivable from current data`
- `Derivable from frozen-model probing`
- `Requires richer post-training evaluation logging`
- `Requires state snapshots`
- `Requires full event/trajectory capture`
- `Requires new engine exposure but not gameplay changes`
- `Unknown / investigate later`

“Current data” means information currently persisted in ordinary outputs, not merely an object that exists transiently in memory.

## 5. Model preference is not observed behavior

Four layers must remain separate in schemas, reports, and language:

| Layer | Question answered | Typical evidence | Main limitation |
|---|---|---|---|
| Observed behavior | What happened in played games? | evaluation events and trajectories | confounded by legality, opponents, state distribution, and action sampling |
| Conditional preference | What is chosen when named alternatives are simultaneously available? | opportunity-conditioned evaluation or probes | sensitive to how comparison states are selected |
| Q preference | How does the network rank legal semantic alternatives? | frozen-model Q probes | Q gaps are not guaranteed causal or globally calibrated |
| Counterfactual outcome | What happens after choosing A rather than B? | matched rollouts from cloned states | rollout-policy and stochastic variance remain |

The dashboard must never translate “chosen most often” into “valued most” without an opportunity denominator. For example, “Actions was selected in 40% of upgrade claims” is weaker than “when Actions and Book were both legal in matched contexts, Actions ranked above Book in 68% of states.”

## 6. Tier choice and policy semantics

Primary strategy extraction should use:

- one frozen shared-model checkpoint;
- Tier-1/strongest action-selection semantics;
- zero epsilon;
- evaluation behavior with no training-only scaffold;
- raw Q and semantic-family rankings when comparing alternatives.

Tiers 2–5 remain valid subjects for a separate robustness or difficulty analysis. Their Top-K/sampling behavior must not be described as the network's strongest preference. Policy-head probabilities, Q rankings, selected actions, and stochastic exploration should be stored as distinct fields.

## 7. Question catalog

Each category below lists questions, preferred evidence, useful outputs, and the minimum likely availability class. The lists are deliberately broad; future work should select a hypothesis before collecting data rather than logging everything indiscriminately.

### 7.1 Opening and early-game priorities

Questions:

- Which track—Actions, Book, Privilege, Bank, or Keys—does the model seek first, and second?
- How does first-upgrade preference change by map, player count, seat, mission, tiles, marker supply, and opponents' first upgrades?
- How many paid actions or turns elapse before the first upgrade, first office, first displacement, and first bonus marker?
- Which cities, individual offices, and routes receive the earliest investment?
- Which routes are occupied early but deliberately left unclaimed?
- Which open areas are ignored despite being immediately available?
- Which placements have high Q without immediate points, an upgrade, or a marker?
- Does the model prefer flexible central presence, endpoint progress, marker routes, upgrade routes, mission cities, or east–west connectivity?
- Does first seat initiate contests that later seats avoid, or do later seats exploit revealed commitments?
- How does the opening change when an opponent takes the intended upgrade or office first?
- Are there recurring 2–5 paid-action opening sequences rather than isolated choices?
- Does early Income timing depend on starting resources, expected displacement cost, or desired piece shape?

Preferred evidence: frozen-model probes plus balanced full-game trajectories.

Outputs: city/route/post heatmaps, upgrade matrices, opening sequence trees, seat-conditioned transition tables, Map × player-count small multiples.
Availability: `Requires richer post-training evaluation logging`; controlled comparisons are `Derivable from frozen-model probing`.

### 7.2 Upgrade strategy

Questions:

- What is the conditional value and selection rate of each upgrade track?
- How do first and later steps differ? Where do returns appear to diminish?
- At what score, turn, resource level, or phase does each upgrade stop being attractive?
- Does the model finish tracks for Ability Points or stop after the tactically useful levels?
- What is the marginal value of Book at each effective Move capacity?
- What is the marginal value of Actions given the tie-break preference for a less-developed Actions track among tied final scores?
- When is greater Bank capacity valuable, and when is Income frequency more important?
- How much does Privilege unlock otherwise-desirable offices?
- How does Keys value depend on current connected offices and projected network size?
- Which track pairs or sequences are complements: Actions→Book, Privilege→office expansion, Keys→network, or others discovered from data?
- Do opponents' upgrades produce races, imitation, avoidance, or defensive upgrades?
- Which final upgrade profiles characterize each finishing place, map, and player count?
- Which profiles correlate with score composition, game duration, or early game ending?
- Is an upgrade pursued to deny an opponent rather than for direct benefit?

Correlation outputs must be separated from matched probes. Winning profiles are descriptive, not proof that copying them improves outcomes.

Preferred evidence: probes for marginal preference, events for timing, final records for profiles, counterfactual rollouts for causal value.

Outputs: level-by-level value curves, conditional preference matrices, upgrade paths/Sankey diagrams, winner-versus-field distributions.
Availability: `Derivable from frozen-model probing` and `Requires richer post-training evaluation logging`.

### 7.3 City and office strategy

Questions:

- Which cities and individual office slots are most desirable overall and by phase?
- How do office shape, privilege color, points, occupancy, and slot position affect desirability?
- Which offices are repeatedly inaccessible because the player's Privilege is insufficient?
- Which cities matter because of upgrades, special prestige, mission membership, regional scoring, or network articulation?
- Which offices are disproportionately owned by winners, second-place players, and last-place players?
- Which cities are contested, conceded, defended, or used as stepping stones?
- Which offices justify displacement, and which are poor displacement targets after accounting for compensation and recovery placement?
- Which office claims are primarily denial plays?
- Does adjacent ownership increase or reduce the value of another office in the same city?
- When does city control matter more than adding a new network node?
- Which cities have high Q despite low immediate points?
- Which privilege-restricted offices cause the model to upgrade Privilege in advance?
- How do Map 2 green-city opportunities and Map 3 regional cities alter normal office value?
- How do `PlaceAdjacent` effects alter office and route value?

Preferred evidence: event logs with opportunity sets, board snapshots, and state-conditioned probes.

Outputs: city and office heatmaps, office-slot glyphs, control-transition timelines, privilege-conditioned tables.
Availability: `Requires richer post-training evaluation logging`; exact contextual analysis `Requires state snapshots`; preference is `Derivable from frozen-model probing`.

### 7.4 Route strategy

Route value must be decomposed rather than represented by one popularity count:

- immediate scoring value;
- upgrade or office endpoint value;
- offensive expansion value;
- defensive denial value;
- blocking value;
- network connectivity value;
- marker acquisition value;
- displacement/bait value;
- mission or east–west progress;
- regional/permanent-marker value.

Questions:

- Which routes are most valuable to claim, occupy without claiming, complete quickly, delay, or leave open?
- Which routes most often provide offices, upgrades, points, or bonus markers?
- Which routes are frequently contested, blocked, displaced on, or abandoned?
- Which routes are network bridges or connect high-value city clusters?
- Which routes change value most across maps, 3/4/5 players, missions, marker locations, and tiles?
- Which routes appear attractive from immediate reward but have poor downstream outcomes?
- Which routes consume many paid actions for little score or board improvement?
- Which routes are worth filling because an opponent is likely to complete them?
- Which occupied routes are held as threats, and for how long before claim?
- When does the model complete a route now versus preserve flexibility and claim later?
- Does the model use Move to consolidate scattered pieces into a claimable route, especially Move → Claim in the same turn?
- Which routes generate productive multi-piece Move opportunities?
- Which routes are valuable because being displaced produces favorable replacement placement?
- Which marker routes are valuable because of location even when the marker type is held constant?
- How do permanent marker routes on Maps 2 and 3 compare with ordinary routes?
- How does route length and required-circle structure affect contesting and displacement?
- What changes when a route borders offices already owned by the actor or opponents?
- Which route claims accelerate or prevent an east–west connection?

Preferred evidence: full event trajectories plus triggered snapshots and controlled probes.

Outputs: layered route heatmaps, route-state timelines, route-purpose classifications, origin/destination flow diagrams.
Availability: `Requires full event/trajectory capture`; conditional value `Derivable from frozen-model probing`.

### 7.5 Bonus-marker strategy

#### Standard and promotional markers

- How many markers are acquired, used, retained, exchanged, or wasted by each placement?
- What are winner/loser distributions for 0, 1, 2, 3, 4, and 5+ acquired markers?
- Which marker types are sought, avoided, denied, used immediately, or held?
- What is the delay in turns and paid actions from acquisition to use?
- What board states trigger `SwapOffice`, `Move3`, `UpgradeAbility`, `3Actions`, `4Actions`, `ExchangeBonusMarker`, `Tribute4EstablishingTP`, `BlockTradeRoute`, or `PlaceAdjacent`?
- Does a marker's value change by phase, map, player count, score position, upgrade profile, or current action count?
- Which acquired markers remain unused at game end?
- Which uses create indirect value not captured by immediate points?
- Is the model pursuing a known marker type, a marker route, or simply a route that is already valuable?
- Which markers are denied to a specific opponent, and at what opportunity cost?
- How does randomized starting-marker location alter spatial priorities?
- How does a promotional supply alter standard marker timing and end-game-pool pressure?

#### Permanent markers

- How frequently and under what context does the model pursue each Map 2 and Map 3 permanent route?
- What is the effective value of `MoveAny2`, `+1Priv`, `ClaimGreenCity`, `Place2TradesmenFromRoute`, and `Place2ScotlandOrWales`?
- Does permanent access alter nearby route/office heatmaps before the effect is used?
- Is a permanent-marker route repeatedly claimed or strategically controlled by one player?
- Which permanent effects enable scoring or denial on the immediately following action?

Preferred evidence: event logs containing route, marker identity, inventory transitions, and use context; matched probes for timing.

Outputs: acquisition/use survival curves, marker-conditioned route maps, inventory timelines, denial matrices.
Availability: `Requires richer post-training evaluation logging`; permanent sequences may `Require full event/trajectory capture`.

### 7.6 Mission strategy

Map 1 missions should be analyzed by exact three-city card and by structural features such as spread, route overlap, and overlap with upgrades or east–west paths.

- How much does each mission shift city, office, route, upgrade, and defensive priorities relative to a matched no-mission state?
- Does the model pursue the full control bonus, collect partial occupancy, or abandon the card?
- When does pursuit begin, intensify, or stop?
- What is completion and partial-completion rate by seat and player count?
- How many paid actions and foregone alternatives does pursuit cost?
- Which missions naturally align with high-value plans and which force a visible detour?
- Which opponents detectably block mission cities, even though their private observation must not reveal the card?
- Does mission pursuit increase predictability or displacement exposure?
- Which mission cities remain valuable after full completion or after completion becomes impossible?
- How much of mission value is direct Mission City Points versus office/network/control value?

Preferred evidence: matched mission/no-mission probes and private mission metadata in post-game analysis records.

Outputs: mission-delta heatmaps, per-card completion curves, opportunity-cost tables.
Availability: `Derivable from frozen-model probing` and `Requires richer post-training evaluation logging`.

### 7.7 Tiles, optional modules, and promotional configuration

For each Emperor's Favour tile, ask:

- How does ownership alter action, route, displacement, Income, city-control, and upgrade preferences?
- When is the tile's special response invoked, declined, or unavailable?
- Does `+4PtsPerOwnedCity` shift behavior toward control and game ending?
- Does `+7PtsPerCompletedAbility` shift track-completion priorities?
- Do `+1Action` and `+1IncomeIfOthersIncome` change action-economy timing?
- Do `DisplaceAnywhere` and `+1DisplacedPiece` alter attack/defense and bait value?

Across optional configurations, ask:

- How do missions on/off, Emperor's Favour on/off, tile selection, promo supply, random/manual marker supply, and randomized starting marker locations change strategy?
- Are effects additive, or are there interactions such as mission × tile, promo marker × player count, and city-scoring tile × game-end timing?
- Does the model remain strategically coherent on uncommon but legal module combinations?

Preferred evidence: factorial or fractional-factorial frozen evaluation with matched seeds and probes.

Outputs: treatment-effect plots, interaction matrices, configuration-specific heatmap deltas.
Availability: `Derivable from frozen-model probing` for local choices; whole-game effects `Require richer post-training evaluation logging`.

### 7.8 Scoring anatomy

- What are the mean, median, range, quantiles, and variance of winning and losing scores by map and player count?
- What is the distribution of margins between every adjacent placement, not only winner and runner-up?
- How much of final score comes from each authoritative breakdown key?
- Can Initial Points be decomposed into office/route claims, east–west awards, and other in-game events?
- What percentage of winner score is Ability, Bonus Marker, Special Prestige, City Control, Largest Network, Britannia Region, and Mission scoring?
- Which categories distinguish first from second, and which merely rise with total game length?
- Are there distinct scoring archetypes with similar win rates?
- Can the model win with low Initial Points and a large network, or with low network and strong markers/upgrades?
- How often does Keys investment translate into enough Largest Network Points to repay its opportunity cost?
- How often do completed abilities earn four points, or seven with the relevant tile?
- How does special prestige acquisition timing relate to final placement?
- How does Map 3's Wales/Scotland 7/4/2 scoring shift the final standings?
- What projected-score swing occurs at the decisive end-game action?
- How often do tie-break rules change a tied-score result?

Preferred evidence: final-result records plus scoring events.

Outputs: score-component stacked distributions, placement deltas, archetype plots, projected-score timelines.
Availability: total scores are `Already derivable from current data`; complete final components `Require richer post-training evaluation logging`; decomposition of Initial Points `Requires full event/trajectory capture`.

### 7.9 Action economy

- How many paid actions and encoded interactions does each placement use?
- What share of paid actions goes to placement/displacement, Income, Move, route claims, upgrades, offices, points, marker effects, permanent effects, or recovery?
- How many interactions are workflow resolution rather than new paid actions?
- Which action sequences produce the most projected-score or win-probability gain per paid action?
- How much time and how many actions are spent setting up versus converting a route?
- How frequently does Move use full effective capacity, create a claimable route, and convert via a later Claim?
- How often are pieces moved productively versus returned to an equivalent arrangement?
- How many actions are spent recovering from displacement or an opponent's block?
- Which routes/regions attract high action investment but weak outcomes?
- How does efficiency change by game phase, upgrade profile, and current placement?
- How often do extra Actions enable a same-turn tactical sequence that would otherwise fail?
- How often is Income taken just before a critical contest rather than reactively after depletion?

Preferred evidence: workflow-aware full trajectories with periodic projected scores.

Outputs: action funnels, action-value curves, sequence diagrams, efficiency by region and phase.
Availability: overall paid-action and Move aggregates are `Already derivable from current data`; strategic allocation `Requires full event/trajectory capture`.

### 7.10 Offensive strategy

- Which expansion directions, office chains, and route chains receive the strongest support?
- What are the highest-valued 2–5 paid-action tactical sequences?
- When does the model choose immediate points over an upgrade, office, marker, or network setup?
- When does it pivot after a route, city, mission, or upgrade plan becomes expensive?
- Which combinations of Move, marker use, and route claim generate surprise completions?
- When does the model race for east–west connection points or special prestige?
- When does it accelerate a score-threshold, marker-pool, or full-city game ending?
- When does it decline immediate points to retain a stronger board position?
- Which attacks also improve network connectivity or city control?

Preferred evidence: sequence mining, snapshots, probes, and counterfactual rollouts.

Outputs: tactical line explorer, expansion arrows, value-over-horizon charts.
Availability: `Requires full event/trajectory capture`; local decisions are `Derivable from frozen-model probing`.

### 7.11 Defensive strategy

- Which routes, cities, offices, upgrades, markers, permanent effects, and regional positions are denied?
- Which opponent is targeted, and is the target selected by score, projected score, network, upgrades, mission-like behavior, marker inventory, seat relation, or end-game power?
- How much immediate Q or projected score is sacrificed to block?
- Which defensive actions delay an opponent by one action versus permanently alter the position?
- Which blocks most often change the eventual winner or placement ordering?
- Which threats are ignored correctly, and which ignored threats convert immediately?
- How does defense change when leading, trailing, or close to an end-game trigger?
- Which board areas are over-defended or consume many actions without changing outcomes?
- Is completing a contested route safer than leaving a claim threat exposed?
- When does occupying an office prevent control, network, mission, privilege, or scoring access?
- Does defense against one player unintentionally help another?

Observed attacks, model preference, and estimated causal impact must be reported separately.

Preferred evidence: opportunity-aware events plus counterfactual rollouts.

Outputs: target matrices, denial heatmaps, prevented-conversion rates, causal impact distributions.
Availability: `Requires full event/trajectory capture`; causal claims require counterfactual analysis and often `Requires state snapshots`.

### 7.12 Displacement strategy

Attacker questions:

- Where and when is displacement preferred over an open placement?
- Which route, piece shape, owner, and post make the extra cost worthwhile?
- Is the purpose to take position, break a route, deny timing, consume an opponent's pieces, or manipulate placement?
- How does `DisplaceAnywhere` change target selection?
- Does the model account for the target's free recovery placements and `+1DisplacedPiece` tile?
- Which displacements create a same-turn route completion or prevent one before the target's next turn?

Target/bait questions:

- Where is being displaced beneficial because replacement placements improve reach or save paid actions?
- Which pieces appear intentionally exposed as attractive targets?
- Can the model induce displacement into mission, regional, marker, upgrade, or network routes?
- Which bait positions are genuinely profitable after counting the displaced workflow and resource changes?
- Does bait value depend on whether the attacker is previous or next in turn order?
- When should the target prefer dense replacement, broad expansion, or immediate counter-pressure?

Preferred evidence: complete displacement event chains and cloned-state rollouts.

Outputs: attack/target heatmaps, displacement flow maps, compensation-value distributions, bait case studies.
Availability: `Requires full event/trajectory capture`; bait analysis `Requires state snapshots` and counterfactuals.

### 7.13 Turn-order and previous/self/next dynamics

Relative seats must be computed cyclically for every event. Absolute seat and relative role should both remain available.

Questions:

- How does the previous player's last action alter the actor's legal set, Q ranking, and chosen plan?
- Which actor decisions most alter the next player's opportunities?
- If the previous player blocks intended action X, does the actor redirect the freed future action toward denying Y from the next player?
- How often does defense propagate as previous → self → next or around a longer cycle?
- Who benefits when two opponents contest one route or repeatedly displace each other?
- Does the model exploit a conflict immediately before its turn more than one immediately after?
- Can a player bait the previous player into spending actions on displacement or defense?
- Does exposing a tempting piece alter downstream pressure on the next player?
- When should a threat from the next player affect what the actor exposes to the previous player?
- Are attacks disproportionately directed forward or backward in turn order after controlling for opportunity?
- How do these effects differ in 3p, where previous and second next coincide, versus 4p/5p?
- How long does the influence of one action persist through subsequent seats?
- Which intervention helps a third party enough to reverse the actor's intended benefit?
- Do end-game triggers create asymmetric last-chance opportunities based on seat order?

This category cannot be reconstructed reliably from per-game aggregates. It needs complete ordered events, legal opportunity sets, and often before/after snapshots.

Preferred evidence: full trajectories, relative-seat features, matched counterfactual branches.

Outputs: directed turn-order influence matrices, Sankey/flow diagrams, previous→self→next case explorers, conditional transition tables.
Availability: `Requires full event/trajectory capture` and frequently `Requires state snapshots`.

### 7.14 Multiplayer interaction and threat selection

- Which opponent is treated as the principal threat at each decision?
- Is threat better predicted by in-game score, projected final score, placement, upgrades, network, city control, marker inventory, supply, mission progress proxy, or turn order?
- Does the model attack the leader, the nearest challenger, the player with tactical access, or the easiest target?
- How does target selection differ while first, second, middle, or last?
- When is allowing two opponents to fight preferable to intervening?
- Which players gain from a contest they do not join?
- When can an action improve expected placement even if it reduces the actor's expected raw score?
- Does the model exhibit rational kingmaking-like interference when only placement, not victory, is salvageable?
- Are there coalition-like transient patterns arising from shared threats without explicit coordination?
- Does the model update threat assessment after hidden-information-free evidence such as upgrades, offices, and marker use?

Preferred evidence: complete events plus projected standings and counterfactual multi-agent rollouts.

Outputs: threat attribution models, target networks, third-party-benefit matrices.
Availability: `Requires full event/trajectory capture`; explicit threat attribution may `Require new engine exposure but not gameplay changes` or an analysis-side derived model.

### 7.15 Temporal strategy

“Early,” “mid,” and “late” should support multiple definitions rather than one arbitrary percentage:

- paid-action or round quantiles;
- turn number;
- board-post occupancy;
- full-city count;
- maximum and median in-game score;
- upgrade development;
- bonus markers remaining in the pool;
- proximity to each end-game condition;
- projected-score certainty or leader margin.

Questions:

- When do upgrade, network, marker, office, defense, and immediate-point priorities cross over?
- When does investment give way to points in hand?
- When does the model start protecting a lead or taking variance while trailing?
- When does route completion become more valuable than continued occupancy?
- When do bonus markers switch from acquisition targets to immediate tactical resources?
- When does the model accelerate or avoid game end?
- Which phase definitions best explain changes in Q preference?
- Are apparent timing effects really caused by occupancy, score, or resource state?

Preferred evidence: event trajectories with several derived clocks and snapshot probes.

Outputs: temporal preference curves, change-point analyses, phase-definition comparison panels.
Availability: `Requires richer post-training evaluation logging`; exact contextual changes may `Require state snapshots`.

### 7.16 Winner-versus-loser analysis

- Which behaviors, upgrade paths, marker counts, offices, routes, networks, displacement patterns, and Move efficiencies differ by final placement?
- When is the earliest statistically meaningful divergence between eventual winner and field?
- Which differences persist after controlling for seat, map, player count, opportunity, and game duration?
- Do winners initiate more contests or exploit contests created by others?
- Do losers over-invest in particular routes, missions, upgrades, or defensive actions?
- Is efficient Income timing or supply management associated with avoiding last place?
- Which apparent winner behaviors disappear in matched probes?

> Winner correlation does not prove causal value.

Preferred evidence: rich final records joined to events, then probes/counterfactuals for candidate explanations.

Outputs: effect-size tables, divergence timelines, matched-cohort comparisons.
Availability: coarse score and Move comparisons are `Already derivable from current data`; strategic comparisons `Require richer post-training evaluation logging`.

### 7.17 Player-placement analysis

- What distinguishes first from second, second from middle, and avoiding last?
- Which strategies maximize expected score but not win probability?
- Which strategies increase variance and are used more while trailing?
- Does a player sacrifice raw score to improve expected placement?
- How do action economy, upgrades, network, markers, and defensive spend vary across 1st–5th?
- Which tie-break-relevant choices separate otherwise tied players?
- Does seat advantage affect the whole placement distribution or only win rate?
- Are some archetypes robust floor strategies while others are high-ceiling strategies?

Preferred evidence: rich final result and event records.

Outputs: ordinal-outcome models, placement-conditioned profiles, score-versus-win frontiers.
Availability: final placements can be derived from current final scores with tie care, so coarse analysis is `Already derivable from current data`; explanatory analysis `Requires richer post-training evaluation logging`.

### 7.18 Strategy archetypes and clustering

Candidate labels such as upgrade-heavy, office-heavy, network-heavy, bonus-marker-heavy, displacement-heavy, defensive, fast-ending, long-game, and mission-focused are hypotheses—not predefined conclusions.

- Does unsupervised analysis find stable and interpretable styles?
- Are clusters strategies, or merely consequences of map, seat, and available actions?
- Does one frozen model express multiple plans depending on context?
- Are archetypes map-, player-count-, seat-, mission-, or tile-specific?
- Which archetypes counter or complement each other?
- Do players pivot between archetypes within a game?
- Which early features predict later style, and are those predictions causally meaningful?
- Are rare styles successful enough to warrant targeted probing?

Preferred evidence: normalized game- and phase-level features from rich trajectories, validated with controlled probes.

Outputs: cluster embeddings, archetype profiles, transition graphs, matchup matrices.
Availability: `Requires richer post-training evaluation logging`; within-game pivots `Require full event/trajectory capture`.

### 7.19 Controlled counterfactual probing

Questions suited to branching include:

- claim route A versus B;
- claim an office versus upgrade versus points;
- complete now versus delay;
- place openly versus displace;
- choose target player A versus B;
- Move pieces into claim position versus another paid action;
- use a bonus marker now versus hold it;
- Actions versus Book or another upgrade;
- block a route versus advance one's own plan;
- defend against the previous player versus interfere with the next player;
- end the game now versus continue;
- trigger an end condition that wins versus an apparently similar trigger that loses after final scoring;
- take immediate points versus network, mission, regional, or ability investment.

Minimum procedure:

1. Start from one validated state snapshot.
2. Record the full legal semantic action set and baseline Q ranking.
3. Select strategically meaningful alternatives, not every raw alias.
4. Clone the state once per alternative.
5. Apply exactly one legal semantic choice with a declared alias rule.
6. Roll forward with the same frozen checkpoint and declared Tier policy.
7. Use matched action RNG/common random numbers where feasible.
8. Repeat enough rollouts to estimate variance.
9. Compare win, placement, final score, projected-score path, and relevant strategic outcomes.
10. Retain failed/divergent workflow branches as diagnostics rather than silently dropping them.

Availability: `Requires state snapshots`; rollout orchestration may `Require new engine exposure but not gameplay changes`.

### 7.20 Board heatmaps

Heatmaps should support:

- city desirability;
- office-slot desirability;
- route claim value;
- route occupation-without-claim value;
- route blocking and denial priority;
- displacement attack targets;
- displacement bait/benefit locations;
- network marginal value;
- mission-adjusted value;
- bonus-marker route value separated from marker-type value;
- permanent-marker route value;
- east–west and Britannia regional value;
- early/mid/late differences;
- 3p/4p/5p and seat differences;
- configuration and opponent-state differences.

Every heatmap must declare its measure: observed count, opportunity-conditioned selection rate, mean Q advantage, counterfactual outcome delta, winner correlation, or another explicit statistic. Raw counts should never masquerade as desirability.

Availability: base board geometry is `Already derivable from current data`/engine map definitions; meaningful values `Require richer post-training evaluation logging` or are `Derivable from frozen-model probing`.

### 7.21 Additional paramount interaction questions

The engine suggests several cross-mechanic questions worth preserving:

- Does claiming an upgrade city now sacrifice a bonus marker, office, or network bridge that is worth more?
- Does increasing Privilege in anticipation of a colored office outperform taking an immediately legal lower-value office?
- Does a Book upgrade improve strategy only when enough movable pieces and productive destinations exist?
- Does Keys investment cause the model to reroute offices toward one connected component?
- Does marker-pool exhaustion make acquiring a marker strategically different near game end?
- Do city-control tiles create defensive office claims that would otherwise be poor?
- Does completed-ability scoring create late upgrade races that conflict with ending the game?
- Can Map 3 regional placement permissions be used for network access rather than regional points?
- Can a permanent Move or placement effect create a same-turn claim or end trigger?
- When does east–west progress conflict with mission cities, marker routes, or largest-network topology?
- Does a deliberate full-city claim end a game that the actor wins only after network and ability scoring?
- How frequently would immediate game end lose despite the actor leading in visible score?
- Which single action changes the projected winner in close-score states?
- How do resource shape constraints—Trader versus Merchant—alter route, office, displacement, and Income priorities?
- Are route blocks valuable because of permanent denial, timing delay, displacement cost, or redirection into another opponent?

## 8. Configuration and filter dimensions

Future queries should compose dimensions on demand rather than precomputing their Cartesian product.

### 8.1 Game setup

- checkpoint/model identifier and architecture/schema versions;
- Map 1, 2, or 3;
- 3, 4, or 5 players;
- absolute seat and cyclic relative seat;
- Tier/action-selection semantics;
- state seed, action seed, and rollout seed;
- missions enabled and exact private mission card;
- Emperor's Favour enabled and tile ownership;
- promotional marker module enabled;
- marker supply mode and exact draw supply;
- starting bonus-marker routes and whether locations were randomized;
- permanent route set implied by map/player count.

### 8.2 Decision context

- engine phase and paid-action number within turn;
- game turn, round-equivalent, total paid actions, and encoded interactions;
- acting player's current placement and projected placement;
- previous/next/second-relative player identity;
- current and projected scores and differentials;
- remaining actions;
- supply/stock counts by piece shape;
- upgrade indices/values for actor and opponents;
- marker inventories and used markers;
- mission progress where analysis is authorized to inspect private truth;
- regional placement permissions;
- held pieces, displacement state, and Move effective capacity;
- legal semantic action families and raw alias groups.

### 8.3 Board context

- occupancy by route/post/piece shape/controller;
- office ownership, color, shape, points, and city controller;
- claimable routes and available endpoint outcomes;
- connected components and marginal network effects;
- marker and permanent-marker locations;
- route length, required circles, and region;
- full-city count and remaining room before the city end condition;
- marker-pool state and proximity to exhaustion;
- score-threshold proximity;
- east–west completion state and awards remaining;
- special prestige occupancy;
- Wales/Scotland standings and Isle of Man effects.

### 8.4 Outcome context

- final placement including ties;
- final score and margin to every opponent;
- complete score breakdown;
- end condition and actor who caused it;
- final upgrades, offices, city control, largest network, markers, and mission result;
- action/event totals and strategy-derived features.

The dimensional space is enormous. The system should maintain queryable records and generate targeted slices. It should not materialize Map × player count × seat × phase × mission × tiles × marker supply × every board state.

## 9. Suggested foundational data model

This is a conceptual design, not a migration or implementation requirement. Stable IDs should reference map entities and semantic actions. Large board states may be normalized or stored as versioned snapshots rather than duplicated in every row.

### 9.1 Analysis run

- analysis-run ID and creation time;
- checkpoint path/hash and model metadata;
- observation and action schema versions;
- code commit/version;
- Tier, epsilon, Top-K, scaffold status, and semantic aggregation policy;
- probe/evaluation/rollout protocol version;
- seed plan and configuration sampling plan.

### 9.2 Game metadata

- game ID;
- state seed, action seed, and any module/rollout RNG seeds;
- map, player count, seat assignment, and model identity per seat;
- mission configuration and cards;
- Emperor's Favour configuration and tiles;
- marker supply and starting marker routes;
- source snapshot/scenario ID;
- initial scores, development, resources, and board-state hash.

### 9.3 Decision event

- game/state/decision IDs;
- before-state hash and optional snapshot reference;
- turn, paid-action index, interaction index, phase, and action remaining;
- acting player, absolute seat, and relative-seat mapping;
- current/projected scores and placements;
- actor and opponent upgrades/resources/markers;
- compact board-derived context;
- all legal semantic families and their raw action aliases;
- per-family Q aggregation, Q rank, optional policy rank/probability;
- chosen semantic family, raw action, Tier rule, and randomness provenance;
- immediate engine outcome references, not a strategy interpretation.

### 9.4 Board event

Use atomic, ordered events that can be grouped into one paid action/workflow:

- post placement/removal/movement;
- displacement initiation, cost, target, and recovery placement;
- route completion and claim choice;
- office claim and city-controller transition;
- upgrade track before/after;
- immediate score change with reason;
- bonus marker acquisition/use/exchange/replacement;
- permanent marker activation and effect;
- Income/resource change;
- tile acquisition/use/response;
- regional permission change;
- end-condition transition.

Each event should identify actor, affected player, route/city/post/office where applicable, before/after values, and causal parent workflow.

### 9.5 State snapshot

- snapshot ID, state hash, schema/version, and serialization reference;
- exact engine state sufficient for validated reload;
- source game/decision and trigger reason;
- legal-mask hash and observation hash for integrity checking;
- optional cached analysis-side features that can be recomputed.

### 9.6 Final result

- placement/tie group and winner set;
- final and pre-final scores;
- authoritative score-component breakdown;
- final upgrade profile and completed abilities;
- offices/city controls and connected components;
- largest network size and multiplied points;
- markers acquired, used, retained, and exchanged;
- mission occupancy/control/result;
- east–west, special prestige, and Britannia results;
- end condition, triggering action, and projected standing immediately before it.

### 9.7 Counterfactual branch

- parent snapshot and baseline choice;
- alternative semantic action and selected raw alias;
- branch validation status;
- rollout policy and RNG pairing group;
- terminal outcomes and derived deltas;
- number of replications, uncertainty, and branch failures.

### 9.8 Derived feature tables

Derived tables may contain route investment, strategic phase, threat scores, network centrality, action efficiency, archetype features, and heatmap values. They should be reproducible from foundational records and versioned transformation code rather than treated as source truth.

## 10. Visualization catalog

### 10.1 Spatial views

- board overlay with selectable city, office, route, and post layers;
- small multiples by map/player count/phase/seat;
- difference heatmaps between configurations or missions;
- arrows for Move, displacement recovery, and expansion flow;
- connected-component/network overlays;
- uncertainty and opportunity-count overlays;
- marker-location and permanent-route overlays.

### 10.2 Preference views

- conditional upgrade priority matrix;
- semantic action rank distribution;
- Q-gap violin/box plots;
- paired preference plots for matched probes;
- decision trees for common openings and tactical sequences;
- legal-opportunity funnel: available → Q1 → selected → converted.

### 10.3 Temporal and sequence views

- event timeline per game;
- route occupation-to-claim lifecycle;
- acquisition-to-use marker timelines;
- projected score and placement over time;
- upgrade-path Sankey diagram;
- Move → Claim and displacement workflow sequence diagrams;
- change-point charts across multiple phase definitions.

### 10.4 Multiplayer views

- directed attack/denial matrix;
- relative-seat interaction matrix;
- previous→self→next propagation graph;
- third-party-benefit network;
- threat target versus actual leader confusion matrix;
- contest participation and beneficiary diagrams.

### 10.5 Outcome and archetype views

- stacked score-component distributions;
- placement-conditioned profiles;
- score/win/placement trade-off frontiers;
- strategy cluster embedding and centroid summaries;
- archetype matchup matrix;
- counterfactual outcome-delta distributions.

All interactive views should display filters, sample size, opportunity count, uncertainty, evidence class, and checkpoint/protocol identity.

## 11. Controlled-probe methodology

### 11.1 Probe construction

1. Begin from a naturally reached or generator-produced valid state when possible.
2. Validate engine invariants and the observation/action schema.
3. Identify the strategic alternatives to compare.
4. Ensure every named alternative is legal in the same state, or construct matched states differing in one declared factor.
5. Preserve the original legal mask before any analysis transformation.
6. Collapse action aliases using the engine's existing semantic-family rule.
7. Query the frozen model without training-only scaffold or exploration.
8. Record Q values, ranks, ties, and legal opportunity counts.
9. Repeat over a balanced panel of background states rather than trusting one handcrafted example.

### 11.2 One-factor perturbations

Useful controlled changes include:

- one upgrade level;
- one opponent upgrade;
- one office owner or privilege level;
- one route post occupant;
- one marker type/location/inventory item;
- mission card on/off or one mission identity;
- score/placement while preserving board state where engine-valid;
- remaining actions;
- seat-relative opponent identity;
- one end-game condition remaining;
- one tile or regional permission.

Perturbations must remain reachable or be explicitly labeled synthetic. If a technically valid state is strategically impossible or implausible, it should not support a broad conclusion.

### 11.3 Probe outputs

- per-alternative semantic Q and rank;
- best-versus-second Q gap;
- pairwise preference probability across the probe panel;
- sensitivity to the varied factor;
- legality/opportunity rate;
- state reachability/provenance;
- representative snapshots for manual inspection.

## 12. Counterfactual methodology

### 12.1 Branch discipline

- Branch only from validated snapshots.
- Compare semantic choices; document how one raw alias is selected.
- Apply identical setup and common random numbers after the branch where feasible.
- Keep opponents and rollout Tier fixed unless opponent response is the variable under study.
- Separate deterministic one-step engine consequences from stochastic long-horizon outcomes.
- Report branch failures and workflow incompatibilities.

### 12.2 Outcome horizons

Use multiple horizons:

- immediate engine delta;
- end of workflow;
- end of paid action;
- end of current turn;
- next time the actor moves;
- fixed number of table rotations;
- terminal game outcome.

This helps distinguish a tactically costly defense from a strategically valuable one and avoids attributing all long-horizon variance to the first branch.

### 12.3 Metrics

- win and placement probability delta;
- expected final-score and margin delta;
- projected-score delta over time;
- route/office/upgrade/marker conversion;
- opponent delay measured in paid actions;
- network and city-control delta;
- probability and value of each end condition;
- variance and downside risk.

### 12.4 Interpretation limits

Counterfactuals estimate outcomes under a specified continuation policy. They do not prove perfect-play value. Q preference and rollout value may disagree because of approximation error, horizon effects, or response-policy assumptions; disagreement is itself a useful diagnostic.

## 13. Statistical safeguards

- Always show game count, decision count, and legal-opportunity count.
- Set and publish minimum sample thresholds for displayed slices.
- Report confidence intervals or bootstrap intervals for rates and mean deltas.
- Balance or adjust for map, player count, seat, configuration, and checkpoint.
- Use identical states and paired seeds for controlled comparisons.
- Cluster uncertainty by source game when many decisions come from one trajectory.
- Treat tied Q values and tied final placements explicitly.
- Correct or clearly flag large multiple-comparison searches over cities/routes/questions.
- Separate exploratory discovery from confirmatory evaluation on held-out seeds/states.
- Do not call the most frequent action “best” without conditioning on legality and alternatives.
- Do not infer causal value from winner correlation.
- Control for game length when comparing counts.
- Normalize board entities only when cross-map equivalence is defensible; otherwise report each map separately.
- Publish missing-data and failed-replay rates.
- Preserve synthetic-versus-natural state provenance.
- Report effect sizes, not only significance.

Opportunity-aware denominators are mandatory. Useful forms include:

- selected / legal opportunities;
- Q1 / jointly legal comparisons;
- converted / setup opportunities;
- successful denial / credible opponent threats;
- marker used / turns held while usable.

## 14. Data-volume strategy

Recommended principles:

- Keep ordinary training outputs compact.
- Enable rich recording only for named post-training analysis runs.
- Sample complete trajectories by a declared plan rather than partially logging every game.
- Capture snapshots on strategic triggers or a low periodic sample.
- Store action/event facts once and derive many aggregates later.
- Keep large Q vectors only for relevant legal semantic families or selected probe sets.
- Deduplicate snapshots by state hash where safe.
- Partition data by checkpoint, map, player count, and run ID.
- Prefer an analysis-oriented store such as Parquet, SQLite, or another queryable versioned format over continually widening `results.csv`.
- Retain compact metadata and hashes that connect records to replay/snapshot artifacts.
- Define retention tiers: summary only, full events, events plus snapshots, and counterfactual branches.

No storage format needs to be chosen now. The important decision is to avoid one bespoke CSV column per strategic question.

## 15. Current-data availability audit

### 15.1 Existing foundations

The repository currently provides useful building blocks:

- ordinary results rows include map, player count, setup seeds, selected configuration metadata, seat tiers, final scores, winner, completion reason, action counts, paid-action counts, and extensive training/Move diagnostics;
- `CompletedTrajectory` contains decisions, final scores, winner indices, seat tiers, and a raw action trace while the game is in memory;
- `TrainingDecision` contains observation, original legal mask, selected action, reward fields, Tier/epsilon/Top-K data, rank, and Move-ranking semantic groups;
- a deterministic replay facility records map, player count, seed, and raw action trace with action-schema metadata;
- `.hansa` persistence can preserve exact engine states, including unusual in-progress workflows covered by persistence tests;
- the engine can compute projected scores and authoritative final score components;
- action decoding, legal masks, semantic aliases, observations, map geometry, and board state are available to future analysis code;
- generated targeted states and evaluation suites can seed controlled studies.

Important limitations:

- ordinary results rows do not persist complete action traces or board events;
- final score components are not currently written to the normal results CSV;
- raw action traces do not by themselves explain strategic purpose;
- the compact replay record does not currently contain every optional configuration field, so it is not a universal replay package for missions, tiles, promo supplies, randomized marker locations, or arbitrary saved starting states;
- transient training decisions are not a durable post-training strategy dataset;
- current Move telemetry is intentionally specialized and should not be generalized into broad strategy telemetry during training.

### 15.2 Category matrix

| Category | Current coarse availability | Minimum source for strong analysis |
|---|---|---|
| Opening priorities | Map/player/seat outcomes exist, but opening choices are not persisted | `Requires full event/trajectory capture`; paired choices are `Derivable from frozen-model probing` |
| Upgrade strategy | Setup development and training context exist, not complete upgrade histories/final profiles | `Requires richer post-training evaluation logging`; marginal preferences are `Derivable from frozen-model probing` |
| City/office strategy | Board definitions exist; ordinary results have no ownership history | `Requires richer post-training evaluation logging`; context-heavy cases `Require state snapshots` |
| Route strategy | Map routes exist; Move conversion has narrow aggregates | `Requires full event/trajectory capture` |
| Bonus markers | Setup supply/location metadata exists; acquisition/use histories do not | `Requires richer post-training evaluation logging` |
| Missions | Enabled flag and source state can exist; ordinary results do not provide per-game mission behavior/results | `Requires richer post-training evaluation logging`; preference shifts are `Derivable from frozen-model probing` |
| Tiles/modules/promos | Several setup fields are already persisted | Whole-game effects `Require richer post-training evaluation logging`; local effects are `Derivable from frozen-model probing` |
| Scoring anatomy | Final total scores and winners are `Already derivable from current data` | Components `Require richer post-training evaluation logging`; Initial Points decomposition `Requires full event/trajectory capture` |
| Action economy | Paid-action, interaction, Move, and selected training metrics are `Already derivable from current data` | Full allocation/purpose `Requires full event/trajectory capture` |
| Offensive strategy | No general persisted sequence semantics | `Requires full event/trajectory capture` and probes |
| Defensive strategy | No general threat/opportunity/event history | `Requires full event/trajectory capture`; causal estimates `Require state snapshots` |
| Displacement | Engine workflows exist; ordinary results lack complete attacker/target chains | `Requires full event/trajectory capture` |
| Turn-order dynamics | Seats are known, but ordered strategic events are not persisted | `Requires full event/trajectory capture` |
| Threat selection | Opponent states are available in engine memory, not explicit durable threat records | `Requires full event/trajectory capture`; explicit model may `Require new engine exposure but not gameplay changes` |
| Temporal strategy | Aggregate game length exists | `Requires richer post-training evaluation logging`, often full events |
| Winner/loser | Final scores/winners and some aggregates are `Already derivable from current data` | Strategic explanation `Requires richer post-training evaluation logging` |
| Placement analysis | Coarse placement can be reconstructed from scores/ties | Rich explanatory analysis `Requires richer post-training evaluation logging` |
| Archetypes | Current aggregates support only narrow prototypes | `Requires richer post-training evaluation logging` |
| Counterfactuals | State persistence and engine execution are foundations | `Requires state snapshots` and likely `Requires new engine exposure but not gameplay changes` for orchestration |
| Heatmaps | Board geometry is available | Values need probes or `Requires richer post-training evaluation logging` |

## 16. Future data requirements

The smallest broadly useful additions for a dedicated frozen-model analysis mode would be:

1. A versioned analysis-run manifest containing checkpoint, code/schema, policy, configuration, and seed provenance.
2. A complete game manifest containing all setup fields needed for exact reproduction, not only map/player/seed.
3. Workflow-aware semantic decision events with legal opportunity sets and chosen alternatives.
4. Atomic board/scoring events tied to their parent paid action.
5. Authoritative final score breakdown and final strategic state.
6. Optional triggered `.hansa` snapshots with stable state hashes.
7. A counterfactual branch manifest for paired rollouts.

Potential engine-facing exposure, without changing gameplay, may include:

- stable IDs for every city, route, post, and office across serialization;
- a public read-only semantic-family/Q query interface;
- explicit score-event reason codes for decomposing Initial Points;
- a read-only structured state summary and state hash;
- a complete replay manifest for all optional configuration and saved-state starts;
- clone/branch helpers that preserve validated state and RNG provenance;
- read-only network components, projected standings, and end-condition proximity helpers.

These should be investigated after training. Existing internals may already provide enough for several items, in which case wrappers—not gameplay changes—would suffice.

## 17. Suggested post-training implementation phases

### Phase 0 — Freeze and provenance

- Select the checkpoint and record its hash and schema compatibility.
- Freeze code/configuration or record the exact commit.
- Define Tier-1, zero-epsilon, unscaffolded analysis semantics.
- Define balanced maps, player counts, seats, and optional configurations.
- Verify deterministic reconstruction for the intended analysis configurations.

### Phase 1 — Frozen-model probe framework

- Load validated `.hansa` states.
- Enumerate legal semantic families and query Q rankings.
- Build matched one-factor probe panels.
- Export compact probe records with state provenance.
- Deliver upgrade, opening, route/office, marker, and game-end preference tables.

### Phase 2 — Rich strategy evaluation runs

- Add an analysis-only recorder outside ordinary training output.
- Record complete manifests, semantic decisions, atomic events, and final results.
- Sample trigger snapshots.
- Run balanced frozen-model games and validate replay/reconstruction rates.

### Phase 3 — Derived strategy database

- Normalize entities and event relationships.
- Derive phase clocks, route lifecycles, networks, opportunity denominators, score events, and relative-seat interactions.
- Version all transformations.
- Add query notebooks/CLI/report APIs without coupling them to training.

### Phase 4 — Visualization

- Implement map-aware city/office/route overlays.
- Add upgrade, marker, scoring, action-economy, and temporal dashboards.
- Make evidence class, opportunity count, sample size, and uncertainty visible everywhere.

### Phase 5 — Counterfactuals and advanced interaction analysis

- Build cloned-state paired rollouts.
- Analyze denial, displacement bait, game-ending timing, and previous/self/next propagation.
- Add strategy clustering and archetype matchup studies.
- Validate discoveries on held-out state/seed panels.

## 18. Open questions and future ideas backlog

### Protocol and interpretation

- Which Q aggregation should define a semantic family when aliases differ numerically?
- Should probes compare raw Q, advantage over best legal alternative, policy-head probability, or all three?
- What rollout Tier best estimates consequence while still representing the strongest model?
- How many paired rollouts are needed for stable game-level deltas?
- How should ties in Q, score, placement, regional ladders, and winner sets be represented?
- Which natural-state corpus should anchor synthetic probes?
- What reachability test is sufficient for edited states?

### State and replay

- Can one complete manifest plus action trace reproduce every optional configuration exactly?
- Should analysis snapshots use `.hansa` directly or a separate immutable/versioned format?
- What stable board-entity IDs survive map/player-count variants?
- Can state hashes include RNG state and configuration without becoming brittle?
- Which decision triggers deserve snapshots, and at what sampling rate?

### Strategic metrics

- How should “blocked,” “defensive,” “wasted,” “bait,” and “productive Move” be operationally defined without circular assumptions?
- Can intended plan be inferred from future actions, or should reports avoid intention language?
- How should an office's immediate, network, control, mission, denial, and end-game values be decomposed?
- What is the correct opportunity denominator for route contesting and marker denial?
- How should score sacrificed now be compared with opponent delay or placement probability?
- Can projected score be supplemented by a frozen learned win/placement evaluator without confusing it with the acting model's Q values?

### Multiplayer causality

- How should common random numbers work when alternate actions change legal-action counts and therefore consume RNG differently?
- Which horizon best captures third-party benefit from two-player conflict?
- How can target selection be separated from simple spatial proximity?
- What constitutes rational kingmaking-like play under expected placement rather than win-only utility?
- How should hidden mission truth be handled when analyzing opponents who cannot observe it?
- Can displacement bait be identified prospectively rather than labeled only after success?

### Visualization and usability

- Should board heatmaps render over existing map geometry or a separate vector abstraction?
- How should offices and overlapping route layers remain legible?
- Which filters need interactive latency, and which can be offline reports?
- How should sparse/uncertain cells be suppressed or hatched?
- What compact “strategy card” best summarizes one checkpoint by map and player count?

### Additional studies

- Compare checkpoints to see when strategic preferences emerged, without resuming training.
- Compare the frozen model against heuristic baselines on identical probe panels.
- Search for adversarial but reachable states where Q rankings are unstable.
- Measure invariance under strategically irrelevant alias or representation changes.
- Identify choices with tiny Q gaps but large counterfactual outcome gaps.
- Identify confident Q choices that produce poor rollouts.
- Build a library of human-readable case studies for game-ending, denial, Move → Claim, displacement bait, and mission trade-offs.
- Test whether strategies learned on common configurations transfer to rare legal module combinations.
- Examine whether map-specific knowledge is truly spatial or merely associated with action-index patterns.

## 19. Definition of success

The future system succeeds when a strategy claim can be stated with all of the following:

- the checkpoint and action-selection semantics;
- the states/configurations to which the claim applies;
- the legal opportunities and alternatives considered;
- whether the evidence is behavior, conditional preference, Q preference, correlation, or counterfactual outcome;
- sample size and uncertainty;
- enough replay/snapshot provenance to reproduce representative cases.

Until then, the safest output is a question and an evidence plan—not an assertion about what the model learned.
