# Opening placement benefit observations

Run the offline diagnostic on trusted local evaluation archives:

```
python tools/review_placement_benefits.py training_output/curriculum/evaluation_records/batch-123/game-456-<hash>.json.gz
```

Pass multiple archive paths to emit one JSON result per record. The existing replay
engine verifies the recorded scores and winners (or the recorded action limit)
without loading a model, changing a save, or learning. Only Fresh records that
start at turn one of round one with an empty board are included. Developed
positions are not treated as genuine openings. Rounds 1–4 are counted inclusively;
later actions are only observed as context for a previously counted candidate.

Each voluntary Place or completed ordinary paid Move is counted once. A Move is
assessed from its completed board, not intermediate pickups and drops. A
restoration without a net new route/shape destination is reported separately;
forced displacement responses and marker-driven placements are excluded.
A Move can have mixed destinations; it is not a candidate if any destination has
a benefit or an uncertainty reason.

The report distinguishes destinations without a known direct self benefit
from the much stricter `no_apparent_route_benefit` candidate category. Reasons
protect own city points, available offices, shape/privilege changes, upgrades,
prestige and markers, all opponents' visible office and upgrade opportunities,
opponent presence, possible displacement bait, board presence, and unusual
routes. Some protections intentionally err on the side of uncertainty.
An opponent's hidden marker hand is not inspected. The observer cannot know
intent, predict opponents, guarantee an office will remain accessible, or trace
the identity of interchangeable pieces. Later own route claims and removal of
own route presence are observations, not proof of causation. An unfinished
archive leaves unresolved observations censored.

A candidate is **not a wasted move**. There are no new penalties, rewards,
action restrictions, model inputs, training changes, or engine changes. The
purpose is to measure the frequency and inspect examples before proposing any
learning signal. Do not interpret a small or zero candidate count as proof that
every placement was useful.

## Routes requiring multiple merchants

For every counted destination on a route with at least two circle-required
posts, the report also lists the currently reusable merchants of **every**
seat (personal supply, stock, map posts and any temporarily off-board held or
displaced pieces). Book-locked pieces and merchants already committed to
offices or prestige are not counted. Pending route-piece choices already
counted in stock are not counted twice. The requirement is read from the
actual post shapes on that board, including the different Britannia layouts.

The report counts destinations where the acting seat lacks enough merchants
and the stricter subset where **every seat** lacks enough. This is a physical
capacity blocker at the observed decision, not proof of a bad placement:
Book upgrades may unlock more merchants, and an otherwise valuable route may
be worth preparing or blocking. Conversely, enough merchants is only an upper
bound, not permission or proof of a legal complete route. The existing route
benefit/uncertainty classification and marker/office/VP protections are
unchanged. No penalty is applied.
