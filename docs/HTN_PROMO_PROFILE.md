# Experimental HTN promo replay

Use this only to read a recorded three-player Base game using [Leo’s pinned promo proposal](https://github.com/Gozuk99/hansa-teutonica-notation/tree/9993af87d43a530469b28a2f39c19f328e258eab). The normal importer and exporter are unchanged.

```sh
python tools/import_htn.py GAME.htn --experimental-profile leo-33@9993af87d43a530469b28a2f39c19f328e258eab
```

Start from the original setup and complete move history, or from a clean start-of-turn Position like the reviewed turn-13 example. This Position form requires an empty map and office spaces, unchanged upgrades, zero scores, and no pending choices. Mission Cards and Emperor’s Favour are outside this profile. The reader stops with an error if a recorded draw is missing. It does not recover the hidden order of the marker pile.

This is replay for inspection, not a normal save file or a training input. The two pinned examples are **still in progress**, not completed-game or winner tests. Transfer cases outside the tested rules (such as Tribute from a different route or an empty stock, and exchanging between identical marker types) stop rather than guessing. Do not use this experimental mode to produce exports or choose live moves.

The two test records are unchanged from `test/scenarios/promo-mixed.htn` and `test/scenarios/promo-resume.htn` at the linked commit. Their upload license is included beside the fixtures.
