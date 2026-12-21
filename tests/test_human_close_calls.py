"""Verify the human-only public capture workflow without training a model."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import unmasked_action_groups
from game.action_validation import state_fingerprint
from game.persistence import load_game, save_game
from notation.export_base import export_base_game
from notation.htn import HTNError, parse
from notation.played_archive import save_played_game
from notation.replay import replay
from tests.htn_fixtures import base_seed_124_htn, base_seed_124_record
from tools.capture_close_calls import human_import_positions, main, save_human_close_calls
from training.practice_positions import load_practice_position, retire_practice_position


def _options(paths):
    return SimpleNamespace(
        trusted_human_htn=paths,
        missions=None,
        max_inputs=3,
        max_states=1,
        score_gap=4,
        city_gap=1,
        markers_remaining=2,
        held_out_suite=[],
        top=2,
        max_q_gap=0,
        min_best_q=None,
        engine_revision="a" * 40,
    )


def _ranking(game, *_args, **_kwargs):
    legal = tuple(i for i, enabled in enumerate(game.ai_action_mask()) if enabled)
    groups = unmasked_action_groups(game, legal)
    return {
        "top_count": 2,
        "top_q_gap": 0.0,
        "candidates": [
            {
                "rank": rank,
                "mean_member_q": 0.0,
                "actions": [
                    {"index": i, "raw_q": 0.0, "type": type(action).__name__, **asdict(action)}
                    for i in group
                    if (action := DEFAULT_ACTION_CODEC.decode(i)) is not None
                ],
            }
            for rank, group in enumerate(groups, 1)
        ],
    }


class HumanCloseCallTests(unittest.TestCase):
    def test_pre_item_observer_preserves_replay_and_exact_locator(self):
        record = parse(base_seed_124_htn())
        seen = []

        def before(game, item):
            if not seen:
                self.assertFalse(any(route.has_tradesmen() for route in game.selected_map.routes))
            seen.append(item)

        observed = replay(record, before_item=before)
        expected = replay(record)
        self.assertEqual(state_fingerprint(observed.game), state_fingerprint(expected.game))
        self.assertEqual(seen, [item for turn in record.turns for item in turn.items])

    def test_complete_import_captures_exact_pre_item_and_skips_retired(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "human-fixture.htn"
            source.write_text(base_seed_124_htn(), encoding="utf-8")
            original = source.read_bytes()
            options = _options([source])
            positions, report = human_import_positions(options)
            self.assertEqual(report["human_games_verified"], 1)
            self.assertEqual(len(positions), options.max_inputs)
            self.assertTrue(report["positions_skipped_at_limit"])
            game, provenance, _ = positions[-1]
            self.assertIsNone(provenance["source_setup_seed"])
            self.assertEqual(provenance["reconstructed_replay_seed"], 0)
            self.assertEqual(provenance["htn_sha256"], sha256(original).hexdigest())
            record = parse(original.decode())
            item = [item for turn in record.turns for item in turn.items][
                provenance["item_number"] - 1
            ]
            self.assertEqual(
                (provenance["turn"], provenance["seat"], provenance["human_item"]),
                (item.turn, item.seat, item.text),
            )
            root = folder / "managed"
            with (
                patch("training.practice_positions.PRACTICE_ROOT", root),
                patch("tools.capture_close_calls.candidate_record", side_effect=_ranking) as rank,
            ):
                first = save_human_close_calls(
                    options, positions, object(), "b" * 64, report.copy()
                )
                self.assertEqual((first["saved"], rank.call_count), (1, len(positions)))
                (active,) = root.rglob("*.hansa")
                game_saved, metadata = load_practice_position(active, root=root)
                expected = load_game(
                    save_game(game, folder / "expected.hansa"), restore_ai_model=False
                )
                self.assertEqual(state_fingerprint(game_saved), state_fingerprint(expected))
                self.assertEqual(metadata["discovery"]["source_human_htn"], provenance)
                self.assertEqual(
                    {a["index"] for c in metadata["discovery"]["candidates"] for a in c["actions"]},
                    {i for i, enabled in enumerate(game.ai_action_mask()) if enabled},
                )
                exact = active.read_bytes()
                retired = retire_practice_position(active, root=root)
                second = save_human_close_calls(
                    options, positions, object(), "b" * 64, report.copy()
                )
                self.assertEqual((second["retired"], second["saved"]), (1, 1))
                self.assertEqual(retired.read_bytes(), exact)
            self.assertEqual(source.read_bytes(), original)

    def test_unfinished_unmapped_missions_and_known_ai_archive_refused(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            text = base_seed_124_htn()
            unfinished = folder / "unfinished.htn"
            unfinished.write_text(text.split("\n1.")[0], encoding="utf-8")
            with self.assertRaises(ValueError):
                human_import_positions(_options([unfinished]))
            mission = folder / "mission.htn"
            mission.write_text(
                text.replace('[Modules "-"]', '[Modules "MC"]\n[Missions "1=M1 2=M2 3=M3"]'),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(HTNError, "not guessing"):
                human_import_positions(_options([mission]))
            indexed = base_seed_124_record()
            archived = save_played_game(
                export_base_game(indexed),
                map_num=1,
                player_count=3,
                setup_seed=indexed.seed,
                human_seats=(1,),
                action_trace=indexed.action_trace,
                root=folder,
            )
            with self.assertRaisesRegex(ValueError, "not entirely human"):
                human_import_positions(_options([archived]))

            copied = folder / "renamed.htn"
            copied.write_bytes(archived.read_bytes())
            companion = copied.with_suffix(".json")
            companion.write_bytes(archived.with_suffix(".json").read_bytes())
            with self.assertRaisesRegex(ValueError, "canonical archive"):
                human_import_positions(_options([copied]))
            damaged = json.loads(companion.read_text(encoding="utf-8"))
            damaged["htn_sha256"] = "0" * 64
            companion.write_text(json.dumps(damaged), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "canonical archive"):
                human_import_positions(_options([copied]))
            companion.write_text(json.dumps({"source_evaluation": {"record": "game.json.gz"}}))
            with self.assertRaisesRegex(ValueError, "Evaluation provenance"):
                human_import_positions(_options([copied]))
            companion.write_text(json.dumps({"format": "hansa-evaluation-v1"}))
            with self.assertRaisesRegex(ValueError, "Evaluation provenance"):
                human_import_positions(_options([copied]))
            companion.write_text("unrelated malformed JSON")
            self.assertEqual(
                human_import_positions(_options([copied]))[1]["human_games_verified"], 1
            )

    def test_new_capture_cli_rejects_unproven_and_eval_sources(self):
        for options in (
            ["unproven.hansa", "--output", "unused"],
            ["unproven.hansa", "--trusted-non-eval-practice"],
            ["--evaluation-record", "unused.json.gz", "--save-close-steps"],
            ["--evaluation-record", "unused.json.gz", "--after-interactions", "3"],
        ):
            with (
                self.subTest(options=options),
                redirect_stderr(io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                main(options)
            self.assertIn("New close-call captures require --trusted-human-htn", error.getvalue())

    def test_cli_uses_explicit_trusted_model_on_verified_import(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "human.htn"
            source.write_text(base_seed_124_htn(), encoding="utf-8")
            model = Mock()
            weights = folder / "trusted.pth"
            weights.write_bytes(b"synthetic trusted model")
            with (
                patch("training.practice_positions.PRACTICE_ROOT", folder / "managed"),
                patch("ai.ai_model.HansaNN", return_value=model),
                patch("tools.capture_close_calls.candidate_record", side_effect=_ranking),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(
                    main(
                        [
                            "--trusted-human-htn",
                            str(source),
                            "--trusted-mature-model",
                            str(weights),
                            "--engine-revision",
                            "a" * 40,
                            "--max-q-gap",
                            "0",
                            "--max-inputs",
                            "1",
                        ]
                    ),
                    0,
                )
            model.load_model.assert_called_once()
            model.eval.assert_called_once()
            self.assertEqual(json.loads(output.getvalue())["saved"], 1)
            (saved,) = (folder / "managed").rglob("*.hansa")
            self.assertEqual(
                load_practice_position(saved, root=folder / "managed")[1]["discovery"][
                    "model_sha256"
                ],
                sha256(weights.read_bytes()).hexdigest(),
            )
