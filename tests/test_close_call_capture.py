from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from functools import cache
import gzip
import hashlib
import io
import json
from pathlib import Path
from random import Random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from ai.ai_model import HansaNN
from ai.observation_encoder import ObservationEncoder
from game.action_validation import state_fingerprint
from game.game_config import GameConfiguration, PlayerControl
from game.game_info import GAME_END_SCORE, Game
from game.persistence import load_game, save_game
from notation.review import ranked_action_values, suggestions
from tools.capture_close_calls import (
    _load_completed_evaluation,
    candidate_record,
    capture_evaluation_step,
    late_game_reasons,
    run,
    scan_evaluations,
    save_evaluation_close_calls,
)
from tests.close_call_storage_fixtures import capture_fixture as main
from training.evaluation_records import load_evaluation_record, save_evaluation_record
from training.near_term_win import generate_near_term_win
from training.practice_positions import trusted_close_call_input


@cache
def _score_witness():
    # Cache the generated board, not the test archives or mutable replay state.
    return generate_near_term_win(14_000_042, max_attempts=2)


from tests.htn_fixtures import rules_of


class FrozenQ:
    def __init__(self, game):
        self.output = torch.full((1, len(game.ai_action_mask())), 3.0)
        groups = suggestions(game, self, len(game.ai_action_mask()))
        for (group, _), score in zip(groups, (22, 21, 20)):
            self.output[0, list(group)] = score

    def forward_q(self, _features):
        if not torch.is_inference_mode_enabled():
            raise AssertionError("Q scoring should not compute gradients")
        return self.output


class CaptureCloseCallTests(unittest.TestCase):
    @staticmethod
    def args(output, saves, **overrides):
        options = dict(
            output=output,
            saves=saves,
            engine_revision="a" * 40,
            max_inputs=5,
            max_states=4,
            score_gap=4,
            city_gap=1,
            markers_remaining=2,
            top=3,
            max_q_gap=2,
            min_best_q=None,
        )
        return SimpleNamespace(**(options | overrides))

    def test_late_gate_uses_map_cities_score_and_marker_supply(self):
        for map_num in (1, 2, 3):
            game = Game(map_num, 4, seed=5)
            settings = dict(score_gap=4, city_gap=1, markers_remaining=2)
            self.assertEqual(late_game_reasons(game, **settings), [])
            game.players[0].score = GAME_END_SCORE - 4
            self.assertEqual(late_game_reasons(game, **settings), ["near_score_limit"])
            game.players[0].score = 0
            game.selected_map.bonus_marker_pool[:] = game.selected_map.bonus_marker_pool[:2]
            self.assertEqual(late_game_reasons(game, **settings), ["near_marker_pool_exhaustion"])
            # Use the map's configured limit, not a hard-coded city count.
            game.selected_map.max_full_cities = 1
            self.assertIn("near_full_city_limit", late_game_reasons(game, **settings))
            game.game_end = True
            self.assertEqual(late_game_reasons(game, **settings), [])

    def test_raw_q_gap_and_all_legal_groups_without_applying_moves(self):
        game = Game(1, 4, seed=5)
        model = FrozenQ(game)
        with patch.object(game, "apply_ai_action", side_effect=AssertionError):
            ranked = candidate_record(game, model, top=3, max_q_gap=2, min_best_q=22)
            self.assertEqual(ranked["top_q_gap"], 2)
            candidates = ranked["candidates"]
            self.assertEqual([c["mean_member_q"] for c in candidates[:3]], [22, 21, 20])
            indices = [a["index"] for c in candidates for a in c["actions"]]
            self.assertEqual(sorted(indices), [i for i, v in enumerate(game.ai_action_mask()) if v])
            self.assertTrue(all("type" in a for c in candidates for a in c["actions"]))
            self.assertIsNone(candidate_record(game, model, top=3, max_q_gap=1.9, min_best_q=None))
            self.assertIsNone(candidate_record(game, model, top=2, max_q_gap=2, min_best_q=23))
            model.output[0, indices[0]] = torch.nan
            with self.assertRaisesRegex(ValueError, "non-finite"):
                candidate_record(game, model, top=2, max_q_gap=2, min_best_q=None)

    def test_ranked_values_reuse_only_matching_board_templates(self):
        first = Game(1, 3, seed=5)
        second = Game(3, 4, seed=7)
        encoder = ObservationEncoder()

        class FeatureQ:
            def forward_q(self, features):
                return features[:, :768]

        model = FeatureQ()

        def assert_same(game):
            self.assertEqual(
                ranked_action_values(game, model, observation=encoder.build(game)),
                ranked_action_values(game, model),
            )

        with patch.object(
            encoder, "_build_structural_template", wraps=encoder._build_structural_template
        ) as build:
            assert_same(first)
            assert_same(second)
            self.assertEqual(build.call_count, 2)

            # Changed owner/phase features are rebuilt even when the board template isn't.
            before = ranked_action_values(first, model, observation=encoder.build(first))
            first.apply_ai_action(
                next(i for i, enabled in enumerate(first.ai_action_mask()) if enabled)
            )
            assert_same(first)
            self.assertNotEqual(
                before, ranked_action_values(first, model, observation=encoder.build(first))
            )
            self.assertEqual(build.call_count, 2)

            first.selected_map.max_full_cities -= 1
            first.mark_observation_structure_changed()
            assert_same(first)
            assert_same(second)
            self.assertEqual(build.call_count, 3)

    def test_candidate_enumerates_legal_choices_once(self):
        game = Game(1, 3, seed=5)
        model = FrozenQ(game)
        with patch.object(game, "get_legal_actions", wraps=game.get_legal_actions) as legal_actions:
            result = candidate_record(game, model, top=3, max_q_gap=2, min_best_q=22)
        self.assertEqual(result["top_q_gap"], 2)
        legal_actions.assert_called_once_with()

    def test_exact_bytes_dedup_header_changes_and_dataset_cap(self):
        game = Game(2, 4, seed=5)
        game.players[0].score = GAME_END_SCORE - 4
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = save_game(game, root / "first.hansa")
            edited = json.loads(source.read_text(encoding="utf-8"))
            edited["metadata"]["created_at"] = "different header timestamp"
            duplicate = root / "duplicate.hansa"
            duplicate.write_text(json.dumps(edited), encoding="utf-8")
            output = root / "captures"
            result = run(self.args(output, [source, duplicate]), FrozenQ(game), "b" * 64)
            self.assertEqual((result["saved"], result["duplicate"]), (1, 1))
            (captured,) = output.glob("state-*")
            self.assertEqual((captured / "position.hansa").read_bytes(), source.read_bytes())
            data = json.loads((captured / "capture.json").read_text(encoding="utf-8"))
            self.assertEqual(data["seed"], 5)
            self.assertEqual(data["top_q_gap"], 2)
            self.assertEqual(data["model_sha256"], "b" * 64)
            self.assertEqual(data["encounter_count"], 2)
            pair = " vs ".join(
                "/".join(sorted({action["type"] for action in group["actions"]}))
                for group in data["candidates"][:2]
            )
            self.assertEqual(
                result["saved_details"],
                {
                    "by_map": {2: 1},
                    "by_player_count": {4: 1},
                    "by_late_game_reason": {"near_score_limit": 1},
                    "by_top_two_action_types": {pair: 1},
                    "average_top_q_gap": 2,
                },
            )

            metadata_path = captured / "capture.json"
            del data["encounter_count"]  # Existing captures imply one original encounter.
            metadata_path.write_text(json.dumps(data), encoding="utf-8")
            game.players[1].score += 1
            distinct = save_game(game, root / "distinct.hansa")
            unused_model = Mock()
            result = run(
                self.args(output, [distinct, duplicate], max_states=1),
                unused_model,
                "c" * 64,
            )
            self.assertEqual(
                (result["examined"], result["duplicate"], result["cap_skipped"]), (2, 1, 1)
            )
            unused_model.forward_q.assert_not_called()
            self.assertEqual(
                result["saved_details"],
                {
                    "by_map": {},
                    "by_player_count": {},
                    "by_late_game_reason": {},
                    "by_top_two_action_types": {},
                    "average_top_q_gap": None,
                },
            )
            self.assertEqual(
                json.loads(metadata_path.read_text(encoding="utf-8")),
                data | {"encounter_count": 2},
            )
            self.assertEqual((captured / "position.hansa").read_bytes(), source.read_bytes())
            result = run(
                self.args(root / "limited", [source, duplicate], max_inputs=1),
                FrozenQ(game),
                "b" * 64,
            )
            self.assertEqual((result["examined"], result["saved"]), (1, 1))

    def test_capture_storage_ignores_message_flags_only_within_current_run(self):
        game = Game(1, 3, seed=8, interactive_errors=True)
        game.players[0].score = GAME_END_SCORE - 1
        quiet = deepcopy(game)
        quiet.set_interactive_errors(False)
        score = deepcopy(quiet)
        score.players[0].score -= 1
        rng = deepcopy(quiet)
        rng.rng.random()
        actor = deepcopy(quiet)
        actor.current_player_index = actor.active_player = 1
        actor.current_player = actor.players[1]
        controller = Random(1234).getstate()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "captures"
            variants = (
                ("ui", game, controller),
                ("quiet", quiet, controller),
                ("score", score, controller),
                ("rng", rng, controller),
                ("controller", quiet, Random(1235).getstate()),
                ("actor", actor, controller),
            )
            inputs = [
                save_game(board, root / f"{name}.hansa", controller_rng_state=state)
                for name, board, state in variants
            ]
            weights = root / "dummy.pth"
            weights.write_bytes(b"synthetic weights")
            model = FrozenQ(game)
            model.load_model, model.eval = Mock(), Mock()
            options = [
                "--output",
                str(output),
                "--engine-revision",
                "a" * 40,
                "--max-q-gap",
                "1",
                "--trusted-mature-model",
                str(weights),
                "--max-states",
                "6",
            ]
            with patch("ai.ai_model.HansaNN", return_value=model):
                with redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(main([*(str(path) for path in inputs), *options]), 0)
                summary = json.loads(stdout.getvalue())
                self.assertEqual((summary["saved"], summary["duplicate"]), (5, 1))
                records = {
                    row["source_save"]: (row, path.parent / "position.hansa")
                    for path in output.glob("state-*/capture.json")
                    for row in [json.loads(path.read_bytes())]
                }
                self.assertEqual(
                    set(records),
                    {"ui.hansa", "score.hansa", "rng.hansa", "controller.hansa", "actor.hansa"},
                )
                recorded_ui, saved_ui = records["ui.hansa"]
                self.assertEqual(recorded_ui["encounter_count"], 2)
                self.assertEqual(saved_ui.read_bytes(), inputs[0].read_bytes())

                # An explicitly selected prior capture can receive another encounter.
                with (
                    patch("tools.capture_close_calls.load_game", wraps=load_game) as loader,
                    redirect_stdout(io.StringIO()) as stdout,
                ):
                    self.assertEqual(
                        main([str(inputs[1]), *options, "--match-capture", saved_ui.parent.name]),
                        0,
                    )
                summary = json.loads(stdout.getvalue())
                self.assertEqual((summary["saved"], summary["duplicate"]), (0, 1))
                self.assertEqual(
                    [
                        call.args[0]
                        for call in loader.call_args_list
                        if call.args[0].parent.name.startswith("state-")
                    ],
                    [saved_ui, saved_ui],
                )
                updated = json.loads(saved_ui.with_name("capture.json").read_bytes())
                self.assertEqual(updated, recorded_ui | {"encounter_count": 3})
                self.assertEqual(saved_ui.read_bytes(), inputs[0].read_bytes())

                # A second command must not read or compare unrelated prior saves.
                with (
                    patch("tools.capture_close_calls.load_game", wraps=load_game) as loader,
                    redirect_stdout(io.StringIO()) as stdout,
                ):
                    self.assertEqual(main([str(inputs[1]), *options]), 0)
                loader.assert_called_once()  # the explicitly supplied quiet file only
                summary = json.loads(stdout.getvalue())
                self.assertEqual((summary["saved"], summary["duplicate"]), (1, 0))

                # If both copies were previously stored, the selected one wins.
                exact_record = next(
                    path
                    for path in output.glob("state-*/capture.json")
                    if json.loads(path.read_bytes())["source_save"] == "quiet.hansa"
                )
                exact_before = exact_record.read_bytes()
                with redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(
                        main([str(inputs[1]), *options, "--match-capture", saved_ui.parent.name]),
                        0,
                    )
                summary = json.loads(stdout.getvalue())
                self.assertEqual((summary["saved"], summary["duplicate"]), (0, 1))
                self.assertEqual(exact_record.read_bytes(), exact_before)
                updated = json.loads(saved_ui.with_name("capture.json").read_bytes())
                self.assertEqual(updated, recorded_ui | {"encounter_count": 4})
                self.assertEqual(saved_ui.read_bytes(), inputs[0].read_bytes())

    def test_failed_encounter_publish_does_not_damage_discovery(self):
        game = Game(1, 4, seed=5)
        game.players[0].score = GAME_END_SCORE - 4
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            root = Path(directory)
            source = save_game(game, root / "first.hansa")
            output = root / "captures"
            args = self.args(output, [source])
            self.assertEqual(run(args, FrozenQ(game), "b" * 64)["saved"], 1)
            (record,) = output.glob("state-*/capture.json")
            previous = record.read_bytes()
            with patch.object(Path, "replace", side_effect=OSError("interrupted")):
                result = run(args, Mock(), "b" * 64)
            self.assertEqual((result["invalid"], result["duplicate"]), (1, 0))
            self.assertEqual(record.read_bytes(), previous)
            self.assertEqual(list(output.glob(".capture-*")), [])

    def test_symlinked_state_directory_and_bad_metadata_fail_closed(self):
        game = Game(1, 4, seed=5)
        game.players[0].score = GAME_END_SCORE - 4
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            root = Path(directory)
            source = save_game(game, root / "first.hansa")
            output = root / "captures"
            args = self.args(output, [source])
            self.assertEqual(run(args, FrozenQ(game), "b" * 64)["saved"], 1)
            (captured,) = output.glob("state-*")
            record = captured / "capture.json"
            original = record.read_bytes()
            outside = root / "outside"
            captured.rename(outside)
            try:
                captured.symlink_to(outside, target_is_directory=True)
            except OSError as error:
                self.skipTest(f"Directory symlinks are unavailable: {error}")
            invalid = run(args, Mock(), "b" * 64)
            self.assertEqual((invalid["invalid"], invalid["saved"]), (1, 0))
            self.assertEqual((outside / "capture.json").read_bytes(), original)
            self.assertEqual(list(output.iterdir()), [captured])

            captured.unlink()
            outside.rename(captured)
            for contents in (None, "not JSON", "{}"):
                with self.subTest(contents=contents):
                    if contents is None:
                        record.unlink()
                    else:
                        record.write_text(contents, encoding="utf-8")
                    invalid = run(args, Mock(), "b" * 64)
                    self.assertEqual((invalid["invalid"], invalid["saved"]), (1, 0))
                    self.assertEqual(list(output.iterdir()), [captured])
                    self.assertEqual(
                        record.read_text(encoding="utf-8") if record.exists() else None, contents
                    )
                    self.assertEqual(
                        (captured / "position.hansa").read_bytes(), source.read_bytes()
                    )

    def test_selected_capture_rejects_missing_invalid_or_linked_metadata(self):
        game = Game(1, 3, seed=8)
        game.players[0].score = GAME_END_SCORE - 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "captures"
            save = save_game(game, root / "first.hansa")
            args = self.args(output, [save])
            self.assertEqual(run(args, FrozenQ(game), "b" * 64)["saved"], 1)
            (capture,) = output.iterdir()
            args.match_capture = ""
            with self.assertRaisesRegex(ValueError, "Choose a trusted state folder"):
                run(args, Mock(), "b" * 64)
            args.match_capture = capture.name
            record = capture / "capture.json"
            contents = record.read_bytes()
            record.unlink()
            with self.assertRaisesRegex(ValueError, "Invalid existing capture record"):
                run(args, Mock(), "b" * 64)
            record.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                run(args, Mock(), "b" * 64)
            outside = root / "outside.json"
            record.unlink()
            outside.write_bytes(contents)
            try:
                record.symlink_to(outside)
            except OSError as error:
                self.skipTest(f"File symlinks are unavailable: {error}")
            with self.assertRaisesRegex(ValueError, "Invalid existing capture record"):
                run(args, Mock(), "b" * 64)
            self.assertEqual(outside.read_bytes(), contents)
            self.assertEqual(list(output.iterdir()), [capture])
            self.assertEqual((capture / "position.hansa").read_bytes(), save.read_bytes())

    def test_bad_stored_position_never_changes_encounter_metadata(self):
        game = Game(1, 4, seed=5)
        game.players[0].score = GAME_END_SCORE - 4
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            root = Path(directory)
            source = save_game(game, root / "first.hansa")
            output = root / "captures"
            args = self.args(output, [source])
            self.assertEqual(run(args, FrozenQ(game), "b" * 64)["saved"], 1)
            (captured,) = output.glob("state-*")
            record = captured / "capture.json"
            original_record = record.read_bytes()
            position = captured / "position.hansa"

            # Keep the original claimed fingerprint but replace the payload.
            modified = json.loads(position.read_text(encoding="utf-8"))
            modified["payload"] = "Y29ycnVwdA=="
            position.write_text(json.dumps(modified), encoding="utf-8")
            self.assertEqual(run(args, Mock(), "b" * 64)["invalid"], 1)
            self.assertEqual(record.read_bytes(), original_record)

            modified = json.loads(source.read_text(encoding="utf-8"))
            modified["metadata"]["map_num"] = 2
            position.write_text(json.dumps(modified), encoding="utf-8")
            self.assertEqual(run(args, Mock(), "b" * 64)["invalid"], 1)
            self.assertEqual(record.read_bytes(), original_record)

            position.unlink()
            self.assertEqual(run(args, Mock(), "b" * 64)["invalid"], 1)
            self.assertEqual(record.read_bytes(), original_record)

            try:
                position.symlink_to(source)
            except OSError:
                return
            self.assertEqual(run(args, Mock(), "b" * 64)["invalid"], 1)
            self.assertEqual(record.read_bytes(), original_record)
            self.assertEqual(list(output.iterdir()), [captured])

    def test_storage_uses_only_the_explicit_model_for_a_save_with_ai_seats(self):
        game = Game(1, 4, seed=5)
        game.configuration = GameConfiguration(
            player_count=4, player_controls=(PlayerControl.EASY,) + (PlayerControl.HUMAN,) * 3
        )
        game.players[0].score = GAME_END_SCORE - 4
        model = FrozenQ(game)
        model.load_model = Mock(
            side_effect=lambda source: self.assertEqual(source.read(), b"weights")
        )
        model.eval = Mock()
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            position = save_game(game, root / "ai-seats.hansa")
            weights = root / "trusted.pth"
            weights.write_bytes(b"weights")
            with (
                patch("ai.ai_model.HansaNN", return_value=model),
                patch.object(GameConfiguration, "_load_ai_model", side_effect=AssertionError),
            ):
                self.assertEqual(
                    main(
                        [
                            str(position),
                            "--output",
                            str(root / "out"),
                            "--engine-revision",
                            "a" * 40,
                            "--max-q-gap",
                            "1",
                            "--trusted-mature-model",
                            str(weights),
                        ]
                    ),
                    0,
                )
            model.load_model.assert_called_once()
            model.eval.assert_called_once()
            (record,) = (root / "out").glob("state-*/capture.json")
            self.assertEqual(
                json.loads(record.read_text(encoding="utf-8"))["model_sha256"],
                hashlib.sha256(b"weights").hexdigest(),
            )

    def test_storage_preserves_each_raw_q_and_exact_late_position(self):
        position = (
            Path(__file__).resolve().parents[1]
            / "training_data/generated/evaluation/map1_4p_near_score/near_score"
            / "map_1/4_players/state-e7924a8d348ee093.hansa"
        )
        game = load_game(position, restore_ai_model=False)
        model = HansaNN()
        groups = [group for group, _ in suggestions(game, model, len(game.ai_action_mask()))]
        alias_group = next(group for group in groups if len(group) > 1)
        others = [group for group in groups if group != alias_group]
        with torch.no_grad():
            model.layer3.weight.zero_()
            bias = model.layer3.bias
            bias.fill_(3)
            bias[list(alias_group)] = 22
            bias[alias_group[0]] = 23
            bias[alias_group[1]] = 21
            bias[list(others[0])] = 21
            bias[list(others[1])] = 20
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            model_path = model.save_model(root / "synthetic.pth")
            output = root / "captures"
            self.assertEqual(
                main(
                    [
                        str(position),
                        "--output",
                        str(output),
                        "--engine-revision",
                        "a" * 40,
                        "--max-q-gap",
                        "2",
                        "--top",
                        "3",
                        "--trusted-mature-model",
                        str(model_path),
                    ]
                ),
                0,
            )
            (record_path,) = output.glob("state-*/capture.json")
            record = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(
                record_path.with_name("position.hansa").read_bytes(), position.read_bytes()
            )

        self.assertIn("near_score_limit", record["late_game_reasons"])
        self.assertEqual(record["top_q_gap"], 2)
        candidates = record["candidates"]
        self.assertEqual([c["mean_member_q"] for c in candidates[:3]], [22, 21, 20])
        self.assertEqual(
            {a["index"]: a["raw_q"] for c in candidates for a in c["actions"]},
            {
                i: float(bias[i].detach())
                for i, enabled in enumerate(game.ai_action_mask())
                if enabled
            },
        )
        self.assertEqual([a["raw_q"] for a in candidates[0]["actions"][:2]], [23, 21])

    def test_historical_evaluation_storage_reconstructs_one_exact_pre_action_position(self):
        witness = deepcopy(_score_witness())
        full_trace = witness.action_indices
        step = len(full_trace) - 1
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            record = self._archive(root, witness.game, full_trace)
            start = next((root / "archive" / "starts").glob("*.hansa"))
            expected = load_game(start, restore_ai_model=False)
            expected.set_interactive_errors(False)
            for index in full_trace[:step]:
                expected.apply_ai_action(index)
            model = FrozenQ(expected)
            model.load_model, model.eval = Mock(), Mock()
            weights = root / "synthetic.pth"
            weights.write_bytes(b"stub model")
            output = root / "captures"
            with patch("ai.ai_model.HansaNN", return_value=model):
                result = main(
                    [
                        "--evaluation-record",
                        str(record),
                        "--after-interactions",
                        str(step),
                        "--output",
                        str(output),
                        "--engine-revision",
                        "a" * 40,
                        "--trusted-mature-model",
                        str(weights),
                        "--max-q-gap",
                        "2",
                        "--top",
                        "3",
                    ]
                )
            self.assertEqual(result, 0)
            (capture,) = output.glob("state-*/capture.json")
            actual = load_game(capture.with_name("position.hansa"), restore_ai_model=False)
            # Round-trip the independently replayed position through the same save normalizer.
            expected = load_game(
                save_game(expected, root / "expected.hansa"), restore_ai_model=False
            )
            self.assertEqual(state_fingerprint(actual), state_fingerprint(expected))
            self.assertIn(
                full_trace[step],
                [index for index, legal in enumerate(actual.ai_action_mask()) if legal],
            )
            metadata = json.loads(capture.read_text())
            self.assertEqual(
                metadata["source_evaluation"],
                {
                    "record": record.name,
                    "archive_sha256": hashlib.sha256(record.read_bytes()).hexdigest(),
                    "start_sha256": start.stem,
                    "after_interactions": step,
                    "recorded_action_index": full_trace[step],
                },
            )
            expected_q = {
                index: model.output[0][index].item()
                for index, legal in enumerate(expected.ai_action_mask())
                if legal
            }
            self.assertEqual(
                {
                    a["index"]: a["raw_q"]
                    for group in metadata["candidates"]
                    for a in group["actions"]
                },
                expected_q,
            )

    def test_lists_verified_late_steps_without_model_or_output(self):
        witness = deepcopy(_score_witness())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self._archive(root, witness.game, witness.action_indices)
            original_files = set(root.rglob("*"))
            listing = [
                "--evaluation-record",
                str(archive),
                "--list-late-steps",
                "--max-inputs",
                "1",
            ]
            with patch("ai.ai_model.HansaNN") as model, redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(listing), 0)
            model.assert_not_called()
            steps = json.loads(stdout.getvalue())
            self.assertEqual(len(steps), 1)
            self.assertEqual(steps[0]["after_interactions"], 0)
            self.assertIn("near_score_limit", steps[0]["reasons"])
            self.assertEqual(set(root.rglob("*")), original_files)

            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(listing[:-2]), 0)
            all_steps = json.loads(stdout.getvalue())
            # The three intermediate decisions are Move responses, not normal actions.
            self.assertEqual(
                [item["after_interactions"] for item in all_steps],
                [0, len(witness.action_indices) - 1],
            )
            self.assertEqual(all_steps[0], steps[0])

            for options in (
                ["--list-late-steps"],
                listing + ["--after-interactions", "0"],
                listing + ["some-save.hansa"],
                listing + ["--max-inputs", "0"],
            ):
                with (
                    self.subTest(options=options),
                    redirect_stdout(io.StringIO()) as stdout,
                    self.assertRaises(SystemExit) as error,
                ):
                    main(options)
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(stdout.getvalue(), "")

            invalid = self._archive(root, witness.game, witness.action_indices[:-1])
            listing[1] = str(invalid)
            with (
                patch("ai.ai_model.HansaNN") as model,
                redirect_stdout(io.StringIO()) as stdout,
                self.assertRaises(SystemExit) as error,
            ):
                main(listing)
            model.assert_not_called()
            self.assertEqual(error.exception.code, 1)
            self.assertEqual(stdout.getvalue(), "")

    def test_batch_close_scan_keeps_results_around_a_damaged_gzip_archive(self):
        witness = _score_witness()
        with tempfile.TemporaryDirectory() as directory:
            archive = self._archive(Path(directory), witness.game, witness.action_indices)
            later = archive.with_name(f"later-{archive.name}")
            later.write_bytes(archive.read_bytes())
            damaged = archive.with_name("damaged.json.gz")
            # Keep a valid gzip header but use an invalid DEFLATE block.
            damaged.write_bytes(gzip.compress(b"x")[:10] + b"\xff" + bytes(8))
            args = SimpleNamespace(
                evaluation_record=[archive, damaged, later],
                max_inputs=1,
                score_gap=100,
                city_gap=1,
                markers_remaining=2,
                top=2,
                max_q_gap=1,
                min_best_q=None,
            )
            with patch(
                "tools.capture_close_calls.candidate_record",
                return_value={"candidates": [], "top_q_gap": 0.25},
            ) as scorer:
                report = scan_evaluations(args, object())

        self.assertEqual(scorer.call_count, 2)
        self.assertEqual(report["summary"]["archives_rejected"], 1)
        self.assertEqual(report["summary"]["close_calls"], 2)
        first, rejected, last = report["archives"]
        self.assertEqual(first["close_calls"][0]["after_interactions"], 0)
        self.assertEqual(last["close_calls"][0]["after_interactions"], 0)
        self.assertIn("Could not decompress evaluation archive", rejected["error"])

    def test_batch_close_scan_then_explicit_capture_preserves_archives(self):
        witness = deepcopy(_score_witness())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self._archive(root, witness.game, witness.action_indices)
            broken_record = json.loads(gzip.decompress(archive.read_bytes()))
            del broken_record["scores"]
            raw = json.dumps(broken_record).encode()
            digest = hashlib.sha256(raw).hexdigest()[:16]
            broken = archive.with_name(f"game-missing-scores-{digest}.json.gz")
            broken.write_bytes(gzip.compress(raw))
            invalid = self._archive(root, witness.game, witness.action_indices[:-1])
            mission = self._archive(root, Game(1, 3, seed=5, use_mission_cards=True), ())
            weights = root / "synthetic.pth"
            weights.write_bytes(b"synthetic fixture")
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            model = FrozenQ(witness.game)
            model.load_model, model.eval = Mock(), Mock()
            played_index = witness.action_indices[0]
            groups = [
                group
                for group, _ in suggestions(witness.game, model, len(witness.game.ai_action_mask()))
            ]
            played_group = next(group for group in groups if played_index in group)
            other_groups = [group for group in groups if played_index not in group]
            model.output.fill_(0)
            model.output[0, list(other_groups[0])] = 22
            model.output[0, list(other_groups[1])] = 21
            model.output[0, list(played_group)] = 19
            model.output[0, played_index] = 17
            scoring = ["--trusted-mature-model", str(weights), "--max-q-gap", "1", "--top", "2"]
            with (
                patch("ai.ai_model.HansaNN", return_value=model),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(
                    main(
                        [
                            "--list-close-steps",
                            "--max-inputs",
                            "1",
                            "--max-archives",
                            "4",
                            "--evaluation-record",
                            str(broken),
                            "--evaluation-record",
                            str(archive),
                            "--evaluation-record",
                            str(invalid),
                            "--evaluation-record",
                            str(mission),
                            *scoring,
                        ]
                    ),
                    1,
                )
            report = json.loads(output.getvalue())
            self.assertEqual(
                report["summary"],
                dict(
                    archives_checked=4,
                    archives_rejected=3,
                    positions_scored=1,
                    positions_skipped_at_limit=1,
                    close_calls=1,
                ),
            )
            malformed, completed, unfinished, hidden = report["archives"]
            self.assertEqual(completed["positions_skipped_at_limit"], 1)
            for rejected in (malformed, unfinished, hidden):
                self.assertEqual(rejected["positions_skipped_at_limit"], 0)
            self.assertIn("invalid or missing fields", malformed["error"])
            self.assertNotIn("recorded_result", malformed)
            selected = completed["close_calls"][0]
            step = selected["after_interactions"]
            self.assertEqual(step, 0)
            self.assertEqual(selected["recorded_action_index"], played_index)
            played = selected["recorded_action"]
            self.assertEqual(
                (played["index"], played["rank"], played["raw_q"]), (played_index, 3, 17)
            )
            self.assertEqual(played["mean_member_q"], 18)
            self.assertTrue(played["type"])
            self.assertEqual([group["rank"] for group in selected["top_candidates"]], [1, 2])
            self.assertEqual(
                completed["recorded_result"],
                {"final_scores": [26, 30, 26], "winner_seats": [2]},
            )
            self.assertNotIn("recorded_result", unfinished)
            archive_sha = completed["archive_sha256"]
            self.assertIn("hidden Mission Cards", hidden["error"])
            self.assertEqual(before, {p: p.read_bytes() for p in root.rglob("*") if p.is_file()})
            target = root / "review-only"
            with patch("ai.ai_model.HansaNN", return_value=model), redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(
                        [
                            "--evaluation-record",
                            str(archive),
                            "--after-interactions",
                            str(step),
                            "--expected-archive-sha256",
                            archive_sha,
                            "--output",
                            str(target),
                            "--engine-revision",
                            "a" * 40,
                            *scoring,
                        ]
                    ),
                    0,
                )
            (metadata,) = target.glob("state-*/capture.json")
            saved = load_game(metadata.with_name("position.hansa"), restore_ai_model=False)
            recorded = json.loads(metadata.read_text())["source_evaluation"]
            self.assertEqual(recorded["archive_sha256"], archive_sha)
            self.assertEqual(recorded["recorded_action_index"], selected["recorded_action_index"])
            start = load_game(
                root / "archive" / "starts" / (recorded["start_sha256"] + ".hansa"),
                restore_ai_model=False,
            )
            start.set_interactive_errors(False)
            start = load_game(save_game(start, root / "expected.hansa"), restore_ai_model=False)
            self.assertEqual(state_fingerprint(saved), state_fingerprint(start))
            self.assertTrue(all(path.read_bytes() == data for path, data in before.items()))

    def test_batch_capture_keeps_only_bounded_review_positions(self):
        witness = deepcopy(_score_witness())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self._archive(root, witness.game, witness.action_indices)
            duplicate = archive.with_name("game-copy-" + archive.name.rsplit("-", 1)[1])
            duplicate.write_bytes(archive.read_bytes())
            unfinished = self._archive(root, witness.game, witness.action_indices[:-1])
            weights = root / "synthetic.pth"
            weights.write_bytes(b"synthetic fixture")
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            model = FrozenQ(witness.game)
            model.output.fill_(0)
            model.load_model, model.eval = Mock(), Mock()
            options = [
                "--save-close-steps",
                "--max-inputs",
                "2",
                "--max-states",
                "1",
                "--max-archives",
                "3",
                "--trusted-mature-model",
                str(weights),
                "--engine-revision",
                "a" * 40,
                "--max-q-gap",
                "0",
            ]
            for item in (archive, duplicate, unfinished):
                options.extend(("--evaluation-record", str(item)))
            with (
                patch("tools.capture_close_calls.ROOT", root),
                patch("ai.ai_model.HansaNN", return_value=model),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(main(options), 1)
            report = json.loads(output.getvalue())
            self.assertEqual(report["summary"]["archives_rejected"], 1)
            self.assertEqual(report["summary"]["positions_scored"], 4)
            review = root / "training_output" / "review_only_close_calls"
            self.assertEqual(
                report["storage"],
                dict(directory=str(review), saved=1, duplicate=1, invalid=0, cap_skipped=2),
            )
            (metadata,) = review.glob("state-*/capture.json")
            saved = json.loads(metadata.read_text())
            self.assertEqual(saved["encounter_count"], 2)
            self.assertEqual(saved["source_evaluation"]["after_interactions"], 0)
            self.assertEqual(saved["source_evaluation"]["record"], archive.name)
            self.assertFalse((root / "training_data").exists())
            with self.assertRaisesRegex(ValueError, "Evaluation or unverified capture"):
                trusted_close_call_input(metadata.with_name("position.hansa"))
            self.assertTrue(all(path.read_bytes() == data for path, data in before.items()))

    def test_prioritized_batch_capture_prefers_top_two_gap_and_later_ties(self):
        witness = deepcopy(_score_witness())
        for gaps, max_inputs in (((0.5, 0.1), 2), ((0.1, 0.1), 2), ((0.5, 0.1), 1)):
            with (
                self.subTest(gaps=gaps, max_inputs=max_inputs),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                archive = self._archive(root, witness.game, witness.action_indices)
                duplicate = archive.with_name("copy-" + archive.name)
                duplicate.write_bytes(archive.read_bytes())
                model = FrozenQ(witness.game)
                model.output.fill_(0)
                options = self.args(
                    root,
                    [],
                    prefer_closest=True,
                    max_states=1,
                    max_inputs=max_inputs,
                    evaluation_record=[archive, duplicate],
                )
                # Every scanned game has the same two eligible steps. At top=3,
                # step one has a wider top-three span but the tighter top-two gap.
                values = iter(list(zip(gaps[-max_inputs:], (0.6, 1.5)[-max_inputs:])) * 2)

                def rank(state, active_model, **kwargs):
                    value = candidate_record(state, active_model, **kwargs)
                    self.assertIsNotNone(value)
                    gap, span = next(values)
                    value["top_q_gap"] = span
                    for group, score in zip(value["candidates"], (0.0, -gap, -span)):
                        group["mean_member_q"] = score
                        for action in group["actions"]:
                            action["raw_q"] = score
                    return value

                with (
                    patch("tools.capture_close_calls.ROOT", root),
                    patch("tools.capture_close_calls.candidate_record", side_effect=rank) as score,
                ):
                    report = save_evaluation_close_calls(options, model, "b" * 64)
                self.assertEqual(report["summary"]["archives_rejected"], 0)
                self.assertEqual(score.call_count, 2 * max_inputs)
                self.assertEqual(
                    report["summary"]["positions_skipped_at_limit"], 2 * (2 - max_inputs)
                )
                self.assertEqual(report["storage"]["saved"], 1)
                self.assertEqual(report["storage"]["duplicate"], 1)
                self.assertEqual(report["storage"]["cap_skipped"], 2 * (max_inputs - 1))
                review = root / "training_output" / "review_only_close_calls"
                (metadata,) = review.glob("state-*/capture.json")
                saved = json.loads(metadata.read_text(encoding="utf-8"))
                self.assertEqual(saved["source_evaluation"]["after_interactions"], 4)
                self.assertEqual(saved["encounter_count"], 2)

    def test_closest_batch_capture_compares_distinct_archives_without_rescoring(self):
        witness = _score_witness()
        later_game = deepcopy(witness.game)
        # Give a non-acting player a different, conserved stock/supply split.
        bystander = max(
            (player for player in later_game.players if player is not later_game.current_player),
            key=lambda player: player.general_stock_squares,
        )
        self.assertGreater(bystander.general_stock_squares, 0)
        bystander.general_stock_squares -= 1
        bystander.personal_supply_squares += 1

        for prefer_closest, expected_gap in ((False, 0.5), (True, 0.1)):
            with (
                self.subTest(prefer_closest=prefer_closest),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                earlier = self._archive(root, witness.game, witness.action_indices)
                later = self._archive(root, later_game, witness.action_indices)
                self.assertNotEqual(earlier, later)
                before = {
                    path: path.read_bytes()
                    for path in (root / "archive").rglob("*")
                    if path.is_file()
                }
                model = FrozenQ(witness.game)
                model.output.fill_(0)
                options = self.args(
                    root,
                    [],
                    evaluation_record=[earlier, later],
                    max_inputs=2,
                    max_states=1,
                    prefer_closest=prefer_closest,
                )
                # The last step has a wider top-three spread but the closest top two.
                gaps = iter(((0.5, 0.6), (0.4, 0.6), (0.2, 1.5), (0.1, 1.5)))

                def rank(state, active_model, **kwargs):
                    ranked = candidate_record(state, active_model, **kwargs)
                    self.assertIsNotNone(ranked)
                    gap, spread = next(gaps)
                    ranked["top_q_gap"] = spread
                    for group, value in zip(ranked["candidates"], (0.0, -gap, -spread)):
                        group["mean_member_q"] = value
                        for action in group["actions"]:
                            action["raw_q"] = value
                    return ranked

                with (
                    patch("tools.capture_close_calls.ROOT", root),
                    patch("tools.capture_close_calls.candidate_record", side_effect=rank) as score,
                ):
                    report = save_evaluation_close_calls(options, model, "b" * 64)
                self.assertEqual(report["summary"]["archives_rejected"], 0)
                self.assertEqual(score.call_count, 4)
                self.assertEqual(report["storage"]["saved"], 1)
                self.assertEqual(report["storage"]["cap_skipped"], 3)
                (metadata,) = root.glob(
                    "training_output/review_only_close_calls/state-*/capture.json"
                )
                saved = json.loads(metadata.read_text(encoding="utf-8"))
                self.assertEqual(
                    saved["source_evaluation"]["record"],
                    (later if prefer_closest else earlier).name,
                )
                best, second = saved["candidates"][:2]
                self.assertAlmostEqual(
                    best["mean_member_q"] - second["mean_member_q"], expected_gap
                )
                self.assertTrue(all(path.read_bytes() == data for path, data in before.items()))

    def test_batch_counts_a_display_variant_of_an_existing_capture(self):
        game = Game(1, 3, seed=8, interactive_errors=True)
        game.players[0].score = GAME_END_SCORE - 1
        quiet = deepcopy(game)
        quiet.set_interactive_errors(False)
        model = FrozenQ(game)
        ranked = candidate_record(game, model, top=3, max_q_gap=2, min_best_q=None)
        self.assertIsNotNone(ranked)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "captures"
            controller = Random(1234).getstate()
            original = save_game(game, root / "first.hansa", controller_rng_state=controller)
            variant = save_game(quiet, root / "quiet.hansa", controller_rng_state=controller)
            original_args = self.args(output, [original])
            self.assertEqual(run(original_args, model, "b" * 64)["saved"], 1)
            known_positions = {}
            with patch("tools.capture_close_calls.candidate_record") as score:
                for args in (original_args, self.args(output, [variant])):
                    result = run(
                        args,
                        model,
                        "b" * 64,
                        ranked=ranked,
                        known_positions=known_positions,
                    )
                    self.assertEqual((result["saved"], result["duplicate"]), (0, 1))
            score.assert_not_called()
            (metadata,) = output.glob("state-*/capture.json")
            first = json.loads(metadata.read_text())
            self.assertEqual(first["encounter_count"], 3)
            saved_bytes = metadata.with_name("position.hansa").read_bytes()
            # Ordinary multi-save capture must also reuse an exact prior match
            # for a later display variant, both at capacity and with room to save.
            with patch("tools.capture_close_calls.candidate_record", return_value=ranked) as score:
                for limit in (1, 2):
                    result = run(
                        self.args(output, [original, variant], max_states=limit),
                        model,
                        "b" * 64,
                    )
                    self.assertEqual(
                        (result["saved"], result["duplicate"], result["cap_skipped"]),
                        (0, 2, 0),
                    )
            score.assert_not_called()
            self.assertEqual(list(output.glob("state-*/capture.json")), [metadata])
            self.assertEqual(json.loads(metadata.read_text()), first | {"encounter_count": 7})
            self.assertEqual(metadata.with_name("position.hansa").read_bytes(), saved_bytes)

    def test_late_step_cli_reads_compressed_archive_once(self):
        witness = deepcopy(_score_witness())
        with tempfile.TemporaryDirectory() as directory:
            archive = self._archive(Path(directory), witness.game, witness.action_indices)
            original_read = Path.read_bytes
            archive_reads = []
            archive_bytes = original_read(archive)
            original_hash = hashlib.sha256
            archive_hashes = []

            def count_archive_hashes(data=b""):
                if data == archive_bytes:
                    archive_hashes.append(data)
                return original_hash(data)

            def count_archive_reads(path):
                if path == archive:
                    archive_reads.append(path)
                return original_read(path)

            with (
                patch.object(Path, "read_bytes", count_archive_reads),
                patch.object(hashlib, "sha256", count_archive_hashes),
                redirect_stdout(io.StringIO()) as stdout,
            ):
                self.assertEqual(
                    main(["--evaluation-record", str(archive), "--list-late-steps"]), 0
                )
            self.assertTrue(json.loads(stdout.getvalue()))
            self.assertEqual(archive_reads, [archive])
            self.assertEqual(archive_hashes, [archive_bytes])

            archive_hashes.clear()
            with patch.object(hashlib, "sha256", count_archive_hashes):
                load_evaluation_record(archive, restore_ai_model=False)
            self.assertEqual(archive_hashes, [])

    def test_changed_archive_is_rejected_before_loading_archive(self):
        original_sha = hashlib.sha256(b"original archive").hexdigest()
        options = SimpleNamespace(
            evaluation_record=Path("unneeded.json.gz"), expected_archive_sha256=original_sha
        )
        with (
            patch.object(Path, "read_bytes", return_value=b"replacement archive"),
            patch("training.evaluation_records.load_game") as loader,
            self.assertRaisesRegex(ValueError, "archive changed since selection"),
        ):
            _load_completed_evaluation(options)
        loader.assert_not_called()

    def test_late_step_listing_rejects_invalid_archive_fields_without_a_traceback(self):
        options = ["--evaluation-record", "unused.json.gz", "--list-late-steps"]
        with (
            patch.object(Path, "read_bytes", return_value=b"fixture"),
            patch(
                "tools.capture_close_calls.load_evaluation_record_with_digest",
                return_value=("a" * 64, {}, None),
            ),
            redirect_stdout(io.StringIO()) as output,
            redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit) as exit_status,
        ):
            main(options)
        self.assertEqual(exit_status.exception.code, 1)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("Evaluation archive has invalid or missing fields", errors.getvalue())

    def test_evaluation_bridge_rejects_partial_corrupt_and_mission_inputs_before_scoring(self):
        witness = deepcopy(_score_witness())
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            cut_off = self._archive(root, witness.game, witness.action_indices[:-1], "action_limit")
            false_completion = self._archive(root, witness.game, witness.action_indices[:-1])
            corrupt = self._archive(root, witness.game, witness.action_indices)
            corrupt.write_bytes(corrupt.read_bytes()[:-8])
            mission = self._archive(root, Game(1, 3, seed=5, use_mission_cards=True), ())
            model = Mock()
            for path, error, text in (
                (cut_off, ValueError, "requires a completed evaluation"),
                (false_completion, ValueError, "did not reach"),
                (corrupt, EOFError, "end-of-stream"),
                (mission, ValueError, "hidden Mission Cards"),
            ):
                with self.subTest(path=path.name):
                    output = root / "captures"
                    with self.assertRaisesRegex(error, text):
                        capture_evaluation_step(
                            self.args(output, [], evaluation_record=path, after_interactions=0),
                            model,
                            "b" * 64,
                        )
                    self.assertFalse(output.exists())
            model.forward_q.assert_not_called()

    @staticmethod
    def _archive(root, game, trace, reason="normal"):
        start = save_game(game, root / "start.hansa")
        end = deepcopy(game)
        end.set_interactive_errors(False)
        for index in trace:
            end.apply_ai_action(index)
        trajectory = SimpleNamespace(
            seat_tiers=[1] * len(game.players),
            action_trace=trace,
            **rules_of(game),
            final_scores=[player.final_score for player in end.players],
            winner_indices=[p.order - 1 for p in end.end_the_game()] if end.game_end else [],
        )
        row = {
            "batch#": 1,
            "game#": 1,
            "run": "evaluation_mid_late_end",
            "scenario": "near_score",
            "map": game.map_num,
            "player_count": len(game.players),
            "evaluation_suite_version": "test",
            "state_seed": game.seed,
            "action_seed": 1,
            "retry_count": 0,
            "completion_reason": reason,
        }
        return save_evaluation_record(root / "archive", start, trajectory, row)

    def test_show_capture_uses_saved_choices_without_a_model(self):
        game = Game(1, 3, seed=8)
        game.players[0].score = GAME_END_SCORE - 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = save_game(game, root / "first.hansa")
            output = root / "captures"
            model = FrozenQ(game)
            chosen = candidate_record(game, model, top=3, max_q_gap=2, min_best_q=None)
            played = chosen["candidates"][1]["actions"][0]["index"]
            archive_sha = hashlib.sha256(b"synthetic archive").hexdigest()
            result = run(
                self.args(output, [source]),
                model,
                "b" * 64,
                source_evaluation={
                    "archive_sha256": archive_sha,
                    "recorded_action_index": played,
                },
            )
            self.assertEqual(result["saved"], 1)
            (folder,) = output.iterdir()
            before = {path.name: path.read_bytes() for path in folder.iterdir()}
            with patch("ai.ai_model.HansaNN") as loader, redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["--show-capture", str(folder)]), 0)
            loader.assert_not_called()
            saved_position_sha = json.loads(before["capture.json"])["state_payload_sha256"]
            self.assertIn(f"Saved position SHA-256: {saved_position_sha}", stdout.getvalue())
            self.assertIn(
                f"Recorded archive SHA-256 (from capture): {archive_sha}", stdout.getvalue()
            )
            self.assertIn(f"Recorded action index: {played}", stdout.getvalue().splitlines())
            self.assertIn("Map 1, 3 players", stdout.getvalue())
            self.assertIn("near the score limit", stdout.getvalue())
            self.assertIn("Gap across top 3 choices: 2.000 raw Q", stdout.getvalue())
            self.assertIn(
                "Move actually played: Place trader Emden-Osnabruck.1",
                stdout.getvalue().splitlines(),
            )
            self.assertEqual(before, {path.name: path.read_bytes() for path in folder.iterdir()})

            # Fail without printing earlier, valid candidates if a later one is illegal.
            bad_capture = json.loads(before["capture.json"])
            illegal = next(
                index for index, enabled in enumerate(game.ai_action_mask()) if not enabled
            )
            bad_capture["candidates"][2]["actions"][0]["index"] = illegal
            game.players[0].score -= 1
            foreign = save_game(game, root / "foreign.hansa").read_bytes()
            for changes, message in (
                ({"position.hansa": foreign}, "does not match the expected position"),
                ({"position.hansa": b"{not valid JSON"}, "Could not read saved game"),
                (
                    {"capture.json": json.dumps(bad_capture).encode()},
                    "move that is not legal",
                ),
            ):
                with self.subTest(message=message):
                    inputs = before | changes
                    for name, contents in inputs.items():
                        (folder / name).write_bytes(contents)
                    with (
                        patch("ai.ai_model.HansaNN") as loader,
                        redirect_stdout(io.StringIO()) as stdout,
                        redirect_stderr(io.StringIO()) as errors,
                        self.assertRaises(SystemExit) as rejected,
                    ):
                        main(["--show-capture", str(folder)])
                    loader.assert_not_called()
                    self.assertEqual(rejected.exception.code, 1)
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertIn(message, errors.getvalue())
                    self.assertEqual(
                        {name: (folder / name).read_bytes() for name in inputs}, inputs
                    )

    def test_invalid_state_writes_no_record_and_missing_mature_model_gate_stops(self):
        game = Game(1, 4, seed=5)
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            root = Path(directory)
            invalid = root / "broken.hansa"
            invalid.write_text("not a snapshot", encoding="utf-8")
            output = root / "captures"
            result = run(self.args(output, [invalid]), FrozenQ(game), "b" * 64)
            self.assertEqual(result["invalid"], 1)
            self.assertEqual(list(output.iterdir()), [])
            with self.assertRaises(SystemExit):
                main(
                    [
                        str(invalid),
                        "--output",
                        str(output),
                        "--engine-revision",
                        "a" * 40,
                        "--max-q-gap",
                        "2",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
