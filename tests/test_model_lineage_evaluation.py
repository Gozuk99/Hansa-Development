import csv
from hashlib import sha256
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import torch

from ai.ai_model import HansaNN
from game.game_actions import InvalidActionError
from game.persistence import load_game
from tests.action_helpers import evaluation_state
from tools.evaluate_model_lineage import (
    DISCOVERY_FIELDS,
    EVALUATION_ACTION_LIMIT,
    GAME_DETAIL_FIELDS,
    HEAD_TO_HEAD_FIELDS,
    HEAD_TO_HEAD_SELECTION_CONFIGURATIONS,
    RUN_CONFIG_FILENAME,
    STANDARD_FAILURE_DIRECTORY,
    SUMMARY_FIELDS,
    FixedTierHeadToHeadTrainer,
    GreedyHeadToHeadTrainer,
    ModelArtifact,
    T0_SELECTION_MODE,
    T5_SELECTION_MODE,
    TierFiveHeadToHeadTrainer,
    _completed_head_to_head_states,
    _head_to_head_detail,
    _lineage_run_config,
    _load_frozen_model,
    _standard_coverage_complete,
    _write_csv,
    _attempt_failure_recorder,
    captured_failed_attempts,
    discover_models,
    evaluate_head_to_head_pair,
    mirrored_seat_ownership,
    run_lineage_evaluation,
    summarize_head_to_head,
    summarize_standard,
)
from tools.evaluation_suite import (
    CURRENT_EVALUATION_RULES_PROTOCOL,
    PREVIOUS_EVALUATION_RULES_PROTOCOL,
)
from tools.evaluation_turns import TurnRecords
from training.curriculum import ACTION_SEED_OFFSET, EVALUATION_RETRY_LIMIT, CurriculumRunner
from training.self_play import IncompleteGameError, SelfPlayTrainer, TrainingConfig


STATE = evaluation_state("map1_3p_near_score")


def _unused_model():
    """Keep the real trainer constructor without allocating a model for stubbed games."""
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(1))
    return model


def _write_test_evaluation_suite(directory):
    directory.mkdir()
    entry = {
        "name": "state",
        "suite_version": 10,
        "seed": 42,
        "map_num": 1,
        "player_count": 3,
        "save_file": "state.hansa",
        "metadata_file": "state.json",
    }
    (directory / "manifest.json").write_text(json.dumps([entry]), encoding="utf-8")
    (directory / entry["save_file"]).write_bytes(b"state-v10")
    (directory / entry["metadata_file"]).write_text("{}", encoding="utf-8")
    return (entry,)


class ModelLineageEvaluationTests(unittest.TestCase):
    def test_head_to_head_trainer_inherits_workflow_selection_and_matches_tier_hook(self):
        self.assertIs(
            FixedTierHeadToHeadTrainer._select_workflow_action,
            SelfPlayTrainer._select_workflow_action,
        )
        self.assertEqual(
            inspect.signature(FixedTierHeadToHeadTrainer._assign_evaluation_tiers),
            inspect.signature(SelfPlayTrainer._assign_evaluation_tiers),
        )

    def test_discovery_reports_ready_missing_and_ambiguous_archives_without_guessing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "archive"
            (archive / "v1").mkdir(parents=True)
            (archive / "v1" / "hansa_nn_model_v1.pth").write_bytes(b"v1")
            (archive / "v2").mkdir()
            (archive / "v3").mkdir()
            (archive / "v3" / "hansa_nn_model.pth").write_bytes(b"first")
            (archive / "v3" / "hansa_nn_model_old.pth").write_bytes(b"second")
            current = root / "hansa_nn_model.pth"
            current.write_bytes(b"current")

            artifacts, rows = discover_models(
                archive,
                current,
                model_loader=lambda _path: object(),
            )

            self.assertEqual([artifact.name for artifact in artifacts], ["v1", "current"])
            expected_hashes = {
                name: sha256(name.encode()).hexdigest() for name in ("v1", "current")
            }
            artifact_hashes = {artifact.name: artifact.sha256 for artifact in artifacts}
            self.assertEqual(artifact_hashes, expected_hashes)
            self.assertEqual(
                {row["model"]: row["model_hash"] for row in rows},
                {**expected_hashes, "v2": "", "v3": ""},
            )
            self.assertEqual(
                {row["model"]: row["status"] for row in rows},
                {"v1": "ready", "v2": "missing", "v3": "ambiguous", "current": "ready"},
            )

    def test_reserved_archive_label_cannot_shadow_requested_current_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "archive" / "current"
            directory.mkdir(parents=True)
            (directory / "hansa_nn_model.pth").write_bytes(b"archive model")
            loader = mock.Mock()
            with self.assertRaisesRegex(ValueError, "Archive label 'current' is reserved"):
                discover_models(directory.parent, root / "missing.pth", model_loader=loader)
            loader.assert_not_called()

    def test_discovery_reports_a_model_that_fails_compatibility_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "archive"
            model_path = archive / "broken" / "hansa_nn_model.pth"
            model_path.parent.mkdir(parents=True)
            model_path.write_bytes(b"broken")
            current = root / "hansa_nn_model.pth"
            current.write_bytes(b"current")

            def loader(path):
                if path.name == "hansa_nn_model.pth" and path.parent.name == "broken":
                    raise ValueError("incompatible")
                return object()

            artifacts, rows = discover_models(archive, current, model_loader=loader)

            self.assertEqual([artifact.name for artifact in artifacts], ["current"])
            broken = next(row for row in rows if row["model"] == "broken")
            self.assertEqual(broken["status"], "invalid")
            self.assertIn("incompatible", broken["detail"])

    def test_frozen_model_requires_recorded_hash_before_and_after_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic.pth"
            original = b"synthetic original"
            path.write_bytes(original)
            artifact = ModelArtifact("current", path, sha256(original).hexdigest())

            with mock.patch(
                "tools.evaluate_model_lineage._load_model", side_effect=lambda source: source.read()
            ) as loader:
                self.assertEqual(_load_frozen_model(artifact), original)
                path.write_bytes(b"synthetic replacement")
                with self.assertRaisesRegex(RuntimeError, "changed since discovery"):
                    _load_frozen_model(artifact)
                self.assertEqual(loader.call_count, 1)

            path.write_bytes(original)

            def change_during_load(source):
                payload = source.read()
                path.write_bytes(b"synthetic in-place replacement")
                return payload

            with mock.patch(
                "tools.evaluate_model_lineage._load_model", side_effect=change_during_load
            ):
                with self.assertRaisesRegex(RuntimeError, "changed since discovery"):
                    _load_frozen_model(artifact)

    def test_discovery_rejects_model_bytes_that_change_during_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            current = root / "synthetic.pth"
            current.write_bytes(b"synthetic original")

            def change_during_load(path):
                path.write_bytes(b"synthetic replacement")
                return object()

            artifacts, rows = discover_models(
                root / "archive", current, model_loader=change_during_load
            )

            self.assertFalse(artifacts)
            self.assertEqual(rows[0]["status"], "invalid")
            self.assertIn("changed during discovery", rows[0]["detail"])

    def test_mirrored_ownership_balances_every_supported_player_count(self):
        for player_count in (3, 4, 5):
            with self.subTest(player_count=player_count):
                pair = mirrored_seat_ownership(player_count, "current", "archive")
                self.assertEqual(
                    sum(owner == "current" for row in pair for owner in row), player_count
                )
                self.assertEqual(
                    sum(owner == "archive" for row in pair for owner in row), player_count
                )
                self.assertEqual(
                    pair[1],
                    tuple("archive" if owner == "current" else "current" for owner in pair[0]),
                )

    def test_per_seat_models_are_evaluation_only(self):
        trainer = SelfPlayTrainer(
            model=HansaNN(),
            config=TrainingConfig(max_actions=1, disable_move_action=False),
        )
        with self.assertRaisesRegex(ValueError, "restricted to evaluation"):
            trainer.collect_game(STATE, evaluation_models_by_seat=(trainer.model,) * 3)

    def test_per_seat_evaluation_does_not_change_parameters_or_action_trace(self):
        model = HansaNN()
        config = TrainingConfig(max_actions=20, disable_move_action=False, seed=991)
        baseline = SelfPlayTrainer(model=model, config=config)
        routed = SelfPlayTrainer(model=HansaNN(), config=config)
        routed.model.load_state_dict(model.state_dict())
        before = {name: value.detach().clone() for name, value in routed.model.state_dict().items()}

        baseline.rng.seed(12345)
        expected = baseline.collect_game(STATE, evaluation=True, capture_action_limit=True)
        routed.rng.seed(12345)
        with mock.patch.object(routed.optimizer, "step") as optimizer_step:
            actual = routed.collect_game(
                STATE,
                evaluation=True,
                capture_action_limit=True,
                evaluation_models_by_seat=(routed.model,) * 3,
            )
        optimizer_step.assert_not_called()

        self.assertEqual(actual.action_trace, expected.action_trace)
        self.assertEqual(actual.final_scores, expected.final_scores)
        self.assertEqual(actual.completion_reason, expected.completion_reason)
        for name, value in routed.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)

    def test_t0_uses_greedy_top_one_zero_epsilon_for_actions_and_workflows(self):
        trainer = GreedyHeadToHeadTrainer(model=HansaNN(), config=TrainingConfig(seed=451))
        tiers = trainer._assign_evaluation_tiers(5, 99)
        self.assertEqual([tier.number for tier in tiers], [0] * 5)
        self.assertEqual([tier.top_k for tier in tiers], [1] * 5)
        self.assertEqual([tier.epsilon for tier in tiers], [0.0] * 5)

        scores = torch.tensor((1.0, 9.0, 4.0, 3.0))
        paid = trainer._select_action(scores, (0, 1, 2), tiers[0])
        workflow = trainer._select_workflow_action(
            scores,
            (0, 1, 2, 3),
            tiers[0],
            (((0,), (1,)), ((2,), (3,))),
            (1.0, 9.0, 4.0, 3.0),
        )
        self.assertEqual((paid.action_index, paid.model_rank, paid.used_epsilon), (1, 1, False))
        self.assertEqual(
            (workflow.action_index, workflow.model_rank, workflow.used_epsilon),
            (1, 1, False),
        )

    def test_t0_seeded_game_is_deterministic_and_does_not_update_the_model(self):
        model = HansaNN()
        config = TrainingConfig(max_actions=20, disable_move_action=False, seed=991)
        first = GreedyHeadToHeadTrainer(model=model, config=config)
        second = GreedyHeadToHeadTrainer(model=HansaNN(), config=config)
        second.model.load_state_dict(model.state_dict())
        with torch.no_grad():
            second.model.policy_head.weight.fill_(100.0)
            second.model.policy_head.bias.copy_(
                torch.arange(second.model.policy_head.bias.numel(), dtype=torch.float32)
            )
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}

        first.rng.seed(8877)
        first_result = first.collect_game(STATE, evaluation=True, capture_action_limit=True)
        second.rng.seed(8877)
        second_result = second.collect_game(STATE, evaluation=True, capture_action_limit=True)

        self.assertEqual(first_result.action_trace, second_result.action_trace)
        self.assertEqual(first_result.final_scores, second_result.final_scores)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)

    def test_t5_uses_rank_weighted_top_ten_with_zero_epsilon(self):
        trainer = TierFiveHeadToHeadTrainer(model=HansaNN(), config=TrainingConfig(seed=451))
        tiers = trainer._assign_evaluation_tiers(5, 99)
        self.assertEqual([tier.number for tier in tiers], [5] * 5)
        self.assertEqual([tier.top_k for tier in tiers], [10] * 5)
        self.assertEqual([tier.epsilon for tier in tiers], [0.0] * 5)

        scores = torch.arange(12, dtype=torch.float32)
        paid_ranks = set()
        workflow_ranks = set()
        for seed in range(20):
            trainer.rng.seed(seed)
            paid = trainer._select_action(scores, tuple(range(12)), tiers[0])
            trainer.rng.seed(seed)
            workflow = trainer._select_workflow_action(
                scores,
                tuple(range(12)),
                tiers[0],
                tuple(((index,),) for index in range(12)),
                tuple(float(index) for index in range(12)),
            )
            self.assertFalse(paid.used_epsilon)
            self.assertFalse(workflow.used_epsilon)
            paid_ranks.add(paid.model_rank)
            workflow_ranks.add(workflow.model_rank)

        self.assertEqual(paid_ranks, workflow_ranks)
        self.assertTrue(all(1 <= rank <= 10 for rank in paid_ranks))
        self.assertTrue(any(rank > 1 for rank in paid_ranks))

    def test_normal_fixed_evaluation_tier_assignment_is_unchanged(self):
        trainer = SelfPlayTrainer(model=HansaNN(), config=TrainingConfig())
        self.assertEqual(
            [tier.number for tier in trainer._assign_evaluation_tiers(3, 0)],
            [1, 3, 5],
        )
        self.assertEqual(
            [tier.number for tier in trainer._assign_evaluation_tiers(4, 0)],
            [1, 2, 4, 5],
        )
        self.assertTrue(
            all(
                tier.epsilon == 0
                for player_count in (3, 4, 5)
                for tier in trainer._assign_evaluation_tiers(player_count, 0)
            )
        )

    def test_csv_writer_emits_the_declared_schema(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "discovery.csv"
            row = dict.fromkeys(DISCOVERY_FIELDS, "value")
            _write_csv(path, DISCOVERY_FIELDS, (row,))
            with path.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                self.assertEqual(tuple(reader.fieldnames), DISCOVERY_FIELDS)
                self.assertEqual(next(reader), row)

    def test_head_to_head_retries_both_mirrors_after_a_dead_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "state.hansa").touch()
            (root / "manifest.json").write_text(
                """[{"name":"state","save_file":"state.hansa","evaluation_set":"fresh",
                "scenario":"fresh_game","map_num":1,"player_count":3,"seed":100}]""",
                encoding="utf-8",
            )
            current = ModelArtifact("current", root / "current.pth", "current-hash")
            archive = ModelArtifact("v1", root / "v1.pth", "archive-hash")
            trajectory = SimpleNamespace(
                winner_indices=(0,),
                seat_tiers=(0, 0, 0),
                final_scores=(30, 20, 10),
                completion_reason="20_points",
                action_trace=(1, 2),
                turn_numbers=(3, 4),
                terminal_turn=True,
            )
            turn_records = TurnRecords(root / "turn_records", "a" * 64)
            completed_pairs = []
            progress_messages = []

            with (
                mock.patch(
                    "tools.evaluate_model_lineage._load_frozen_model",
                    side_effect=(_unused_model(), _unused_model()),
                ),
                mock.patch.object(
                    GreedyHeadToHeadTrainer,
                    "collect_game",
                    side_effect=(
                        trajectory,
                        IncompleteGameError("dead end"),
                        trajectory,
                        trajectory,
                    ),
                ) as collect_game,
            ):
                details = evaluate_head_to_head_pair(
                    current,
                    archive,
                    root,
                    progress_callback=progress_messages.append,
                    completed_pair_callback=completed_pairs.append,
                    failure_directory=root / "failures",
                    turn_records=turn_records,
                )

            self.assertEqual(
                captured_failed_attempts(root / "failures"), ({("T0", "engine_dead_end"): 1}, 0)
            )
            paths = list((root / "failures").glob("attempt-*/attempt.json"))
            failure = json.loads(paths[0].read_text())
            self.assertEqual((failure["mirror"], failure["retry_count"]), (2, 0))
            self.assertEqual(failure["state_seed"], 100)
            self.assertEqual(failure["action_seed"], 100 + ACTION_SEED_OFFSET)
            self.assertIsNone(failure["action_trace"])
            self.assertEqual(collect_game.call_count, 4)
            self.assertEqual(len(details), 2)
            self.assertEqual(len(completed_pairs), 1)
            self.assertEqual(turn_records.read_pair(details), ((3, 4, True), (3, 4, True)))
            self.assertEqual(len(list(turn_records.directory.glob("*.json"))), 1)
            self.assertEqual({row["retry_count"] for row in details}, {1})
            self.assertEqual({row["action_seed"] for row in details}, {100 + 1_000_000_007 + 1})
            self.assertEqual({row["selection_mode"] for row in details}, {T0_SELECTION_MODE})
            self.assertIn(
                "Head-to-head T0 v1, state: engine_dead_end: Pair discarded after mirror 2/2 failed "
                '(seats ["v1", "current", "v1"]): dead end; retrying both mirrors',
                progress_messages,
            )

            callback = mock.Mock()
            with (
                mock.patch(
                    "tools.evaluate_model_lineage._load_frozen_model",
                    side_effect=(_unused_model(), _unused_model()),
                ),
                mock.patch.object(
                    GreedyHeadToHeadTrainer,
                    "collect_game",
                    side_effect=(
                        trajectory,
                        IncompleteGameError("dead end"),
                        trajectory,
                        trajectory,
                    ),
                ),
                mock.patch(
                    "tools.evaluation_turns.Path.unlink", side_effect=PermissionError("denied")
                ),
                self.assertRaisesRegex(RuntimeError, "Cannot invalidate prior"),
            ):
                evaluate_head_to_head_pair(
                    current,
                    archive,
                    root,
                    completed_pair_callback=callback,
                    turn_records=turn_records,
                )
            callback.assert_not_called()

    def test_head_to_head_logs_typed_rejection_and_keeps_original_abort(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries = _write_test_evaluation_suite(root / "suite")
            (root / "suite" / "manifest.json").write_text(
                json.dumps([{**entries[0], "map_num": 1}])
            )
            current = ModelArtifact("current", root / "current.pth", "current-hash")
            archive = ModelArtifact("v1", root / "v1.pth", "archive-hash")
            error = InvalidActionError("Engine rejected the selected interaction")

            def rejected_game(*args, failure_callback, **kwargs):
                failure_callback(SimpleNamespace(turn_number=12), (7, 8), (), error)
                raise error

            def fake_save(_game, path):
                path.write_bytes(b"fake board")

            with (
                mock.patch(
                    "tools.evaluate_model_lineage._load_frozen_model",
                    side_effect=(_unused_model(), _unused_model()),
                ),
                mock.patch("tools.evaluate_model_lineage.save_game", side_effect=fake_save),
                mock.patch.object(
                    GreedyHeadToHeadTrainer, "collect_game", side_effect=rejected_game
                ) as collect_game,
                self.assertRaises(InvalidActionError) as raised,
            ):
                evaluate_head_to_head_pair(
                    current, archive, root / "suite", failure_directory=root / "failures"
                )
            self.assertIs(raised.exception, error)
            collect_game.assert_called_once()
            failures = list((root / "failures").glob("attempt-*/attempt.json"))
            self.assertEqual(len(failures), 1)
            attempt = json.loads(failures[0].read_text())
            self.assertEqual(attempt["failure_kind"], "action_rejected")
            self.assertEqual(attempt["turn_number"], 12)
            self.assertEqual(attempt["action_trace"], [7, 8])
            self.assertEqual(
                (failures[0].parent / attempt["state_file"]).read_bytes(), b"fake board"
            )
            self.assertEqual(
                captured_failed_attempts(root / "failures"), ({("T0", "action_rejected"): 1}, 0)
            )

    def test_attempt_report_skips_bad_records_and_counts_observed_retries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            valid = {"selection_mode": "T0", "failure_kind": "action_rejected"}
            records = [
                json.dumps(valid),
                json.dumps(valid),
                json.dumps({"selection_mode": "T5", "failure_kind": "engine_dead_end"}),
                "{broken",
                "{}",
                "[]",
                '{"selection_mode":[],"failure_kind":{}}',
                '{"selection_mode":"unknown","failure_kind":"other_error"}',
                '{"selection_mode":"T0","failure_kind":"unknown"}',
                json.dumps(valid),
            ]
            for index, record in enumerate(records):
                path = root / f"attempt-{index}" / "attempt.json"
                path.parent.mkdir()
                path.write_text(record, encoding="utf-8")

            read = Path.read_text

            def read_with_unreadable_file(path, **kwargs):
                if path.parent.name == "attempt-9":
                    raise PermissionError("unreadable log")
                return read(path, **kwargs)

            with mock.patch.object(Path, "read_text", read_with_unreadable_file):
                self.assertEqual(
                    captured_failed_attempts(root),
                    ({("T0", "action_rejected"): 2, ("T5", "engine_dead_end"): 1}, 7),
                )

    def test_diagnostic_and_warning_failure_preserve_original_gameplay_error(self):
        error = InvalidActionError("playback failed")
        for progress in (None, mock.Mock(side_effect=OSError("cannot warn"))):
            with (
                self.subTest(callback=progress is not None),
                mock.patch(
                    "tools.evaluate_model_lineage._save_head_to_head_failure",
                    side_effect=OSError("cannot save attempt"),
                ),
                mock.patch("sys.stderr", mock.Mock(write=mock.Mock(side_effect=OSError))),
            ):
                callback = _attempt_failure_recorder(Path("unused"), progress, {})
                with self.assertRaises(InvalidActionError) as raised:
                    try:
                        raise error
                    except InvalidActionError as observed:
                        callback(None, None, (), observed)
                        raise
                self.assertIs(raised.exception, error)

    def test_exhausted_head_to_head_dead_end_is_recorded_instead_of_raised(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "state.hansa").touch()
            (root / "manifest.json").write_text(
                """[{"name":"state","save_file":"state.hansa","evaluation_set":"fresh",
                "scenario":"fresh_game","map_num":1,"player_count":3,"seed":100}]""",
                encoding="utf-8",
            )
            current = ModelArtifact("current", root / "current.pth", "current-hash")
            archive = ModelArtifact("v1", root / "v1.pth", "archive-hash")

            with (
                mock.patch(
                    "tools.evaluate_model_lineage._load_frozen_model",
                    side_effect=(_unused_model(), _unused_model()),
                ),
                mock.patch.object(
                    GreedyHeadToHeadTrainer,
                    "collect_game",
                    side_effect=IncompleteGameError("dead end"),
                ) as collect_game,
            ):
                details = evaluate_head_to_head_pair(
                    current,
                    archive,
                    root,
                    progress_callback=None,
                )

            self.assertEqual(collect_game.call_count, 3)
            self.assertEqual(len(details), 2)
            self.assertEqual({row["completion_reason"] for row in details}, {"engine_dead_end"})
            self.assertEqual(
                {row["failure_detail"] for row in details},
                {
                    'Pair discarded after mirror 1/2 failed (seats ["current", "v1", "current"]): dead end'
                },
            )
            self.assertEqual({row["retry_count"] for row in details}, {2})

    def test_discarded_pair_reports_actual_failed_mirror_and_trace(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "state.hansa").touch()
            (root / "manifest.json").write_text(
                """[{"name":"state","save_file":"state.hansa","evaluation_set":"fresh",
                "scenario":"fresh_game","map_num":1,"player_count":3,"seed":100}]""",
                encoding="utf-8",
            )
            current = ModelArtifact("current", root / "current.pth", "current-hash")
            archive = ModelArtifact("v1", root / "v1.pth", "archive-hash")
            completed = SimpleNamespace(completion_reason="20_points")
            failed = SimpleNamespace(completion_reason="no_replacement_route", action_trace=(1, 2))
            with (
                mock.patch(
                    "tools.evaluate_model_lineage._load_frozen_model",
                    side_effect=(_unused_model(), _unused_model()),
                ),
                mock.patch.object(
                    GreedyHeadToHeadTrainer, "collect_game", side_effect=[completed, failed] * 3
                ),
            ):
                details = evaluate_head_to_head_pair(current, archive, root)
            self.assertEqual(len(details), 2)
            self.assertEqual(
                {row["completion_reason"] for row in details}, {"no_replacement_route"}
            )
            self.assertEqual({row["action_count"] for row in details}, {""})
            self.assertEqual(
                {row["failure_detail"] for row in details},
                {
                    'Pair discarded after mirror 2/2 failed (seats ["v1", "current", "v1"]): '
                    f"No legal replacement route remained; 2 interactions; action trace SHA-256 {sha256(b'[1,2]').hexdigest()}"
                },
            )

    def test_timeout_detail_identifies_the_recorded_trace_without_changing_row_schema(self):
        current = ModelArtifact("current", Path("current.pth"), "hash")
        archive = ModelArtifact("v1", Path("v1.pth"), "other")
        entry = {"name": "state", "seed": 42, "map_num": 1, "player_count": 3}
        timeout = SimpleNamespace(
            completion_reason="action_limit",
            action_trace=(1, 2),
            seat_tiers=(0, 0, 0),
            final_scores=(1, 2, 3),
        )
        row = _head_to_head_detail(
            current,
            archive,
            entry,
            ("current", "v1", "current"),
            42,
            0,
            T0_SELECTION_MODE,
            trajectory=timeout,
        )
        self.assertEqual(row["action_count"], 2)
        self.assertEqual(row["winner_models"], "[]")
        self.assertEqual(row["completion_reason"], "action_limit")
        self.assertEqual(
            row["failure_detail"],
            f"Interaction cap {EVALUATION_ACTION_LIMIT}; 2 interactions; action trace SHA-256 {sha256(b'[1,2]').hexdigest()}",
        )
        self.assertEqual(set(row), set(GAME_DETAIL_FIELDS))

    def test_head_to_head_details_are_labeled_t0(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "state.hansa").touch()
            (root / "manifest.json").write_text(
                """[{"name":"state","save_file":"state.hansa","evaluation_set":"fresh",
                "scenario":"fresh_game","map_num":1,"player_count":3,"seed":100}]""",
                encoding="utf-8",
            )
            current = ModelArtifact("current", root / "current.pth", "current-hash")
            archive = ModelArtifact("v1", root / "v1.pth", "archive-hash")
            trajectory = SimpleNamespace(
                winner_indices=(0,),
                seat_tiers=(0, 0, 0),
                final_scores=(30, 20, 10),
                completion_reason="20_points",
                action_trace=(1, 2),
            )
            with (
                mock.patch(
                    "tools.evaluate_model_lineage._load_frozen_model",
                    side_effect=(_unused_model(), _unused_model()),
                ),
                mock.patch.object(
                    GreedyHeadToHeadTrainer,
                    "collect_game",
                    side_effect=(trajectory, trajectory),
                ),
            ):
                details = evaluate_head_to_head_pair(
                    current,
                    archive,
                    root,
                    progress_callback=None,
                )

            self.assertEqual({row["selection_mode"] for row in details}, {T0_SELECTION_MODE})
            self.assertTrue(all("Top-1" in row["selection_configuration"] for row in details))

    def test_head_to_head_details_are_labeled_t5_top_ten_zero_epsilon(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "state.hansa").touch()
            (root / "manifest.json").write_text(
                """[{"name":"state","save_file":"state.hansa","evaluation_set":"fresh",
                "scenario":"fresh_game","map_num":1,"player_count":3,"seed":100}]""",
                encoding="utf-8",
            )
            current = ModelArtifact("current", root / "current.pth", "current-hash")
            archive = ModelArtifact("v1", root / "v1.pth", "archive-hash")
            trajectory = SimpleNamespace(
                winner_indices=(0,),
                seat_tiers=(5, 5, 5),
                final_scores=(30, 20, 10),
                completion_reason="20_points",
                action_trace=(1, 2),
            )
            with (
                mock.patch(
                    "tools.evaluate_model_lineage._load_frozen_model",
                    side_effect=(_unused_model(), _unused_model()),
                ),
                mock.patch.object(
                    TierFiveHeadToHeadTrainer,
                    "collect_game",
                    side_effect=(trajectory, trajectory),
                ),
            ):
                details = evaluate_head_to_head_pair(
                    current,
                    archive,
                    root,
                    selection_mode=T5_SELECTION_MODE,
                    progress_callback=None,
                )

            self.assertEqual({row["selection_mode"] for row in details}, {T5_SELECTION_MODE})
            self.assertEqual({row["seat_tiers"] for row in details}, {"[5, 5, 5]"})
            self.assertTrue(all("Top-10" in row["selection_configuration"] for row in details))
            self.assertTrue(all("epsilon=0" in row["selection_configuration"] for row in details))

    def test_lineage_run_executes_separate_t0_and_t5_head_to_head_passes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            current = ModelArtifact("current", root / "current.pth", "current-hash")
            archive = ModelArtifact("v1", root / "v1.pth", "archive-hash")
            suite = root / "evaluation"
            _write_test_evaluation_suite(suite)
            observed_modes = []

            def evaluate_pair(*_args, selection_mode, **_kwargs):
                observed_modes.append(selection_mode)
                return (
                    {"selection_mode": selection_mode},
                    {"selection_mode": selection_mode},
                )

            def summarize_pair(_current, _archive, details):
                row = dict.fromkeys(HEAD_TO_HEAD_FIELDS, "")
                row["selection_mode"] = details[0]["selection_mode"]
                return row

            with (
                mock.patch(
                    "tools.evaluate_model_lineage.discover_models",
                    return_value=((archive, current), ()),
                ),
                mock.patch(
                    "tools.evaluate_model_lineage.evaluate_standard_model",
                    return_value=(
                        (
                            {
                                "run": "evaluation_fresh",
                                "winner_tier": "[1]",
                                "action_count": 1,
                                "completion_reason": "normal",
                            },
                        ),
                        0,
                        0.0,
                    ),
                ),
                mock.patch(
                    "tools.evaluate_model_lineage.standard_game_details",
                    return_value=(
                        {"comparison": "standard", "evaluation_state": "state", "state_seed": 42},
                    ),
                ),
                mock.patch(
                    "tools.evaluate_model_lineage.evaluate_head_to_head_pair",
                    side_effect=evaluate_pair,
                ),
                mock.patch(
                    "tools.evaluate_model_lineage.summarize_head_to_head",
                    side_effect=summarize_pair,
                ),
            ):
                run_directory, _artifacts, _discovery = run_lineage_evaluation(
                    archive_directory=root / "archive",
                    current_model=root / "current.pth",
                    evaluation_suite=suite,
                    output_directory=root / "output",
                    progress_callback=None,
                )

            self.assertEqual(observed_modes, [T0_SELECTION_MODE, T5_SELECTION_MODE])
            self.assertTrue((run_directory / RUN_CONFIG_FILENAME).is_file())
            with (run_directory / "head_to_head.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(
                [row["selection_mode"] for row in rows],
                [T0_SELECTION_MODE, T5_SELECTION_MODE],
            )

    def test_standard_failure_artifacts_survive_retry_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            suite = root / "evaluation"
            (entry,) = _write_test_evaluation_suite(suite)
            (suite / entry["save_file"]).write_bytes(STATE.read_bytes())
            current = ModelArtifact("current", root / "current.pth", "hash")
            game = load_game(STATE, restore_ai_model=False)

            def stop_game(_path, *, failure_callback, **_options):
                error = IncompleteGameError("test dead end")
                failure_callback(game, (123,), (), error)
                raise error

            with (
                mock.patch(
                    "tools.evaluate_model_lineage.discover_models", return_value=((current,), ())
                ),
                mock.patch(
                    "tools.evaluate_model_lineage._load_frozen_model",
                    return_value=torch.nn.Linear(1, 1),
                ),
                mock.patch.object(SelfPlayTrainer, "collect_game", side_effect=stop_game),
            ):
                output = root / "output"
                with self.assertRaisesRegex(RuntimeError, "Failure records:"):
                    run_lineage_evaluation(
                        current_model=root / "current.pth",
                        evaluation_suite=suite,
                        output_directory=output,
                    )
                (run,) = output.iterdir()
                folder = run / STANDARD_FAILURE_DIRECTORY / "current"
                records = sorted(folder.glob("*/diagnostics.json"))
                self.assertEqual(len(records), EVALUATION_RETRY_LIMIT + 1)
                for retry, record in enumerate(records):
                    diagnostic = json.loads(record.read_text(encoding="utf-8"))
                    self.assertEqual(diagnostic["failure_kind"], "engine_dead_end")
                    self.assertEqual(diagnostic["action_seed"], 42 + ACTION_SEED_OFFSET + retry)
                    self.assertEqual(diagnostic["retry_count"], retry)
                    self.assertEqual(diagnostic["turn_number"], game.turn_number)
                    self.assertTrue(record.with_name("latest_state.hansa").is_file())
                    self.assertEqual(
                        json.loads(record.with_name("action_trace.json").read_text()), [123]
                    )
                    self.assertFalse(Path(diagnostic["source_state"]).exists())
                    self.assertTrue(record.with_name("source_state.hansa").is_file())
                with (run / "model_summary.csv").open(encoding="utf-8") as source:
                    self.assertEqual(list(csv.DictReader(source)), [])
                before = {record: record.read_bytes() for record in records}
                with self.assertRaisesRegex(RuntimeError, "Failure records:"):
                    run_lineage_evaluation(
                        current_model=root / "current.pth",
                        evaluation_suite=suite,
                        resume_directory=run,
                    )
                self.assertEqual(len(list(folder.glob("*/diagnostics.json"))), len(records) * 2)
                self.assertEqual({record: record.read_bytes() for record in records}, before)

                # Losing the log must not replace the original failure, skip retries,
                # or make an unfinished game appear in the summary.
                retained = list(folder.glob("*/diagnostics.json"))
                with (
                    mock.patch.object(
                        CurriculumRunner, "_save_failure", side_effect=OSError("disk full")
                    ),
                    self.assertRaisesRegex(
                        RuntimeError, f"{EVALUATION_RETRY_LIMIT + 1} incomplete attempts"
                    ),
                ):
                    run_lineage_evaluation(
                        current_model=root / "current.pth",
                        evaluation_suite=suite,
                        resume_directory=run,
                    )
                self.assertCountEqual(folder.glob("*/diagnostics.json"), retained)
                with (run / "model_summary.csv").open(encoding="utf-8") as source:
                    self.assertEqual(list(csv.DictReader(source)), [])

    def test_exhausted_standard_fixture_has_no_official_summary_and_can_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            suite = root / "evaluation"
            _write_test_evaluation_suite(suite)
            current = ModelArtifact("current", root / "current.pth", "hash")
            archive = ModelArtifact("v1", root / "v1.pth", "other-hash")
            row = {
                "run": "evaluation_fresh",
                "winner_tier": "[1]",
                "action_count": 1,
                "completion_reason": "normal",
            }

            def game_details(artifact, rows, _entries):
                return [
                    {
                        "model": artifact.name,
                        "comparison": "standard",
                        "evaluation_rules_protocol": CURRENT_EVALUATION_RULES_PROTOCOL,
                        "evaluation_state": "state",
                        "state_seed": 42,
                    }
                    for _ in rows
                ]

            with (
                mock.patch(
                    "tools.evaluate_model_lineage.discover_models",
                    return_value=((archive, current), ()),
                ),
                mock.patch(
                    "tools.evaluate_model_lineage.evaluate_standard_model",
                    side_effect=[((row,), 1, 0.0), ((), 3, 0.0)],
                ) as evaluate_standard,
                mock.patch(
                    "tools.evaluate_model_lineage.standard_game_details", side_effect=game_details
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "current: 0/1 completed fixture results"):
                    run_lineage_evaluation(
                        current_model=root / "current.pth",
                        evaluation_suite=suite,
                        output_directory=root / "output",
                    )
                run_directory = next((root / "output").iterdir())
                with (run_directory / "model_summary.csv").open(encoding="utf-8") as source:
                    self.assertEqual([row["model"] for row in csv.DictReader(source)], ["v1"])

                evaluate_standard.side_effect = [((), 3, 0.0)]
                evaluate_standard.reset_mock()
                with self.assertRaisesRegex(
                    RuntimeError, "Standard evaluation incomplete for current"
                ):
                    run_lineage_evaluation(
                        current_model=root / "current.pth",
                        evaluation_suite=suite,
                        resume_directory=run_directory,
                    )
                evaluate_standard.assert_called_once()
                self.assertEqual(evaluate_standard.call_args.args[0], current)

    def test_standard_coverage_only_accepts_matching_recorded_fresh_timeouts(self):
        fresh = {"name": "state", "seed": 42, "evaluation_set": "fresh"}
        row = {
            "evaluation_state": "state",
            "state_seed": "42",
            "evaluation_set": "fresh",
            "completion_reason": "action_limit",
        }
        self.assertTrue(_standard_coverage_complete((row,), (fresh,)))
        self.assertFalse(_standard_coverage_complete((), (fresh,)))
        self.assertFalse(_standard_coverage_complete((row, row), (fresh,)))
        self.assertFalse(_standard_coverage_complete((dict(row, state_seed="43"),), (fresh,)))
        self.assertFalse(
            _standard_coverage_complete((dict(row, completion_reason="engine_dead_end"),), (fresh,))
        )
        self.assertFalse(
            _standard_coverage_complete((row,), (dict(fresh, evaluation_set="mid_late_end"),))
        )

    def test_recorded_fresh_timeout_preserves_coverage_and_reaches_head_to_head(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            suite = root / "evaluation"
            (entry,) = _write_test_evaluation_suite(suite)
            entry["evaluation_set"] = "fresh"
            (suite / "manifest.json").write_text(json.dumps([entry]), encoding="utf-8")
            current = ModelArtifact("current", root / "current.pth", "hash")
            archive = ModelArtifact("v1", root / "v1.pth", "other-hash")
            row = {
                "run": "evaluation_fresh",
                "state_seed": 42,
                "action_seed": 42 + ACTION_SEED_OFFSET,
                "map": 1,
                "player_count": 3,
                "tier_to_seat_assignments": "[1, 3, 5]",
                "winner_tier": "[1]",
                "winner_player": "[1]",
                "final_player_scores": "[20, 10, 5]",
                "completion_reason": "20_points",
                "action_count": 100,
                "retry_count": 0,
            }
            timeout = dict(
                row,
                winner_tier="[]",
                winner_player="[]",
                completion_reason="action_limit",
                action_count=EVALUATION_ACTION_LIMIT,
            )

            def evaluate_pair(*_args, selection_mode, **_kwargs):
                tier = 0 if selection_mode == T0_SELECTION_MODE else 5
                trajectory = SimpleNamespace(
                    completion_reason="20_points",
                    action_trace=(1, 2),
                    final_scores=(20, 10, 5),
                    seat_tiers=(tier,) * 3,
                )
                censored = SimpleNamespace(
                    completion_reason="action_limit",
                    action_trace=(1, 2, 3),
                    final_scores=(10, 15, 5),
                    seat_tiers=(tier,) * 3,
                )
                pair = mirrored_seat_ownership(3, current.name, archive.name)
                details = tuple(
                    _head_to_head_detail(
                        current,
                        archive,
                        entry,
                        owners,
                        42 + ACTION_SEED_OFFSET,
                        0,
                        selection_mode,
                        trajectory=game,
                        winner_players=(1,) if i == 0 else (),
                        winner_models=(owners[0],) if i == 0 else (),
                    )
                    for i, (owners, game) in enumerate(
                        zip(pair, (trajectory, censored), strict=True)
                    )
                )
                _kwargs["completed_pair_callback"](details)
                return details

            with (
                mock.patch(
                    "tools.evaluate_model_lineage.discover_models",
                    return_value=((archive, current), ()),
                ),
                mock.patch(
                    "tools.evaluate_model_lineage.evaluate_standard_model",
                    side_effect=[((row,), 0, 0.0), ((timeout,), 1, 0.0)],
                ) as standard,
                mock.patch(
                    "tools.evaluate_model_lineage.evaluate_head_to_head_pair",
                    side_effect=evaluate_pair,
                ) as paired,
            ):
                run, _, _ = run_lineage_evaluation(
                    current_model=root / "current.pth",
                    evaluation_suite=suite,
                    output_directory=root / "output",
                )
                self.assertEqual(paired.call_count, 2)
                with (run / "model_summary.csv").open(encoding="utf-8") as source:
                    summary = {item["model"]: item for item in csv.DictReader(source)}
                self.assertEqual(summary["current"]["standard_evaluation_games"], "1")
                self.assertEqual(summary["current"]["early_t1_wins"], "0")
                self.assertEqual(summary["current"]["early_t1_win_rate"], "")
                self.assertEqual(
                    summary["current"]["average_actions"], str(float(EVALUATION_ACTION_LIMIT))
                )
                self.assertEqual(summary["current"]["timeouts"], "1")
                with (run / "head_to_head.csv").open(encoding="utf-8") as source:
                    comparisons = list(csv.DictReader(source))
                self.assertEqual(len(comparisons), 2)
                for comparison in comparisons:
                    self.assertEqual(comparison["current_win_rate_per_controlled_seat"], "")
                    self.assertEqual(comparison["current_average_final_score"], "")
                    self.assertEqual(comparison["timeouts"], "1")
                # Retained timeout is a recorded result, so resume must not replay
                # standard fixtures or treat censored mirrors as completed wins.
                standard.reset_mock()
                paired.reset_mock()
                run_lineage_evaluation(
                    current_model=root / "current.pth", evaluation_suite=suite, resume_directory=run
                )
                standard.assert_not_called()
                paired.assert_not_called()

    def test_failed_head_to_head_games_without_scores_are_summarized(self):
        current = ModelArtifact("current", Path("current.pth"), "current-hash")
        archive = ModelArtifact("v1", Path("v1.pth"), "archive-hash")
        details = (
            {
                "selection_mode": T5_SELECTION_MODE,
                "evaluation_state": "state",
                "seat_ownership": '["current", "v1", "current"]',
                "final_scores": "[]",
                "winner_models": "[]",
                "action_count": "",
                "completion_reason": "no_replacement_route",
            },
            {
                "selection_mode": T5_SELECTION_MODE,
                "evaluation_state": "state",
                "seat_ownership": '["v1", "current", "v1"]',
                "final_scores": "[]",
                "winner_models": "[]",
                "action_count": "",
                "completion_reason": "no_replacement_route",
            },
        )

        summary = summarize_head_to_head(current, archive, details)

        self.assertEqual(summary["games"], 2)
        self.assertEqual(summary["failed_games"], 2)
        self.assertEqual(summary["current_controlled_seats"], 3)
        self.assertEqual(summary["archived_controlled_seats"], 3)
        self.assertIsNone(summary["current_average_final_score"])
        self.assertIsNone(summary["archived_average_final_score"])
        self.assertIsNone(summary["current_win_rate_per_controlled_seat"])

    def test_standard_summary_supports_fresh_and_legacy_early_without_timeouts(self):
        model = ModelArtifact("current", Path("current.pth"), "hash")
        for run in ("evaluation_fresh", "evaluation_early"):
            won = {
                "run": run,
                "winner_tier": "[1]",
                "action_count": 20,
                "completion_reason": "normal",
            }
            timeout = {**won, "winner_tier": "[]", "completion_reason": "action_limit"}
            summary = summarize_standard(model, (won, timeout), 1)
            self.assertEqual(summary["early_t1_win_rate"], 1)
            self.assertEqual(summary["overall_t1_win_rate"], 1)
            self.assertEqual(summary["timeouts"], 1)
            self.assertEqual(summary["standard_evaluation_games"], 2)

    def test_head_to_head_metrics_exclude_both_mirrors_of_a_timeout(self):
        current = ModelArtifact("current", Path("current.pth"), "hash")
        archive = ModelArtifact("v1", Path("v1.pth"), "other")
        game = {
            "evaluation_state": "ok",
            "selection_mode": T0_SELECTION_MODE,
            "seat_ownership": '["current", "v1", "current"]',
            "winner_models": '["current"]',
            "final_scores": "[20, 2, 10]",
            "action_count": 20,
            "completion_reason": "normal",
        }
        mirror = {**game, "seat_ownership": '["v1", "current", "v1"]', "action_count": 40}
        timeout = {
            **mirror,
            "evaluation_state": "timeout",
            "winner_models": "[]",
            "final_scores": "[99, 99, 99]",
            "completion_reason": "action_limit",
            "action_count": 200,
        }
        failed_pair = ({**game, "evaluation_state": "timeout", "action_count": 100}, timeout)
        summary = summarize_head_to_head(current, archive, (game, mirror, *failed_pair))
        self.assertEqual(summary["current_controlled_seats"], 6)
        self.assertAlmostEqual(summary["current_win_rate_per_controlled_seat"], 2 / 3)
        self.assertAlmostEqual(summary["current_average_final_score"], 32 / 3)
        self.assertEqual(summary["timeouts"], 1)
        self.assertEqual(summary["average_actions"], 30)

        missing_length = summarize_head_to_head(
            current, archive, (game, {**mirror, "action_count": ""}, *failed_pair)
        )
        self.assertIsNone(missing_length["average_actions"])
        self.assertEqual(
            missing_length["current_average_final_score"], summary["current_average_final_score"]
        )

    def test_resume_state_validation_requires_complete_mirrored_pairs(self):
        entry = {"name": "first", "seed": 42, "map_num": 1, "player_count": 3}
        entries = {"first": entry}
        current = ModelArtifact("current", Path("synthetic-current.pth"), "current-hash")
        archive = ModelArtifact("v1", Path("synthetic-archive.pth"), "archive-hash")
        first, second = (
            _head_to_head_detail(
                current,
                archive,
                entry,
                ownership,
                42 + ACTION_SEED_OFFSET,
                0,
                T0_SELECTION_MODE,
                failure_reason="engine_dead_end",
            )
            for ownership in mirrored_seat_ownership(3, "current", "v1")
        )
        completed = _completed_head_to_head_states(
            (first, second),
            entries,
            "current",
            "v1",
            T0_SELECTION_MODE,
        )
        self.assertEqual(completed, {"first"})
        t5_configuration = HEAD_TO_HEAD_SELECTION_CONFIGURATIONS[T5_SELECTION_MODE]
        for invalid in (
            (first,),
            (first, first),
            (first, {**second, "action_seed": "0"}),
            (first, {**second, "seat_ownership": '["unknown", "current", "v1"]'}),
            (first, {**second, "map": "3"}),
            (first, {**second, "player_count": "4"}),
            (first, {**second, "scenario": "other"}),
            (first, {**second, "evaluation_set": "fresh"}),
            # Even matching rows cannot override the fixture's identity.
            ({**first, "map": "3"}, {**second, "map": "3"}),
            (first, {**second, "selection_mode": T5_SELECTION_MODE}),
            (first, {**second, "selection_configuration": "different selection"}),
            (
                first,
                {
                    **second,
                    "selection_configuration": t5_configuration,
                    "seat_tiers": "[5, 5, 5]",
                },
            ),
            (first, {**second, "seat_tiers": "[5, 5, 5]"}),
            (first, {**second, "seat_tiers": "[0, 0]"}),
            (first, {**second, "seat_tiers": "[0.0, 0, 0]"}),
            (first, {**second, "seat_tiers": "[false, 0, 0]"}),
            (first, {**second, "seat_tiers": ""}),
        ):
            with self.assertRaisesRegex(RuntimeError, "both mirrors"):
                _completed_head_to_head_states(
                    invalid,
                    entries,
                    "current",
                    "v1",
                    T0_SELECTION_MODE,
                )

    def test_resume_skips_completed_standard_and_head_to_head_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_directory = root / "existing-run"
            run_directory.mkdir()
            suite = root / "evaluation"
            entries = _write_test_evaluation_suite(suite)
            (run_directory / RUN_CONFIG_FILENAME).write_text(
                json.dumps(
                    _lineage_run_config(
                        suite,
                        entries,
                        evaluation_rotation=0,
                        standard_limit=None,
                        head_to_head_limit=None,
                    )
                ),
                encoding="utf-8",
            )
            current = ModelArtifact("current", root / "current.pth", "current-hash")
            archive = ModelArtifact("v1", root / "v1.pth", "archive-hash")
            artifacts = (archive, current)
            discovery_rows = (
                {
                    "model": artifact.name,
                    "model_path": str(artifact.path),
                    "model_hash": artifact.sha256,
                    "status": "ready",
                    "detail": "",
                }
                for artifact in artifacts
            )
            discovery_rows = tuple(discovery_rows)
            summaries = tuple(
                {
                    "model": artifact.name,
                    "model_hash": artifact.sha256,
                    "standard_evaluation_games": 1,
                }
                for artifact in artifacts
            )
            standard_details = tuple(
                {
                    "comparison": "standard",
                    "evaluation_rules_protocol": CURRENT_EVALUATION_RULES_PROTOCOL,
                    "model": artifact.name,
                    "evaluation_state": "state",
                    "state_seed": 42,
                }
                for artifact in artifacts
            )
            head_to_head_details = []
            for selection_mode in (T0_SELECTION_MODE, T5_SELECTION_MODE):
                selection_configuration = HEAD_TO_HEAD_SELECTION_CONFIGURATIONS[selection_mode]
                seat_tier = 0 if selection_mode == T0_SELECTION_MODE else 5
                for ownership in ('["current", "v1", "current"]', '["v1", "current", "v1"]'):
                    head_to_head_details.append(
                        {
                            "comparison": "head_to_head",
                            "evaluation_rules_protocol": CURRENT_EVALUATION_RULES_PROTOCOL,
                            "selection_mode": selection_mode,
                            "archived_model": archive.name,
                            "current_model": current.name,
                            "evaluation_state": "state",
                            "map": 1,
                            "player_count": 3,
                            "evaluation_set": "mid_late_end",
                            "scenario": "",
                            "seat_ownership": ownership,
                            "selection_configuration": selection_configuration,
                            "seat_tiers": json.dumps([seat_tier] * 3),
                            "state_seed": 42,
                            "action_seed": 42 + ACTION_SEED_OFFSET,
                            "retry_count": 0,
                            "winner_models": "[]",
                            "final_scores": "[]",
                            "completion_reason": "no_replacement_route",
                        }
                    )

            _write_csv(run_directory / "model_discovery.csv", DISCOVERY_FIELDS, discovery_rows)
            _write_csv(run_directory / "model_summary.csv", SUMMARY_FIELDS, summaries)
            _write_csv(run_directory / "head_to_head.csv", HEAD_TO_HEAD_FIELDS, ())
            _write_csv(
                run_directory / "game_details.csv",
                GAME_DETAIL_FIELDS,
                standard_details + tuple(head_to_head_details),
            )

            def resume_run():
                return run_lineage_evaluation(
                    archive_directory=root / "archive",
                    current_model=root / "current.pth",
                    evaluation_suite=suite,
                    output_directory=root / "unused-output",
                    resume_directory=run_directory,
                    progress_callback=None,
                )

            with (
                mock.patch(
                    "tools.evaluate_model_lineage.discover_models",
                    return_value=(artifacts, discovery_rows),
                ),
                mock.patch(
                    "tools.evaluate_model_lineage.evaluate_standard_model"
                ) as evaluate_standard,
                mock.patch(
                    "tools.evaluate_model_lineage.evaluate_head_to_head_pair"
                ) as evaluate_pair,
            ):
                # An unknown-mode row must not disappear from the resume plan.
                # Omit standard details too, so validation must happen before new work.
                details_path = run_directory / "game_details.csv"
                for invalid_mode in ("", "T9"):
                    with self.subTest(invalid_mode=invalid_mode):
                        _write_csv(
                            details_path,
                            GAME_DETAIL_FIELDS,
                            (
                                {**head_to_head_details[0], "selection_mode": invalid_mode},
                                *head_to_head_details[1:],
                            ),
                        )
                        previous = details_path.read_bytes()
                        with self.assertRaisesRegex(
                            RuntimeError,
                            "unknown or missing selection mode",
                        ):
                            resume_run()
                        self.assertEqual(details_path.read_bytes(), previous)
                        evaluate_standard.assert_not_called()
                        evaluate_pair.assert_not_called()

                _write_csv(
                    details_path,
                    GAME_DETAIL_FIELDS,
                    standard_details + tuple(head_to_head_details),
                )
                resumed_directory, _artifacts, _discovery = resume_run()

            self.assertEqual(resumed_directory, run_directory.resolve())
            evaluate_standard.assert_not_called()
            evaluate_pair.assert_not_called()
            with (run_directory / "head_to_head.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(
                [row["selection_mode"] for row in rows],
                [T0_SELECTION_MODE, T5_SELECTION_MODE],
            )

    def test_resume_recovers_an_interrupted_standard_report_without_duplicate_rows(self):
        from tools import evaluate_model_lineage as lineage

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            suite = root / "suite"
            _write_test_evaluation_suite(suite)
            current = ModelArtifact("current", root / "unused.pth", "model-hash")
            discovery = (
                {
                    "model": "current",
                    "model_path": str(current.path),
                    "model_hash": current.sha256,
                    "status": "ready",
                    "detail": "",
                },
            )
            row = {
                "run": "evaluation_mid_late_end",
                "completed": True,
                "completion_reason": "20_points",
                "action_count": 5,
                "winner_tier": "[1]",
                "map": 1,
                "player_count": 3,
                "state_seed": 42,
                "action_seed": 42 + ACTION_SEED_OFFSET,
                "tier_to_seat_assignments": "[1,3,5]",
                "winner_player": "[1]",
                "final_player_scores": "[20,11,8]",
                "retry_count": 0,
            }
            with (
                mock.patch.object(lineage, "discover_models", return_value=((current,), discovery)),
                mock.patch.object(
                    lineage, "evaluate_standard_model", return_value=([row], 0, 0.1)
                ) as evaluate,
            ):
                clean, _, _ = run_lineage_evaluation(
                    current_model=root / "current.pth",
                    evaluation_suite=suite,
                    output_directory=root / "clean",
                    progress_callback=None,
                )
                summary = "model_summary.csv"
                details = "game_details.csv"

                def interrupt_summary(path, fields, rows):
                    if path.name == summary and rows:
                        raise OSError("interrupted before committing the summary")
                    return _write_csv(path, fields, rows)

                with (
                    mock.patch.object(lineage, "_write_csv", side_effect=interrupt_summary),
                    self.assertRaisesRegex(OSError, "interrupted before committing the summary"),
                ):
                    run_lineage_evaluation(
                        current_model=root / "current.pth",
                        evaluation_suite=suite,
                        output_directory=root / "interrupted",
                        progress_callback=None,
                    )
                (run,) = (root / "interrupted").iterdir()
                self.assertEqual((run / details).read_bytes(), (clean / details).read_bytes())
                self.assertNotEqual((run / summary).read_bytes(), (clean / summary).read_bytes())

                for orphan in (details, summary):
                    with self.subTest(orphan=orphan):
                        _write_csv(
                            run / summary,
                            SUMMARY_FIELDS,
                            lineage._read_csv(clean / summary, SUMMARY_FIELDS)
                            if orphan == summary
                            else (),
                        )
                        _write_csv(
                            run / details,
                            GAME_DETAIL_FIELDS,
                            lineage._read_csv(clean / details, GAME_DETAIL_FIELDS)
                            if orphan == details
                            else (),
                        )
                        evaluate.reset_mock()
                        run_lineage_evaluation(
                            current_model=root / "current.pth",
                            evaluation_suite=suite,
                            resume_directory=run,
                            progress_callback=None,
                        )
                        evaluate.assert_called_once()
                        self.assertEqual(
                            (run / summary).read_bytes(), (clean / summary).read_bytes()
                        )
                        self.assertEqual(
                            (run / details).read_bytes(), (clean / details).read_bytes()
                        )
                # A second interruption while repairing a legacy summary must not
                # commit an old summary alongside newly evaluated details.
                _write_csv(run / details, GAME_DETAIL_FIELDS, ())
                replacement = {**row, "action_count": 9}
                evaluate.return_value = ([replacement], 0, 0.2)
                with (
                    mock.patch.object(lineage, "_write_csv", side_effect=interrupt_summary),
                    self.assertRaisesRegex(OSError, "interrupted before committing the summary"),
                ):
                    run_lineage_evaluation(
                        current_model=root / "current.pth",
                        evaluation_suite=suite,
                        resume_directory=run,
                        progress_callback=None,
                    )
                self.assertEqual(lineage._read_csv(run / summary, SUMMARY_FIELDS), [])
                self.assertEqual(
                    lineage._read_csv(run / details, GAME_DETAIL_FIELDS)[0]["action_count"], "9"
                )
                evaluate.reset_mock()
                run_lineage_evaluation(
                    current_model=root / "current.pth",
                    evaluation_suite=suite,
                    resume_directory=run,
                    progress_callback=None,
                )
                evaluate.assert_called_once()
                self.assertEqual(
                    lineage._read_csv(run / summary, SUMMARY_FIELDS)[0]["average_actions"], "9.0"
                )
                self.assertEqual(len(lineage._read_csv(run / details, GAME_DETAIL_FIELDS)), 1)

                bad_row = {
                    **lineage._read_csv(clean / details, GAME_DETAIL_FIELDS)[0],
                    "state_seed": 43,
                }
                _write_csv(run / details, GAME_DETAIL_FIELDS, (bad_row,))
                damaged = (run / details).read_bytes()
                evaluate.reset_mock()
                with self.assertRaisesRegex(RuntimeError, "incomplete or incompatible"):
                    run_lineage_evaluation(
                        current_model=root / "current.pth",
                        evaluation_suite=suite,
                        resume_directory=run,
                        progress_callback=None,
                    )
                evaluate.assert_not_called()
                self.assertEqual((run / details).read_bytes(), damaged)

    def test_resume_rejects_unverifiable_or_changed_suite_and_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            suite = root / "evaluation"
            entries = _write_test_evaluation_suite(suite)
            run_directory = root / "existing-run"
            run_directory.mkdir()
            config_path = run_directory / RUN_CONFIG_FILENAME
            _write_csv(run_directory / "model_discovery.csv", DISCOVERY_FIELDS, ())
            _write_csv(run_directory / "model_summary.csv", SUMMARY_FIELDS, ())
            _write_csv(run_directory / "game_details.csv", GAME_DETAIL_FIELDS, ())
            current = ModelArtifact("current", root / "current.pth", "current-hash")
            config = _lineage_run_config(
                suite, entries, evaluation_rotation=0, standard_limit=None, head_to_head_limit=None
            )

            def resume(**settings):
                return run_lineage_evaluation(
                    current_model=root / "current.pth",
                    evaluation_suite=suite,
                    resume_directory=run_directory,
                    progress_callback=None,
                    **settings,
                )

            with (
                mock.patch(
                    "tools.evaluate_model_lineage.discover_models", return_value=((current,), ())
                ),
                mock.patch(
                    "tools.evaluate_model_lineage.evaluate_standard_model"
                ) as evaluate_standard,
                mock.patch(
                    "tools.evaluate_model_lineage.evaluate_head_to_head_pair"
                ) as evaluate_pair,
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "original evaluation suite cannot be verified"
                ):
                    resume()
                historical_config = dict(config)
                historical_config.pop("evaluation_rules_protocol")
                config_path.write_text(json.dumps(historical_config), encoding="utf-8")
                details_path = run_directory / "game_details.csv"
                historical_details = details_path.read_bytes()
                with self.assertRaisesRegex(RuntimeError, "evaluation rules changed"):
                    resume()
                self.assertEqual(details_path.read_bytes(), historical_details)
                self.assertEqual(json.loads(config_path.read_text()), historical_config)
                previous_config = {
                    **config,
                    "evaluation_rules_protocol": PREVIOUS_EVALUATION_RULES_PROTOCOL,
                }
                config_path.write_text(json.dumps(previous_config), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "evaluation rules changed"):
                    resume()
                self.assertEqual(details_path.read_bytes(), historical_details)
                self.assertEqual(json.loads(config_path.read_text()), previous_config)
                config_path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaisesRegex(
                    RuntimeError, "original evaluation rotation and limits"
                ):
                    resume(evaluation_rotation=1)
                with self.assertRaisesRegex(
                    RuntimeError, "original evaluation rotation and limits"
                ):
                    resume(head_to_head_limit=1)
                manifest = suite / "manifest.json"
                original = manifest.read_text(encoding="utf-8")
                manifest.write_text(
                    json.dumps([{**entries[0], "suite_version": 11}]), encoding="utf-8"
                )
                with self.assertRaisesRegex(RuntimeError, "evaluation suite changed"):
                    resume()
                manifest.write_text(original, encoding="utf-8")
                (suite / "state.hansa").write_bytes(b"changed without changing manifest")
                with self.assertRaisesRegex(RuntimeError, "evaluation suite changed"):
                    resume()
                evaluate_standard.assert_not_called()
                evaluate_pair.assert_not_called()


if __name__ == "__main__":
    unittest.main()
