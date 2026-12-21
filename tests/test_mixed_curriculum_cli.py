"""Verify the public setup path without collecting games or training weights."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from ai.observation_schema import observation_schema_metadata

from tools import run_curriculum_training as cli
from training.curriculum import (
    MODEL_CHECKPOINT_FORMAT,
    MODEL_CHECKPOINT_VERSION,
    TRAINING_CHECKPOINT_FORMAT,
    TRAINING_CHECKPOINT_VERSION,
    CurriculumRunError,
    verify_completed_backup,
)
from training.mixed_batch_plan import MixedBatchPlan
from training.mixed_batch_runner import MixedBatchRunner


class MixedCurriculumCLITests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.trial = self.root / "candidate"
        self.source = self.root / "trusted-backup"
        self.evaluation = self.root / "held-out"
        for folder in (self.trial, self.source, self.evaluation):
            folder.mkdir()
        self.checkpoint = self.trial / "training_checkpoint.pth"
        self.positions = self.root / "positions.json"
        self.positions.write_text(json.dumps(["manual/example.hansa"]), encoding="utf-8")
        self.args = [
            "--checkpoint",
            str(self.checkpoint),
            "--mixed-positions",
            str(self.positions),
            "--evaluation-suite",
            str(self.evaluation),
            "--iterations",
            "500",
        ]
        self.first = [*self.args, "--mixed-backup", str(self.source)]
        self.plan = MixedBatchPlan(124, (), "tested-holdout", frozenset())
        self.fixture = self.enterContext(
            patch("training.mixed_batch_runner.build_mixed_batch_plan", return_value=self.plan)
        )
        self.loader = self.enterContext(
            patch.object(cli.SelfPlayTrainer, "from_checkpoint", side_effect=self.load_trainer)
        )
        self.enterContext(patch("builtins.print"))
        self.play = self.enterContext(
            patch.object(
                MixedBatchRunner,
                "_collect_training",
                side_effect=CurriculumRunError("synthetic stop before any game"),
            )
        )
        probe = object.__new__(cli.BalancedCurriculumRunner)
        probe.config = cli._curriculum_config(cli.parse_args(self.first))
        self.state = {
            "configuration_version": 4,
            "configuration_signature": probe._configuration_signature(),
            "batch_number": 3,
            "batch_complete": True,
        }
        self.write_backup(self.source, self.state)
        self.copy_backup(self.source)

    @staticmethod
    def load_trainer(path):
        state = torch.load(path, map_location="cpu", weights_only=True)["curriculum_state"]
        return SimpleNamespace(
            curriculum_state=state,
            config=cli.TrainingConfig(),
            progress=SimpleNamespace(completed_games=12, training_updates=12),
        )

    def write_backup(self, directory, state):
        directory.mkdir(parents=True, exist_ok=True)
        results = b"game#,batch#,run\n12,3,evaluation_fresh\n"
        results_digest = hashlib.sha256(results).hexdigest()
        (directory / "results.csv").write_bytes(results)
        state = state | {"results_sha256": results_digest}
        torch.save(
            {
                "training_checkpoint_format": TRAINING_CHECKPOINT_FORMAT,
                "training_checkpoint_version": TRAINING_CHECKPOINT_VERSION,
                "state_dict": {"test_weight": torch.tensor([1.0])},
                **observation_schema_metadata(),
                "curriculum_state": state,
            },
            directory / "training_checkpoint.pth",
        )
        torch.save(
            {
                "model_checkpoint_format": MODEL_CHECKPOINT_FORMAT,
                "model_checkpoint_version": MODEL_CHECKPOINT_VERSION,
                "state_dict": {"test_weight": torch.tensor([1.0])},
                **observation_schema_metadata(),
            },
            directory / "hansa_nn_model.pth",
        )
        meta = {
            "backup_kind": "completed_batch",
            "batch_number": state["batch_number"],
            "configuration_signature": state["configuration_signature"],
            "results_sha256": results_digest,
            "training_checkpoint_sha256": hashlib.sha256(
                (directory / "training_checkpoint.pth").read_bytes()
            ).hexdigest(),
            "model_sha256": hashlib.sha256(
                (directory / "hansa_nn_model.pth").read_bytes()
            ).hexdigest(),
        }
        (directory / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    def copy_backup(self, source):
        for name in ("training_checkpoint.pth", "results.csv", "hansa_nn_model.pth"):
            shutil.copy2(source / name, self.trial / name)

    def test_initial_full_bootstrap_and_pinned_resume_without_play(self):
        source_bytes = {p.name: p.read_bytes() for p in self.source.iterdir()}
        with self.assertRaisesRegex(SystemExit, "Restart in a new experiment folder"):
            cli.main(self.first)
        self.loader.assert_called_once_with(self.checkpoint)
        self.fixture.assert_called_once_with(
            (self.root / "manual/example.hansa",),
            seed=124,
            evaluation_suite=self.evaluation,
            practice_root=None,
        )
        backup = self.trial / "backups" / "batch_0003"
        self.assertEqual(verify_completed_backup(backup)["batch_number"], 3)
        completed = self.trial / "backups" / "batch_0004"
        self.write_backup(
            completed,
            self.state
            | {
                "batch_number": 4,
                "mixed_plan_id": self.plan.identity,
                "mixed_origin_batch": 3,
            },
        )
        self.copy_backup(completed)
        with self.assertRaisesRegex(SystemExit, "synthetic stop before any game"):
            cli.main(self.args)
        self.assertEqual(self.play.call_count, 2)
        self.assertEqual({p.name: p.read_bytes() for p in self.source.iterdir()}, source_bytes)
        with self.assertRaisesRegex(ValueError, "requires its original mixed training plan"):
            cli.main(
                ["--checkpoint", str(self.checkpoint), "--csv", str(self.trial / "results.csv")]
            )

    def test_undo_learning_requires_verified_isolated_copy_and_keeps_opt_in(self):
        args = [
            "--checkpoint",
            str(self.checkpoint),
            "--playable-model",
            str(self.trial / "hansa_nn_model.pth"),
            "--csv",
            str(self.trial / "results.csv"),
            "--learn-avoidable-move-undos",
        ]
        with self.assertRaisesRegex(SystemExit, "separate existing checkpoint copy"):
            cli.main(["--learn-avoidable-move-undos"])
        self.loader.assert_not_called()
        with self.assertRaisesRegex(SystemExit, "--undo-backup"):
            cli.main(args)
        with patch.object(cli, "BalancedCurriculumRunner") as runner:
            runner.return_value.run.side_effect = RuntimeError("stop before games")
            with self.assertRaisesRegex(RuntimeError, "stop before games"):
                cli.main([*args, "--undo-backup", str(self.source)])
            trainer = runner.call_args.args[0]
            self.assertTrue(trainer.config.learn_avoidable_move_undos)
            runner.return_value.run.assert_called_once()

        with (
            patch.object(cli.SelfPlayTrainer, "from_checkpoint", return_value=trainer),
            patch.object(cli, "BalancedCurriculumRunner") as runner,
        ):
            runner.return_value.run.side_effect = RuntimeError("stop before games")
            with self.assertRaisesRegex(RuntimeError, "stop before games"):
                cli.main(args[:-1])
            self.assertTrue(runner.call_args.args[0].config.learn_avoidable_move_undos)

    def test_missing_playable_alias_and_link_fail_before_loading(self):
        self.loader.assert_not_called()
        self.trial.joinpath("hansa_nn_model.pth").unlink()
        with self.assertRaisesRegex(SystemExit, "Missing hansa_nn_model.pth"):
            cli.main(self.first)
        self.copy_backup(self.source)
        original_args = self.first.copy()
        original_args[original_args.index("--checkpoint") + 1] = str(
            self.source / "training_checkpoint.pth"
        )
        with self.assertRaisesRegex(SystemExit, "original backup folder|backup, evaluation"):
            cli.main(original_args)
        eval_args = self.first.copy()
        eval_args[eval_args.index("--checkpoint") + 1] = str(
            self.evaluation / "candidate/training_checkpoint.pth"
        )
        with self.assertRaisesRegex(SystemExit, "backup, evaluation"):
            cli.main(eval_args)
        try:
            (self.trial / "failures").symlink_to(self.source, target_is_directory=True)
        except OSError:
            pass
        else:
            with self.assertRaisesRegex(SystemExit, "not a link"):
                cli.main(self.first)
        self.loader.assert_not_called()
        self.play.assert_not_called()

    def test_evaluation_overlap_fails_before_any_learning(self):
        self.fixture.side_effect = ValueError("Map 1, 3 players belongs to held-out eval")
        with self.assertRaisesRegex(SystemExit, "belongs to held-out eval"):
            cli.main(self.first)
        self.play.assert_not_called()
        self.assertFalse((self.trial / "backups").exists())
