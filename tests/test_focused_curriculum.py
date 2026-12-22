from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import json
from io import StringIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_config import GameConfiguration
from game.loaded_state_validation import validate_loaded_game
from tools.generate_move_claim_early import board_fingerprint
from training import focused_states
from training.balanced_curriculum import BalancedCurriculumRunner, _PROFILE_BY_NAME
from training.focused_curriculum import (
    FocusedCurriculumRunner,
    _generate_verified_focused_start,
    _useful_focused_claim,
    verify_focused_policy,
)
from training.focused_plan import (
    FOCUSED_SEED_WINDOW,
    LEGACY_FOCUSED_PROFILE,
    FocusedSlot,
    focused_seed,
    focused_slot,
)
from training.focused_states import focused_position_key, generate_focused_start
from training.self_play import TrainingConfig
from training.targeted_state_generator import StateGenerationError


class FocusedCurriculumTests(unittest.TestCase):
    def test_final_move_retry_searches_bounded_extra_seed_blocks(self):
        # Synthetic Batch 6 game 70: actual 5-player Britannia Book4 End
        # setup can fail all 32 original attempts. Preserve the earlier path.
        slot = focused_slot(124, 2569, profile=LEGACY_FOCUSED_PROFILE)
        seed = focused_seed(451261, 5, 5)
        config = TrainingConfig(full_income_square_green_city=True, disable_move_action=False)
        with redirect_stdout(StringIO()):
            with self.assertRaises(StateGenerationError):
                _generate_verified_focused_start(slot, seed, config)
            start = _generate_verified_focused_start(slot, seed, config, final_retry=True)
        self.assertEqual(start.label, "move_to_claim_book4")
        self.assertEqual(start.stage, "end")
        self.assertEqual(len(start.game.current_player.holding_pieces), 4)
        self.assertGreaterEqual(start.game.seed, seed + 32 * 1_000_003)
        self.assertLess(start.game.seed, seed + FOCUSED_SEED_WINDOW)
        self.assertTrue(all(16 <= player.score <= 17 for player in start.game.players))
        scores = start.game.projected_scores()
        self.assertLessEqual(max(scores) - min(scores), 3)
        validate_loaded_game(start.game)
        self.assertEqual(verify_focused_policy(start, config).proof, start.proof)

    def test_final_move_fallback_preserves_success_and_rejects_exhaustion(self):
        slot = focused_slot(124, 2569, profile=LEGACY_FOCUSED_PROFILE)
        seed = focused_seed(451261, 0, 5)
        config = TrainingConfig(full_income_square_green_city=True, disable_move_action=False)
        module = "training.focused_curriculum"
        sentinel = object()
        with (
            patch(f"{module}.generate_focused_start", return_value=sentinel) as generate,
            patch(f"{module}.verify_focused_policy", return_value=sentinel),
        ):
            self.assertIs(
                _generate_verified_focused_start(slot, seed, config, final_retry=True), sentinel
            )
            self.assertEqual(generate.call_count, 1)
        with (
            patch(f"{module}.generate_focused_start", return_value=sentinel) as generate,
            patch(
                f"{module}.verify_focused_policy",
                side_effect=StateGenerationError("no useful Claim"),
            ),
        ):
            with self.assertRaisesRegex(StateGenerationError, "no useful Claim"):
                _generate_verified_focused_start(slot, seed, config)
            self.assertEqual(generate.call_count, 1)
            generate.reset_mock()
            with self.assertRaisesRegex(StateGenerationError, "no useful Claim"):
                _generate_verified_focused_start(slot, seed, config, final_retry=True)
            self.assertEqual(
                [c.args[1] for c in generate.call_args_list],
                [seed + n * 32 * 1_000_003 for n in range(9)],
            )

    def test_generated_families_are_visible_under_live_training_policy(self):
        cases = (
            (1, 3, "early_upgrade", 0),
            (2, 4, "move_to_claim", 0),
            (1, 4, "move_to_claim", 1),
            (3, 3, "regional_move_to_claim", 0),
            (3, 5, "regional_move_to_claim", 3),
        )
        for board, seats, family, occurrence in cases:
            with self.subTest(board=board, players=seats, family=family):
                slot = FocusedSlot(0, True, board, seats, family, occurrence)
                for seed in range(600_001, 600_007):
                    try:
                        with redirect_stdout(StringIO()):
                            start = generate_focused_start(
                                slot,
                                seed,
                                move_profile=_PROFILE_BY_NAME[
                                    ("mid", "late", "end")[occurrence % 3]
                                ],
                            )
                            verified = verify_focused_policy(
                                start, TrainingConfig(full_income_square_green_city=True)
                            )
                            trial = deepcopy(start.game)
                            for index in verified.proof[:-1]:
                                trial.apply_ai_action(index)
                            self.assertTrue(
                                _useful_focused_claim(
                                    trial, DEFAULT_ACTION_CODEC.decode(verified.proof[-1])
                                )
                            )
                    except StateGenerationError:
                        continue
                    break
                else:
                    self.fail("No policy-visible focused witness in the bounded test seeds")

    def test_merchant_office_retry_does_not_keep_a_rejected_placement(self):
        slot = FocusedSlot(0, True, 1, 3, "merchant_office", 0)
        place_office = focused_states._place_office
        create_game = GameConfiguration.create_game

        for seed in (600_004, None):
            with self.subTest(seed=seed):
                rejected = []
                created = []

                def reject_first_placement(office, player, pools):
                    placed = place_office(office, player, pools)
                    if placed and not rejected:
                        rejected.append(office)
                        return False
                    return placed

                def deterministic_setup(config):
                    if config.seed is not None:
                        return create_game(config)
                    # Give each would-be entropy draw a different reproducible board.
                    game = create_game(replace(config, seed=600_004 + len(created)))
                    game.seed = None
                    game.configuration = config
                    created.append(game.rng.getstate())
                    return game

                with (
                    patch.object(
                        focused_states, "_place_office", side_effect=reject_first_placement
                    ),
                    patch.object(focused_states, "Random", side_effect=lambda _: Random(600_004)),
                    patch.object(GameConfiguration, "create_game", deterministic_setup),
                ):
                    start = generate_focused_start(slot, seed)

                (discarded_office,) = rejected
                self.assertIsNotNone(discarded_office.controller)
                game = start.game
                self.assertEqual(game.seed, seed)
                if seed is None:
                    (initial_rng,) = created
                    self.assertEqual(game.rng.getstate(), initial_rng)
                action = DEFAULT_ACTION_CODEC.decode(start.proof[0])
                target = game.selected_map.routes[action.route_slot].cities[
                    action.interaction_slot - 1
                ]
                for city in game.selected_map.cities:
                    for office in city.offices:
                        self.assertIsNot(office, discarded_office)
                        if city is not target:
                            self.assertIsNone(office.controller)
                validate_loaded_game(game)

    def test_merchant_office_practice_preserves_both_real_choices(self):
        config = TrainingConfig(full_income_square_green_city=True, disable_move_action=False)
        for board in (1, 2, 3):
            for seats in (3, 4, 5):
                for occurrence in (0, 1):
                    slot = FocusedSlot(0, True, board, seats, "merchant_office", occurrence)
                    with self.subTest(board=board, seats=seats, occurrence=occurrence):
                        with redirect_stdout(StringIO()):
                            start = generate_focused_start(slot, 600_001)
                            verified = verify_focused_policy(start, config)
                        game = start.game
                        actor = game.current_player
                        validate_loaded_game(game)
                        self.assertEqual(verified.proof, start.proof)
                        self.assertEqual(start.alternatives, start.alternate_proof)
                        fingerprint = focused_position_key(game)
                        count = (
                            actor.general_stock_circles
                            + actor.personal_supply_circles
                            + sum(
                                post.owner is actor and post.owner_piece_shape == "circle"
                                for route in game.selected_map.routes
                                for post in route.posts
                            )
                        )
                        if occurrence == 0:
                            self.assertEqual(count, 1)
                        else:
                            self.assertGreaterEqual(count, 2)
                        for trace, shape in (
                            (start.proof, "circle"),
                            (start.alternate_proof, "square"),
                        ):
                            with self.subTest(shape=shape):
                                trial = deepcopy(game)
                                player = trial.current_player
                                action = DEFAULT_ACTION_CODEC.decode(trace[0])
                                city = trial.selected_map.routes[action.route_slot].cities[
                                    action.interaction_slot - 1
                                ]
                                office = next(o for o in city.offices if o.is_open())
                                self.assertEqual(office.shape, shape)
                                trial.apply_ai_action(trace[0])
                                self.assertIs(office.controller, player)
                                self.assertEqual(office.owner_piece_shape, shape)
                                self.assertEqual(
                                    player.general_stock_circles + player.personal_supply_circles,
                                    count - (shape == "circle"),
                                )
                                self.assertFalse(trial.game_end)
                                validate_loaded_game(trial)
                        self.assertEqual(focused_position_key(game), fingerprint)
                        self.assertEqual(
                            focused_position_key(generate_focused_start(slot, 600_001).game),
                            fingerprint,
                        )
        with self.assertRaisesRegex(StateGenerationError, "wrong office shape"):
            verify_focused_policy(replace(start, proof=start.alternate_proof), config)

    def test_keys_positions_with_same_route_layout_are_distinct(self):
        # Actual v2 seed124 first-batch collision: the old layout-only key
        # falsely rejects the later four-office network after the one-office network.
        starts = [
            generate_focused_start(
                focused_slot(124, index, profile=LEGACY_FOCUSED_PROFILE), focused_seed(index, 0, 5)
            )
            for index in (51, 173)
        ]
        first, second = (start.game for start in starts)
        self.assertEqual(board_fingerprint(first), board_fingerprint(second))
        self.assertEqual(first.calculate_largest_network(first.current_player), 1)
        self.assertEqual(second.calculate_largest_network(second.current_player), 4)
        self.assertNotEqual(focused_position_key(first), focused_position_key(second))

        # A setup seed or RNG alone must not make the same decision look new.
        repeat = deepcopy(first)
        repeat.seed += 1
        repeat.rng.seed(repeat.seed)
        self.assertEqual(focused_position_key(first), focused_position_key(repeat))

        # Exercise the real runner key check with the completed first position.
        runner = object.__new__(FocusedCurriculumRunner)
        runner.config = SimpleNamespace(seed=124, retry_limit=5)
        runner.training_generation_number = runner.game_number = 173
        runner.focused_origin_generation = 0
        runner.focused_holdout_origins = frozenset()
        runner._focused_board_keys = {focused_position_key(first)}
        runner._pending_focused_key = None
        runner.trainer = SimpleNamespace(config=TrainingConfig(disable_move_action=False))
        duplicate = replace(starts[0], game=repeat)
        duplicate.game.seed = focused_seed(173, 1, 5)
        duplicate.game.rng.seed(duplicate.game.seed)
        request = runner.config.seed + runner.game_number * 10_007
        with (
            patch(
                "training.focused_curriculum.generate_focused_start",
                side_effect=(starts[1], duplicate),
            ),
            patch(
                "training.focused_curriculum.save_game", return_value=Path("unused.hansa")
            ) as save,
        ):
            runner._generate_state(None, request, Path("unused"))
            self.assertEqual(runner._pending_focused_key, focused_position_key(second))
            with self.assertRaisesRegex(StateGenerationError, "repeats a completed position"):
                runner._generate_state(None, request + 1, Path("unused"))
            self.assertIsNone(runner._pending_focused_key)
            save.assert_called_once()

        # Repeated multiplier 2→2 is still a distinct Keys track choice.
        repeat = deepcopy(first)
        player = repeat.current_player
        player.upgrade_keys()
        key_after_first = focused_position_key(repeat)
        multiplier = player.keys
        player.upgrade_keys()
        self.assertEqual(player.keys, multiplier)
        self.assertNotEqual(focused_position_key(repeat), key_after_first)

    def test_keys_focus_counts_owned_offices_not_controlled_cities(self):
        config = TrainingConfig(full_income_square_green_city=True, disable_move_action=False)
        for board in (1, 2, 3):
            for seats in (3, 4, 5):
                for position, size in enumerate((1, 2, 4, 8)):
                    keys_index = (board + seats + position) % 4
                    occurrence = position + 4 * keys_index
                    slot = FocusedSlot(0, True, board, seats, "network_keys", occurrence)
                    with self.subTest(board=board, seats=seats, size=size, track=keys_index):
                        with redirect_stdout(StringIO()):
                            start = generate_focused_start(slot, 600_001)
                            fingerprint = board_fingerprint(start.game)
                            verified = verify_focused_policy(start, config)
                        game = start.game
                        player = game.current_player
                        self.assertEqual(verified.proof, start.proof)
                        self.assertEqual(board_fingerprint(game), fingerprint)
                        self.assertEqual(game.calculate_largest_network(player), size)
                        self.assertEqual(player.keys_index, keys_index)
                        shared = [
                            city
                            for city in game.selected_map.cities
                            if city.has_office_owned_by(player)
                            and city.determine_controller() is not player
                        ]
                        self.assertTrue(shared)
                        if size >= 2:
                            self.assertTrue(
                                any(
                                    sum(office.controller is player for office in city.offices) >= 2
                                    for city in shared
                                )
                            )
                        trial = deepcopy(game)
                        actor = trial.current_player
                        before_keys = actor.keys
                        before_score = trial.projected_scores()[trial.current_player_index]
                        trial.apply_ai_action(verified.proof[0])
                        validate_loaded_game(trial)
                        self.assertEqual(actor.keys_index, keys_index + 1)
                        self.assertEqual(trial.calculate_largest_network(actor), size)
                        self.assertGreaterEqual(
                            trial.projected_scores()[game.current_player_index] - before_score,
                            size * (actor.keys - before_keys),
                        )

    def test_regional_witness_selects_useful_claim_or_rejects_neutral_seed(self):
        slot = FocusedSlot(0, True, 3, 4, "regional_move_to_claim", 1)
        config = TrainingConfig(full_income_square_green_city=True, disable_move_action=False)
        with redirect_stdout(StringIO()):
            neutral = generate_focused_start(slot, 922_848)
            with self.assertRaisesRegex(StateGenerationError, "no policy-visible useful Claim"):
                verify_focused_policy(neutral, config)
            start = generate_focused_start(slot, 922_849)
            original = board_fingerprint(start.game)
            verified = verify_focused_policy(start, config)
        self.assertEqual(board_fingerprint(start.game), original)
        self.assertEqual(verified.proof[:-1], start.proof[:-1])
        self.assertEqual(verified.alternate_proof, start.alternate_proof)
        self.assertNotEqual(verified.proof[-1], start.proof[-1])
        trial = deepcopy(start.game)
        for index in verified.proof[:-1]:
            trial.apply_ai_action(index)
        self.assertFalse(_useful_focused_claim(trial, DEFAULT_ACTION_CODEC.decode(start.proof[-1])))
        self.assertTrue(
            _useful_focused_claim(trial, DEFAULT_ACTION_CODEC.decode(verified.proof[-1]))
        )

    def test_normal_evaluation_and_complete_collection_remain_parent_paths(self):
        runner = object.__new__(FocusedCurriculumRunner)
        stage, seed, directory = object(), 104, Path("unused")
        with patch.object(
            BalancedCurriculumRunner, "_generate_state", return_value="evaluation"
        ) as generate:
            self.assertEqual(
                runner._generate_state(stage, seed, directory, map_num=2, player_count=4),
                "evaluation",
            )
            generate.assert_called_once_with(stage, seed, directory, map_num=2, player_count=4)
        self.assertIs(
            FocusedCurriculumRunner._collect_training, BalancedCurriculumRunner._collect_training
        )

    def test_completed_cursor_and_focus_profile_are_explicitly_pinned(self):
        runner = object.__new__(FocusedCurriculumRunner)
        runner.config = SimpleNamespace(seed=124, retry_limit=5)
        runner.training_generation_number = 1_500
        runner.focused_origin_generation = 1_000
        runner.game_number = 2_000
        runner.report_game_number = 2_010
        runner.focused_holdout_id = "held-out"
        runner.trainer = SimpleNamespace(config=TrainingConfig(full_income_square_green_city=True))
        runner._focused_board_keys = {"prior"}
        runner._pending_focused_key = "new"
        self.assertFalse(runner._current_focus_slot().focused)
        with patch.object(BalancedCurriculumRunner, "_curriculum_state", return_value={}):
            state = runner._curriculum_state()
        self.assertEqual(state["focused_origin_generation"], 1_000)
        self.assertEqual(state["focused_holdout_id"], "held-out")
        self.assertTrue(state["focused_policy"]["full_income_square_green_city"])
        self.assertTrue(state["focused_policy"]["require_useful_claim_witness"])
        runner._record_completed_training_game()
        self.assertTrue(runner._current_focus_slot().focused)
        self.assertEqual(runner.training_generation_number, 1_501)
        self.assertEqual(runner._focused_board_keys, {"prior", "new"})

    def test_actual_attempt_seed_is_rejected_if_held_out(self):
        runner = object.__new__(FocusedCurriculumRunner)
        runner.focused_holdout_origins = {(2, 4, 123)}
        runner._verify_origin(2, 4, 124)
        with self.assertRaises(StateGenerationError):
            runner._verify_origin(2, 4, 123)

    def test_normal_profile_uses_disjoint_attempt_window_and_actual_origin(self):
        runner = object.__new__(FocusedCurriculumRunner)
        runner.config = SimpleNamespace(seed=124, retry_limit=5)
        runner.training_generation_number = runner.focused_origin_generation = 1000
        runner.game_number = 1200
        runner._focused_board_keys = set()
        runner._pending_focused_key = None
        selected_seed = focused_seed(1000, 2, 5)
        request_seed = runner.config.seed + runner.game_number * 10_007 + 2
        with TemporaryDirectory() as d:
            metadata = Path(d) / "state.json"
            actual = selected_seed + FOCUSED_SEED_WINDOW - 1
            metadata.write_text(json.dumps({"attempt_seed": actual}))
            descriptor = SimpleNamespace(
                seed=selected_seed, metadata_path=metadata, map_num=2, player_count=4
            )
            runner.focused_holdout_origins = {(2, 4, actual)}
            with patch.object(
                BalancedCurriculumRunner, "_generate_state", return_value=descriptor
            ) as generate:
                with self.assertRaisesRegex(StateGenerationError, "held-out evaluation"):
                    runner._generate_state(None, request_seed, Path(d))
                generate.assert_called_once_with(None, selected_seed, Path(d))
                metadata.write_text(
                    json.dumps({"attempt_seed": selected_seed + FOCUSED_SEED_WINDOW})
                )
                with self.assertRaisesRegex(StateGenerationError, "reserved setup seed window"):
                    runner._generate_state(None, request_seed, Path(d))
