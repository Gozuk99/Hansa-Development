"""Prepared openings preserve real rules and separate assisted choices."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from random import Random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch, Mock

import torch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_config import GameConfiguration, human_players
from game.game_runner import select_progress_action
from game.loaded_state_validation import validate_loaded_game
from game.invariants import GameInvariantError
from game.persistence import load_game
from game.structured_actions import IncomeInteraction, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from training.balanced_curriculum import MATURITY_CYCLE
from training.curriculum import StateDescriptor
from training.focused_plan import FOCUSED_SEED_WINDOW
from training.prepared_opening import (
    prepare_opening,
    goal_is_useful,
    _set_first_turn,
    prepared_opening_choice_records,
)
from training.self_play import (
    ActionSelection,
    SelfPlayTrainer,
    TrainingConfig,
    training_action_mask,
)
from tests.test_map2_opening_practice import FrozenOpeningQ
from training.training_balance import configuration_at
from training.targeted_state_generator import StateGenerationError
from training.upgrade_demonstration_curriculum import (
    UpgradeDemonstrationCurriculumRunner,
    _DEMO_FALLBACK_SEED_STRIDE,
    prepared_opening_schedule,
    prepared_opening_mode,
    prepared_opening_resume_origin,
    upgrade_demonstration_slot,
)


def new_game(map_num, player_count, seed):
    return GameConfiguration(
        map_num=map_num,
        player_count=player_count,
        player_controls=human_players(player_count),
        seed=seed,
        randomize_starting_bonus_marker_locations=True,
    ).create_game()


def stock(game, player, shape):
    return (
        getattr(player, f"general_stock_{shape}s")
        + getattr(player, f"personal_supply_{shape}s")
        + sum(
            post.owner is player and post.owner_piece_shape == shape
            for route in game.selected_map.routes
            for post in route.posts
        )
    )


class PreparedOpeningTests(unittest.TestCase):
    def test_schedule_preserves_all_nine_cells_and_maturities(self):
        for seed in (1, 27, 107, 1007):
            for block in range(4):
                # Actual #1005 legacy cursor had ordinary offset 3250.
                origin = (3250, 0, 17, 3463)[block]
                result = prepared_opening_schedule(seed, block, origin)
                self.assertEqual(
                    Counter(mode for mode, _ in result), {None: 30, "forced": 10, "free": 10}
                )
                for mode in ("forced", "free"):
                    cells = {
                        configuration_at(seed, origin + block * 50 + i)
                        for i, (actual, _) in enumerate(result)
                        if actual == mode
                    }
                    self.assertEqual(len(cells), 9)
                old = []
                for index in range(origin + block * 50, origin + block * 50 + 50):
                    maturity_block, within = divmod(index, len(MATURITY_CYCLE))
                    profiles = list(MATURITY_CYCLE)
                    Random(seed + 500_009 + maturity_block * 1_000_003).shuffle(profiles)
                    old.append(profiles[within].name)
                self.assertEqual(Counter(old), Counter(m.name for _, m in result))
                self.assertTrue(all(m.fresh for mode, m in result if mode))

    def test_legacy_nonzero_batch_offset_preserves_full_roster(self):
        cursor = 32503
        origin = cursor // 10
        slots = [upgrade_demonstration_slot(124, i) for i in range(cursor, cursor + 500)]
        demo = [s for s in slots if s.demonstration]
        ordinary = [s for s in slots if not s.demonstration]
        self.assertEqual(len(demo), 450)
        self.assertEqual(
            Counter(prepared_opening_mode(124, s.index, origin) for s in ordinary),
            {None: 30, "forced": 10, "free": 10},
        )
        for mode in ("forced", "free"):
            self.assertEqual(
                len(
                    {
                        (s.map_num, s.player_count)
                        for s in ordinary
                        if prepared_opening_mode(124, s.index, origin) == mode
                    }
                ),
                9,
            )

    def test_interrupted_prepared_batch_reanchors_new_full_batch(self):
        saved = {"prepared_opening_origin_index": 3250}
        cursor = 3261
        for partial, batch_size, expected in (
            (True, 500, cursor),
            (False, 500, cursor),
            (False, 10, 3250),
        ):
            origin = prepared_opening_resume_origin(
                saved, cursor, partial=partial, batch_size=batch_size
            )
            self.assertEqual(origin, expected)
            if origin == cursor:
                counts = Counter(
                    prepared_opening_mode(124, i, origin) for i in range(cursor, cursor + 50)
                )
                self.assertEqual(counts, {None: 30, "forced": 10, "free": 10})
        self.assertEqual(
            prepared_opening_resume_origin(saved, 3300, partial=False, batch_size=500), 3250
        )
        with self.assertRaises(ValueError):
            prepared_opening_resume_origin(
                {"prepared_opening_origin_index": cursor + 1}, cursor, partial=True, batch_size=500
            )

    def test_emergency_fallback_is_explicit_and_not_a_prepared_lesson(self):
        runner = object.__new__(UpgradeDemonstrationCurriculumRunner)
        runner.config = SimpleNamespace(seed=124)
        runner.prepared_opening_origin_index = 3250
        runner.demonstration_holdout_origins = set()
        runner._report = Mock()
        ordinary_index = next(
            i for i in range(3250, 3300) if prepared_opening_mode(124, i, 3250) == "forced"
        )
        slot = upgrade_demonstration_slot(124, ordinary_index * 10 + 9)
        seed = 867220
        ordinary_seed = seed + FOCUSED_SEED_WINDOW - _DEMO_FALLBACK_SEED_STRIDE
        descriptor = StateDescriptor(
            Path("scratch.hansa"),
            None,
            slot.map_num,
            slot.player_count,
            ordinary_seed,
            scenario="fresh",
        )
        with patch(
            "training.upgrade_demonstration_curriculum.BalancedCurriculumRunner._generate_state",
            return_value=descriptor,
        ):
            result = runner._ordinary_emergency_state("stage", Path("."), slot, seed)
        self.assertEqual(result.scenario, "fresh+prepared_opening_forced_fallback")
        self.assertFalse(result.prepared_opening_goals)
        self.assertIn(
            "not counted as a completed prepared lesson", runner._report.call_args.args[0]
        )

    def test_actual_runner_saves_and_loads_prepared_descriptors(self):
        runner = object.__new__(UpgradeDemonstrationCurriculumRunner)
        runner.config = SimpleNamespace(seed=124)
        runner.prepared_opening_origin_index = 3250
        runner.demonstration_holdout_origins = set()
        with TemporaryDirectory() as tmp:
            for mode in ("forced", "free"):
                ordinary_index = next(
                    i for i in range(3250, 3300) if prepared_opening_mode(124, i, 3250) == mode
                )
                slot = upgrade_demonstration_slot(124, ordinary_index * 10 + 9)
                descriptor = runner._generate_slot_state(
                    "stage", Path(tmp), slot, 867220 + ordinary_index, allow_fallback=False
                )
                self.assertEqual(descriptor.scenario, f"fresh+prepared_opening_{mode}")
                self.assertEqual(descriptor.prepared_opening_force, mode == "forced")
                self.assertEqual(len(descriptor.prepared_opening_goals), slot.player_count)
                game = load_game(descriptor.path, restore_ai_model=False)
                validate_loaded_game(game)
                for goal in descriptor.prepared_opening_goals:
                    _set_first_turn(game, goal.actor)
                    self.assertTrue(goal_is_useful(game, goal))

    def test_all_nine_cells_conserve_stock_and_prove_benefits(self):
        categories = set()
        for map_num in range(1, 4):
            for count in (3, 4, 5):
                assignments = set()
                for repeat in range(4):
                    seed = 8744 + 100 * map_num + 10 * count + repeat
                    game = new_game(map_num, count, seed)
                    original_stocks = tuple(
                        tuple(stock(game, p, shape) for shape in ("square", "circle"))
                        for p in game.players
                    )
                    original_abilities = tuple(
                        (p.actions_index, p.keys_index, p.bank, p.book, p.privilege)
                        for p in game.players
                    )
                    goals = prepare_opening(game)
                    replay = new_game(map_num, count, seed)
                    self.assertEqual(goals, prepare_opening(replay))
                    self.assertEqual(len(goals), count)
                    assignments.add(tuple(g.route_slot for g in goals))
                    self.assertEqual(len(set(g.route_slot for g in goals)), count)
                    self.assertEqual(
                        original_stocks,
                        tuple(
                            tuple(stock(game, p, shape) for shape in ("square", "circle"))
                            for p in game.players
                        ),
                    )
                    self.assertEqual(
                        original_abilities,
                        tuple(
                            (p.actions_index, p.keys_index, p.bank, p.book, p.privilege)
                            for p in game.players
                        ),
                    )
                    self.assertEqual(game.turn_number, 1)
                    self.assertFalse(
                        any(o.controller for c in game.selected_map.cities for o in c.offices)
                    )
                    validate_loaded_game(game)
                    for goal in goals:
                        categories.add(goal.benefit)
                        p = game.players[goal.actor]
                        route = game.selected_map.routes[goal.route_slot]
                        self.assertTrue(all(post.owner is p for post in route.posts))
                        self.assertTrue(
                            all(
                                post.required_shape in (None, post.owner_piece_shape)
                                for post in route.posts
                            )
                        )
                        self.assertIsNone(route.region)
                        self.assertEqual(
                            sum(
                                post.owner is p
                                for r in game.selected_map.routes
                                for post in r.posts
                            ),
                            len(route.posts),
                        )
                        trial = deepcopy(game)
                        _set_first_turn(trial, goal.actor)
                        self.assertTrue(goal_is_useful(trial, goal))
                self.assertGreater(len(assignments), 1)
        self.assertTrue(
            {"Actions", "Bank", "Book", "Privilege", "Keys", "BonusMarker", "Office"} <= categories
        )

    def test_generated_invariant_failure_is_retryable(self):
        game = new_game(1, 3, 78221)
        with patch(
            "training.prepared_opening.validate_loaded_game",
            side_effect=GameInvariantError("fixture"),
        ):
            with self.assertRaisesRegex(StateGenerationError, "Invalid generated prepared opening"):
                prepare_opening(game)

    def test_income_only_mask_and_restore(self):
        game = new_game(1, 4, 22334)
        goals = prepare_opening(game)
        for actor, goal in enumerate(goals):
            trial = deepcopy(game)
            _set_first_turn(trial, actor)
            raw = torch.as_tensor(trial.ai_action_mask(), dtype=torch.bool)
            filtered = training_action_mask(
                trial, disable_move_action=True, restrict_prepared_opening=True
            )
            kinds = set()
            for i in raw.nonzero().flatten().tolist():
                action = DEFAULT_ACTION_CODEC.decode(i)
                if isinstance(action, IncomeInteraction):
                    self.assertFalse(filtered[i])
                    kinds.add("income")
                else:
                    self.assertTrue(filtered[i])
                    if isinstance(action, PostInteraction):
                        owner = trial.post_context(action.post_slot)[1].owner
                        kinds.add(
                            "move"
                            if owner is trial.current_player
                            else "displace"
                            if owner
                            else "place"
                        )
                    elif isinstance(action, RouteInteraction):
                        kinds.add("claim")
            self.assertTrue({"income", "move", "place", "claim"} <= kinds)
            self.assertTrue(filtered[goal.action_index])
            trial.round_number = 2
            self.assertTrue(
                torch.equal(
                    raw,
                    training_action_mask(
                        trial, disable_move_action=False, restrict_prepared_opening=True
                    ),
                )
            )

    def test_intervening_displacement_invalidates_designated_claim(self):
        game = new_game(1, 3, 72811)
        goals = prepare_opening(game)
        goal = goals[1]
        route = game.selected_map.routes[goal.route_slot]
        post = route.posts[0]
        shape = post.owner_piece_shape
        # Change ownership with a real legal displacement, then resolve it on
        # the actual engine before checking the later seat's designated claim.
        actions = [
            a
            for a in game.get_legal_actions()
            if isinstance(a, PostInteraction) and game.post_context(a.post_slot)[1] is post
        ]
        self.assertTrue(actions)
        game.apply_ai_action(DEFAULT_ACTION_CODEC.encode(actions[0]))
        self.assertIs(game.turn_phase, TurnPhase.DISPLACEMENT)
        for _ in range(12):
            if game.turn_phase is not TurnPhase.DISPLACEMENT:
                break
            game.apply_ai_action(DEFAULT_ACTION_CODEC.encode(game.get_legal_actions()[0]))
        self.assertIsNot(game.turn_phase, TurnPhase.DISPLACEMENT)
        _set_first_turn(game, 1)
        self.assertFalse(goal_is_useful(game, goal))
        self.assertNotEqual(post.owner, game.players[1])

    def test_collector_forced_and_free_games_complete_with_real_claims(self):
        trainer = SelfPlayTrainer(FrozenOpeningQ(), TrainingConfig(max_actions=1000))
        base = new_game(1, 3, 797224000)
        goals = prepare_opening(base)
        completed = {}
        for force in (True, False):
            game = deepcopy(base)
            rng = Random(972)

            def choose(scores, legal, _tier, groups=None, semantic_q_scores=None):
                groups = groups or tuple((index,) for index in legal)
                values = (
                    trainer._group_mean_scores(scores, groups)
                    if semantic_q_scores is None
                    else semantic_q_scores
                )
                # Deliberately choose a real non-claim first in free mode,
                # proving no hidden forced claim; then play normally.
                action = None
                if game.round_number == 1 and game.turn_phase is TurnPhase.ACTIONS:
                    action = next(
                        (
                            index
                            for index in legal
                            if isinstance(a := DEFAULT_ACTION_CODEC.decode(index), PostInteraction)
                            and game.post_context(a.post_slot)[1].owner is None
                        ),
                        None,
                    )
                if action is None:
                    action = select_progress_action(game, legal, rng)
                position, group = next((i, g) for i, g in enumerate(groups) if action in g)
                return ActionSelection(
                    action, False, trainer._model_rank(values, position), len(groups), group, values
                )

            with (
                patch("training.self_play.load_game", return_value=game),
                patch.object(trainer, "_select_action", side_effect=choose),
            ):
                result = trainer.collect_game(
                    "in-memory", prepared_opening_goals=goals, prepared_opening_force=force
                )
            self.assertTrue(result.completed)
            first = [d for d in result.decisions if d.prepared_opening_first_choice]
            self.assertEqual(len(first), 3)
            forced = [d for d in result.decisions if d.prepared_opening_forced_claim]
            self.assertEqual(len(forced), 3 if force else 0)
            if force:
                self.assertTrue(all(d.prepared_opening_designated_claim for d in forced))
                self.assertTrue(
                    all(
                        isinstance(DEFAULT_ACTION_CODEC.decode(d.action_index), RouteInteraction)
                        for d in forced
                    )
                )
                sampled = trainer._training_batches(
                    result.decisions, max_training_decisions=10, effective_batch_count=2
                )
                self.assertTrue({id(d) for d in forced} <= {id(d) for b in sampled for d in b})
            else:
                self.assertTrue(
                    all(
                        isinstance(DEFAULT_ACTION_CODEC.decode(d.action_index), PostInteraction)
                        for d in first
                    )
                )
            self.assertFalse(
                any(
                    isinstance(DEFAULT_ACTION_CODEC.decode(d.action_index), IncomeInteraction)
                    for d in result.decisions
                    if d.game_turn_number <= 3
                )
            )
            self.assertTrue(
                any(
                    isinstance(DEFAULT_ACTION_CODEC.decode(d.action_index), IncomeInteraction)
                    for d in result.decisions
                    if d.game_turn_number > 3
                )
            )
            records = prepared_opening_choice_records(goals, result.decisions)
            self.assertEqual(len(records), 3)
            assisted = (
                replace(first[0], route_planned=True),
                replace(first[1], adaptive_goal_source="teacher"),
                first[2],
            )
            self.assertEqual(
                prepared_opening_choice_records(goals, assisted),
                [records[2]],
            )
            self.assertEqual(sum(r["forced"] for r in records), 3 if force else 0)
            self.assertEqual(
                sum(r["beneficial_designated_claim"] for r in records), 3 if force else 0
            )
            completed[force] = result
        self.assertNotEqual(completed[True].action_trace, completed[False].action_trace)
