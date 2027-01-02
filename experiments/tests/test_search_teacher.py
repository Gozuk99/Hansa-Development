"""Isolated SAVE teaching acceptance tests; not part of core engine tests."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import random
import unittest
from unittest.mock import patch

import torch

from ai.observation_encoder import ObservationEncoder
from experiments import search_teacher as teacher
from experiments.save_search import _HansaBatchAdapter
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import move_workflow_exploration_categories
from game.action_schema import ACTION_SPACE_SIZE, GREEN_CITY_SLOT_START, CITY
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.structured_actions import IncomeInteraction, RouteInteraction
from game.turn_state import TurnPhase
from training.near_term_win import generate_near_term_win


class FixedPolicy(torch.nn.Module):
    def __init__(self, baseline=0, better=1):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(ACTION_SPACE_SIZE))
        self.policy_head = torch.nn.Linear(1, 1)
        with torch.no_grad():
            self.bias[baseline] = 100
            self.bias[better] = 90

    def forward_q(self, observations):
        return self.bias.expand(len(observations), -1)


class SearchTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def runner(self, model):
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        # Warm Adam, so rollback must preserve existing counters/moments.
        model.bias.sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        trainer = SimpleNamespace(
            model=model,
            optimizer=optimizer,
            config=SimpleNamespace(decision_batch_size=16, full_income_square_green_city=False),
            progress=SimpleNamespace(completed_games=500, training_updates=40),
            rng=random.Random(123),
            _clip_q_gradients=lambda: torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0),
        )
        return SimpleNamespace(
            trainer=trainer,
            config=SimpleNamespace(seed=124),
            batch_number=2,
            stop_after_evaluation_callback=None,
            _report=lambda s: None,
        )

    def assert_state_equal(self, first, second):
        if isinstance(first, torch.Tensor):
            self.assertTrue(torch.equal(first, second))
        elif isinstance(first, dict):
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                self.assert_state_equal(first[key], second[key])
        elif isinstance(first, (tuple, list)):
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second, strict=True):
                self.assert_state_equal(a, b)
        else:
            self.assertEqual(first, second)

    def test_actual_sole_win_learns_confirmed_claim_without_mutating_source(self):
        witness = generate_near_term_win(124)
        board = witness.game
        for action in witness.action_indices[:-1]:
            board.apply_ai_action(action)
        claim = witness.action_indices[-1]
        baseline = DEFAULT_ACTION_CODEC.encode(
            next(a for a in board.get_legal_actions() if isinstance(a, IncomeInteraction))
        )
        model = FixedPolicy(baseline, claim).eval()
        original = (board.projected_scores(), board.ai_action_mask(), board.rng.getstate())
        result = teacher.find_preference(board, model, seed=124)
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.comparisons, 3)
        self.assertEqual(result.preference.better, (claim,))
        self.assertEqual(result.preference.baseline, (baseline,))
        self.assertEqual(
            original, (board.projected_scores(), board.ai_action_mask(), board.rng.getstate())
        )
        runner = self.runner(model)
        head = deepcopy(model.policy_head.state_dict())
        before = teacher.preference_margins(model, [result.preference])
        with (
            patch.object(teacher, "generated_position", return_value=board),
            patch.object(teacher, "find_preference", return_value=result),
        ):
            receipt = teacher.teach_batch(runner, 1)
        self.assertTrue(receipt["updated"])
        self.assertGreater(teacher.preference_margins(model, [result.preference])[0], before[0])
        self.assert_state_equal(head, model.policy_head.state_dict())
        self.assertEqual(runner.trainer.progress.completed_games, 500)
        self.assertEqual(runner.trainer.progress.training_updates, 40)

    def test_real_move_scaffold_filters_short_placement_until_capacity(self):
        witness = generate_near_term_win(124)
        board = witness.game
        adapter = _HansaBatchAdapter(
            torch,
            FixedPolicy().eval(),
            ObservationEncoder(),
            DEFAULT_ACTION_CODEC,
            TurnPhase.ACTIONS,
            4,
        )
        initial = adapter.decision(board)
        first = witness.action_indices[0]
        capacity = teacher._normal_move_capacity(board, initial, first)
        self.assertGreaterEqual(capacity, 2)
        adapter.apply(board, first, initial)
        self.assertEqual(board.turn_phase, TurnPhase.MOVE_PIECES)
        state = adapter.decision(board)
        pickup, placement = move_workflow_exploration_categories(board, state.legal)
        self.assertTrue(pickup)
        self.assertTrue(placement)
        state_under_policy = teacher._policy_state(board, state, True)
        self.assertEqual(state_under_policy, state)
        filtered = teacher._scaffold_state(board, state_under_policy, capacity, False)
        self.assertEqual(set(filtered.legal), {a for group in pickup for a in group})
        self.assertEqual(filtered.mask, state.mask)  # no rule-mask mutation
        self.assertEqual(teacher._scaffold_state(board, state, capacity, True), state)
        self.assertEqual(teacher._scaffold_state(board, state, 1, False), state)

    def test_full_income_and_square_green_policy_keep_original_engine_mask(self):
        board = create_headless_game(2, 3, seed=124)
        player = board.current_player
        player.general_stock_squares = 2
        player.general_stock_circles = 1
        adapter = _HansaBatchAdapter(
            torch,
            FixedPolicy().eval(),
            ObservationEncoder(),
            DEFAULT_ACTION_CODEC,
            TurnPhase.ACTIONS,
            4,
        )
        state = adapter.decision(board)
        partial = DEFAULT_ACTION_CODEC.encode(IncomeInteraction(0))
        full = DEFAULT_ACTION_CODEC.encode(IncomeInteraction(1))
        self.assertIn(partial, state.legal)
        self.assertIn(full, state.legal)
        filtered = teacher._policy_state(board, state, True)
        self.assertNotIn(partial, filtered.legal)
        self.assertIn(full, filtered.legal)
        self.assertEqual(filtered.mask, state.mask)
        self.assertEqual(teacher._policy_state(board, state, False), state)

        board.waiting_for_bm_green_city = True
        player.personal_supply_squares = player.personal_supply_circles = 1
        state = adapter.decision(board)
        square, circle = CITY.start + GREEN_CITY_SLOT_START, CITY.start + GREEN_CITY_SLOT_START + 1
        self.assertIn(square, state.legal)
        self.assertIn(circle, state.legal)
        filtered = teacher._policy_state(board, state, True)
        self.assertIn(square, filtered.legal)
        self.assertNotIn(circle, filtered.legal)
        self.assertEqual(filtered.mask, state.mask)
        player.personal_supply_squares = 0
        state = adapter.decision(board)
        self.assertTrue(state.legal)
        self.assertIsNone(teacher._policy_state(board, state, True))
        self.assertEqual(teacher._policy_state(board, state, False), state)

    def test_merchant_only_green_decline_in_actual_rollout(self):
        board = create_headless_game(2, 3, seed=124)
        player = board.current_player
        player.perform_upgrade("Privilege")
        route = next(
            r for r in board.selected_map.routes if r.has_permanent_bm_type == "ClaimGreenCity"
        )
        for post in route.posts:
            shape = post.required_shape or "square"
            attr = "personal_supply_circles" if shape == "circle" else "personal_supply_squares"
            setattr(player, attr, getattr(player, attr) - 1)
            post.owner, post.owner_piece_shape = player, shape
        player.general_stock_squares += player.personal_supply_squares
        player.personal_supply_squares = 0
        board.check_for_game_end()
        validate_game(board)
        claim = DEFAULT_ACTION_CODEC.encode(
            RouteInteraction(board.selected_map.routes.index(route), 2)
        )
        adapter = _HansaBatchAdapter(
            torch,
            FixedPolicy().eval(),
            ObservationEncoder(),
            DEFAULT_ACTION_CODEC,
            TurnPhase.ACTIONS,
            4,
        )
        from experiments.save_search import _validate_snapshot
        from time import perf_counter

        self.assertIn(claim, adapter.decision(board).legal)
        green_requests = []
        original_evaluate = adapter.evaluate

        def capture(requests):
            green_requests.extend(b.green_city_bonus_active for b, _ in requests)
            return original_evaluate(requests)

        with patch.object(adapter, "evaluate", side_effect=capture):
            outcomes, interactions = teacher._rollouts(
                board,
                adapter,
                _validate_snapshot(board),
                [claim],
                124,
                perf_counter() + 5,
                100,
                greedy=True,
                full_income_square_green_city=True,
            )
            self.assertIsNotNone(outcomes[0])
            self.assertGreaterEqual(interactions, 2)
            self.assertTrue(green_requests)
            self.assertFalse(any(green_requests))
        self.assertEqual(board.turn_phase, TurnPhase.ACTIONS)

    def test_saved_income_policy_flag_forwarded_to_every_search(self):
        runner = self.runner(FixedPolicy())
        runner.trainer.config.full_income_square_green_city = True
        with (
            patch.object(teacher, "generated_position", return_value=object()),
            patch.object(
                teacher, "find_preference", return_value=teacher.LessonResult("unconfirmed")
            ) as find,
        ):
            teacher.teach_batch(runner, 1)
        self.assertTrue(find.call_args.kwargs["full_income_square_green_city"])

    def test_candidate_tradeoffs_and_losses_rejected(self):
        base = teacher.TurnOutcome(10, 1, (1, 3, 2, 0, 1), False, False, 2, ("SwapOffice",))
        stronger = replace(base, score=12, margin=3)
        self.assertTrue(teacher._clear_improvement(stronger, base))
        for better in (
            replace(stronger, reusable_merchants=1),
            replace(stronger, unused_markers=("3Actions",)),
            replace(stronger, margin=0),
            replace(stronger, upgrades=(0, 3, 2, 0, 1)),
            replace(stronger, terminal=True, won=False),
        ):
            self.assertFalse(teacher._clear_improvement(better, base))
        self.assertFalse(
            teacher._clear_improvement(stronger, replace(base, owned_tiles=("Action",)))
        )
        self.assertTrue(
            teacher._clear_improvement(replace(stronger, terminal=True, won=True), base)
        )
        self.assertFalse(
            teacher._clear_improvement(stronger, replace(base, terminal=True, won=True))
        )

    def test_real_upgrade_with_equal_scores_is_already_an_improvement(self):
        from training.upgrade_demonstrations import generate_upgrade_demonstration

        demo = generate_upgrade_demonstration(1, 3, 124, "fresh", "Actions", "place")
        board = demo.start_game
        for action in demo.action_trace[:-1]:
            board.apply_ai_action(action)
        root = demo.actor_index
        before = teacher._outcome(board, root)
        board.apply_ai_action(demo.action_trace[-1])
        validate_game(board)
        after = teacher._outcome(board, root)
        self.assertEqual((before.score, before.margin), (after.score, after.margin))
        self.assertGreater(after.upgrades[0], before.upgrades[0])
        self.assertTrue(teacher._clear_improvement(after, before))

    def test_real_upgrade_giving_opponent_vp_is_a_tradeoff_candidate(self):
        from training.upgrade_demonstrations import generate_upgrade_demonstration

        demo = generate_upgrade_demonstration(1, 3, 124, "fresh", "Actions", "place")
        board = demo.start_game
        for action in demo.action_trace[:-1]:
            board.apply_ai_action(action)
        root = demo.actor_index
        route = board.selected_map.routes[demo.route_slot]
        city = next(c for c in route.cities if "Actions" in c.upgrade_city_type)
        opponent = board.players[(root + 1) % len(board.players)]
        office = city.offices[0]
        self.assertIsNone(office.controller)
        stock = "general_stock_circles" if office.shape == "circle" else "general_stock_squares"
        self.assertGreater(getattr(opponent, stock), 0)
        setattr(opponent, stock, getattr(opponent, stock) - 1)
        office.controller = opponent
        office.color = opponent.color
        office.owner_piece_shape = office.shape
        city.get_controller()
        board.mark_observation_structure_changed()
        validate_game(board)
        before = teacher._outcome(board, root)
        board.apply_ai_action(demo.action_trace[-1])
        validate_game(board)
        after = teacher._outcome(board, root)
        self.assertGreater(after.upgrades[0], before.upgrades[0])
        self.assertEqual(sum(after.opponent_vp), sum(before.opponent_vp) + 1)
        self.assertEqual(after.score, before.score)
        self.assertLess(after.margin, before.margin)
        self.assertTrue(teacher._strategic_tradeoff(after, before))
        self.assertFalse(teacher._clear_improvement(after, before))

    def test_real_tradeoff_payoff_reaches_optimizer(self):
        """Real legal engine paths; a scripted test policy isolates the investment."""
        from training.upgrade_demonstrations import generate_upgrade_demonstration

        # Freeze unrelated opponents' opening filler for this scripted SAVE
        # payoff fixture. Productive curriculum context is tested separately.
        with patch("training.upgrade_demonstrations._context_progress", return_value=None):
            demo = generate_upgrade_demonstration(1, 3, 124, "fresh", "Actions", "place")
        board = demo.start_game
        for action in demo.action_trace[:-1]:
            board.apply_ai_action(action)
        root = demo.actor_index
        city = next(
            c
            for c in board.selected_map.routes[demo.route_slot].cities
            if "Actions" in c.upgrade_city_type
        )
        opponent = board.players[(root + 1) % len(board.players)]
        office = city.offices[0]
        stock = "general_stock_circles" if office.shape == "circle" else "general_stock_squares"
        setattr(opponent, stock, getattr(opponent, stock) - 1)
        office.controller = opponent
        office.color = opponent.color
        office.owner_piece_shape = office.shape
        city.get_controller()
        # Three other complete routes let a player with early Actions claim
        # three offices next turn, rather than spending that turn on the upgrade.
        extra = (2, 6, 27)
        player = board.current_player
        for slot in extra:
            for post in board.selected_map.routes[slot].posts:
                stock = (
                    "personal_supply_squares"
                    if player.personal_supply_squares
                    else "general_stock_squares"
                )
                setattr(player, stock, getattr(player, stock) - 1)
                post.owner = player
                post.owner_piece_shape = "square"
        board.mark_observation_structure_changed()
        validate_game(board)

        claim = demo.action_trace[-1]
        baseline = DEFAULT_ACTION_CODEC.encode(
            next(a for a in board.get_legal_actions() if isinstance(a, IncomeInteraction))
        )
        model = FixedPolicy(baseline, claim).eval()
        runner = self.runner(model)
        original = (board.projected_scores(), board.ai_action_mask(), board.rng.getstate())
        original_rank = teacher._ranked_groups
        original_rollouts = teacher._rollouts
        origin_turn = board.turn_number
        longer = []

        def scripted_rank(current, state, values):
            groups = original_rank(current, state, values)
            if current is board:
                return groups[:2]  # baseline Income and the Actions claim
            chosen = None
            legal = tuple(group[0] for group in groups)
            if current.turn_phase is TurnPhase.ACTIONS:
                if current.active_player == root:
                    if current.turn_number == origin_turn:
                        if baseline in state.legal:
                            chosen = baseline
                    elif claim in state.legal:
                        chosen = claim
                    else:
                        chosen = next(
                            (
                                a
                                for a in legal
                                if isinstance(DEFAULT_ACTION_CODEC.decode(a), RouteInteraction)
                                and DEFAULT_ACTION_CODEC.decode(a).route_slot in extra
                                and DEFAULT_ACTION_CODEC.decode(a).interaction_slot in (1, 2)
                            ),
                            None,
                        )
                else:
                    chosen = next(
                        (
                            a
                            for a in legal
                            if isinstance(DEFAULT_ACTION_CODEC.decode(a), IncomeInteraction)
                        ),
                        None,
                    )
            if chosen is not None:
                return [next(group for group in groups if chosen in group)]
            return groups[:1]

        def capture(*args, **kwargs):
            outcomes, count = original_rollouts(*args, **kwargs)
            if kwargs.get("next_turn"):
                longer.append(outcomes)
            return outcomes, count

        before = float((model.bias[claim] - model.bias[baseline]).detach())
        with (
            patch.object(teacher, "generated_position", return_value=board),
            patch.object(teacher, "_ranked_groups", side_effect=scripted_rank),
            patch.object(teacher, "_rollouts", side_effect=capture),
        ):
            receipt = teacher.teach_batch(runner, 10)
        self.assertEqual(receipt["tradeoff_slots"], 1)
        self.assertEqual(receipt["accepted_types"], {"tradeoff": 1})
        self.assertEqual(receipt["statuses"], {"accepted": 1, "no_improvement": 9})
        self.assertEqual(receipt["q_margin_improved"], 1)
        self.assertTrue(receipt["updated"])
        self.assertGreater(float((model.bias[claim] - model.bias[baseline]).detach()), before)
        self.assertEqual(len(longer), 3)
        for base, better in longer:
            self.assertEqual((base.score, base.margin, base.offices), (5, 1, 2))
            self.assertEqual((better.score, better.margin, better.offices), (7, 3, 3))
        self.assertEqual(
            original, (board.projected_scores(), board.ai_action_mask(), board.rng.getstate())
        )
        self.assertEqual(runner.trainer.progress.completed_games, 500)
        self.assertEqual(runner.trainer.progress.training_updates, 40)

    def test_tradeoff_gate_requires_real_investment_and_opponent_gain(self):
        base = teacher.TurnOutcome(10, 1, (1, 3, 2, 0, 1), False, False, 2, opponent_vp=(4, 1))
        sacrifice = replace(base, margin=-1, opponent_vp=(6, 1))
        for better in (
            replace(sacrifice, upgrades=(2, 3, 2, 0, 1)),
            replace(sacrifice, offices=1),
            replace(sacrifice, marker_count=1),
            replace(sacrifice, prestige=7),
        ):
            self.assertTrue(teacher._strategic_tradeoff(better, base))
            self.assertFalse(teacher._clear_improvement(better, base))
            self.assertFalse(teacher._strategic_tradeoff(replace(better, terminal=True), base))
            self.assertFalse(
                teacher._strategic_tradeoff(replace(better, reusable_merchants=1), base)
            )
            self.assertFalse(teacher._strategic_tradeoff(replace(better, opponent_vp=(4, 1)), base))
        self.assertFalse(teacher._strategic_tradeoff(sacrifice, base))
        gain = replace(sacrifice, score=12, margin=2, upgrades=(2, 3, 2, 0, 1))
        self.assertTrue(teacher._tradeoff_paid_off(gain, base))
        self.assertFalse(teacher._tradeoff_paid_off(replace(gain, margin=1), base))
        self.assertFalse(teacher._tradeoff_paid_off(replace(gain, terminal=True), base))
        self.assertTrue(teacher._tradeoff_paid_off(replace(gain, terminal=True, won=True), base))
        self.assertFalse(teacher._tradeoff_paid_off(gain, replace(base, terminal=True, won=True)))

    def test_tradeoff_only_learns_when_all_next_turn_confirmations_pay_off(self):
        board = create_headless_game(1, 3, seed=124)
        model = FixedPolicy().eval()
        base = teacher.TurnOutcome(10, 1, (1, 3, 2, 0, 1), False, False, 2, opponent_vp=(4, 1))
        investment = replace(base, margin=-1, opponent_vp=(6, 1), upgrades=(2, 3, 2, 0, 1))
        paid = replace(investment, score=14, margin=3)
        for failure in (None, "incomplete", "no_payoff", "no_investment", "disabled"):
            with self.subTest(failure=failure):
                calls = []

                def simulate(
                    game,
                    adapter,
                    marker_knowledge,
                    actions,
                    seed,
                    deadline,
                    max_interactions,
                    **kwargs,
                ):
                    calls.append((seed, kwargs))
                    if len(calls) == 1:
                        return [base, investment, *([base] * (len(actions) - 2))], 4
                    self.assertTrue(kwargs["next_turn"])
                    snapshots = kwargs["first_turn_outcomes"]
                    snapshots[:] = [base, investment if failure != "no_investment" else base]
                    if len(calls) == 3 and failure == "incomplete":
                        return [base, None], 12
                    if len(calls) == 3 and failure == "no_payoff":
                        return [base, investment], 12
                    return [base, paid], 12

                with patch.object(teacher, "_rollouts", side_effect=simulate):
                    result = teacher.find_preference(
                        board, model, seed=124, allow_tradeoff=failure != "disabled"
                    )
                if failure is None:
                    self.assertEqual(result.status, "accepted")
                    self.assertEqual(result.kind, "tradeoff")
                    self.assertEqual(result.comparisons, 3)
                    self.assertEqual(len({seed for seed, _ in calls}), 4)
                else:
                    self.assertIsNone(result.preference)
                    self.assertNotEqual(result.status, "accepted")
                if failure == "disabled":
                    self.assertEqual(len(calls), 1)

    def test_real_next_turn_rollouts_use_exact_handoffs_for_all_seat_counts(self):
        from experiments.save_search import _validate_snapshot
        from time import perf_counter

        for seats in (3, 4, 5):
            board = create_headless_game(1, seats, seed=124)
            model = FixedPolicy().eval()
            adapter = _HansaBatchAdapter(
                torch, model, ObservationEncoder(), DEFAULT_ACTION_CODEC, TurnPhase.ACTIONS, 4
            )
            action = adapter.decision(board).legal[0]
            snapshots = [None]
            captured = []
            original = teacher._outcome

            def capture(current, root):
                captured.append((current.turn_number, current.active_player, root))
                return original(current, root)

            with patch.object(teacher, "_outcome", side_effect=capture):
                outcomes, count = teacher._rollouts(
                    board,
                    adapter,
                    _validate_snapshot(board),
                    [action],
                    124,
                    perf_counter() + 5,
                    100,
                    greedy=True,
                    next_turn=True,
                    first_turn_outcomes=snapshots,
                )
            self.assertIsNotNone(outcomes[0])
            self.assertIsNotNone(snapshots[0])
            self.assertGreater(count, seats)
            self.assertEqual(
                captured,
                [
                    (board.turn_number + 1, (board.active_player + 1) % seats, board.active_player),
                    (
                        board.turn_number + seats + 1,
                        (board.active_player + 1) % seats,
                        board.active_player,
                    ),
                ],
            )

    def test_rejected_and_cutoff_have_no_learning_or_rng_mutation(self):
        runner = self.runner(FixedPolicy())
        model = runner.trainer.model
        model.train()
        before = deepcopy(model.state_dict())
        adam = deepcopy(runner.trainer.optimizer.state_dict())
        python_rng, torch_rng, own_rng = (
            random.getstate(),
            torch.random.get_rng_state(),
            runner.trainer.rng.getstate(),
        )
        with (
            patch.object(teacher, "generated_position", return_value=object()) as generate,
            patch.object(
                teacher, "find_preference", return_value=teacher.LessonResult("unconfirmed")
            ),
            patch.object(teacher, "optimize_preferences") as optimize,
        ):
            receipt = teacher.teach_batch(runner, 3)
            self.assertEqual(receipt["statuses"], {"unconfirmed": 3})
            self.assertFalse(receipt["updated"])
            generate.assert_called()
            optimize.assert_not_called()
        with patch.object(teacher, "generated_position") as generate:
            runner.stop_after_evaluation_callback = lambda: True
            self.assertEqual(teacher.teach_batch(runner, 100)["statuses"], {"cutoff_skipped": 100})
            runner.stop_after_evaluation_callback = None
            self.assertEqual(
                teacher.teach_batch(runner, 100, max_seconds=1)["statuses"],
                {"budget_skipped": 100},
            )
            generate.assert_not_called()
        self.assert_state_equal(before, model.state_dict())
        self.assert_state_equal(adam, runner.trainer.optimizer.state_dict())
        self.assertTrue(model.training)
        self.assertEqual(python_rng, random.getstate())
        self.assertTrue(torch.equal(torch_rng, torch.random.get_rng_state()))
        self.assertEqual(own_rng, runner.trainer.rng.getstate())

    def test_two_hundred_positions_obey_budget_and_rotate(self):
        runner = self.runner(FixedPolicy())
        model = runner.trainer.model
        before = deepcopy(model.state_dict())
        adam = deepcopy(runner.trainer.optimizer.state_dict())
        self.assertEqual(teacher.BATCH_SECONDS, 180.0)
        for batch in (2, 3):
            with self.subTest(batch=batch):
                runner.batch_number = batch
                now = 0.0

                def generate(*args, **kwargs):
                    nonlocal now
                    now += 2.0
                    return object()

                with (
                    patch.object(teacher, "perf_counter", side_effect=lambda: now),
                    patch.object(teacher, "generated_position", side_effect=generate) as generated,
                    patch.object(
                        teacher, "find_preference", return_value=teacher.LessonResult("unconfirmed")
                    ) as find,
                    patch.object(teacher, "optimize_preferences") as optimize,
                ):
                    receipt = teacher.teach_batch(runner, 200)
                    self.assertEqual(receipt["positions"], 200)
                    self.assertEqual(receipt["attempted"], 85)
                    self.assertEqual(receipt["tradeoff_slots"], 20)
                    self.assertLessEqual(
                        sum(c.kwargs["allow_tradeoff"] for c in find.call_args_list), 20
                    )
                    self.assertEqual(receipt["statuses"]["budget_skipped"], 115)
                    self.assertEqual(sum(receipt["statuses"].values()), 200)
                    self.assertEqual(receipt["seconds"], 170.0)
                    self.assertFalse(receipt["updated"])
                    self.assertEqual(
                        [call.args[0] for call in generated.call_args_list],
                        [(index + batch * 7) % 36 for index in range(85)],
                    )
                    optimize.assert_not_called()
        self.assert_state_equal(before, model.state_dict())
        self.assert_state_equal(adam, runner.trainer.optimizer.state_dict())

    def test_failed_optimizer_and_regressed_pair_roll_back_exactly(self):
        for failure in ("exception", "regressed"):
            with self.subTest(failure=failure):
                runner = self.runner(FixedPolicy())
                model, optimizer = runner.trainer.model, runner.trainer.optimizer
                before, adam = deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())
                pref = teacher.Preference(torch.zeros(1), (1,), (0,))
                lesson = teacher.LessonResult("accepted", pref, 10, 3)

                def update(trainer, preferences):
                    teacher.optimize_preferences_original(trainer, preferences)
                    if failure == "exception":
                        raise RuntimeError("simulated optimization failure")
                    with torch.no_grad():
                        model.bias[1] -= 100
                    return 1.0

                with (
                    patch.object(teacher, "generated_position", return_value=object()),
                    patch.object(teacher, "find_preference", return_value=lesson),
                    patch.object(
                        teacher,
                        "optimize_preferences_original",
                        teacher.optimize_preferences,
                        create=True,
                    ),
                    patch.object(teacher, "optimize_preferences", side_effect=update),
                ):
                    receipt = teacher.teach_batch(runner, 1)
                self.assertFalse(receipt["updated"])
                self.assertEqual(receipt["statuses"]["update_rolled_back"], 1)
                self.assert_state_equal(before, model.state_dict())
                self.assert_state_equal(adam, optimizer.state_dict())

    def test_snapshot_failure_does_not_attempt_update(self):
        runner = self.runner(FixedPolicy())
        pref = teacher.Preference(torch.zeros(1), (1,), (0,))
        lesson = teacher.LessonResult("accepted", pref, 10, 3)
        with (
            patch.object(teacher, "generated_position", return_value=object()),
            patch.object(teacher, "find_preference", return_value=lesson),
            patch.object(teacher, "deepcopy", side_effect=RuntimeError("OOM")),
            patch.object(teacher, "optimize_preferences") as optimize,
        ):
            receipt = teacher.teach_batch(runner, 1)
        self.assertFalse(receipt["updated"])
        self.assertEqual(receipt["statuses"]["update_rolled_back"], 1)
        optimize.assert_not_called()

    def test_generation_excludes_both_reserved_request_and_actual_seed(self):
        request_seed = 100
        reserved = {(1, 3, request_seed), (1, 3, 777)}
        with patch.object(
            teacher,
            "generate_balanced_state",
            side_effect=[
                SimpleNamespace(game=SimpleNamespace(seed=777)),
                SimpleNamespace(game=SimpleNamespace(seed=888)),
            ],
        ) as generate:
            board = teacher.generated_position(0, request_seed, reserved_origins=reserved)
        self.assertEqual(board.seed, 888)
        self.assertEqual(
            [c.args[0].seed for c in generate.call_args_list],
            [request_seed + 1_000_003, request_seed + 2_000_006],
        )


if __name__ == "__main__":
    unittest.main()
