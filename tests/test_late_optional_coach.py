"""Exercise the actual collector after the tenth personal turn."""

from random import Random
from unittest import TestCase, mock

import torch

from ai.ai_model import HansaNNOutput
from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.adaptive_goals import adaptive_goal_candidates as actual_candidates
from game.game_runner import create_headless_game, select_progress_action
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from tests import test_self_play_training as fixtures
from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig


class LateOptionalCoachTests(TestCase):
    def test_prestige_can_be_selected_after_opening_teaching_window(self):
        self.exercise_late_prestige("teacher")

    def test_learned_late_prestige_excludes_unrelated_candidates(self):
        self.exercise_late_prestige("learned")

    def exercise_late_prestige(self, mode):
        game = create_headless_game(1, 3, seed=712)
        target = next(
            route
            for route in game.selected_map.routes
            if any("SpecialPrestigePoints" in city.upgrade_city_type for city in route.cities)
        )
        book_route = next(
            route
            for route in game.selected_map.routes
            if any("Book" in city.upgrade_city_type for city in route.cities)
        )
        model = fixtures.TinyDualHead()
        trainer = SelfPlayTrainer(
            model=model,
            config=TrainingConfig(
                seed=712, route_planning=True, max_actions=2500, disable_move_action=False
            ),
        )
        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        logits = scores.clone()
        if mode == "learned":
            # Give routine candidate actions greater learned logits than ready
            # prestige. The late gate must exclude the unrelated actions.
            trainer.progress.adaptive_teacher_updates = 1
            logits.fill_(100)
            target_slot = game.selected_map.routes.index(target)
            for slot in range(3, 7):
                logits[0, CODEC.encode(RouteInteraction(target_slot, slot))] = 0
        rng = Random(712)
        challenged = set()

        def arrange(values, indices, tier, equivalent_groups=None, semantic_q_scores=None):
            groups = equivalent_groups or tuple((i,) for i in indices)
            actions = [(i, CODEC.decode(i)) for i in indices]
            choice = None
            if game.turn_number <= 31 and game.turn_phase is TurnPhase.ACTIONS:
                placements = [
                    (i, a, *game.post_context(a.post_slot))
                    for i, a in actions
                    if isinstance(a, PostInteraction)
                    and game.post_context(a.post_slot)[1].owner is None
                ]
                if game.current_player_index == 0 and game.current_player.book == 2:
                    upgrades = [
                        i
                        for i, a in actions
                        if isinstance(a, RouteInteraction)
                        and game.selected_map.routes[a.route_slot] is book_route
                        and a.interaction_slot >= 3
                    ]
                    options = [
                        i
                        for i, a, r, _ in placements
                        if r is book_route and a.shape is PieceShape.TRADER
                    ]
                    choice = upgrades[0] if upgrades else options[0] if options else None
                if (
                    choice is None
                    and game.current_player_index == 0
                    and not target.is_controlled_by(game.current_player)
                ):
                    has_merchant = any(post.owner_piece_shape == "circle" for post in target.posts)
                    options = [(i, a) for i, a, r, _ in placements if r is target]
                    if options:
                        preferred = PieceShape.TRADER if has_merchant else PieceShape.MERCHANT
                        choice = next(
                            (i for i, a in options if a.shape is preferred), options[0][0]
                        )
                if choice is None:
                    # Deliberately avoid a claim until the actual late-window
                    # selector gets the opportunity; all setup is legal.
                    incomes = [i for i, a in actions if isinstance(a, IncomeInteraction)]
                    empty = [
                        (i, a, r) for i, a, r, _ in placements if r not in (target, book_route)
                    ]
                    if incomes and game.current_player.personal_supply_squares <= 1:
                        choice = incomes[0]
                    elif empty:
                        choice = min(
                            empty, key=lambda item: sum(p.owner is not None for p in item[2].posts)
                        )[0]
                    elif incomes:
                        choice = incomes[0]
                    else:
                        choice = next(
                            (
                                i
                                for i, a in actions
                                if isinstance(a, PostInteraction)
                                and game.post_context(a.post_slot)[0] not in (target, book_route)
                            ),
                            None,
                        )
            if choice is None:
                choice = select_progress_action(game, tuple(indices), rng)
            group = next(g for g in groups if choice in g)
            return ActionSelection(choice, False, 1, len(groups), group, (0.0,) * len(groups))

        def candidates(board, allowed, q):
            if board.turn_number < 31:
                return ()
            options = actual_candidates(board, allowed, q)
            if mode == "learned":
                prestige = tuple(item for item in options if item.kind == "Prestige" and item.ready)
                ordinary = tuple(
                    item
                    for item in options
                    if item.kind in ("Actions", "Bank", "Book", "Privilege", "Keys")
                    and item.action_index not in {goal.action_index for goal in prestige}
                )
                if prestige and ordinary:
                    challenged.add(board.turn_number)
                    return prestige + ordinary
            return options

        with (
            mock.patch("training.self_play.load_game", return_value=game),
            mock.patch.object(
                trainer, "_model_outputs", return_value=HansaNNOutput(scores, logits)
            ),
            mock.patch.object(trainer, "_select_action", side_effect=arrange),
            mock.patch("training.self_play.adaptive_goal_candidates", side_effect=candidates),
        ):
            result = trainer.collect_game(
                fixtures.STATE,
                evaluation=True,
                adaptive_goal_evaluation_mode=mode,
                capture_action_limit=True,
            )
        late = [
            d
            for d in result.decisions
            if d.game_turn_number >= 31
            and d.acting_player_index == 0
            and d.adaptive_goal_kind == "Prestige"
            and d.adaptive_goal_source == mode
        ]
        if mode == "learned":
            self.assertTrue(challenged)
            self.assertTrue(any(row.game_turn_number in challenged for row in late))
        self.assertTrue(
            late, (result.adaptive_teacher_choices, result.completion_reason, game.turn_number)
        )
        self.assertGreater(
            game.selected_map.specialprestigepoints.get_special_prestige_points_for_player(
                game.players[0]
            ),
            0,
        )
