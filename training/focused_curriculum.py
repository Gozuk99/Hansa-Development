"""Opt-in 250 normal + 250 on-demand focused games on one resumable model."""

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import move_workflow_exploration_categories
from game.persistence import save_game
from game.structured_actions import PostInteraction, RouteInteraction
from game.turn_state import TurnPhase
from training.balanced_curriculum import (
    BalancedCurriculumRunner,
    _PROFILE_BY_NAME,
    starting_bonus_marker_routes,
)
from training.curriculum import CurriculumRunError, StateDescriptor, TrainingSetupIntegrityError
from training.focused_plan import (
    FOCUSED_BATCH_SIZE,
    FOCUSED_PROFILE,
    FOCUSED_SEED_WINDOW,
    focused_recovery_seed,
    focused_resume_origin,
    focused_seed,
    focused_slot,
)
from training.focused_states import focused_position_key, generate_focused_start
from training.practice_overlap import verified_holdout
from training.self_play import (
    _office_count,
    _post_contexts_by_slot,
    apply_full_income_square_green_city_policy,
    loaded_normal_move_context,
    move1_scaffold_action_mask,
    pointless_route_claim_penalty,
    training_action_mask,
    training_move_scaffold_action_families,
)
from training.targeted_state_generator import StateGenerationError, _development_total


def _policy_identity(config, curriculum_config):
    return {
        "full_income_square_green_city": config.full_income_square_green_city,
        "disable_move_action": config.disable_move_action,
        "move_general_stock_threshold": config.move_general_stock_threshold,
        "curriculum_seed": curriculum_config.seed,
        "retry_limit": curriculum_config.retry_limit,
        "require_useful_claim_witness": True,
    }


def _useful_focused_claim(game, action):
    """Prove a paid claim's immediate useful result with the collector's outcome test."""
    if game.turn_phase is not TurnPhase.ACTIONS or not isinstance(action, RouteInteraction):
        return False
    trial = deepcopy(game)
    player = trial.current_player
    seat = trial.current_player_index
    before_paid = player.paid_actions_spent_this_turn
    before_offices = _office_count(trial, player)
    before_abilities = (
        player.keys_index,
        player.actions_index,
        player.book,
        player.bank,
        player.privilege,
    )
    before_markers = len(player.bonus_markers) + len(player.used_bonus_markers)
    before_score = player.score
    before_projected = trial.projected_scores()[seat]
    trial.apply_structured_action(action)
    if player.paid_actions_spent_this_turn != before_paid + 1:
        return False
    after_abilities = (
        player.keys_index,
        player.actions_index,
        player.book,
        player.bank,
        player.privilege,
    )
    return not pointless_route_claim_penalty(
        action=action,
        turn_phase=TurnPhase.ACTIONS,
        action_was_spent=True,
        gained_office=_office_count(trial, player) > before_offices,
        gained_upgrade=after_abilities != before_abilities,
        gained_marker=len(player.bonus_markers) + len(player.used_bonus_markers) > before_markers,
        gained_points=player.score > before_score
        or trial.projected_scores()[seat] > before_projected,
        # A permanent marker may promise a future choice; the focused witness
        # must actually demonstrate a useful outcome, not just its presence.
        route_had_permanent_marker=False,
    )


def verify_focused_policy(start, config):
    """Return a policy-visible witness that proves a genuinely useful claim."""
    merchant_focus = start.label.startswith("merchant_office_")
    if merchant_focus and (len(start.proof) != 1 or len(start.alternate_proof) != 1):
        raise StateGenerationError("Merchant focus requires two direct office claims")
    verified_primary = []
    for trace_number, trace in enumerate((start.proof, start.alternate_proof)):
        if not trace:
            continue
        game = deepcopy(start.game)
        contexts = _post_contexts_by_slot(game)
        placement_begun = False
        for step, index in enumerate(trace):
            mask = training_action_mask(
                game,
                disable_move_action=config.disable_move_action,
                move_general_stock_threshold=config.move_general_stock_threshold,
                post_contexts=contexts,
                restrict_fresh_opening=False,
            )
            if config.full_income_square_green_city and apply_full_income_square_green_city_policy(
                game, mask
            ):
                raise StateGenerationError("Focused witness requires a policy-skipped green office")
            if game.turn_phase is TurnPhase.MOVE_PIECES and not placement_begun:
                context = loaded_normal_move_context(game, contexts)
                if context is None:
                    raise StateGenerationError("Focused Move is missing its normal Move context")
                legal = tuple(mask.nonzero(as_tuple=False).flatten().tolist())
                categories = move_workflow_exploration_categories(
                    game, legal, post_contexts=contexts
                )
                pickups, placements = training_move_scaffold_action_families(
                    1,
                    len(game.current_player.holding_pieces),
                    False,
                    min(game.current_player.book, context.movable_pieces_at_start),
                    categories,
                    evaluation=False,
                )
                mask = move1_scaffold_action_mask(mask, pickups, placements)
            if trace_number == 0 and step == len(trace) - 1:
                target = DEFAULT_ACTION_CODEC.decode(index)
                if not isinstance(target, RouteInteraction):
                    raise StateGenerationError("Focused primary witness must finish with a Claim")
                choices = (target,)
                if not start.label.startswith(("upgrade_", "merchant_office_")):
                    choices += tuple(
                        action
                        for action in game.get_legal_actions()
                        if isinstance(action, RouteInteraction)
                        and action.route_slot == target.route_slot
                        and action != target
                    )
                for action in choices:
                    candidate = DEFAULT_ACTION_CODEC.encode(action)
                    if bool(mask[candidate]) and _useful_focused_claim(game, action):
                        index = candidate
                        break
                else:
                    raise StateGenerationError("Focused witness has no policy-visible useful Claim")
            if not bool(mask[index]):
                raise StateGenerationError("Focused witness is hidden by the current training mask")
            if (
                step == 0
                and start.alternatives
                and not any(bool(mask[alternative]) for alternative in start.alternatives)
            ):
                raise StateGenerationError("Focused witness has no policy-visible alternate action")
            if game.turn_phase is TurnPhase.MOVE_PIECES:
                action = DEFAULT_ACTION_CODEC.decode(index)
                if isinstance(action, PostInteraction):
                    placement_begun |= not game.post_context(action.post_slot)[1].is_owned()
            office = None
            if merchant_focus:
                action = DEFAULT_ACTION_CODEC.decode(index)
                shape = "circle" if trace_number == 0 else "square"
                if not isinstance(action, RouteInteraction) or action.interaction_slot not in (
                    1,
                    2,
                ):
                    raise StateGenerationError("Merchant focus must claim an ordinary office")
                city = game.selected_map.routes[action.route_slot].cities[
                    action.interaction_slot - 1
                ]
                office = next(
                    (candidate for candidate in city.offices if candidate.is_open()), None
                )
                if office is None or office.shape != shape:
                    raise StateGenerationError("Merchant focus targets the wrong office shape")
                actor = game.current_player
            game.apply_ai_action(index)
            if office is not None and (
                office.controller is not actor or office.owner_piece_shape != shape
            ):
                raise StateGenerationError("Merchant focus did not acquire the intended office")
            if trace_number == 0:
                verified_primary.append(index)
    if not verified_primary:
        raise StateGenerationError("Focused witness has no primary trace")
    return replace(start, proof=tuple(verified_primary))


def _generate_verified_focused_start(slot, seed, config, *, final_retry=False):
    move_profile = _PROFILE_BY_NAME[("mid", "late", "end")[slot.occurrence % 3]]
    # Each Move generator call uses 32 attempts spaced by 1,000,003.
    # Keep existing successful starts unchanged, but on the final retry search
    # eight additional nonoverlapping blocks in the reserved seed window.
    blocks = 9 if final_retry and slot.family == "move_to_claim" else 1
    for block in range(blocks):
        try:
            start = generate_focused_start(
                slot, seed + block * 32 * 1_000_003, move_profile=move_profile
            )
            return verify_focused_policy(start, config)
        except StateGenerationError:
            if block == blocks - 1:
                raise


class FocusedCurriculumRunner(BalancedCurriculumRunner):
    """Use the existing full-game collector/optimizer/evaluation for every start."""

    _supports_focused_profile = True

    def __init__(self, trainer, config, *args, **kwargs):
        saved = trainer.curriculum_state or {}
        if config.training_games_per_batch != FOCUSED_BATCH_SIZE:
            raise ValueError("Focused curriculum requires exactly 500 training games per batch")
        if (
            config.opening_upgrade_bonus
            or trainer.config.opening_placement_preference
            or getattr(trainer.config, "learn_avoidable_move_undos", False)
        ):
            raise ValueError(
                "Keep focused curriculum separate from experimental reward/undo settings"
            )
        if "mixed_plan_id" in saved:
            raise ValueError("Restore a normal completed checkpoint, not a mixed experiment")
        if saved.get("batch_complete") is not True or not saved.get("results_sha256"):
            raise ValueError(
                "Restore a verified completed training batch before focused curriculum"
            )
        super().__init__(trainer, config, *args, **kwargs)
        self.focused_holdout_origins, self.focused_holdout_id = verified_holdout(
            (self.evaluation_suite_directory,), pin_assets=True
        )
        if saved.get("upgrade_demonstration_holdout_id") not in (None, self.focused_holdout_id):
            raise ValueError("Changing curriculum must not change held-out evaluation")
        self.focused_origin_generation = focused_resume_origin(
            saved,
            self.training_generation_number,
            self.focused_holdout_id,
            _policy_identity(trainer.config, config),
        )
        self._focused_board_keys = set()
        self._pending_focused_key = None

    def _current_focus_slot(self):
        return focused_slot(
            self.config.seed, self.training_generation_number - self.focused_origin_generation
        )

    def _configuration_for_game(self):
        slot = self._current_focus_slot()
        return slot.map_num, slot.player_count

    def _maturity_for_game(self, generation_number=None):
        if generation_number is None:
            generation_number = self._current_focus_slot().index
        return super()._maturity_for_game(generation_number)

    def _move_continuation_spec(self, maturity, generation_number=None):
        if generation_number is None:
            generation_number = self._current_focus_slot().index
        return super()._move_continuation_spec(maturity, generation_number)

    def _curriculum_state(self, *, batch_complete=True):
        return {
            **super()._curriculum_state(batch_complete=batch_complete),
            "focused_profile": FOCUSED_PROFILE,
            "focused_origin_generation": self.focused_origin_generation,
            "focused_holdout_id": self.focused_holdout_id,
            "focused_policy": _policy_identity(self.trainer.config, self.config),
        }

    def _record_completed_training_game(self):
        if self._pending_focused_key is not None:
            self._focused_board_keys.add(self._pending_focused_key)
            self._pending_focused_key = None
        super()._record_completed_training_game()

    @staticmethod
    def _verify_seed_window(setup_seed, actual_seed):
        if (
            type(actual_seed) is not int
            or not setup_seed <= actual_seed < setup_seed + FOCUSED_SEED_WINDOW
        ):
            raise TrainingSetupIntegrityError("Generator escaped its reserved setup seed window")

    def _verify_origin(self, map_num, player_count, seed):
        if (map_num, player_count, seed) in self.focused_holdout_origins:
            raise TrainingSetupIntegrityError(
                "Generated starting position belongs to held-out evaluation"
            )

    def _generate_state(self, stage, seed, directory, *, map_num=None, player_count=None):
        # Evaluation is the untouched parent path, never the focused timetable.
        if map_num is not None or player_count is not None:
            return super()._generate_state(
                stage, seed, directory, map_num=map_num, player_count=player_count
            )
        retry = seed - (self.config.seed + self.game_number * 10_007)
        setup_seed = self._training_attempt_setup_seed(seed, retry)
        return self._generate_focused_training_state(
            stage, setup_seed, directory, final_retry=retry == self.config.retry_limit
        )

    def _training_attempt_setup_seed(self, seed, retry_count):
        if retry_count <= self.config.retry_limit:
            return focused_seed(
                self.training_generation_number, retry_count, self.config.retry_limit
            )
        return focused_recovery_seed(
            self.training_generation_number, retry_count, self.config.retry_limit
        )

    def _generate_recovery_state(self, stage, seed, directory, retry_count):
        setup_seed = self._training_attempt_setup_seed(seed, retry_count)
        group_size = self.config.retry_limit + 1
        return self._generate_focused_training_state(
            stage,
            setup_seed,
            directory,
            final_retry=(retry_count + 1) % group_size == 0,
            fresh_only=retry_count >= 2 * group_size,
        )

    def _generate_focused_training_state(
        self, stage, setup_seed, directory, *, final_retry, fresh_only=False
    ):
        slot = self._current_focus_slot()
        self._pending_focused_key = None
        if (
            self.training_generation_number - self.focused_origin_generation
        ) % FOCUSED_BATCH_SIZE == 0:
            self._focused_board_keys.clear()
        if not slot.focused or fresh_only:
            descriptor = (
                super()._generate_state(stage, setup_seed, directory, fresh_only=True)
                if fresh_only
                else super()._generate_state(stage, setup_seed, directory)
            )
            actual_seed = descriptor.seed
            if descriptor.metadata_path is not None:
                actual_seed = json.loads(descriptor.metadata_path.read_text())["attempt_seed"]
            self._verify_seed_window(setup_seed, actual_seed)
            self._verify_origin(descriptor.map_num, descriptor.player_count, actual_seed)
            if fresh_only:
                self._report(
                    "Training Setup recovered: playing an ordinary Fresh game in the same cell"
                )
            return descriptor

        self._latest_descriptor = StateDescriptor(
            directory / f"pending-{setup_seed}.hansa",
            None,
            slot.map_num,
            slot.player_count,
            setup_seed,
            scenario=f"focus_{slot.family}",
        )
        with redirect_stdout(StringIO()):
            start = _generate_verified_focused_start(
                slot, setup_seed, self.trainer.config, final_retry=final_retry
            )
        game = start.game
        self._verify_seed_window(setup_seed, game.seed)
        self._verify_origin(game.map_num, len(game.players), game.seed)
        key = focused_position_key(game)
        if key in self._focused_board_keys:
            raise StateGenerationError("Focused board repeats a completed position in this batch")
        self._pending_focused_key = key
        path = save_game(game, directory / f"focus-{game.seed}.hansa")
        descriptor = StateDescriptor(
            path=path,
            metadata_path=None,
            map_num=game.map_num,
            player_count=len(game.players),
            seed=game.seed,
            scenario=f"{start.stage}+focus_{start.label}",
            starting_position=start.stage,
            starting_scores_by_seat=tuple(player.score for player in game.players),
            starting_development_by_seat=tuple(
                _development_total(game, player) for player in game.players
            ),
            mission_cards_enabled=game.use_mission_cards,
            emperors_favour_enabled=game.use_emperors_favour,
            emperors_favour_tiles=tuple(game.tile_pool),
            bonus_marker_supply_mode="standard",
            bonus_marker_draw_supply=tuple(game.selected_map.bonus_marker_pool),
            starting_bonus_marker_routes=starting_bonus_marker_routes(game),
        )
        self._latest_descriptor = descriptor
        return descriptor

    def _collect_evaluation(self, stage, directory):
        origins, identity = verified_holdout((self.evaluation_suite_directory,), pin_assets=True)
        if origins != self.focused_holdout_origins or identity != self.focused_holdout_id:
            raise CurriculumRunError("Held-out evaluation changed during focused curriculum")
        return super()._collect_evaluation(stage, directory)
