"""Minimal legal-action-driven Pygame window for an initialized game."""

from __future__ import annotations

import math
import random

import pygame
import torch

from ai.ai_model import HansaNN
from ai.observation_encoder import ObservationEncoder
from ai.observation_schema import ObservationSchemaCompatibilityError
from drawing.action_ui import action_label, fit_text, phase_prompt, wrap_text
from drawing.ai_observation import public_game_state
from drawing.drawing_utils import draw_end_game, post_covers_pixel, redraw_window
from drawing.outlook_review import capture_outlook, compare_outlook, draw_outlook_review
from drawing.save_dialogs import choose_htn_file, choose_practice_stage, choose_save_file
from drawing.scaled_display import ScaledDisplay
from drawing.win_odds import WIN_ODDS_WIDTH, draw_win_odds
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_groups import (
    ai_swap_office_indices,
    ai_exchange_loop_indices,
    ai_income_favour_indices,
    ai_replacement_reservation_indices,
    group_mean_scores,
    rank_group_positions,
    unmasked_action_groups,
)
from game.action_legality import minimum_full_income_merchants
from game.action_schema import (
    GREEN_CITY_SLOT_START,
    INCOME,
    ROUTE_COMPLETE_SLOT,
    ROUTE_OFFICE_SLOT_START,
    ROUTE_OUTCOME_SLOT_START,
    TILE_SLOT_BY_TYPE,
    ActionSchemaCompatibilityError,
    green_city_catalogue,
    special_prestige_endpoint,
)
from game.game_config import (
    PlayerControl,
    ai_model_path,
    choose_ranked_ai_action,
    model_window_caption,
)
from game.green_city_rules import historical_green_city_overflow
from game.magnus_finish import MagnusFinishQueue, WAIT_FOR_FINISH
from game.persistence import SAVE_EXTENSION, save_game
from game.score_details import score_details
from notation.recorded_action import GREEN_CITY_SKIP_INDEX, is_recorded_green_city_skip
from game.structured_actions import (
    AbilityInteraction,
    BonusMarkerInteraction,
    CityInteraction,
    PieceShape,
    PlayerInteraction,
    PostInteraction,
    RouteInteraction,
    SupplyInteraction,
    TileInteraction,
)
from game.game_runner import FAVOUR_ACTION_TIMING_VERSION
from game.turn_state import TurnPhase
from game.win_rollout import LiveRollouts
from map_data.constants import COLOR_NAMES, TAN
from training.practice_positions import PRACTICE_STAGES, save_practice_position

CONTEXT_ROWS = 9


def _desktop_legal_actions(game):
    if historical_green_city_overflow(game):
        # Historical uncapped boards remain review-only.
        return []
    first_full_income = INCOME.start + minimum_full_income_merchants(game)
    indices = [
        index
        for index, enabled in enumerate(game.ai_action_mask())
        if enabled and not INCOME.start <= index < first_full_income
    ]
    if not game.green_city_bonus_active:
        return indices
    catalogue = green_city_catalogue(game.selected_map.cities)
    return [
        index
        for index in indices
        if isinstance(action := DEFAULT_ACTION_CODEC.decode(index), CityInteraction)
        and catalogue[action.city_interaction_slot - GREEN_CITY_SLOT_START][1] == "square"
    ] + [GREEN_CITY_SKIP_INDEX]


def _desktop_model_actions(game, legal_actions):
    if game.green_city_bonus_active:
        return [action for action in legal_actions if action != GREEN_CITY_SKIP_INDEX]
    favour_choices = ai_income_favour_indices(game, legal_actions)
    choices = ai_replacement_reservation_indices(
        game,
        ai_exchange_loop_indices(game, ai_swap_office_indices(game, favour_choices)),
    )
    return choices if isinstance(legal_actions, tuple) else list(choices)


def _desktop_proof_mask(game):
    return _desktop_model_actions(game, _desktop_legal_actions(game))


class GameWindow:
    def __init__(self, game, *, record_htn=False, fresh_game=False):
        self.game = game
        self._htn_actions = [] if record_htn else None
        self._htn_favours = (
            tuple(game.tile_pool) if record_htn and game.use_emperors_favour else None
        )
        self._htn_favour_timing_version = FAVOUR_ACTION_TIMING_VERSION
        saved_recording = vars(game).pop("_saved_desktop_htn", None)
        if saved_recording is not None and not record_htn:
            from notation.desktop_recording import restore_recording

            recording = restore_recording(game, saved_recording)
            if recording is not None:
                self._htn_actions, self._htn_favours = recording
                self._htn_favour_timing_version = saved_recording.get(
                    "favour_action_timing_version", 0
                )
        self.width = game.selected_map.map_width + 1100
        self.height = game.selected_map.map_height
        self.display = ScaledDisplay(
            (self.width + WIN_ODDS_WIDTH, self.height), model_window_caption("Hansa Teutonica")
        )
        self.screen = self.display.canvas.subsurface((WIN_ODDS_WIDTH, 0, self.width, self.height))
        self.opening_odds = fresh_game
        self.live_rollouts = LiveRollouts()
        self.magnus_finish = MagnusFinishQueue()
        self.last_outlook = None
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 22)
        self.compact_suggestion_font = pygame.font.Font(None, 16)
        self.observation_encoder = ObservationEncoder()
        self.rng = random.Random()
        saved_rng_state = getattr(game, "_saved_controller_rng_state", None)
        if saved_rng_state is None:
            self.rng.seed(game.seed)
        else:
            self.rng.setstate(saved_rng_state)
            del game._saved_controller_rng_state
        self.context_choices: tuple[int, ...] = ()
        self.context_page = 0
        self.choice_rects: dict[int, pygame.Rect] = {}
        self.page_rects: dict[int, pygame.Rect] = {}
        self.save_rect = pygame.Rect(0, 0, 0, 0)
        self.save_status = ""
        self.practice_rect = pygame.Rect(0, 0, 0, 0)
        self.practice_status = ""
        self.htn_rect = pygame.Rect(0, 0, 0, 0)
        self.learning_rect = pygame.Rect(0, 0, 0, 0)
        self.htn_status = ""
        self.suggestion = ()
        self.suggestion_model = None
        self.layout = None
        self.score_panel_seat = next(
            (
                index
                for index, player in enumerate(game.players)
                if getattr(player, "control", PlayerControl.HUMAN).is_human
            ),
            0,
        )
        self.score_rows = []

    def _apply_action(self, index, *, hold_human_income=False):
        game = self.game
        if is_recorded_green_city_skip(game, index):
            game.decline_green_city_bonus()
            self._record_action(index)
            return
        actor = game.current_player
        if (
            hold_human_income
            and not getattr(game, "explicit_bonus_end_turn", False)
            and INCOME.is_assigned(index)
            and game.turn_phase is TurnPhase.ACTIONS
            and getattr(actor, "control", PlayerControl.HUMAN).is_human
            and self._hold_after_income()
        ):
            action = DEFAULT_ACTION_CODEC.decode(index)
            merchants = action.merchant_count
            traders = min(actor.general_stock_squares, actor.bank - merchants)
            game.apply_exact_income(traders, merchants, hold_turn=True)
            self._record_action(("income-hold", traders, merchants))
            return
        # A verified old desktop log must continue using its recorded turn handoff.
        # Do not re-enable v0's restored-budget purchase in a live resumed game.
        timing = getattr(self, "_htn_favour_timing_version", FAVOUR_ACTION_TIMING_VERSION)
        if game.use_emperors_favour and timing < FAVOUR_ACTION_TIMING_VERSION:
            game._replay_legacy_favour_turn_end = True
            try:
                game.apply_action(index)
            finally:
                vars(game).pop("_replay_legacy_favour_turn_end", None)
        else:
            game.apply_action(index)
        self._record_action(index)

    def _hold_after_income(self):
        game = self.game
        actor = game.current_player
        return (
            actor.actions_remaining == 1
            and not game.replace_bonus_marker
            and game.income_favour_responder(actor) is None
            and any(marker.type == "Move3" for marker in actor.bonus_markers)
            and any(
                post.owner is not None and post.owner is not actor
                for route in game.selected_map.routes
                for post in route.posts
            )
        )

    def _record_action(self, event):
        self.suggestion = ()
        self.opening_odds = False
        if hasattr(self, "magnus_finish"):
            self.magnus_finish.record_action(event, self.live_rollouts.revision)
        self.live_rollouts.changed()
        if self._htn_actions is not None:
            self._htn_actions.append(event)

    def map_position(self, position):
        x, y = self.display.to_logical(position)
        return x - WIN_ODDS_WIDTH, y

    def legal_actions(self) -> list[int]:
        return _desktop_legal_actions(self.game)

    def draw_turn_panel(self, actions):
        panel = pygame.Rect(self.game.selected_map.map_width + 810, 10, 280, 488)
        pygame.draw.rect(self.screen, (245, 238, 218), panel)
        pygame.draw.rect(self.screen, (45, 38, 30), panel, 2)
        control = getattr(self.acting_player, "control", PlayerControl.HUMAN)
        heading = self.font.render(
            f"Player {self.acting_player.order}: {control.value}",
            True,
            (30, 25, 20),
        )
        self.screen.blit(heading, (panel.x + 10, panel.y + 10))
        spacing = self.font.get_linesize()
        prompt_text = (
            "Historical uncapped green city: review only (AI capacity exceeded)."
            if historical_green_city_overflow(self.game)
            else phase_prompt(self.game)
        )
        for row, line in enumerate(wrap_text(self.font, prompt_text, panel.width - 20)):
            prompt = self.font.render(line, True, (117, 70, 42))
            self.screen.blit(prompt, (panel.x + 10, panel.y + 32 + row * spacing))
        if control.is_human and self.game.turn_phase == TurnPhase.ACTIONS:
            route_slots = {
                action.interaction_slot
                for index in actions
                if isinstance(action := DEFAULT_ACTION_CODEC.decode(index), RouteInteraction)
            }
            if any(
                ROUTE_OFFICE_SLOT_START <= slot < ROUTE_OUTCOME_SLOT_START for slot in route_slots
            ):
                help_text = self.font.render("Left-click city: claim an office", True, (30, 25, 20))
                self.screen.blit(help_text, (panel.x + 10, panel.y + 66))
            if ROUTE_COMPLETE_SLOT in route_slots:
                help_text = self.font.render(
                    "Right-click city: finish, no office", True, (30, 25, 20)
                )
                self.screen.blit(help_text, (panel.x + 10, panel.y + 66 + spacing))

        legacy_review = self.game.legacy_britannia_result
        self.save_rect = pygame.Rect(0, 0, 0, 0)
        if legacy_review:
            self.screen.blit(
                self.font.render("Historical result (read-only)", True, (30, 25, 20)),
                (panel.x + 10, panel.y + 408),
            )
        else:
            self.save_rect = pygame.Rect(panel.x + 10, panel.y + 402, 120, 28)
            pygame.draw.rect(self.screen, (117, 70, 42), self.save_rect, border_radius=5)
            save_label = self.font.render("Save Game", True, (255, 255, 255))
            self.screen.blit(save_label, save_label.get_rect(center=self.save_rect.center))
            if self.save_status:
                status = fit_text(self.font, self.save_status, panel.width - 150)
                self.screen.blit(
                    self.font.render(status, True, (30, 25, 20)),
                    (self.save_rect.right + 8, self.save_rect.y + 5),
                )

        if self.game.game_end:
            self.draw_suggestions(panel, ("Suggested moves: game over",))
        elif not control.is_human:
            self.draw_suggestions(
                panel, (f"Suggested moves: Player {self.acting_player.order} is thinking",)
            )
        elif not actions:
            self.draw_suggestions(panel, ("Suggested moves: no legal moves",))
        else:
            self.draw_suggestions(panel)

        self.practice_rect = pygame.Rect(0, 0, 0, 0)
        if (
            actions
            and control.is_human
            and not self.game.game_end
            and self.game.turn_phase == TurnPhase.ACTIONS
        ):
            self.practice_rect = pygame.Rect(panel.x + 10, panel.y + 434, 130, 26)
            self.draw_choice_button(self.practice_rect, "Use for training")
        if self.practice_status and not self.game.game_end:
            status = fit_text(self.font, self.practice_status, panel.width - 20)
            self.screen.blit(
                self.font.render(status, True, (30, 25, 20)), (panel.x + 10, panel.y + 464)
            )

        self.htn_rect = pygame.Rect(0, 0, 0, 0)
        self.learning_rect = pygame.Rect(0, 0, 0, 0)
        if self.game.game_end and not legacy_review:
            reason = self._unavailable_htn_reason()
            if reason is None:
                self.htn_rect = pygame.Rect(panel.x + 10, panel.y + 434, 120, 26)
                pygame.draw.rect(self.screen, (70, 110, 75), self.htn_rect, border_radius=5)
                label = self.font.render("Export HTN…", True, (255, 255, 255))
                self.screen.blit(label, label.get_rect(center=self.htn_rect.center))
                if self._has_human_player():
                    self.learning_rect = pygame.Rect(panel.x + 140, panel.y + 434, 130, 26)
                    self.draw_choice_button(self.learning_rect, "Save for learning")
            message = reason or self.htn_status
            if message.startswith("Learning archive failed:"):
                message = "Archive failed; see console"
            status = fit_text(self.font, message, panel.width - 20)
            self.screen.blit(
                self.font.render(status, True, (30, 25, 20)), (panel.x + 10, panel.y + 464)
            )

        self.draw_context_choices(panel, actions if control.is_human else ())

    def draw_suggestions(self, panel, lines=None):
        width = panel.width - 20
        font = self.font
        if lines is None:
            lines = self.suggestion

        def line_parts(line):
            if " · " in line:
                return tuple(line.split(" · ", 1))
            if any(
                f": {action}: " in line
                for action in ("Complete route (no office)", "Place marker", "Route choice")
            ):
                heading, _, route = line.rpartition(": ")
                return (f"{heading}:", route)
            return (line,)

        spacing = 18
        parts = tuple(line_parts(line) for line in lines)
        if any(
            len(split) > 1 and font.size(line)[0] > width
            for line, split in zip(lines, parts, strict=True)
        ):
            # Three suggestions can each use two compact lines between the choices and Save.
            font = self.compact_suggestion_font
            spacing = 11
            lines = tuple(
                part
                for line, split in zip(lines, parts, strict=True)
                for part in (split if font.size(line)[0] > width else (line,))
            )
        # Seven rows need the full space between pagination and Save.
        top = panel.y + (322 if len(lines) > 6 else 326)
        for row, line in enumerate(lines):
            status = fit_text(font, line, width)
            self.screen.blit(
                font.render(status, True, (30, 25, 20)),
                (panel.x + 10, top + row * spacing),
            )

    def draw_context_choices(self, panel, actions):
        self.choice_rects.clear()
        self.page_rects.clear()
        choices = tuple(action for action in actions if self.needs_choice_button(action))
        if choices != self.context_choices:
            self.context_page = 0
            self.context_choices = choices
        start = self.context_page * CONTEXT_ROWS
        adjacent_office = self.game.turn_phase is TurnPhase.PLACE_ADJACENT_ROUTE
        for row, action in enumerate(choices[start : start + CONTEXT_ROWS]):
            rect = pygame.Rect(panel.x + 10, panel.y + 102 + row * 22, panel.width - 20, 20)
            if adjacent_office:
                label = self._suggestion_label(action, actions)
                font = (
                    self.compact_suggestion_font
                    if self.font.size(label)[0] > rect.width - 8
                    else self.font
                )
                self.draw_choice_button(rect, label, font=font)
            else:
                self.draw_choice_button(rect, action_label(action, self.game))
            self.choice_rects[action] = rect
        for offset, label, x in ((-1, "Previous", 10), (1, "More", 95)):
            if 0 <= start + offset * CONTEXT_ROWS < len(choices):
                rect = pygame.Rect(panel.x + x, panel.y + 302, 80, 20)
                self.draw_choice_button(rect, label)
                self.page_rects[offset] = rect

    def draw_choice_button(self, rect, label, *, font=None):
        pygame.draw.rect(self.screen, (229, 216, 186), rect, border_radius=4)
        font = self.font if font is None else font
        label = fit_text(font, label, rect.width - 8)
        text = font.render(label, True, (30, 25, 20))
        self.screen.blit(text, text.get_rect(midleft=(rect.left + 4, rect.centery)))

    def needs_choice_button(self, index):
        action = DEFAULT_ACTION_CODEC.decode(index)
        phase = self.game.turn_phase
        if isinstance(
            action,
            (
                AbilityInteraction,
                BonusMarkerInteraction,
                CityInteraction,
                PlayerInteraction,
                SupplyInteraction,
            ),
        ):
            return True
        if isinstance(action, TileInteraction):
            return phase in (TurnPhase.BUY_TILE_PAYMENT, TurnPhase.INCOME_FAVOUR_RESPONSE)
        return isinstance(action, RouteInteraction) and phase == TurnPhase.PLACE_ADJACENT_ROUTE

    def score_panel_lines(self):
        game = self.game
        details = score_details(game)
        legacy_review = game.legacy_britannia_result
        lines = (
            ["Historical final scores" if legacy_review else "Official final scores"]
            if game.game_end
            else [
                "Score if the game ended now",
                "Mission points excluded",
            ]
        )
        lines.extend(
            f"Player {player.order} · {COLOR_NAMES[player.color].title()}: {row.total}"
            for player, row in zip(game.players, details, strict=True)
        )
        player = game.players[self.score_panel_seat]
        lines.append(f"Details: Player {player.order} · {COLOR_NAMES[player.color].title()}")
        categories = details[self.score_panel_seat].categories
        lines.extend(f"  {category}: {points}" for category, points in categories.items())
        network = categories.get("Largest Network Points", 0)
        if network and player.keys:
            lines.append(f"  Network: {network // player.keys} offices × {player.keys} keys")
        if legacy_review:
            lines.append("  Recorded under old Wales scoring")
            current = game._britannia_region_points(include_legacy_hereford=False)
            corrected = sum(game.projected_score_breakdown(player, current).values())
            lines.append(f"  Corrected score: {corrected}")
        return lines

    def draw_score_panel(self, estimate=None):
        self.score_rows.clear()
        if self.game.game_end:
            hint = (
                "Left sidebar: historical points"
                if self.game.legacy_britannia_result
                else "Left sidebar: final points"
            )
        elif estimate is not None and estimate.finish is not None:
            hint = "Left sidebar: points if this turn wins"
        else:
            hint = "Left sidebar: outlook (even = 1.0)"
        lines = [hint, "Click a player for details", *self.score_panel_lines()]
        review = compare_outlook(self.game, self.last_outlook) if self.game.game_end else None
        spacing = self.font.get_linesize()
        text_height = len(lines) * spacing + 16
        review_height = 70 + 23 * len(review.rows) if review else 0
        panel = pygame.Rect(
            self.game.selected_map.map_width + 810, 508, 280, text_height + review_height
        )
        pygame.draw.rect(self.screen, (245, 238, 218), panel)
        pygame.draw.rect(self.screen, (45, 38, 30), panel, 2)
        seat_start = 3 + int(not self.game.game_end)
        for index, line in enumerate(lines):
            x, y = panel.x + 10, panel.y + 8 + index * spacing
            seat = index - seat_start
            if 0 <= seat < len(self.game.players):
                rect = pygame.Rect(panel.x + 5, y, panel.width - 10, spacing)
                self.score_rows.append((rect, seat))
                if seat == self.score_panel_seat:
                    pygame.draw.rect(self.screen, (221, 208, 174), rect)
                pygame.draw.rect(
                    self.screen, self.game.players[seat].color, (x, y + 2, 12, spacing - 4)
                )
                x += 18
            line = fit_text(self.font, line, panel.right - x - 10)
            self.screen.blit(self.font.render(line, True, (30, 25, 20)), (x, y))
        if review is not None:
            self.score_rows.extend(
                draw_outlook_review(
                    self.screen, self.font, review, left=panel.x, top=panel.y + text_height
                )
            )

    def select_score_row(self, point):
        for rect, seat in self.score_rows:
            if rect.collidepoint(point):
                self.score_panel_seat = seat
                return True
        return False

    def _rank_legal_actions(self, model, legal_actions):
        state = public_game_state(self.observation_encoder, self.game, self.acting_player).float()
        with torch.no_grad():
            output = model(state.unsqueeze(0))
            scores = (output.q_values if hasattr(output, "q_values") else output).squeeze(0)
        return [(index, float(scores[index])) for index in legal_actions]

    def _model_actions(self, legal_actions):
        return _desktop_model_actions(self.game, legal_actions)

    def choose_ai_action(self, legal_actions):
        legal_actions = self._model_actions(legal_actions)
        if self.game.ai_model is None:
            raise RuntimeError("The game has no shared AI model")
        return choose_ranked_ai_action(
            self._rank_legal_actions(self.game.ai_model, legal_actions),
            self.acting_player.control,
            self.rng,
            dict(self.game.configuration.difficulty_top_k),
            groups=unmasked_action_groups(self.game, legal_actions),
        )

    def _next_ai_action(self, legal_actions, estimate):
        """Let Magnus consume a live same-turn proof; others remain raw Q."""
        game = self.game
        if (
            self.acting_player.control is PlayerControl.MAGNUS
            and getattr(self, "_htn_favour_timing_version", FAVOUR_ACTION_TIMING_VERSION)
            == FAVOUR_ACTION_TIMING_VERSION
        ):
            result = self.magnus_finish.choose(
                game,
                self._model_actions(legal_actions),
                estimate,
                self.live_rollouts.revision,
                _desktop_proof_mask,
            )
            if result is WAIT_FOR_FINISH:
                return None
            if result is not None:
                return result
        else:
            self.magnus_finish.clear()
        return self.choose_ai_action(legal_actions)

    def _suggestion_label(self, index, legal_actions):
        label = action_label(index, self.game)
        action = DEFAULT_ACTION_CODEC.decode(index)
        if not isinstance(action, RouteInteraction):
            return label
        phase = self.game.turn_phase
        if (
            phase is TurnPhase.PLACE_ADJACENT_ROUTE
            and action.interaction_slot >= ROUTE_OUTCOME_SLOT_START
        ):
            route = self.game.selected_map.routes[action.route_slot]
            endpoint, shape = divmod(action.interaction_slot - ROUTE_OUTCOME_SLOT_START, 2)
            city, source = route.cities[endpoint], route.cities[1 - endpoint]
            return f"{('Trader', 'Merchant')[shape]}: {city.name} · via {source.name}"
        if phase is not TurnPhase.ACTIONS:
            return label

        routes = self.game.selected_map.routes
        route = routes[action.route_slot]
        slot = action.interaction_slot
        if ROUTE_OFFICE_SLOT_START <= slot < ROUTE_OUTCOME_SLOT_START:
            start, stride = ROUTE_OFFICE_SLOT_START, 1
        elif slot >= ROUTE_OUTCOME_SLOT_START and special_prestige_endpoint(route) is None:
            start, stride = ROUTE_OUTCOME_SLOT_START, 2
        else:
            return label

        endpoint, choice_slot = divmod(slot - start, stride)
        city = route.cities[endpoint]
        for candidate in city.routes:
            if candidate is route:
                continue
            choice = RouteInteraction(
                routes.index(candidate),
                start + stride * candidate.cities.index(city) + choice_slot,
            )
            candidate_index = DEFAULT_ACTION_CODEC.encode(choice)
            if (
                candidate_index in legal_actions
                and action_label(candidate_index, self.game) == label
            ):
                return f"{label} · via {route.cities[1 - endpoint].name}"
        return label

    def suggest_move(self, legal_actions):
        legal_actions = self._model_actions(legal_actions)
        if (
            not legal_actions
            or self.game.game_end
            or not getattr(self.acting_player, "control", PlayerControl.HUMAN).is_human
        ):
            return
        try:
            if self.suggestion_model is None:
                model = self.game.ai_model
                if model is None:
                    try:
                        model_path = ai_model_path()
                    except ValueError:
                        self.suggestion = (
                            "Suggested moves unavailable",
                            "Restore the wide model or launch with --model.",
                        )
                        return
                    model = HansaNN()
                    try:
                        model.load_model(model_path)
                    except ActionSchemaCompatibilityError:
                        self.suggestion = (
                            "AI model: incompatible move format.",
                            "Use a compatible playable model.",
                        )
                        return
                    except ObservationSchemaCompatibilityError:
                        self.suggestion = (
                            "AI model: incompatible board format.",
                            "Use a compatible playable model.",
                        )
                        return
                self.suggestion_model = model
            scores = {
                action: score
                for action, score in self._rank_legal_actions(self.suggestion_model, legal_actions)
                if math.isfinite(score)
            }
            if not scores:
                self.suggestion = ("Suggested moves: no finite scores",)
                return
            groups = unmasked_action_groups(self.game, tuple(scores))
            group_scores = group_mean_scores(scores, groups)
            # A fixed 10-Q-unit display scale, not a policy or win probability.
            best = max(group_scores)
            weights = [math.exp((score - best) / 10.0) for score in group_scores]
            total = math.fsum(weights)
            lines = ["Suggested moves (not win odds)"]
            for group_index in rank_group_positions(group_scores, 3):
                action = max(groups[group_index], key=scores.__getitem__)
                percent = 100 * weights[group_index] / total
                share = "<0.1%" if percent < 0.05 else f"{percent:.1f}%"
                lines.append(f"{share}: {self._suggestion_label(action, legal_actions)}")
            self.suggestion = tuple(lines)
        except Exception:
            self.suggestion = ("Suggested moves: model could not run",)

    def save_current_game(self):
        if self.game.legacy_britannia_result:
            return
        try:
            filename = choose_save_file(self.game)
            if filename is None:
                return
            if filename.suffix.lower() != SAVE_EXTENSION:
                self.save_status = "Use a .hansa filename"
                return
            options = {}
            if self._htn_actions is not None:
                from notation.desktop_recording import capture_recording

                options["desktop_htn"] = capture_recording(
                    self.game,
                    self._htn_actions,
                    self._htn_favours,
                    favour_action_timing_version=getattr(
                        self, "_htn_favour_timing_version", FAVOUR_ACTION_TIMING_VERSION
                    ),
                )
            saved_path = save_game(
                self.game,
                filename,
                controller_rng_state=self.rng.getstate(),
                **options,
            )
        except Exception as error:
            self.save_status = f"Save failed: {error}"
        else:
            self.save_status = f"Saved: {saved_path.name}"

    def save_practice_position(self):
        if (
            self.game.game_end
            or self.game.turn_phase != TurnPhase.ACTIONS
            or not getattr(self.acting_player, "control", PlayerControl.HUMAN).is_human
            or not self.legal_actions()
        ):
            return
        try:
            stage = choose_practice_stage(PRACTICE_STAGES)
            if stage is None:
                return
            save_practice_position(self.game, stage=stage, controller_rng_state=self.rng.getstate())
        except Exception as error:
            self.practice_status = f"Practice save failed: {error}"
        else:
            self.practice_status = f"Practice position saved ({stage})"

    def _verified_completed_htn(self):
        from game.game_runner import ReplayRecord
        from notation.export_base import _public_outcome, export_base_game
        from notation.htn import HTNError, parse
        from notation.replay import replay

        record = ReplayRecord(
            self.game.map_num,
            len(self.game.players),
            self.game.seed,
            tuple(self._htn_actions),
            use_mission_cards=self.game.use_mission_cards,
            use_emperors_favour=self.game.use_emperors_favour,
            explicit_bonus_end_turn=getattr(self.game, "explicit_bonus_end_turn", False),
            britannia_rules_version=getattr(self.game, "britannia_rules_version", 0),
            green_city_tribute_rules_version=getattr(
                self.game, "green_city_tribute_rules_version", 0
            ),
            favour_action_timing_version=getattr(
                self, "_htn_favour_timing_version", FAVOUR_ACTION_TIMING_VERSION
            ),
        )
        text = (
            export_base_game(record, initial_favours=self._htn_favours)
            if self._htn_favours is not None
            else export_base_game(record)
        )
        imported = replay(
            parse(text),
            explicit_bonus_end_turn=record.explicit_bonus_end_turn,
            britannia_rules_version=record.britannia_rules_version,
            green_city_tribute_rules_version=record.green_city_tribute_rules_version,
            favour_action_timing_version=record.favour_action_timing_version,
        )

        def finished_result(game):
            return (
                tuple(player.final_score for player in game.players),
                tuple(player.order for player in game.end_the_game()),
            )

        if _public_outcome(imported.game) != _public_outcome(self.game) or finished_result(
            imported.game
        ) != finished_result(self.game):
            raise HTNError("Replay does not match the finished game")
        return text, imported

    def _unavailable_htn_reason(self):
        if self._htn_actions is not None:
            return None
        configuration = getattr(self.game, "configuration", None)
        if self.game.use_mission_cards:
            return "HTN unavailable: Mission Cards"
        if configuration is not None and configuration.use_promo_markers:
            return "HTN unavailable: promo markers"
        if configuration is not None and configuration.randomize_starting_bonus_marker_locations:
            return "HTN unavailable: random starters"
        return "No verified move history to export"

    def export_completed_htn(self):
        if self.game.legacy_britannia_result:
            return
        from notation.export_file import write_htn
        from notation.htn import HTNError

        if not self.game.game_end:
            self.htn_status = "HTN export requires a finished game"
            return
        reason = self._unavailable_htn_reason()
        if reason is not None:
            self.htn_status = reason
            return
        try:
            text, _ = self._verified_completed_htn()
            try:
                filename = choose_htn_file()
            except Exception as error:
                raise HTNError(f"Couldn't open the file picker: {error}") from error
            if filename is None:
                return
            if filename.suffix.lower() != ".htn":
                self.htn_status = "Use a .htn filename"
                return
            write_htn(filename, text)
        except FileExistsError:
            self.htn_status = "HTN export won't overwrite an existing file"
        except (HTNError, OSError, RuntimeError) as error:
            self.htn_status = f"HTN export failed: {error}"
        else:
            self.htn_status = f"HTN saved: {filename.name}"

    def _has_human_player(self):
        return any(
            getattr(player, "control", None) is PlayerControl.HUMAN for player in self.game.players
        )

    def save_completed_for_learning(self):
        if self.game.legacy_britannia_result:
            return
        from notation.played_archive import save_played_game
        from notation.exact_archive import save_exact_game
        from notation.htn import HTNError
        from training.practice_overlap import verify_practice_disjoint

        if not self.game.game_end or self._htn_actions is None or not self._has_human_player():
            return
        try:
            verify_practice_disjoint([self.game])
            try:
                text, imported = self._verified_completed_htn()
            except HTNError:
                humans = tuple(
                    index + 1
                    for index, player in enumerate(self.game.players)
                    if getattr(player, "control", None) is PlayerControl.HUMAN
                )
                save_exact_game(
                    self.game,
                    tuple(self._htn_actions),
                    self._htn_favours,
                    humans,
                    timing=getattr(
                        self, "_htn_favour_timing_version", FAVOUR_ACTION_TIMING_VERSION
                    ),
                )
                self.htn_status = "Exact game saved for learning"
                return
            human_seats = tuple(
                sorted(
                    imported.seat(index)
                    for index, player in enumerate(self.game.players)
                    if getattr(player, "control", None) is PlayerControl.HUMAN
                )
            )
            save_played_game(
                text,
                map_num=self.game.map_num,
                player_count=len(self.game.players),
                setup_seed=self.game.seed,
                human_seats=human_seats,
                action_trace=tuple(self._htn_actions),
                initial_favours=self._htn_favours,
                explicit_bonus_end_turn=getattr(self.game, "explicit_bonus_end_turn", False),
                britannia_rules_version=getattr(self.game, "britannia_rules_version", 0),
                green_city_tribute_rules_version=getattr(
                    self.game, "green_city_tribute_rules_version", 0
                ),
                favour_action_timing_version=(
                    getattr(self, "_htn_favour_timing_version", FAVOUR_ACTION_TIMING_VERSION)
                    if self.game.use_emperors_favour
                    else 0
                ),
            )
        except (OSError, ValueError, RuntimeError) as error:
            self.htn_status = f"Learning archive failed: {error}"
            print(self.htn_status)
        else:
            self.htn_status = "Saved in played_games (not yet trained)"

    @property
    def acting_player(self):
        return self.game.players[self.game.active_player]

    def action_for_click(self, position, button, legal_actions):
        # Middle-click has no game meaning. In particular, it must not fall
        # through to the left-click Trader action while moving pieces.
        if button not in (1, 3):
            return None

        if button == 1:
            for action, rect in getattr(self, "choice_rects", {}).items():
                if action in legal_actions and rect.collidepoint(position):
                    return action
        layout = getattr(self, "layout", None)
        if layout is not None:
            for action, rect in layout.action_rects.items():
                if rect.collidepoint(position) and action in legal_actions:
                    return action

        if self.game.green_city_bonus_active:
            return self._city_action_for_click(position, button, legal_actions)

        if button == 1 and self.game.turn_phase == TurnPhase.ACTIONS:
            upgrade_action = self._upgrade_action_for_click(position, legal_actions)
            if upgrade_action is not None:
                return upgrade_action

        # Pick the topmost painted post; only margins use center distance.
        # Resolve geometry before legality so an unavailable post cannot redirect a click.
        nearest_post = None
        post_priority = (True, math.inf)
        post_index = 0
        for route_index, route in enumerate(self.game.selected_map.routes):
            first_post_index = post_index
            for post in route.posts:
                dx = position[0] - post.pos[0]
                dy = position[1] - post.pos[1]
                if abs(dx) <= 24 and abs(dy) <= 24:
                    painted = post_covers_pixel(post, position)
                    priority = (not painted, -post_index if painted else dx * dx + dy * dy)
                    if priority < post_priority:
                        nearest_post = post_index, route_index, first_post_index
                        post_priority = priority
                post_index += 1
        # A visible city with an eligible action beats an invisible post margin.
        if post_priority[0]:
            city_action = self._city_action_for_click(position, button, legal_actions)
            if city_action is not None:
                return city_action

        if nearest_post is not None:
            post_index, route_index, first_post_index = nearest_post
            if button == 1 and getattr(self.game, "waiting_for_bm_tribute_trading_post", False):
                # Tribute targets the route; its first post is the engine's canonical slot.
                tribute = DEFAULT_ACTION_CODEC.encode(
                    PostInteraction(first_post_index, PieceShape.TRADER)
                )
                return tribute if tribute in legal_actions else None
            shape = PieceShape.MERCHANT if button == 3 else PieceShape.TRADER
            action = DEFAULT_ACTION_CODEC.encode(PostInteraction(post_index, shape))
            if action in legal_actions:
                return action
            replacement = DEFAULT_ACTION_CODEC.encode(RouteInteraction(route_index, 0))
            return replacement if replacement in legal_actions else None

        if self.game.turn_phase != TurnPhase.ACTIONS:
            return None
        tile_rects = layout.tile_rects if layout is not None else {}
        for tile, rect in tile_rects.items():
            if rect.collidepoint(position):
                action = DEFAULT_ACTION_CODEC.encode(TileInteraction(TILE_SLOT_BY_TYPE[tile]))
                return action if action in legal_actions else None
        return None

    def _city_action_for_click(self, position, button, legal_actions):
        clicked_city = next(
            (
                city
                for city in self.game.selected_map.cities
                if city.x_pos <= position[0] <= city.x_pos + city.width
                and city.y_pos <= position[1] <= city.y_pos + city.height
            ),
            None,
        )
        if self.game.green_city_bonus_active:
            if button == 1 and clicked_city is not None:
                for slot, (city, shape) in enumerate(
                    green_city_catalogue(self.game.selected_map.cities)
                ):
                    if city is clicked_city and shape == "square":
                        action = DEFAULT_ACTION_CODEC.encode(
                            CityInteraction(GREEN_CITY_SLOT_START + slot)
                        )
                        return action if action in legal_actions else None
            return None
        if clicked_city is not None:
            route_actions = {}
            for route in clicked_city.routes:
                if not route.is_controlled_by(self.game.current_player):
                    continue
                route_index = self.game.selected_map.routes.index(route)
                slot = (
                    ROUTE_OFFICE_SLOT_START + route.cities.index(clicked_city)
                    if button == 1
                    else ROUTE_COMPLETE_SLOT
                )
                action = DEFAULT_ACTION_CODEC.encode(RouteInteraction(route_index, slot))
                if action in legal_actions:
                    route_actions[route] = action
            if route_actions:
                route = self._route_toward_click(clicked_city, position, list(route_actions))
                return route_actions[route]
        return None

    def _upgrade_action_for_click(self, position, legal_actions):
        selected_map = self.game.selected_map
        upgrades = [*selected_map.upgrade_cities, selected_map.specialprestigepoints]
        upgrade = next(
            (
                candidate
                for candidate in upgrades
                if pygame.Rect(
                    candidate.x_pos,
                    candidate.y_pos,
                    candidate.width,
                    candidate.height,
                ).collidepoint(position)
            ),
            None,
        )
        if upgrade is None:
            return None

        city = next(
            candidate for candidate in selected_map.cities if candidate.name == upgrade.city_name
        )
        candidates = []
        if upgrade.upgrade_type == "SpecialPrestigePoints":
            relative_x = max(0, min(upgrade.width - 1, position[0] - upgrade.x_pos))
            choice = int(relative_x * 4 / upgrade.width)
            for route in city.routes:
                route_index = selected_map.routes.index(route)
                action = DEFAULT_ACTION_CODEC.encode(
                    RouteInteraction(route_index, ROUTE_OUTCOME_SLOT_START + choice)
                )
                if action in legal_actions:
                    candidates.append((action, route))
        else:
            upgrade_index = city.upgrade_city_type.index(upgrade.upgrade_type)
            for route in city.routes:
                route_index = selected_map.routes.index(route)
                city_index = route.cities.index(city)
                action = DEFAULT_ACTION_CODEC.encode(
                    RouteInteraction(
                        route_index,
                        ROUTE_OUTCOME_SLOT_START + city_index * 2 + upgrade_index,
                    )
                )
                if action in legal_actions:
                    candidates.append((action, route))

        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0][0]

        route_targets = []
        for action, route in candidates:
            other_city = next(endpoint for endpoint in route.cities if endpoint is not city)
            route_targets.append((action, route, other_city.midpoint))
        x_values = [target[2][0] for target in route_targets]
        y_values = [target[2][1] for target in route_targets]
        use_x_axis = max(x_values) - min(x_values) >= max(y_values) - min(y_values)
        axis = 0 if use_x_axis else 1
        ordered = sorted(route_targets, key=lambda target: target[2][axis])
        origin = upgrade.x_pos if use_x_axis else upgrade.y_pos
        extent = upgrade.width if use_x_axis else upgrade.height
        relative = max(0, min(extent - 1, position[axis] - origin))
        selection = int(relative * len(ordered) / extent)
        return ordered[selection][0]

    @staticmethod
    def _route_toward_click(city, position, routes):
        if len(routes) == 1:
            return routes[0]

        center = (city.x_pos + city.width / 2, city.y_pos + city.height / 2)
        click_vector = (position[0] - center[0], position[1] - center[1])

        def alignment(route):
            other = route.cities[0] if route.cities[1] is city else route.cities[1]
            route_vector = (
                other.x_pos + other.width / 2 - center[0],
                other.y_pos + other.height / 2 - center[1],
            )
            length = max(1, (route_vector[0] ** 2 + route_vector[1] ** 2) ** 0.5)
            return (click_vector[0] * route_vector[0] + click_vector[1] * route_vector[1]) / length

        return max(routes, key=alignment)

    def draw_evaluation(self):
        status, estimate = "unavailable", None
        if (
            not self.opening_odds
            and not self.game.game_end
            and not historical_green_city_overflow(self.game)
        ):
            status, estimate = self.live_rollouts.poll(self.game)
        draw_win_odds(
            self.display.canvas,
            self.font,
            self.game,
            opening=self.opening_odds,
            status=status,
            result=estimate,
        )
        return estimate

    def run(self):
        try:
            self._run()
        finally:
            self.live_rollouts.close()

    def _run(self):
        running = True
        while running:
            actions = self.legal_actions()
            if actions == [GREEN_CITY_SKIP_INDEX] and self.game.green_city_bonus_active:
                self._apply_action(GREEN_CITY_SKIP_INDEX)
                actions = self.legal_actions()
            control = getattr(self.acting_player, "control", PlayerControl.HUMAN)
            if control.is_human and actions and not self.game.game_end and not self.suggestion:
                self.suggest_move(actions)
            self.screen.fill(TAN)
            self.layout = redraw_window(self.screen, self.game, actions)
            self.draw_turn_panel(actions)
            if self.game.game_end:
                draw_end_game(
                    self.screen,
                    self.game.end_the_game(),
                    historical=self.game.legacy_britannia_result,
                )
            estimate = self.draw_evaluation()
            self.draw_score_panel(estimate)
            self.display.present()
            current_outlook = capture_outlook(
                self.game, estimate, revision=self.live_rollouts.revision
            )
            if current_outlook is not None:
                self.last_outlook = current_outlook

            action_applied = False
            page_changed = False
            file_action_taken = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break
                elif event.type == pygame.VIDEORESIZE:
                    self.display.resize(event.size)
                elif file_action_taken:
                    continue  # A save or export already handled this batch of clicks.
                elif event.type == pygame.KEYDOWN and pygame.K_1 <= event.key < pygame.K_1 + len(
                    self.game.players
                ):
                    self.score_panel_seat = event.key - pygame.K_1
                elif (
                    event.type == pygame.MOUSEBUTTONUP
                    and event.button == 1
                    and self.select_score_row(self.map_position(event.pos))
                ):
                    continue  # A score row changes the view, never the board.
                elif (
                    event.type == pygame.MOUSEBUTTONUP
                    and event.button == 1
                    and self.save_rect.collidepoint(self.map_position(event.pos))
                ):
                    self.save_current_game()
                    file_action_taken = True
                elif (
                    self.game.game_end
                    and event.type == pygame.MOUSEBUTTONUP
                    and event.button == 1
                    and self.htn_rect.collidepoint(self.map_position(event.pos))
                ):
                    self.export_completed_htn()
                    file_action_taken = True
                elif (
                    self.game.game_end
                    and event.type == pygame.MOUSEBUTTONUP
                    and event.button == 1
                    and self.learning_rect.collidepoint(self.map_position(event.pos))
                ):
                    self.save_completed_for_learning()
                    file_action_taken = True
                elif (
                    control.is_human
                    and not action_applied
                    and not page_changed
                    and event.type == pygame.MOUSEBUTTONUP
                    and actions
                    and not self.game.game_end
                ):
                    position = self.map_position(event.pos)
                    if position[0] < 0:
                        continue
                    if event.button == 1 and self.practice_rect.collidepoint(position):
                        self.save_practice_position()
                        page_changed = True  # Ignore queued gameplay clicks after the dialog.
                        continue
                    if event.button == 1:
                        page = next(
                            (
                                offset
                                for offset, rect in self.page_rects.items()
                                if rect.collidepoint(position)
                            ),
                            None,
                        )
                        if page is not None:
                            self.context_page += page
                            page_changed = True  # Redraw before another gameplay click.
                            continue
                    action = self.action_for_click(position, event.button, actions)
                    if action is not None:
                        if INCOME.is_assigned(action):
                            self._apply_action(action, hold_human_income=True)
                        else:
                            self._apply_action(action)
                        action_applied = True

            if running and not control.is_human and not self.game.game_end and actions:
                selected = self._next_ai_action(actions, estimate)
                if selected is not None:
                    self._apply_action(selected)
            self.clock.tick(30)
