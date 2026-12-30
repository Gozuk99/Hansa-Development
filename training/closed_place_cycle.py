"""Remove winner credit from a demonstrably redundant pre-win action sequence."""

from copy import deepcopy

from game.action_groups import ACTIONS_BY_INDEX
from game.game_actions import InvalidActionError
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
    TileInteraction,
)
from game.turn_state import TurnPhase
from game.game_info import GAME_END_SCORE


def _plain(route):
    return (
        route.region is None
        and not route.required_circles
        and route.bonus_marker is None
        and route.permanent_bonus_marker is None
        and not route.block_marker_owners
        and not route.tribute_owners
        and all(not post.blocked_bm and post.required_shape is None for post in route.posts)
    )


class ClosedPlaceCycle:
    """Prove an exact, same-turn empty -> fill -> clear -> independent win
    or ordinary Income -> independent win.

    No inference from unrelated placements or a later win. Snapshot only an
    empty, plain route with enough actions and an already-legal scoring claim
    that could immediately end the game. Ordinary stock recovery is not
    inherently wasteful; the successful direct replay is required.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.snapshot = None
        self.route_slot = None
        self.turn = None
        self.actor = None
        self.direct = frozenset()
        self.rows = []
        self.cleared = False
        self.step = None

    def before(self, game, action, context, legal_indices, row, independent):
        self.step = None
        if not independent or game.turn_phase is not TurnPhase.ACTIONS:
            self.reset()
            return
        actor = game.current_player
        if self.snapshot is not None:
            if game.turn_number == self.turn and actor.order == self.actor:
                if self.cleared and action in self.direct:
                    self.step = ("win", row)
                    return
                route = (
                    game.selected_map.routes[self.route_slot]
                    if self.route_slot is not None
                    else None
                )
                if (
                    route is not None
                    and not self.cleared
                    and isinstance(action, PostInteraction)
                    and context[0] == self.route_slot
                    and context[2].owner is None
                    and _plain(route)
                ):
                    self.step = ("place", row)
                    return
                if isinstance(action, RouteInteraction):
                    if (
                        route is not None
                        and not self.cleared
                        and action.route_slot == self.route_slot
                        and action.interaction_slot == 0
                        and len(self.rows) == len(route.posts)
                        and all(post.owner is actor for post in route.posts)
                        and _plain(route)
                        and not any(
                            # A free marker or other available enabling choice
                            # can turn the filled route into a productive office
                            # or upgrade, even when only its body is legal now.
                            isinstance(
                                other, (BonusMarkerInteraction, CityInteraction, TileInteraction)
                            )
                            or (
                                isinstance(other, RouteInteraction)
                                and other.route_slot == self.route_slot
                                and other.interaction_slot != 0
                            )
                            for other in game.get_legal_actions()
                        )
                    ):
                        self.step = ("clear", row)
                        return
            self.reset()

        if (
            actor.score < GAME_END_SCORE - 2
            or game.game_end_pending_immediate_resolution
            or not isinstance(action, (PostInteraction, IncomeInteraction))
        ):
            return
        income = isinstance(action, IncomeInteraction)
        if income:
            route_slot = None
            if actor.actions_remaining < 2 or game.income_favour_responder(actor) is not None:
                return
        else:
            route_slot, route, post = context
            if (
                actor.actions_remaining < len(route.posts) + 2
                or post.owner is not None
                or not _plain(route)
                or any(p.owner is not None for p in route.posts)
                or any(city.determine_controller() is not None for city in route.cities)
            ):
                return
        direct = frozenset(
            claim
            for index in legal_indices
            if isinstance(claim := ACTIONS_BY_INDEX[index], RouteInteraction)
            and claim.interaction_slot == 0
            and claim.route_slot != route_slot
            and _plain(candidate := game.selected_map.routes[claim.route_slot])
            and actor.score + sum(city.determine_controller() is actor for city in candidate.cities)
            >= GAME_END_SCORE
        )
        if not direct:
            return
        if income and any(
            isinstance(other, (BonusMarkerInteraction, CityInteraction, TileInteraction))
            for other in game.get_legal_actions()
        ):
            return
        self.snapshot = deepcopy(game)
        self.route_slot = route_slot
        self.turn = game.turn_number
        self.actor = actor.order
        self.direct = direct
        self.step = ("income" if income else "place", row)

    def after(self, game, action_index, *, spent, beneficial):
        if self.step is None:
            return ()
        kind, row = self.step
        self.step = None
        if not spent:
            self.reset()
            return ()
        if kind == "income":
            if (
                beneficial
                or game.turn_phase is not TurnPhase.ACTIONS
                or game.turn_number != self.turn
                or game.current_player.order != self.actor
                or any(
                    isinstance(other, (BonusMarkerInteraction, CityInteraction, TileInteraction))
                    for other in game.get_legal_actions()
                )
                or game.projected_scores() != self.snapshot.projected_scores()
                or tuple(p.score for p in game.players)
                != tuple(p.score for p in self.snapshot.players)
            ):
                self.reset()
                return ()
            self.rows.append(row)
            self.cleared = True
            return ()
        if kind == "place":
            if (
                game.game_end
                or game.turn_number != self.turn
                or game.current_player.order != self.actor
            ):
                self.reset()
                return ()
            self.rows.append(row)
            return ()
        if kind == "clear":
            if (
                beneficial
                or game.game_end
                or game.game_end_pending_immediate_resolution
                or game.turn_number != self.turn
                or game.current_player.order != self.actor
                or any(p.owner is not None for p in game.selected_map.routes[self.route_slot].posts)
                or game.projected_scores() != self.snapshot.projected_scores()
                or tuple(p.score for p in game.players)
                != tuple(p.score for p in self.snapshot.players)
            ):
                self.reset()
                return ()
            # Include the paid clear itself in the exact proof. Its existing
            # local penalty is untouched; its paid slot is as unnecessary as
            # those placements if the subsequent identical direct win proves it.
            self.rows.append(row)
            self.cleared = True
            return ()
        rows, direct, actor = tuple(self.rows), self.snapshot, self.actor
        self.reset()
        if not game.game_end or actor not in tuple(p.order for p in game.end_the_game()):
            return ()
        try:
            direct.apply_ai_action(action_index)
        except InvalidActionError:
            return ()
        if (
            not direct.game_end
            or tuple(p.score for p in direct.players) != tuple(p.score for p in game.players)
            or tuple(p.final_score for p in direct.players)
            != tuple(p.final_score for p in game.players)
            or tuple(p.final_score_breakdown for p in direct.players)
            != tuple(p.final_score_breakdown for p in game.players)
            or tuple(p.order for p in direct.end_the_game())
            != tuple(p.order for p in game.end_the_game())
        ):
            return ()
        return rows
