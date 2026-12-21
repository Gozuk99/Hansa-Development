import re
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_runner import run_game, select_progress_action
from game.structured_actions import (
    IncomeInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from notation.export_base import export_base_game
from notation.game_archive import CompletedGame, GameArchive, GameFilter, _completed_facts
from notation.htn import parse
from notation.replay import replay

from tests.htn_fixtures import LEGACY_RULES


def _choose_prestige(game, legal, rng):
    # Legal scripted opening: first seat seeks one special prestige box.
    # All other decisions use the existing deterministic progress fixture policy.
    player = game.current_player
    if game.has_pending_immediate_workflow or game.current_player_index != 0:
        return select_progress_action(game, legal, rng)
    prestige = game.selected_map.specialprestigepoints
    if any(box["owner"] is player for box in prestige.circle_data):
        return select_progress_action(game, legal, rng)
    route = next(
        route
        for route in game.selected_map.routes
        if any("SpecialPrestigePoints" in city.upgrade_city_type for city in route.cities)
    )
    slot = game.selected_map.routes.index(route)
    actions = [(index, DEFAULT_ACTION_CODEC.decode(index)) for index in legal]
    claims = [
        index
        for index, action in actions
        if isinstance(action, RouteInteraction)
        and action.route_slot == slot
        and action.interaction_slot >= 3
    ]
    if claims:
        return claims[0]
    posts = []
    for index, action in actions:
        if isinstance(action, PostInteraction):
            post_route, post = game.post_context(action.post_slot)
            if post_route is route and post.owner is not player:
                posts.append((index, action))
    if posts:
        has_merchant = any(
            post.owner is player and post.owner_piece_shape == "circle" for post in route.posts
        )
        wanted = PieceShape.TRADER if has_merchant else PieceShape.MERCHANT
        return next((index for index, action in posts if action.shape == wanted), posts[0][0])
    income = [index for index, action in actions if isinstance(action, IncomeInteraction)]
    return income[0] if income else select_progress_action(game, legal, rng)


class SpecialPrestigeAnalysisTests(unittest.TestCase):
    def test_verified_fresh_games_on_all_maps_distinguish_claimant_from_winner(self):
        for map_num, seed, route, winner in (
            (1, 1, "COE-WAR", 2),
            (2, 1, "DAN-KON", 1),
            (3, 4, "PLY-SAL", 2),
        ):
            with self.subTest(map_num=map_num):
                with patch(
                    "game.game_runner.select_progress_action",
                    side_effect=_choose_prestige,
                ):
                    text = export_base_game(
                        run_game(map_num, 3, seed, **LEGACY_RULES).replay_record()
                    )
                record = parse(text)
                result = replay(record, **LEGACY_RULES)
                self.assertTrue(result.game.game_end)
                game = _completed_facts(record, result)
                self.assertEqual(game.winner_seats, (winner,))
                self.assertEqual(game.prestige_claims, ((1, 7, route, 7),))
                self.assertIn(f"C {route} $1", text)
                self.assertGreater(sum(count for _, _, count in game.claims_by_seat), 1)
                archive = GameArchive((game,), 0, 0, 0)
                self.assertEqual(
                    archive.prestige_claim_counts(GameFilter(map_num=map_num)),
                    (1, 0, ((7, 1, int(winner == 1)), (8, 0, 0), (9, 0, 0), (11, 0, 0))),
                )
                rotated = text.replace('[StartSeat "1"]', '[StartSeat "3"]')

                def rotate_seat(match):
                    return f"{match[1]}{(int(match[2]) + 1) % 3 + 1}:"

                rotated = parse(re.sub(r"(?m)(^\d+\. |\()([1-3]):", rotate_seat, rotated))
                other = _completed_facts(rotated, replay(rotated, **LEGACY_RULES))
                self.assertEqual(other.prestige_claims, ((3, 7, route, 7),))
                # A record with inconsistent final box ownership is not a known zero.
                result.game.selected_map.specialprestigepoints.circle_data[0]["owner"] = None
                self.assertIsNone(_completed_facts(record, result).prestige_claims)

    def test_missing_and_verified_empty_are_distinct_under_filters(self):
        archive = GameArchive(
            (
                CompletedGame(1, 3, False, (), prestige_claims=()),
                CompletedGame(1, 3, False, ()),
                CompletedGame(
                    1,
                    3,
                    False,
                    (),
                    winner_seats=(1, 3),
                    prestige_claims=((1, 4, "COE-WAR", 8), (2, 6, "COE-WAR", 11)),
                ),
                CompletedGame(2, 3, False, (), prestige_claims=()),
            ),
            0,
            0,
            0,
        )
        self.assertEqual(
            archive.prestige_claim_counts(GameFilter(map_num=1)),
            (3, 1, ((7, 0, 0), (8, 1, 1), (9, 0, 0), (11, 1, 0))),
        )

    def test_table_uses_verified_counts_and_winner_subset(self):
        import pygame

        from drawing import game_analysis

        with patch.object(game_analysis, "_draw_analysis_table") as table:
            game_analysis._draw_prestige_claims(None, 2, 1, ((7, 1, 0), (8, 0, 0)))
        self.assertIn(
            "1 matching games with verified prestige facts; 1 unavailable",
            table.call_args.args[2],
        )
        self.assertEqual(table.call_args.args[-1], (("7", "1", "0"), ("8", "0", "0")))
        with patch.object(game_analysis, "_draw_analysis_table") as table:
            game_analysis._draw_prestige_claims(None, 1, 1, ((7, 0, 0),))
        self.assertEqual(table.call_args.args[-1], (("7", "n/a", "n/a"),))

        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        archive = GameArchive((CompletedGame(2, 3, False, (), prestige_claims=()),), 0, 0, 0)
        with patch.object(game_analysis, "_draw_prestige_claims") as table:
            game_analysis.render_heat_board(
                archive,
                GameFilter(),
                view_map=2,
                view_seats=3,
                metric="prestige_claims",
            )
        self.assertEqual(table.call_args.args[1:3], (1, 0))


if __name__ == "__main__":
    unittest.main()
