import unittest
from pathlib import Path
from unittest.mock import patch

import pygame

from drawing import game_analysis
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import create_headless_game, run_game, select_progress_action
from game.structured_actions import BonusMarkerInteraction, RouteInteraction
from notation.export_base import export_base_game
from notation.game_archive import (
    CompletedGame,
    GameArchive,
    GameFilter,
    _completed_facts,
    _observe_first_upgrades,
    _observe_upgrade_steps,
    read_game_archive,
)
from notation.htn import parse
from notation.replay import replay


class FirstUpgradeAnalysisTests(unittest.TestCase):
    def test_verified_archive_includes_all_seats_even_co_winners_without_upgrades(self):
        folder = Path(__file__).parent / "fixtures/htn-draft-v1-33e0997/played_games/map2/3p"
        with patch("notation.game_archive.replay", wraps=replay) as scan:
            archive = read_game_archive(folder)
        scan.assert_called_once()
        self.assertEqual(len(archive.games), 1)
        game = archive.games[0]
        self.assertEqual(game.winner_seats, (2, 3))
        self.assertEqual(game.first_upgrades, ("Book", None, None))
        matching, seats, counts = archive.first_upgrade_counts(
            GameFilter(map_num=2, player_count=3),
        )
        self.assertEqual((matching, seats), (1, 3))
        self.assertEqual(dict(counts)["Book"], 1)
        self.assertEqual(dict(counts)["No upgrade"], 2)
        self.assertEqual(dict(counts)["Unknown"], 0)
        self.assertEqual(archive.first_upgrade_counts(GameFilter(map_num=1))[:2], (0, 0))

    def test_develop_ability_marker_counts_first_upgrade_not_later_upgrade(self):
        develop = DEFAULT_ACTION_CODEC.encode(
            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["UpgradeAbility"]),
        )

        def choose(game, legal, rng):
            return develop if develop in legal else select_progress_action(game, legal, rng)

        with patch("game.game_runner.select_progress_action", side_effect=choose):
            record = parse(export_base_game(run_game(1, 3, 129).replay_record()))
        previous, first, steps = {}, {}, []
        item_number = 0

        def observe(game, item):
            nonlocal item_number
            item_number += 1
            _observe_upgrade_steps(game, item, item_number, 1, previous, first, steps)

        result = replay(record, after_item=observe)
        self.assertTrue(result.game.game_end)
        facts = _completed_facts(record, result, first_upgrades=first, upgrade_steps=steps)
        self.assertEqual(facts.first_upgrades, (None, "Bank", None))
        self.assertIsNotNone(facts.upgrade_steps)
        self.assertEqual(
            [(seat, turn, ability, step) for seat, turn, _, ability, step in facts.upgrade_steps],
            [(2, 32, "Bank", 1), (2, 38, "Book", 1)],
        )
        self.assertEqual(result.game.players[1].book, 3)

    def test_track_steps_not_display_value_and_unexpected_tie(self):
        game = create_headless_game(2, 3, seed=124)
        game.set_interactive_errors(False)
        first = {}
        _observe_first_upgrades(game, first)
        self.assertEqual(first, {0: None, 1: None, 2: None})
        player = game.players[0]
        player.perform_upgrade("Keys")
        _observe_first_upgrades(game, first)
        self.assertEqual(first[0], "Keys")
        player.perform_upgrade("Keys")
        self.assertEqual((player.keys, player.keys_index), (2, 2))
        _observe_first_upgrades(game, first)
        self.assertEqual(first[0], "Keys")
        # An unexpected compound first advancement has no unambiguous ordering.
        game.players[1].perform_upgrade("Actions")
        game.players[1].perform_upgrade("Bank")
        _observe_first_upgrades(game, first)
        self.assertEqual(first[1], "Unknown")

    def test_forced_privilege_does_not_replace_an_earlier_book_upgrade(self):
        game = create_headless_game(2, 3, seed=124)
        game.set_interactive_errors(False)
        player = game.current_player
        first = {}
        player.perform_upgrade("Book")
        _observe_first_upgrades(game, first)
        route_slot = next(
            slot
            for slot, route in enumerate(game.selected_map.routes)
            if route.has_permanent_bm_type == "+1Priv"
        )
        route = game.selected_map.routes[route_slot]
        for post in route.posts:
            shape = post.required_shape or "square"
            post.claim(player, shape)
            supply = f"personal_supply_{shape}s"
            setattr(player, supply, getattr(player, supply) - 1)
        claim = RouteInteraction(route_slot, 0)
        self.assertIn(claim, game.get_legal_actions())
        before = player.privilege
        game.apply_structured_action(claim)
        self.assertNotEqual(player.privilege, before)
        _observe_first_upgrades(game, first)
        self.assertEqual(first[0], "Book")

    def test_setup_filters_keep_unknown_distinct_from_no_upgrade(self):
        archive = GameArchive(
            (
                CompletedGame(
                    2,
                    3,
                    True,
                    (),
                    offered_tiles=("DA",),
                    first_upgrades=("Book", None, "Unknown"),
                ),
                CompletedGame(2, 3, True, (), offered_tiles=("DA",)),
                CompletedGame(
                    2,
                    3,
                    True,
                    (),
                    offered_tiles=("XA",),
                    first_upgrades=("Bank", None, None),
                ),
            ),
            0,
            0,
            0,
        )
        matching, seats, counts = archive.first_upgrade_counts(
            GameFilter(map_num=2, player_count=3, tiles=True, offered_tile="DA"),
        )
        self.assertEqual((matching, seats), (2, 6))
        self.assertEqual(dict(counts)["Book"], 1)
        self.assertEqual(dict(counts)["No upgrade"], 1)
        self.assertEqual(dict(counts)["Unknown"], 4)
        self.assertEqual(sum(count for _, count in counts), seats)

    def test_first_upgrade_view_uses_displayed_board_then_restores_heat_map(self):
        pygame.display.init()
        self.addCleanup(pygame.display.quit)
        archive = GameArchive(
            (
                CompletedGame(2, 3, False, (), first_upgrades=("Book", None, None)),
                CompletedGame(1, 3, False, (), first_upgrades=("Bank", None, None)),
            ),
            0,
            0,
            0,
        )
        with (
            patch.object(game_analysis, "_draw_first_upgrades") as table,
            patch.object(game_analysis, "draw_routes", wraps=game_analysis.draw_routes) as routes,
        ):
            display = game_analysis.render_heat_board(
                archive,
                GameFilter(),
                view_map=2,
                view_seats=3,
                metric="first_upgrades",
            )
            self.assertEqual(table.call_args.args[1], 3)
            self.assertEqual(dict(table.call_args.args[2])["Book"], 1)
            self.assertEqual(dict(table.call_args.args[2])["Bank"], 0)
            routes.assert_not_called()
            restored = game_analysis.render_heat_board(
                archive,
                GameFilter(),
                view_map=2,
                view_seats=3,
                metric="displacements",
            )
            self.assertEqual(display.logical_size, restored.logical_size)
            routes.assert_called_once()
            table.assert_called_once()


if __name__ == "__main__":
    unittest.main()
