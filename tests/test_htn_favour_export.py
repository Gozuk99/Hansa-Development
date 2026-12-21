from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from functools import cache
from io import BytesIO, StringIO, TextIOWrapper
import sys
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pygame

from drawing.game_questions import answer_question
from drawing.game_window import GameWindow
from game.action_codec import DEFAULT_ACTION_CODEC as codec
from game.action_schema import TILE_SLOT_BY_TYPE
from game.game_config import GameConfiguration
from game.game_runner import (
    GameRunResult,
    ReplayRecord,
    create_headless_game,
    select_progress_action,
)
from game.invariants import validate_game
from game.structured_actions import (
    ControlInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
    TileInteraction,
)
from notation.export_base import _public_outcome, export_base_game
from notation.htn import HTNError, parse
from notation.replay import replay
from run_headless_game import main
from tools.import_htn import main as import_htn

from tests.htn_fixtures import LEGACY_RULES, rules_of, set_fixture_rules


def _keeps_income_piece(action, holder):
    if not isinstance(action, IncomeInteraction):
        return True
    circles = min(action.merchant_count, holder.general_stock_circles)
    squares = min(holder.general_stock_squares, holder.bank - circles)
    return holder.general_stock_circles + holder.general_stock_squares > circles + squares


def play_ef_fixture(seed, purchase):
    record, game = _play_ef_fixture(seed, purchase)
    # Share the verified trace, not the mutable board used by each caller.
    return record, deepcopy(game)


@cache
def _play_ef_fixture(seed, purchase):
    game = create_headless_game(1, 3, seed, use_emperors_favour=True, **LEGACY_RULES)
    rng = Random(seed)
    trace, responses = [], []
    for _ in range(650):
        if game.game_end:
            if purchase and not responses:
                raise AssertionError("Fixture did not exercise an Income Favour reply")
            return ReplayRecord(
                1, 3, seed, tuple(trace), use_emperors_favour=True, **rules_of(game)
            ), game
        legal = game.get_legal_actions()
        if holder := game.pending_income_favour_owner:
            stock = holder.general_stock_squares + holder.general_stock_circles
            choice = TileInteraction(
                0 if not responses and TileInteraction(0) in legal and stock > 1 else 2
            )
            responses.append((holder.order, choice.tile_slot))
        else:
            tile = TileInteraction(TILE_SLOT_BY_TYPE["+1IncomeIfOthersIncome"])
            if purchase and tile in legal and len(game.current_player.bonus_markers) == 2:
                choice = tile
            else:
                normal = [
                    a
                    for a in legal
                    if isinstance(a, (RouteInteraction, IncomeInteraction, ControlInteraction))
                    or (
                        isinstance(a, PostInteraction)
                        and not game.post_context(a.post_slot)[1].owner
                    )
                ]
                holder = game.OneIncomeIfOthersIncomeOwner
                if holder:
                    stock = holder.general_stock_squares + holder.general_stock_circles
                    if holder is game.current_player:
                        filtered = [a for a in normal if _keeps_income_piece(a, holder)]
                    elif stock == 0:
                        filtered = [a for a in normal if not isinstance(a, IncomeInteraction)]
                    else:
                        filtered = normal
                    if filtered:
                        normal = filtered
                choice = codec.decode(
                    select_progress_action(game, [codec.encode(a) for a in normal], rng)
                )
        i = codec.encode(choice)
        game.apply_ai_action(i)
        validate_game(game)
        trace.append(i)
    raise AssertionError("Fixture did not finish")


class FavourExportTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record, cls.finished = play_ef_fixture(185, True)

    def check_replay(self, text, display="IT DA CS"):
        self.assertIn(f'[Favours "{display}"]', text)
        self.assertIn("15. 3: F IT[A4s,M3g]", text)
        self.assertIn("16. 1: I3t (3: ITt)", text)
        self.assertIn("(3: IT-)", text)
        imported = replay(parse(text)).game
        imported_outcome = _public_outcome(imported)
        expected_outcome = _public_outcome(self.finished)
        imported_favours = imported_outcome.pop("favours")
        expected_favours = expected_outcome.pop("favours")
        self.assertEqual(imported_outcome, expected_outcome)
        self.assertEqual(imported_favours[1:], expected_favours[1:])
        if display == "IT DA CS":
            self.assertEqual(imported_favours[0], expected_favours[0])
        else:
            self.assertEqual(imported_favours[0], expected_favours[0][::-1])
        self.assertEqual(tuple(p.final_score for p in imported.players), (28, 12, 38))
        self.assertEqual([p.order for p in imported.end_the_game()], [3])

    def test_completed_game_preserves_tile_purchase_and_income_replies(self):
        self.check_replay(export_base_game(self.record))

    def test_game_questions_ignore_favour_spacing_but_not_order(self):
        text = export_base_game(self.record)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for number, record in enumerate(
                (
                    text,
                    text.replace('Favours "IT DA CS"', 'Favours "IT   DA CS"'),
                    text.replace('Favours "IT DA CS"', 'Favours "CS DA IT"'),
                )
            ):
                (folder / f"game-{number}.htn").write_text(record, encoding="utf-8")
            result = answer_question(folder, "How many completed games?")
        self.assertIn("2 completed HTN records", result)
        self.assertIn("1 duplicate", result)

    def test_board_only_replays_completed_game_without_mission_scores(self):
        text = export_base_game(self.record).replace('Modules "EF"', 'Modules "MC+EF"')
        plain = replay(parse(export_base_game(self.record)))
        for header in ("", '[Missions "1=M8"]\n'):
            source = text.replace('[Modules "MC+EF"]\n', '[Modules "MC+EF"]\n' + header)
            output = StringIO()
            with (
                self.subTest(header=header),
                patch("sys.stdin", TextIOWrapper(BytesIO(source.encode()))),
                patch("tools.import_htn.report") as normal_report,
                redirect_stdout(output),
            ):
                self.assertEqual(import_htn(["-", "--board-only"]), 0)
                normal_report.assert_not_called()
                self.assertIn("Board only: game over", output.getvalue())
                self.assertIn("final scores, and winners cannot be verified", output.getvalue())
                for player in plain.game.players:
                    cities = [
                        city.name
                        for city in plain.game.selected_map.cities
                        if city.has_office_owned_by(player)
                    ]
                    self.assertIn(
                        f"Seat {player.order} offices: {', '.join(cities) or 'none'}\n",
                        output.getvalue(),
                    )
            with (
                patch("sys.stdin", TextIOWrapper(BytesIO(source.encode()))),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                import_htn(["-"])

    def test_completed_desktop_game_exports_favours(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        default = create_headless_game(1, 3, 185, use_emperors_favour=True)
        game = GameConfiguration(
            seed=185,
            use_emperors_favour=True,
            emperor_tile_mode="manual",
            emperor_tiles=tuple(reversed(default.tile_pool)),
        ).create_game()
        set_fixture_rules(game, rules_of(self.record))
        window = GameWindow(game, record_htn=True)
        self.addCleanup(window.live_rollouts.close)
        for action in self.record.action_trace:
            window._apply_action(action)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "favours.htn"
            with patch("drawing.game_window.choose_htn_file", return_value=output):
                window.export_completed_htn()
            self.assertTrue(output.is_file(), window.htn_status)
            self.check_replay(output.read_text(encoding="utf-8"), display="CS DA IT")

    def test_refuses_invalid_saved_tile_display(self):
        with self.assertRaisesRegex(HTNError, "Invalid recorded Emperor"):
            export_base_game(self.record, initial_favours=("unknown",) * 3)

    def test_completed_terminal_game_exports_favours(self):
        result = GameRunResult(
            map_num=1,
            num_players=3,
            seed=185,
            action_count=len(self.record.action_trace),
            terminal_reason="game_end",
            final_scores=(28, 12, 38),
            action_trace=self.record.action_trace,
            **rules_of(self.record),
            use_emperors_favour=True,
        )
        with TemporaryDirectory() as directory:
            output = Path(directory) / "favours.htn"
            with (
                patch.object(
                    sys,
                    "argv",
                    ["run_headless_game.py", "--emperors-favour", "--export-htn", str(output)],
                ),
                patch("run_headless_game.run_game", return_value=result) as runner,
            ):
                main()
            self.assertTrue(runner.call_args.kwargs["use_emperors_favour"])
            self.check_replay(output.read_text(encoding="utf-8"))
