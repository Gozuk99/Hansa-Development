import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import cache, partial
from pathlib import Path
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import (
    GameRunResult,
    ReplayRecord,
    create_headless_game,
    legal_action_indices,
    run_game,
    select_progress_action,
)
from game.structured_actions import (
    BonusMarkerInteraction,
    ControlInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
    SupplyInteraction,
)
from game.turn_state import TurnPhase
from notation.export_base import _move_item, export_base_game
from notation.export_file import write_htn
from notation.game_archive import _completed_facts, _observe_upgrade_steps
from notation.htn import HTNError, parse
from notation.replay import replay
from run_headless_game import main
from tests.htn_fixtures import (
    LEGACY_RULES,
    base_seed_124_record,
    base_seed_129_develop_record,
    rules_of,
)


def play_supported_match(map_num=1, players=3, seed=124):
    trace, terminal = _play_supported_match(map_num, players, seed)
    # Different tests inspect or modify boards; share only the immutable trace.
    return trace, deepcopy(terminal)


@cache
def _play_supported_match(map_num, players, seed):
    game = create_headless_game(map_num, players, seed, **LEGACY_RULES)
    rng = random.Random(seed)
    trace = []
    for _ in range(500):
        if game.game_end:
            return ReplayRecord(map_num, players, seed, tuple(trace), **rules_of(game)), game
        supported = []
        for index in legal_action_indices(game):
            action = DEFAULT_ACTION_CODEC.decode(index)
            if isinstance(action, RouteInteraction):
                marker = game.selected_map.routes[action.route_slot].permanent_bonus_marker
                if marker is None or marker.type == "+1Priv":
                    supported.append(index)
            elif isinstance(action, (IncomeInteraction, ControlInteraction)) or (
                isinstance(action, PostInteraction)
                and not game.post_context(action.post_slot)[1].owner
            ):
                supported.append(index)
        index = select_progress_action(game, supported, rng)
        game.apply_ai_action(index)
        trace.append(index)
    raise AssertionError("Test match did not finish")


def board_ownership(game):
    return (
        [
            [(p.owner.order if p.owner else None, p.owner_piece_shape) for p in r.posts]
            for r in game.selected_map.routes
        ],
        [
            [(o.controller.order if o.controller else None, o.owner_piece_shape) for o in c.offices]
            for c in game.selected_map.cities
        ],
    )


class BaseHTNExportTests(unittest.TestCase):
    def test_final_income_move_three_and_decline_keep_old_htn_boundaries(self):
        recorded, _ = play_supported_match()
        portable = export_base_game(recorded)
        before, after = recorded.action_trace[:43], recorded.action_trace[44:]
        # The original final Income on turn 16 is two Traders and one Merchant.
        with_decline = replace(recorded, action_trace=before + (("income-hold", 2, 1), 737) + after)
        self.assertEqual(export_base_game(with_decline), portable)

        # A same-turn Move Three after final Income must still belong to seat 1.
        headers, turns = portable.strip().split("\n\n")
        prefix = turns.splitlines()[:16]
        self.assertEqual(prefix[-1], "16. 1: Pt HIL-PAD.1 I2t1m")
        prefix[-1] += " B M3g[-PAD-WAR.3,+EMD-GRO.3<PAD-WAR.3]"
        restored = replay(parse(headers + "\n\n" + "\n".join(prefix) + "\n"))
        self.assertEqual(restored.game.turn_number, 17)
        self.assertIn(
            "Move3", {marker.type for marker in restored.game.players[0].used_bonus_markers}
        )

    def test_failed_htn_write_or_close_does_not_publish_and_can_retry(self):
        original = tempfile.NamedTemporaryFile
        for failure in ("write", "close"):

            @contextmanager
            def failing_file(*args, **kwargs):
                with original(*args, **kwargs) as output:
                    if failure == "write":
                        write = output.write

                        def partial_write(text):
                            write(text[:3])
                            raise OSError("injected write failure")

                        output.write = partial_write
                    yield output
                if failure == "close":
                    raise OSError("injected close failure")

            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "game.htn"
                with patch("notation.export_file.tempfile.NamedTemporaryFile", failing_file):
                    with self.assertRaisesRegex(OSError, f"injected {failure}"):
                        write_htn(path, "complete HTN")
                self.assertFalse(path.exists())
                self.assertEqual(list(path.parent.iterdir()), [])
                write_htn(path, "complete HTN")
                self.assertEqual(path.read_text(encoding="utf-8"), "complete HTN")
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_complete_actual_game_round_trips_through_existing_htn_entry_points(self):
        trace, expected = play_supported_match()
        text = export_base_game(trace)
        imported = replay(parse(text)).game
        self.assertEqual(len(trace.action_trace), 301)
        self.assertEqual(imported.turn_number, expected.turn_number)
        self.assertEqual(board_ownership(imported), board_ownership(expected))
        self.assertEqual(imported.projected_scores(), (24, 16, 36))
        self.assertEqual([player.order for player in imported.end_the_game()], [3])
        for game in (expected, imported):
            self.assertTrue(game.game_end)

        root = Path(__file__).resolve().parents[1]
        command = subprocess.run(
            [sys.executable, "-B", "tools/import_htn.py", "-"],
            input=text,
            text=True,
            capture_output=True,
            cwd=root,
            check=True,
        )
        self.assertIn("Game over. Scores: seat 1: 24, seat 2: 16, seat 3: 36", command.stdout)
        self.assertIn("Winners: [3]", command.stdout)

    def test_export_rejects_same_score_board_or_stock_divergence_on_replay(self):
        trace, _ = play_supported_match()

        def moved_piece(game):
            post = next(
                post for route in game.selected_map.routes for post in route.posts if post.owner
            )
            post.owner = game.players[1]

        def changed_stock(game):
            game.current_player.general_stock_squares += 1

        for name, diverge in (("posts", moved_piece), ("stocks", changed_stock)):

            def replay_with_divergence(record, *, after_item, **rules):
                def inject(game, item):
                    diverge(game)
                    after_item(game, item)

                return replay(record, after_item=inject, **rules)

            with (
                self.subTest(name=name),
                patch("notation.export_base.replay", side_effect=replay_with_divergence),
                self.assertRaisesRegex(HTNError, rf"turn 1.*Exported replay differs in {name}"),
            ):
                export_base_game(trace)

    def test_completed_htn_preserves_optional_and_board_source_displacement(self):
        game = create_headless_game(1, 3, 126, **LEGACY_RULES)
        rng = random.Random(126)
        trace = []
        used_board_source = False
        holding_board_piece = False
        for _ in range(400):
            if game.game_end:
                break
            legal = game.get_legal_actions()
            posts = [action for action in legal if isinstance(action, PostInteraction)]
            empty = [action for action in posts if not game.post_context(action.post_slot)[1].owner]
            choice = None
            if game.waiting_for_displaced_player:
                displaced = game.displaced_player
                if SupplyInteraction(0) in legal:
                    choice = SupplyInteraction(0)
                elif displaced.use_optional_displaced_shape:
                    piece = "m" if displaced.displaced_shape == "circle" else "t"
                    choice = next(a for a in empty if a.shape.value[0] == piece)
                elif holding_board_piece:
                    choice = empty[0]
                    holding_board_piece = False
                elif displaced.played_displaced_shape and not used_board_source:
                    for action in posts:
                        post = game.post_context(action.post_slot)[1]
                        piece = "m" if post.owner_piece_shape == "circle" else "t"
                        if post.owner is displaced.player and action.shape.value[0] == piece:
                            choice = action
                            used_board_source = holding_board_piece = True
                            break
                if choice is None:
                    if ControlInteraction(0) in legal:
                        choice = ControlInteraction(0)
                    elif empty:
                        choice = empty[0]
            if choice is None:
                supported = [
                    DEFAULT_ACTION_CODEC.encode(action)
                    for action in legal
                    if isinstance(action, (ControlInteraction, IncomeInteraction, RouteInteraction))
                    or (
                        isinstance(action, PostInteraction)
                        and game.post_context(action.post_slot)[1].owner is not game.current_player
                    )
                ]
                choice = DEFAULT_ACTION_CODEC.decode(select_progress_action(game, supported, rng))
            game.apply_structured_action(choice)
            trace.append(DEFAULT_ACTION_CODEC.encode(choice))

        self.assertTrue(game.game_end)
        record = ReplayRecord(1, 3, 126, tuple(trace), **rules_of(game))
        text = export_base_game(record)
        self.assertIn("(2: At HIL-PAD.3 Rt HIL-PAD.2)", text)
        self.assertIn("(3: Rt GOS-MAG.1 At GOS-MAG.2<BRE-MIN.2)", text)
        arrivals = []
        imported = replay(parse(text), on_post_entry=lambda *event: arrivals.append(event)).game
        # Both pieces arrive during the responding seat's turn-context, even for board fallback.
        self.assertIn((3, 2, "HIL-PAD.3", 2), arrivals)
        self.assertIn((3, 2, "HIL-PAD.2", 2), arrivals)
        self.assertIn((64, 3, "GOS-MAG.1", 3), arrivals)
        self.assertIn((64, 3, "GOS-MAG.2", 3), arrivals)
        self.assertNotIn((64, 3, "BRE-MIN.2", 3), arrivals)
        self.assertEqual(board_ownership(imported), board_ownership(game))
        self.assertEqual(tuple(p.final_score for p in imported.players), (15, 30, 12))
        self.assertEqual([p.order for p in imported.end_the_game()], [2])

    def test_east_rejects_an_unsupported_permanent_marker_instead_of_guessing(self):
        trace, _ = play_supported_match(2)
        game = create_headless_game(2, 3, trace.seed, **rules_of(trace))
        marker = next(
            route.permanent_bonus_marker
            for route in game.selected_map.routes
            if route.permanent_bonus_marker and route.permanent_bonus_marker.type == "+1Priv"
        )
        marker.type = "unknown"
        with (
            patch("notation.export_base.create_headless_game", return_value=game),
            self.assertRaisesRegex(HTNError, "Unsupported permanent marker unknown"),
        ):
            export_base_game(trace)

    def test_britannia_refuses_non_equivalent_region_permissions(self):
        trace, _ = play_supported_match(3, 5, 138)

        def diverging_replay(record, *, after_item, **rules):
            def change_permission(game, item):
                game.current_player.brown_priv_count += 1
                after_item(game, item)

            return replay(record, after_item=change_permission, **rules)

        with (
            patch("notation.export_base.replay", side_effect=diverging_replay),
            self.assertRaisesRegex(HTNError, "Exported replay differs in region permissions"),
        ):
            export_base_game(trace)

    def test_rejects_unsupported_setup_choice_and_incomplete_match(self):
        trace, _ = play_supported_match()
        with self.assertRaisesRegex(HTNError, "standard marker pool"):
            export_base_game(replace(trace, use_mission_cards=True))
        with self.assertRaisesRegex(HTNError, "complete game"):
            export_base_game(replace(trace, action_trace=trace.action_trace[:1]))
        game = create_headless_game(1, 3, 124)
        place = next(
            index
            for index in legal_action_indices(game)
            if isinstance(DEFAULT_ACTION_CODEC.decode(index), PostInteraction)
        )
        game.apply_ai_action(place)
        self.assertIn(place, legal_action_indices(game))
        with self.assertRaisesRegex(HTNError, "complete game"):
            export_base_game(replace(trace, action_trace=(place, place)))

    def test_paid_three_piece_cycle_round_trips_and_checks_intermediate_shape(self):
        from game.invariants import validate_game
        from game.structured_actions import PieceShape
        from notation.export_base import _public_outcome
        from notation.replay import _Translator
        from tests.test_htn import HEADER

        a, b, c = "GOT-QUE.1", "GOT-QUE.2", "GOT-QUE.3"
        shapes = ("square", "circle", "square")

        def prepared():
            translator = _Translator(parse(HEADER).headers, None)
            player = translator.game.current_player
            player.perform_upgrade("Book")
            for address, shape in zip((a, b, c), shapes, strict=True):
                translator.post(address).claim(player, shape)
                if shape == "square":
                    player.general_stock_squares -= 1
                else:
                    player.personal_supply_circles -= 1
            validate_game(translator.game)
            return translator

        actual, imported = prepared(), prepared()
        for address, shape in zip((a, b, c, b, c, a), shapes * 2, strict=True):
            piece = PieceShape.MERCHANT if shape == "circle" else PieceShape.TRADER
            action = PostInteraction(actual.posts[address], piece)
            self.assertIn(action, actual.game.get_legal_actions())
            actual.apply(action)
            validate_game(actual.game)
        item = _move_item((a, b, c), (b, c, a))
        self.assertEqual(item, f"M {a}<>{b} {a}<>{c}")
        imported.item(item)
        validate_game(imported.game)
        self.assertEqual(_public_outcome(actual.game), _public_outcome(imported.game))
        self.assertEqual(
            [actual.post(address).owner_piece_shape for address in (a, b, c)],
            ["square", "square", "circle"],
        )
        invalid = prepared()
        invalid.post(a).required_shape = "square"
        with self.assertRaisesRegex(HTNError, "Incompatible destination"):
            invalid.item(item)

    def test_move_steps_order_vacated_posts_and_use_existing_swap_syntax(self):
        self.assertEqual(_move_item(("A", "B"), ("B", "C")), "M B>C A>B")
        self.assertEqual(_move_item(("A", "B"), ("B", "A")), "M A<>B")
        with self.assertRaisesRegex(HTNError, "returning a piece"):
            _move_item(("A",), ("A",))
        self.assertEqual(_move_item(("A", "B"), ("A", "C"), omit_paid_returns=True), "M B>C")
        self.assertEqual(
            _move_item(("A", "B", "C"), ("B", "A", "C"), omit_paid_returns=True),
            "M A<>B",
        )
        self.assertEqual(
            _move_item(("A", "B"), ("A", "C"), interleaved=True, omit_paid_returns=True),
            "M B>C",
        )
        # The normalization is for paid Move only, not the free marker call.
        with self.assertRaisesRegex(HTNError, "returning a piece"):
            _move_item(("A", "B"), ("A", "C"))
        with self.assertRaisesRegex(HTNError, "every piece returned"):
            _move_item(("A", "B"), ("A", "B"), omit_paid_returns=True)
        with self.assertRaisesRegex(HTNError, "pickup and destination posts overlap"):
            _move_item(("A", "B", "C"), ("C", "B", "D"), interleaved=True, omit_paid_returns=True)

    def test_completed_east_cli_writes_verified_htn(self):
        record, game = play_supported_match(2)
        scores = tuple(player.final_score for player in game.players)
        result = GameRunResult(
            map_num=record.map_num,
            num_players=record.num_players,
            seed=record.seed,
            action_count=len(record.action_trace),
            terminal_reason="game_end",
            final_scores=scores,
            action_trace=record.action_trace,
            **rules_of(record),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "east.htn"
            argv = ["run_headless_game.py", "--map", "2", "--export-htn", str(path)]
            with (
                patch.object(sys, "argv", argv),
                patch("run_headless_game.run_game", return_value=result) as runner,
            ):
                main()
            self.assertEqual(runner.call_args.kwargs["map_num"], 2)
            text = path.read_text(encoding="utf-8")
        parsed = parse(text)
        self.assertEqual(parsed.headers["Board"], "HT-EAST")
        self.assertIn(" +DP", text)
        previous, first, steps = {}, {}, []
        item_number = 0

        def observe(current, item):
            nonlocal item_number
            item_number += 1
            _observe_upgrade_steps(current, item, item_number, 1, previous, first, steps)

        verified = replay(parsed, after_item=observe)
        imported = verified.game
        self.assertTrue(imported.game_end)
        facts = _completed_facts(parsed, verified, upgrade_steps=steps)
        self.assertIsNotNone(facts.upgrade_steps)
        by_turn = {
            (seat, turn, ability, step) for seat, turn, _, ability, step in facts.upgrade_steps
        }
        self.assertIn((1, 19, "Keys", 1), by_turn)
        self.assertIn((1, 34, "Keys", 2), by_turn)
        self.assertIn((1, 109, "Privilege", 1), by_turn)
        self.assertEqual(board_ownership(imported), board_ownership(game))
        self.assertEqual(tuple(player.final_score for player in imported.players), scores)
        self.assertEqual([player.order for player in imported.end_the_game()], [2])

    def test_completed_base_cli_exports_actual_ordinary_move(self):
        picked_and_placed = []
        actual = []

        def choose(game, legal, rng):
            phase = game.turn_phase
            for index in legal:
                action = DEFAULT_ACTION_CODEC.decode(index)
                if not isinstance(action, PostInteraction) or action.shape.value != "trader":
                    continue
                slot = action.post_slot
                owner = game.post_context(slot)[1].owner
                if (
                    not picked_and_placed
                    and phase == TurnPhase.ACTIONS
                    and owner is game.current_player
                ) or (
                    len(picked_and_placed) == 1
                    and phase == TurnPhase.MOVE_PIECES
                    and owner is None
                    and slot != picked_and_placed[0]
                ):
                    picked_and_placed.append(slot)
                    return index
            return select_progress_action(game, legal, rng)

        def play(**kwargs):
            result = run_game(**kwargs, **LEGACY_RULES)
            actual.append(result.replay_record().replay())
            return result

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "move.htn"
            argv = [
                "run_headless_game.py",
                "--map",
                "1",
                "--seed",
                "128",
                "--export-htn",
                str(path),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("game.game_runner.select_progress_action", side_effect=choose),
                patch("run_headless_game.run_game", side_effect=play),
            ):
                main()
            self.assertEqual(len(picked_and_placed), 2)
            text = path.read_text(encoding="utf-8")
            self.assertRegex(text, r" M [A-Z]{3}-[A-Z]{3}\.\d+>[A-Z]{3}-[A-Z]{3}\.\d+")
            imported = replay(parse(text)).game
            self.assertEqual(board_ownership(imported), board_ownership(actual[0]))
            self.assertEqual(imported.projected_scores(), actual[0].projected_scores())
            review = subprocess.run(
                [sys.executable, "-B", "tools/import_htn.py", str(path)],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Game over. Scores: seat 1: 6, seat 2: 11, seat 3: 22", review.stdout)

    def test_completed_base_exports_develop_ability_markers(self):
        record = base_seed_129_develop_record()

        text = export_base_game(record)
        self.assertIn(" B DVs[B]", text)
        self.assertIn(" B DVs[L]", text)
        result = replay(parse(text))
        self.assertTrue(result.game.game_end)
        self.assertEqual(tuple(player.final_score for player in result.game.players), (3, 16, 13))

    def test_completed_base_cli_exports_both_action_grants(self):
        grant_indices = {
            DEFAULT_ACTION_CODEC.encode(BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE[kind]))
            for kind in ("3Actions", "4Actions")
        }

        def choose(game, legal, rng):
            for index in legal:
                if index in grant_indices:
                    return index
            return select_progress_action(game, legal, rng)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grants.htn"
            argv = [
                "run_headless_game.py",
                "--map",
                "1",
                "--seed",
                "125",
                "--export-htn",
                str(path),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("game.game_runner.select_progress_action", side_effect=choose),
                patch("run_headless_game.run_game", side_effect=partial(run_game, **LEGACY_RULES)),
            ):
                main()
            text = path.read_text(encoding="utf-8")
            self.assertIn(" B A3s", text)
            self.assertIn(" B A4s", text)
            review = subprocess.run(
                [sys.executable, "-B", "tools/import_htn.py", str(path)],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Game over. Scores: seat 1: 9, seat 2: 20, seat 3: 3", review.stdout)

    def test_modern_base_cli_exports_a_verified_complete_game(self):
        result = run_game(1, 3, 124)
        record = result.replay_record()
        self.assertTrue(record.explicit_bonus_end_turn)
        self.assertEqual(rules_of(record), rules_of(result))
        self.assertIn(DEFAULT_ACTION_CODEC.encode(ControlInteraction(1)), record.action_trace)
        expected = record.replay()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "modern.htn"
            command = [
                sys.executable,
                "-B",
                "run_headless_game.py",
                "--map",
                "1",
                "--seed",
                "124",
                "--export-htn",
                str(output),
            ]
            exported = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[1],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(exported.returncode, 0, exported.stderr)
            self.assertIn("Terminal reason: game_end", exported.stdout)
            actual = replay(parse(output.read_text(encoding="utf-8"))).game
            self.assertTrue(actual.game_end)
            self.assertEqual(board_ownership(actual), board_ownership(expected))
            self.assertEqual(tuple(p.final_score for p in actual.players), result.final_scores)
            self.assertEqual(
                tuple(p.order for p in actual.end_the_game()),
                tuple(p.order for p in expected.end_the_game()),
            )

    def test_completed_base_cli_exports_displacement_and_protects_mission_privacy(self):
        root = Path(__file__).resolve().parents[1]
        trace = base_seed_124_record()
        expected = trace.replay()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.htn"
            command = [
                sys.executable,
                "-B",
                "-c",
                "from functools import partial; import run_headless_game as cli; "
                "cli.run_game = partial(cli.run_game, explicit_bonus_end_turn=False, "
                "britannia_rules_version=0); cli.main()",
                "--map",
                "1",
                "--export-htn",
                str(path),
            ]

            def run(*options):
                return subprocess.run(
                    command + list(options), text=True, capture_output=True, cwd=root, check=False
                )

            missions = run("--mission-cards")
            self.assertNotEqual(missions.returncode, 0)
            self.assertIn("Mission Cards", missions.stderr)
            self.assertFalse(path.exists())

            exported = run()
            self.assertEqual(exported.returncode, 0, exported.stderr)
            text = path.read_text(encoding="utf-8")
            self.assertIn(" D", text)
            self.assertRegex(text, r"\([1-3]: R[tm]")
            self.assertNotIn("[Missions", text)
            actual = replay(parse(text)).game
            self.assertEqual(board_ownership(actual), board_ownership(expected))
            self.assertEqual(actual.projected_scores(), (22, 9, 3))
            self.assertEqual([player.order for player in actual.end_the_game()], [1])

            review_result = subprocess.run(
                [sys.executable, "-B", "tools/import_htn.py", str(path)],
                text=True,
                capture_output=True,
                cwd=root,
                check=True,
            )
            self.assertIn(
                "Game over. Scores: seat 1: 22, seat 2: 9, seat 3: 3", review_result.stdout
            )
            refused = run()
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("refused to overwrite", refused.stderr)
            self.assertEqual(path.read_text(encoding="utf-8"), text)
