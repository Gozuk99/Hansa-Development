import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from ai.ai_model import HansaNN
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_validation import state_fingerprint
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE, city_pair_catalogue
from game.game_runner import create_headless_game
from game.structured_actions import (
    BonusMarkerInteraction,
    CityInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from map_data.map_attributes import BonusMarker
from notation.htn import HTNError, parse
from notation.replay import replay
from notation.review import choice_label, ranked_action_values, suggestions
from notation.setup import board_addresses
from tools.import_htn import main


HEADER = """[Spec "0.1.0-draft"]
[Board "HT-BASE-3"]
[BoardVersion "1"]
[Players "3"]
[Modules "-"]
[StartSeat "3"]
[Markers "BRE-OSN=EXg GOS-HIL=M3g LUN-PER=APg"]

"""
ROUND = "\n2. 1: I1t\n3. 2: I1t\n4. 3: "


def post(game, address):
    return game.post_context(board_addresses(game)[1][address])[1]


class HTNTests(unittest.TestCase):
    def test_cli_replays_stdin_without_a_model_or_evaluation_record(self):
        text = HEADER + "1. 3: Pt GOT-QUE.1"
        output = io.StringIO()
        with (
            patch("sys.stdin", io.TextIOWrapper(io.BytesIO(text.encode()))),
            redirect_stdout(output),
        ):
            self.assertEqual(main(["-"]), 0)
        self.assertIn("Turn 1, active seat 3, actions, 1 action left for seat 3", output.getvalue())

    def test_board_only_refuses_ranking_and_non_mission_games(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(["-", "--board-only", "--top", "2"])
        self.assertEqual(error.exception.code, 2)

        errors = io.StringIO()
        with (
            patch("sys.stdin", io.TextIOWrapper(io.BytesIO(HEADER.encode()))),
            redirect_stderr(errors),
            self.assertRaises(SystemExit) as error,
        ):
            main(["-", "--board-only"])
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Mission Cards enabled", errors.getvalue())

    def test_review_uses_record_seats_and_post_numbers(self):
        result = replay(parse(HEADER + "1. 3: Pt GOT-QUE.1 Pt GOT-QUE.2\n2. 1:"))
        _, posts = board_addresses(result.game)
        action = PostInteraction(posts["GOT-QUE.1"], PieceShape.TRADER)
        label = choice_label(result, DEFAULT_ACTION_CODEC.encode(action))
        self.assertEqual(label, "Displace seat 3 with trader GOT-QUE.1")

    def test_review_claim_distinguishes_no_reward_and_marker(self):
        result = replay(parse(HEADER + "1. 3: Pt BRE-OSN.1 Pt BRE-OSN.2" + ROUND + "Pt BRE-OSN.3"))
        routes, _ = board_addresses(result.game)
        action = RouteInteraction(routes["BRE-OSN"], 0)
        label = choice_label(result, DEFAULT_ACTION_CODEC.encode(action))
        self.assertTrue(label.startswith("BRE-OSN: Claim "))
        self.assertIn("no optional reward; take SwapOffice", label)

    def test_restricted_post_addresses(self):
        for board, markers, route, restricted in (
            ("HT-EAST", "ALL-BRN=M3g BRA-TAN=EXg KUL-STT=APg", "MAL-VIS", (2,)),
            ("HT-BRIT-45", "COV-NOT=APg LAN-RIC=EXg SAL-SOU=M3g", "CAR-CHE", (2, 3)),
        ):
            with self.subTest(board=board):
                header = HEADER.replace("HT-BASE-3", board).replace('Players "3"', 'Players "4"')
                header = header.replace("BRE-OSN=EXg GOS-HIL=M3g LUN-PER=APg", markers)
                game = replay(parse(header)).game
                self.assertIsNone(post(game, route + ".1").required_shape)
                for number in restricted:
                    self.assertEqual(post(game, f"{route}.{number}").required_shape, "circle")
                with self.assertRaisesRegex(HTNError, "Engine rejects"):
                    replay(parse(header + f"1. 3: Pt {route}.2"))

    def test_different_displacement_payment_is_not_silently_substituted(self):
        with self.assertRaisesRegex(HTNError, "payment differs"):
            replay(parse(HEADER + "1. 3: Pt GOT-QUE.1\n2. 1: Dt GOT-QUE.1 -m"))

    def test_prefix_does_not_consult_future_draw(self):
        text = HEADER + "1. 3: Pt BRE-OSN.1 Pt BRE-OSN.2" + ROUND + "Pt BRE-OSN.3 C BRE-OSN"
        games = [replay(parse(text + draw), through_turn=3).game for draw in (" =A3", " =DV")]
        self.assertEqual(state_fingerprint(games[0]), state_fingerprint(games[1]))
        self.assertEqual(
            games[0].selected_map.bonus_marker_pool, games[1].selected_map.bonus_marker_pool
        )

    def test_live_prefix_does_not_end_the_turn(self):
        record = parse("\ufeff" + HEADER + "1. 3: {comment} Pt GOT-QUE.1! ; note\n2. 1: I1t")
        result = replay(record, through_turn=1)
        self.assertEqual(result.seat(result.game.active_player), 3)
        self.assertEqual(result.game.current_player.actions_remaining, 1)
        self.assertEqual(replay(record).game.turn_number, 2)

    def test_unknown_and_promo_inputs_rejected(self):
        for text in (
            HEADER.replace('[BoardVersion "1"]', ""),
            HEADER.replace('Modules "-"', 'Modules "Promo"'),
            HEADER.replace("APg", "TRg"),
            HEADER + "1. 3: B TRs",
            HEADER + "1. 3: Pt BAD-XYZ.1",
            HEADER + "1. 1: I1t",
        ):
            with self.subTest(text=text), self.assertRaises(HTNError):
                replay(parse(text))

    def test_silver_pool_is_rejected_instead_of_using_default_inventory(self):
        record = parse(HEADER + '[SilverPool "TR1"]\n')
        with self.assertRaisesRegex(HTNError, "SilverPool"):
            replay(record)

    def test_corpus_continues_after_missions_on_incompatible_map(self):
        invalid = (
            HEADER.replace("HT-BASE-3", "HT-EAST")
            .replace('Players "3"', 'Players "4"')
            .replace('Modules "-"', 'Modules "MC"')
            .replace("BRE-OSN=EXg GOS-HIL=M3g LUN-PER=APg", "ALL-BRN=M3g BRA-TAN=EXg KUL-STT=APg")
            + '[Missions "1=M1 2=M2 3=M3 4=M4"]\n'
        )
        with self.assertRaisesRegex(HTNError, "Mission Cards.*Base"):
            replay(parse(invalid))
        output = io.StringIO()
        with TemporaryDirectory() as folder, redirect_stdout(output):
            (Path(folder) / "a-invalid.htn").write_text(invalid, encoding="utf-8")
            (Path(folder) / "b-valid.htn").write_text(HEADER, encoding="utf-8")
            self.assertEqual(main([folder]), 1)
        self.assertIn("a-invalid.htn: Mission Cards", output.getvalue())
        self.assertIn("b-valid.htn in progress", output.getvalue())
        self.assertIn("1 blocked", output.getvalue())

    def test_parse_reports_invalid_quoted_value_at_source(self):
        with self.assertRaisesRegex(HTNError, r"line 9:13: Invalid Event header value"):
            parse(HEADER + '[Event "here\tthere"]\n')

    def test_parse_reports_oversized_turn_at_source(self):
        with self.assertRaisesRegex(HTNError, r"line 9:1: Invalid turn number"):
            parse(HEADER + "9" * 5000 + ". 3: I1t\n")

    def test_missing_missions_never_guessed(self):
        record = parse(
            HEADER.replace('Modules "-"', 'Modules "MC"') + '[Missions "1=M1 2=M2 3=M3"]'
        )
        with self.assertRaisesRegex(HTNError, "--missions"):
            replay(record)
        with self.assertRaisesRegex(HTNError, "three city"):
            replay(record, missions={"M1": None})
        mapping = {
            "M1": ["Dortmund", "Minden", "Luneburg"],
            "M2": ["Minden", "Perleberg", "Goslar"],
            "M3": ["Arnheim", "Perleberg", "Hannover"],
        }
        game = replay(record, missions=mapping).game
        self.assertEqual(game.players[0].mission_card, mapping["M3"])

    def test_swap_and_chained_move(self):
        game = replay(
            parse(HEADER + "1. 3: Pt GOT-QUE.1 Pm GOT-QUE.2" + ROUND + "M GOT-QUE.1<>GOT-QUE.2")
        ).game
        self.assertEqual(post(game, "GOT-QUE.1").owner_piece_shape, "circle")
        self.assertEqual(post(game, "GOT-QUE.2").owner_piece_shape, "square")
        game = replay(
            parse(HEADER + "1. 3: Pt GOT-QUE.1 M GOT-QUE.1>GOT-QUE.2 GOT-QUE.2>HAM-LUB.1")
        ).game
        self.assertIsNone(post(game, "GOT-QUE.2").owner)
        self.assertIs(post(game, "HAM-LUB.1").owner, game.players[0])

    def test_move_then_claim(self):
        game = replay(
            parse(
                HEADER
                + "1. 3: Pt GOT-QUE.1 Pt GOT-QUE.2"
                + ROUND
                + "M GOT-QUE.1>KAM-OSN.1 GOT-QUE.2>KAM-OSN.2 C KAM-OSN >OSN"
            )
        ).game
        city = next(c for c in game.selected_map.cities if c.name == "Osnabruck")
        self.assertIs(city.offices[0].controller, game.players[0])
        self.assertIsNone(post(game, "KAM-OSN.2").owner)

    def test_draw_and_replace(self):
        text = HEADER + "1. 3: Pt BRE-OSN.1 Pt BRE-OSN.2" + ROUND + "Pt BRE-OSN.3 C BRE-OSN"
        with self.assertRaisesRegex(HTNError, "Replacement draw"):
            replay(parse(text))
        game = replay(parse(text + " =A3 *GOT-QUE")).game
        self.assertEqual(game.players[0].bonus_markers[0].type, "SwapOffice")
        route = game.selected_map.routes[board_addresses(game)[0]["GOT-QUE"]]
        self.assertEqual(route.bonus_marker.type, "3Actions")

    def test_recorded_replacement_can_end_turn_with_an_action_left(self):
        text = (
            HEADER + "1. 3: Pt BRE-OSN.1 Pt BRE-OSN.2\n"
            "2. 1: I1t\n"
            "3. 2: I1t\n"
            "4. 3: Pt BRE-OSN.3\n"
            "5. 1: I1t\n"
            "6. 2: I1t\n"
            "7. 3: C BRE-OSN =A3"
        )
        prefix = replay(parse(text)).game
        self.assertEqual(prefix.turn_number, 7)
        self.assertEqual(prefix.current_player.actions_remaining, 1)
        self.assertEqual(prefix.replace_bonus_marker, 1)

        for next_turn, actions_left in (("", 2), ("\n8. 1: I1t", 1)):
            with self.subTest(next_turn=next_turn):
                game = replay(parse(text + " *GOT-QUE" + next_turn)).game
                self.assertEqual(game.turn_number, 8)
                self.assertEqual(game.current_player.actions_remaining, actions_left)
                self.assertEqual(game.replace_bonus_marker, 0)
                route = game.selected_map.routes[board_addresses(game)[0]["GOT-QUE"]]
                self.assertEqual(route.bonus_marker.type, "3Actions")

    def test_displacement_and_read_only_suggestions(self):
        text = HEADER + "1. 3: Pt GOT-QUE.1 Pt GOT-QUE.2\n2. 1: Pt GOT-QUE.3 Dt GOT-QUE.1 -t"
        result = replay(parse(text))
        self.assertEqual(result.seat(result.game.active_player), 3)
        before = state_fingerprint(result.game)
        ranked = suggestions(result.game, HansaNN(model_file=None), 3)
        self.assertEqual(len(ranked), 3)
        for group, _ in ranked:
            self.assertTrue(choice_label(result, group[0]))
        self.assertEqual(before, state_fingerprint(result.game))
        with self.assertRaisesRegex(HTNError, "Wrong responding seat"):
            replay(parse(text + " (2: Rt GOS-QUE.1 At GOS-QUE.2)"))
        game = replay(parse(text + " (3: Rt GOS-QUE.1 At GOS-QUE.2)")).game
        self.assertIs(post(game, "GOS-QUE.2").owner, game.players[0])
        self.assertFalse(game.waiting_for_displaced_player)

    def test_swap_suggestions_use_policy_but_leave_raw_ranking_and_replay_legality(self):
        import torch

        game = create_headless_game(1, 3, seed=124)
        actor, rival = game.players[:2]
        leftward, rightward = [
            city
            for city in game.selected_map.cities
            if [office.shape for office in city.offices[:2]] == ["square", "square"]
        ][:2]
        for city, owners in ((leftward, (rival, actor)), (rightward, (actor, rival))):
            for office, player in zip(city.offices[:2], owners, strict=True):
                office.controller = player
                office.owner_piece_shape = "square"
                player.personal_supply_squares -= 1
        game.selected_map.bonus_marker_pool.remove("SwapOffice")
        actor.bonus_markers.append(BonusMarker("SwapOffice", actor))
        game.apply_structured_action(
            BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["SwapOffice"])
        )
        catalogue = city_pair_catalogue(game.selected_map.cities)
        bad, good = (
            DEFAULT_ACTION_CODEC.encode(CityInteraction(catalogue.index((city, (0, 1)))))
            for city in (leftward, rightward)
        )

        class FixedScores:
            def forward_q(self, _features):
                scores = torch.zeros((1, len(game.ai_action_mask())))
                scores[0, bad] = 100
                return scores

        before = state_fingerprint(game)
        model = FixedScores()
        raw, _ = ranked_action_values(game, model)
        self.assertEqual(raw[0], ((bad,), 100))
        self.assertEqual(suggestions(game, model, 3), [((good,), 0)])
        self.assertEqual(state_fingerprint(game), before)
        self.assertTrue(game.ai_action_mask()[bad])
        game.apply_ai_action(bad)
        self.assertIs(leftward.offices[0].controller, actor)

    def test_illegal_action_stops_at_source_location(self):
        record = parse(HEADER + "1. 3: Pt GOT-QUE.1\n2. 1: Pt GOT-QUE.1")
        with self.assertRaisesRegex(HTNError, r"turn 2, seat 1, line 10:7 \(Pt GOT-QUE.1\)"):
            replay(record)
        self.assertEqual(replay(record, through_turn=0).game.turn_number, 1)
