"""Pinned public promo replay parity, without hidden draws or training."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import unittest

from notation.htn import HTNError, PROMO_PROFILE, parse
from notation.replay import replay
from tools.import_htn import main

FIXTURES = Path(__file__).parent / "fixtures" / "promo-9993af87"


def source(name):
    return (FIXTURES / (name + ".htn")).read_text(encoding="utf-8")


def snapshot(g):
    def owner(player):
        return player.order if player else None

    def marker_types(markers):
        return sorted(marker.type for marker in markers)

    players = [
        (
            p.personal_supply_squares,
            p.personal_supply_circles,
            p.general_stock_squares,
            p.general_stock_circles,
            p.actions_remaining,
            p.score,
            marker_types(p.bonus_markers),
            marker_types(p.used_bonus_markers),
        )
        for p in g.players
    ]
    routes = [
        (
            r.bonus_marker.type if r.bonus_marker else None,
            tuple(map(owner, r.tribute_owners)),
            tuple(map(owner, r.block_marker_owners)),
            tuple((owner(p.owner), p.owner_piece_shape) for p in r.posts),
        )
        for r in g.selected_map.routes
    ]
    offices = [
        tuple((owner(o.controller), o.owner_piece_shape) for o in c.offices)
        for c in g.selected_map.cities
    ]
    return (
        g.turn_number,
        g.active_player,
        g.turn_phase,
        g.game_end,
        players,
        routes,
        offices,
        sorted(g.selected_map.bonus_marker_pool),
        g.pending_bonus_markers.copy(),
        tuple(map(owner, g.pending_tribute_income_owners)),
        set(g.get_legal_actions()),
    )


class TestPromoProfile(unittest.TestCase):
    def test_live_paths_match_at_each_recorded_item(self):
        full = parse(source("promo-mixed"), profile=PROMO_PROFILE)
        resume = parse(source("promo-resume"), profile=PROMO_PROFILE)
        self.assertEqual(
            snapshot(replay(full, through_turn=12).game),
            snapshot(replay(resume, through_turn=12).game),
        )
        expected, actual = [], []
        end = replay(
            full,
            after_item=lambda game, item: expected.append(snapshot(game))
            if item.turn >= 13
            else None,
        ).game
        continuation = replay(
            resume, after_item=lambda game, item: actual.append(snapshot(game))
        ).game
        self.assertEqual(len(actual), 18)
        self.assertEqual(actual, expected)
        self.assertEqual(snapshot(continuation), snapshot(end))
        self.assertEqual(end.turn_number, 20)
        self.assertFalse(end.game_end)

    def test_cli_explicit_only(self):
        for name in ("promo-mixed", "promo-resume"):
            path = str(FIXTURES / (name + ".htn"))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main([path])
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(main([path, "--experimental-profile", PROMO_PROFILE]), 0)
            self.assertIn("Turn 20, active seat 2", out.getvalue())

    def test_omitted_draw_and_bad_block_payment_fail_closed(self):
        data = source("promo-resume")
        for changed, error in (
            (data.replace(">HAM =A4", ">HAM"), "Replacement draw missing"),
            (data.replace(" [BP=m]", ""), "Missing or unexpected recorded Block"),
            (data.replace("[BP=m]", "[BP=mm]"), "Missing or unexpected recorded Block"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(HTNError, error):
                replay(parse(changed, profile=PROMO_PROFILE))

    def test_uncertain_positions_and_old_block_syntax_fail_closed(self):
        data = source("promo-resume")
        for old, new in (
            ("a0+0p0w0s0 - -", "a0+0p0w0s0 D3:HAM-LUB:t:u:1 -"),
            ("1:2t1m", "1:20t1m"),
            ("HAM-LUB=BL2", "DOR-DUI=BL2,DOR-DUI=BL2"),
            ("A41,AP2", "A41,??1,AP2"),
            ("[BP=m]", "-m"),
        ):
            with self.subTest(new=new), self.assertRaises(HTNError):
                replay(parse(data.replace(old, new), profile=PROMO_PROFILE))

    def test_rejects_gold_on_nonstarting_route_and_extra_promo_rule(self):
        position = source("promo-resume")
        misplaced_gold = position.replace("1=EXg;", "1=EXs;").replace("DOR-DUI=EXs", "DOR-DUI=EXg")
        with self.assertRaisesRegex(HTNError, "Gold marker must be on a starting"):
            replay(parse(misplaced_gold, profile=PROMO_PROFILE))

        for name in ("promo-mixed", "promo-resume"):
            data = source(name).replace(
                '[Ruleset "HTBB-1"]', '[Ruleset "HTBB-1"]\n[PromoRule "invented"]'
            )
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(HTNError, "Unsupported promo header"),
            ):
                replay(parse(data, profile=PROMO_PROFILE))

        start_seat = position.replace('[Position "', '[StartSeat "1"]\n[Position "')
        with self.assertRaisesRegex(HTNError, "Position already supplies"):
            replay(parse(start_seat, profile=PROMO_PROFILE))

        ordinary_tag = position.replace('[Position "', '[Comment "ignored"]\n[Position "')
        self.assertEqual(replay(parse(ordinary_tag, profile=PROMO_PROFILE)).game.turn_number, 20)

    def test_spent_deployments_cannot_be_stored_in_a_hand(self):
        position = source("promo-resume")
        for original, changed, effect in (
            ("1=EXg;", "1=EXg,TRs*;", ",HAM-LUB=TR1"),
            ("2=M3g;", "2=M3g,BLs*;", ",HAM-LUB=BL2"),
        ):
            data = position.replace(original, changed).replace(effect, "")
            with self.subTest(effect=effect), self.assertRaisesRegex(HTNError, "belong on a route"):
                replay(parse(data, profile=PROMO_PROFILE))

    def test_recorded_payment_changes_stock_shape(self):
        record = parse(source("promo-resume"), profile=PROMO_PROFILE)
        merchant = replay(record, through_turn=13).game.players[0]
        trader_record = parse(
            source("promo-resume").replace("[BP=m]", "[BP=t]"), profile=PROMO_PROFILE
        )
        trader = replay(trader_record, through_turn=13).game.players[0]
        self.assertEqual((merchant.general_stock_squares, merchant.general_stock_circles), (5, 1))
        self.assertEqual((trader.general_stock_squares, trader.general_stock_circles), (6, 0))
