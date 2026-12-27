"""Opening placement audit regressions using the real Hansa map and replay engine."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_runner import create_headless_game, legal_action_indices
from game.game_actions import get_adjacent_routes
from game.persistence import save_game
from game.invariants import validate_game
from game.structured_actions import PieceShape, PostInteraction
from game.turn_state import TurnPhase
from map_data.constants import DARK_GREEN
from tests.test_evaluation_progress import _record
from tests.test_htn_export_base import play_supported_match
from tests.htn_fixtures import rules_of
from training.evaluation_records import save_evaluation_record
from tools.review_placement_benefits import (
    PlacementAudit,
    main,
    merchant_capacity,
    route_reasons,
    summarize,
)


class PlacementBenefitsTests(unittest.TestCase):
    def make_game(self, map_num=1, seats=5):
        with redirect_stdout(StringIO()):
            return create_headless_game(map_num, seats, seed=124)

    def test_all_maps_and_seats(self):
        for map_num in (1, 2, 3):
            for seats in (3, 4, 5):
                game = self.make_game(map_num, seats)
                for route in game.selected_map.routes:
                    self.assertIsInstance(route_reasons(game, route, game.current_player), list)

    def test_actual_multi_merchant_routes_all_nine_cells(self):
        for map_num in (1, 2, 3):
            for seats in (3, 4, 5):
                with self.subTest(map_num=map_num, seats=seats):
                    game = self.make_game(map_num, seats)
                    actor = game.current_player
                    double = []
                    for route in game.selected_map.routes:
                        info = merchant_capacity(game, route, actor)
                        if sum(p.required_shape == "circle" for p in route.posts) < 2:
                            self.assertIsNone(info)
                            continue
                        double.append(frozenset(c.name for c in route.cities))
                        self.assertEqual(info["required_merchants"], 2)
                        self.assertTrue(info["actor_short"])
                        self.assertTrue(info["all_seats_short"])
                        self.assertEqual(
                            [r["currently_reusable"] for r in info["by_seat"]], [1] * seats
                        )
                        self.assertTrue(
                            all(r["book_unlock_could_supply_enough"] for r in info["by_seat"])
                        )
                    expected = 0 if map_num == 1 else 2 if map_num == 2 else 3 if seats == 3 else 4
                    self.assertEqual(len(double), expected)
                    if map_num == 3:
                        self.assertEqual(frozenset(("Carlisle", "Chester")) in double, seats > 3)

    def test_stock_board_and_later_seat_upgrade_count_once(self):
        game = self.make_game(2, 5)
        actor, later = game.current_player, game.players[-1]
        route = next(r for r in game.selected_map.routes if r.required_circles == 2)
        later.perform_upgrade("Book")
        info = merchant_capacity(game, route, actor)
        self.assertTrue(info["actor_short"])
        self.assertFalse(info["all_seats_short"])
        self.assertEqual(info["by_seat"][-1]["currently_reusable"], 2)
        self.assertTrue(info["by_seat"][1]["currently_short"])
        actor.perform_upgrade("Book")
        actor.personal_supply_circles -= 1
        actor.general_stock_circles += 1
        info = merchant_capacity(game, route, actor)
        self.assertFalse(info["actor_short"])
        self.assertEqual(info["by_seat"][0]["general_stock"], 1)
        actor.personal_supply_circles -= 1
        route.posts[0].claim(actor, "circle")
        validate_game(game)
        info = merchant_capacity(game, route, actor)
        self.assertFalse(info["actor_short"])
        self.assertEqual(info["by_seat"][0]["currently_reusable"], 2)
        self.assertEqual(info["by_seat"][0]["route_posts"], 1)
        # A claimed route's pending pieces are already counted in general stock.
        game.pending_route_piece_choices = [("circle", actor, None)]
        self.assertEqual(
            merchant_capacity(game, route, actor)["by_seat"][0]["currently_reusable"], 2
        )

    def test_locked_and_spent_merchants_are_not_reusable(self):
        game = self.make_game(2, 3)
        actor = game.current_player
        route = next(r for r in game.selected_map.routes if r.required_circles == 2)
        actor.perform_upgrade("Book")
        office = next(o for c in game.selected_map.cities for o in c.offices if o.shape == "circle")
        actor.personal_supply_circles -= 1
        office.controller = actor
        office.owner_piece_shape = "circle"
        validate_game(game)
        row = merchant_capacity(game, route, actor)["by_seat"][0]
        self.assertEqual(row["currently_reusable"], 1)
        self.assertEqual(row["locked_book"], 2)
        self.assertTrue(row["currently_short"])
        self.assertTrue(row["book_unlock_could_supply_enough"])
        actor.personal_supply_circles -= 1
        self.assertTrue(game.selected_map.specialprestigepoints.claim_prestige(actor, 7))
        validate_game(game)
        self.assertEqual(
            merchant_capacity(game, route, actor)["by_seat"][0]["currently_reusable"], 0
        )

    def test_book_max_with_merchants_committed_cannot_unlock_more(self):
        game = self.make_game(2, 3)
        actor = game.current_player
        route = next(r for r in game.selected_map.routes if r.required_circles == 2)
        while actor.book != 5:
            actor.perform_upgrade("Book")
        # Two merchants are committed to city offices and one to prestige.
        offices = [o for c in game.selected_map.cities for o in c.offices if o.shape == "circle"]
        for office in offices[:2]:
            actor.personal_supply_circles -= 1
            office.controller = actor
            office.owner_piece_shape = "circle"
        actor.personal_supply_circles -= 1
        self.assertTrue(game.selected_map.specialprestigepoints.claim_prestige(actor, 7))
        validate_game(game)
        row = merchant_capacity(game, route, actor)["by_seat"][0]
        self.assertEqual(row["currently_reusable"], 1)
        self.assertEqual(row["locked_book"], 0)
        self.assertTrue(row["currently_short"])
        self.assertFalse(row["book_unlock_could_supply_enough"])

    def test_actual_round_four_place_and_move_to_double_merchant_route(self):
        for map_num, seats in ((2, 3), (2, 5), (3, 3), (3, 4), (3, 5)):
            for kind in ("place", "move"):
                with self.subTest(map_num=map_num, seats=seats, kind=kind):
                    game = self.make_game(map_num, seats)
                    game.round_number = 4
                    actor = game.current_player
                    route = next(
                        r
                        for r in game.selected_map.routes
                        if r.required_circles == 2 and r.region is None
                    )
                    catalogue = [(r, p) for r in game.selected_map.routes for p in r.posts]
                    target = DEFAULT_ACTION_CODEC.encode(
                        PostInteraction(
                            catalogue.index((route, route.posts[0])), PieceShape.MERCHANT
                        )
                    )
                    audit = PlacementAudit(game)
                    if kind == "move":
                        origin = next(
                            r
                            for r in game.selected_map.routes
                            if r is not route and r.region is None and not r.required_circles
                        )
                        source = DEFAULT_ACTION_CODEC.encode(
                            PostInteraction(
                                catalogue.index((origin, origin.posts[0])), PieceShape.MERCHANT
                            )
                        )
                        self.assertIn(source, legal_action_indices(game))
                        game.apply_ai_action(source)
                        self.assertIn(source, legal_action_indices(game))
                        audit.before(1, source)
                        game.apply_ai_action(source)
                        self.assertEqual(game.turn_phase, TurnPhase.MOVE_PIECES)
                        self.assertEqual(
                            merchant_capacity(game, route, actor)["by_seat"][0][
                                "currently_reusable"
                            ],
                            1,
                        )
                    self.assertIn(target, legal_action_indices(game))
                    audit.before(2, target)
                    game.apply_ai_action(target)
                    result = audit.finish(censored=True)
                    event = result["events"][-1]
                    self.assertEqual(event["kind"], kind)
                    self.assertEqual(event["round"], 4)
                    self.assertTrue(
                        event["destinations"][0]["merchant_capacity"]["all_seats_short"]
                    )
                    self.assertEqual(event["status"], "benefit_or_uncertainty")
                    self.assertEqual(result["multi_merchant_destinations_actor_short"], 1)
                    self.assertEqual(result["multi_merchant_destinations_all_seats_short"], 1)
                    self.assertEqual(
                        event["destinations"][0]["merchant_capacity"]["by_seat"][0][
                            "currently_reusable"
                        ],
                        1,
                    )
                    audit._event(actor, 5, 3, kind, [game.selected_map.routes.index(route)])
                    self.assertEqual(len(audit.events), 1)

    def test_multi_merchant_real_archive(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            game = self.make_game(2, 5)
            start = save_game(game, folder / "start.hansa")
            route = next(r for r in game.selected_map.routes if r.required_circles == 2)
            catalogue = [(r, p) for r in game.selected_map.routes for p in r.posts]
            index = DEFAULT_ACTION_CODEC.encode(
                PostInteraction(catalogue.index((route, route.posts[0])), PieceShape.MERCHANT)
            )
            self.assertIn(index, legal_action_indices(game))
            game.apply_ai_action(index)
            path = _record(folder / "records", start, game, [index])
            result = summarize(path)
            self.assertEqual(result["completion_reason"], "action_limit")
            self.assertEqual(result["multi_merchant_destinations"], 1)
            self.assertEqual(result["multi_merchant_destinations_all_seats_short"], 1)
            self.assertEqual(result["events"][0]["status"], "benefit_or_uncertainty")

    def test_later_opponent_can_claim_after_upgrade(self):
        game = self.make_game()
        actor = game.current_player
        route = next(
            r
            for r in game.selected_map.routes
            if any(city.color != DARK_GREEN and city.has_empty_office() for city in r.cities)
        )
        # Make next office require black Privilege on both ordinary endpoints;
        # use the actual office privilege method, not a mocked result.
        for city in route.cities:
            for office in city.offices:
                if office.controller is None:
                    office.color = "BLACK"
                    break
        self.assertNotIn("opponent_office", route_reasons(game, route, actor))
        later = game.players[-1]
        while later.privilege != "BLACK":
            later.upgrade_privilege()
        self.assertIn("opponent_office", route_reasons(game, route, actor))
        self.assertEqual(game.players[1].privilege, "WHITE")

    def test_own_points_and_other_presence_protected(self):
        game = self.make_game()
        actor = game.current_player
        route = game.selected_map.routes[0]
        route.cities[0].offices[0].controller = actor
        route.posts[0].claim(game.players[-1], "square")
        reasons = route_reasons(game, route, actor)
        self.assertIn("own_endpoint_points", reasons)
        self.assertIn("opponent_presence", reasons)
        self.assertIn("board_presence", reasons)

    def test_marker_upgrade_and_adjacent_bait_protected(self):
        game = self.make_game()
        actor = game.current_player
        marked = next(r for r in game.selected_map.routes if r.bonus_marker)
        self.assertIn("route_marker", route_reasons(game, marked, actor))
        upgrade = next(
            r
            for r in game.selected_map.routes
            if any("Actions" in c.upgrade_city_type for c in r.cities)
        )
        self.assertIn("own_upgrade", route_reasons(game, upgrade, actor))
        while actor.actions != 5:
            actor.upgrade_actions()
        self.assertIn("opponent_upgrade", route_reasons(game, upgrade, actor))
        self.assertNotIn("own_upgrade", route_reasons(game, upgrade, actor))
        adjacent = next(
            r
            for r in game.selected_map.routes
            if r is not marked and set(r.cities).intersection(marked.cities)
        )
        self.assertIn("possible_displacement_bait", route_reasons(game, adjacent, actor))

    def test_developed_state_not_reported_as_opening(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            game = self.make_game(1, 3)
            game.round_number = 3
            start = save_game(game, folder / "start.hansa")
            path = _record(folder / "records", start, game, [])
            self.assertEqual(summarize(path)["excluded"], "not_fresh_round_one")

    def test_candidate_and_mixed_move_not_called_wasted(self):
        for map_num in (1, 2, 3):
            for seats in (3, 4, 5):
                with self.subTest(map_num=map_num, seats=seats):
                    self._check_candidate_and_mixed_move(map_num, seats)

    def _check_candidate_and_mixed_move(self, map_num, seats):
        game = self.make_game(map_num, seats)
        actor, rival = game.players[:2]
        route = next(
            r
            for r in game.selected_map.routes
            if not (r.bonus_marker or r.permanent_bonus_marker or r.required_circles or r.region)
            and all(not c.upgrade_city_type and c.color != DARK_GREEN for c in r.cities)
        )
        # Deliberately constructed classifier fixture: full cities and all
        # neighboring posts occupied remove the visible office/bait reasons.
        for city in route.cities:
            for office in city.offices:
                office.controller = rival
        adjacent = get_adjacent_routes(route, route.region)
        for other in adjacent:
            for post in other.posts:
                post.claim(rival, post.required_shape or "square")
        other = next(r for r in game.selected_map.routes if r is not route and r not in adjacent)
        other.posts[0].claim(actor, other.posts[0].required_shape or "square")
        route.posts[0].claim(actor, "square")
        self.assertEqual(route_reasons(game, route, actor), [])
        audit = PlacementAudit(game)
        index = game.selected_map.routes.index(route)
        audit._event(actor, 3, 1, "place", [index])
        self.assertEqual(audit.events[-1]["status"], "no_apparent_route_benefit")
        # A move with a productive second destination is not a candidate.
        marked = next(r for r in game.selected_map.routes if r.bonus_marker)
        audit._event(actor, 3, 2, "move", [index, game.selected_map.routes.index(marked)])
        self.assertEqual(audit.events[-1]["status"], "mixed_destinations")
        result = audit.finish(censored=True)
        self.assertEqual(result["events"][0]["destinations"][0]["later_observation"], "censored")

    def test_round_four_inclusive_and_round_five_excluded(self):
        game = self.make_game()
        actor = game.current_player
        audit = PlacementAudit(game)
        audit._event(actor, 4, 1, "place", [0])
        audit._event(actor, 5, 2, "place", [0])
        self.assertEqual([event["round"] for event in audit.events], [4])

    def test_forced_post_actions_excluded(self):
        game = self.make_game()
        audit = PlacementAudit(game)
        index = next(
            i
            for i in legal_action_indices(game)
            if isinstance(DEFAULT_ACTION_CODEC.decode(i), PostInteraction)
        )
        game.waiting_for_bm_move3 = True
        audit.before(1, index)
        self.assertIsNone(audit.pending)
        self.assertIsNone(audit.move)
        game.waiting_for_bm_move3 = False
        game.active_player = 1
        audit.before(2, index)
        self.assertIsNone(audit.pending)

    def test_real_replay_entrypoint_and_archive_unchanged(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            game = self.make_game(1, 3)
            start = save_game(game, folder / "start.hansa")
            trace = []
            for _ in range(7):
                index = next(
                    i
                    for i in legal_action_indices(game)
                    if isinstance((a := DEFAULT_ACTION_CODEC.decode(i)), PostInteraction)
                    and game.post_context(a.post_slot)[1].owner is None
                )
                game.apply_ai_action(index)
                trace.append(index)
            path = _record(folder / "records", start, game, trace)
            before = {file: file.read_bytes() for file in folder.rglob("*") if file.is_file()}
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main([str(path)]), 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result["completion_reason"], "action_limit")
            self.assertEqual(len(result["events"]), 7)
            self.assertTrue(all(e["kind"] == "place" for e in result["events"]))
            self.assertEqual(
                {file: file.read_bytes() for file in folder.rglob("*") if file.is_file()}, before
            )

    def test_complete_real_replay(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            trace, terminal = play_supported_match()
            game = create_headless_game(1, 3, seed=124, **rules_of(trace))
            start = save_game(game, folder / "start.hansa")
            trajectory = SimpleNamespace(
                seat_tiers=[1, 2, 3],
                final_scores=[player.final_score for player in terminal.players],
                winner_indices=[player.order - 1 for player in terminal.end_the_game()],
                action_trace=trace.action_trace,
                **rules_of(trace),
            )
            row = {
                "batch#": 1,
                "game#": 1,
                "run": "evaluation_fresh",
                "scenario": "",
                "map": 1,
                "player_count": 3,
                "evaluation_suite_version": 1,
                "state_seed": 124,
                "action_seed": 124,
                "retry_count": 0,
                "completion_reason": "20_points",
            }
            path = save_evaluation_record(folder / "records", start, trajectory, row)
            result = summarize(path)
            self.assertEqual(result["completion_reason"], "20_points")
            self.assertGreater(len(result["events"]), 0)
            self.assertTrue(all(1 <= event["round"] <= 4 for event in result["events"]))

    def test_finished_move_only_and_no_intermediate_drops(self):
        game = self.make_game(1, 3)
        audit = PlacementAudit(game)
        with redirect_stdout(StringIO()):
            for step in range(1, 8):
                index = next(
                    i
                    for i in legal_action_indices(game)
                    if isinstance((a := DEFAULT_ACTION_CODEC.decode(i)), PostInteraction)
                    and game.post_context(a.post_slot)[1].owner is None
                )
                audit.before(step, index)
                game.apply_ai_action(index)
            # Find next actual paid Move initiation, then complete it legally.
            step = 8
            index = next(
                i
                for i in legal_action_indices(game)
                if isinstance((a := DEFAULT_ACTION_CODEC.decode(i)), PostInteraction)
                and game.post_context(a.post_slot)[1].owner is game.current_player
            )
            audit.before(step, index)
            game.apply_ai_action(index)
            self.assertEqual(game.turn_phase, TurnPhase.MOVE_PIECES)
            before_count = len(audit.events)
            self.assertIsNotNone(audit.move)
            while game.turn_phase == TurnPhase.MOVE_PIECES:
                step += 1
                index = next(
                    i
                    for i in legal_action_indices(game)
                    if isinstance((a := DEFAULT_ACTION_CODEC.decode(i)), PostInteraction)
                    and game.post_context(a.post_slot)[1].owner is None
                )
                audit.before(step, index)
                self.assertEqual(len(audit.events), before_count)
                game.apply_ai_action(index)
            result = audit.finish(censored=True)
            self.assertEqual(len(result["events"]), before_count + 1)
            self.assertEqual(result["events"][-1]["kind"], "move")
            self.assertEqual(result["incomplete_moves_excluded"], 0)


if __name__ == "__main__":
    unittest.main()
