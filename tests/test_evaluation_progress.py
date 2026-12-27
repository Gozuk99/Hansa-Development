"""Verify progress summaries using real engine interactions and trusted temporary records."""

from contextlib import redirect_stdout
from io import StringIO
import json
import gzip
import hashlib
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_runner import create_headless_game, legal_action_indices, select_progress_action
from tests.test_htn_export_base import play_supported_match
from tests.htn_fixtures import rules_of
from game.persistence import save_game
from map_data.constants import UPGRADE_MAX_VALUES
from game.structured_actions import IncomeInteraction, PieceShape, PostInteraction, RouteInteraction
from tools.review_evaluation import (
    _direct_benefit_claim,
    _progress_events,
    _progress_snapshot,
    _ReplayProgress,
    main,
    summarize,
    summarize_failure,
)
from training.evaluation_records import save_evaluation_record


def _record(folder, start, game, trace, *, scores=None):
    trajectory = SimpleNamespace(
        seat_tiers=(1,) * len(game.players),
        final_scores=tuple(game.projected_scores() if scores is None else scores),
        winner_indices=(),
        action_trace=trace,
    )
    row = {
        "batch#": 1,
        "game#": 1,
        "run": "evaluation_fresh",
        "scenario": "",
        "map": game.map_num,
        "player_count": len(game.players),
        "evaluation_suite_version": 11,
        "state_seed": game.seed,
        "action_seed": 124,
        "retry_count": 0,
        "completion_reason": "action_limit",
    }
    return save_evaluation_record(folder, start, trajectory, row)


class EvaluationProgressTests(unittest.TestCase):
    def test_interior_income_and_placement_turns_and_archive_verification(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            game = create_headless_game(1, 3, seed=124)
            start = save_game(game, folder / "start.hansa")
            trace = []
            for _ in range(7):
                choices = [
                    (index, DEFAULT_ACTION_CODEC.decode(index))
                    for index in legal_action_indices(game)
                ]
                if game.current_player_index == 1:
                    index = next(
                        i for i, action in choices if isinstance(action, IncomeInteraction)
                    )
                else:
                    index = next(
                        i
                        for i, action in choices
                        if isinstance(action, PostInteraction)
                        and game.post_context(action.post_slot)[1].owner is None
                    )
                game.apply_ai_action(index)
                trace.append(index)
            self.assertEqual(game.turn_number, 4)
            path = _record(folder / "records", start, game, trace)
            before = {file: file.read_bytes() for file in folder.rglob("*") if file.is_file()}
            result = summarize(path)
            self.assertEqual(result["completion_reason"], "action_limit")
            self.assertEqual(result["fully_observed_turns"], 2)
            self.assertEqual(result["fully_observed_turns_without_progress"], 1)
            self.assertEqual(result["longest_run_without_progress"], 1)
            self.assertEqual(
                result["fully_observed_turns_with_progress_by_kind"]["route_occupancy_increased"], 1
            )
            self.assertEqual(
                {file: file.read_bytes() for file in folder.rglob("*") if file.is_file()}, before
            )
            bad = _record(folder / "records", start, game, trace, scores=[999] * 3)
            with self.assertRaisesRegex(ValueError, "scores or winners differ"):
                summarize(bad)

    def test_failure_and_evaluation_share_progress_criteria(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            game = create_headless_game(1, 3, seed=124)
            start = save_game(game, folder / "source_state.hansa")
            rng = Random(124)
            trace = []
            for _ in range(24):
                index = select_progress_action(game, legal_action_indices(game), rng)
                game.apply_ai_action(index)
                trace.append(index)
            self.assertFalse(game.game_end)
            save_game(game, folder / "latest_state.hansa")
            (folder / "diagnostics.json").write_text(
                json.dumps(
                    {
                        "failure_kind": "interaction_limit",
                        "map": game.map_num,
                        "player_count": len(game.players),
                        "turn_number": game.turn_number,
                        "recorded_interactions": len(trace),
                    }
                ),
                encoding="utf-8",
            )
            (folder / "action_trace.json").write_text(json.dumps(trace), encoding="utf-8")
            evaluation = summarize(_record(folder / "records", start, game, trace))
            failure = summarize_failure(folder)
            for field in (
                "fully_observed_turns",
                "fully_observed_turns_with_progress_by_kind",
                "fully_observed_turns_without_progress",
                "longest_run_without_progress",
                "repeated_turn_sequences",
                "repeated_route_layouts_on_next_same_seat_turn",
            ):
                self.assertEqual(evaluation[field], failure[field])
            counts = evaluation["fully_observed_turns_with_progress_by_kind"]
            self.assertGreater(counts["route_claimed"], 0)
            self.assertGreater(counts["office_established"], 0)
            self.assertGreater(counts["marker_inventory_changed"], 0)

    def test_keys_track_step_counts_when_multiplier_does_not_change(self):
        with redirect_stdout(StringIO()):
            game = create_headless_game(1, 3, seed=124)
            player = game.current_player
            player.upgrade_keys()
            before = _progress_snapshot(game)
            multiplier = player.keys
            player.upgrade_keys()
            self.assertEqual(player.keys, multiplier)
            events = _progress_events(before, _progress_snapshot(game), False)
            self.assertTrue(events["ability_advanced"])
            self.assertFalse(events["prestige_changed"])

    def test_replay_circular_moves_across_rounds_are_not_new_presence(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            game = create_headless_game(1, 3, seed=124)
            # Start from a legal saved position with one trader of each player.
            positions = [0, 12, 18]
            for slot, player in zip(positions, game.players):
                game.post_context(slot)[1].claim(player, "square")
                player.personal_supply_squares -= 1
            start = save_game(game, folder / "start.hansa")
            trace = []
            home = (0, 3, 7)
            temporary = (9, 15, 20)
            for turn in range(13):
                seat = game.current_player_index
                destination = home[(turn // 3 + 1) % 3] if seat == 0 else positions[seat]
                for slot in (positions[seat], temporary[seat], temporary[seat], destination):
                    index = DEFAULT_ACTION_CODEC.encode(PostInteraction(slot, PieceShape.TRADER))
                    self.assertIn(index, legal_action_indices(game))
                    game.apply_ai_action(index)
                    trace.append(index)
                positions[seat] = destination
            path = _record(folder / "records", start, game, trace)
            before = {file: file.read_bytes() for file in folder.rglob("*") if file.is_file()}
            result = summarize(path)
            self.assertTrue(result["censored"])
            self.assertEqual(result["fully_observed_turns"], 11)
            self.assertEqual(result["fully_observed_turns_without_progress"], 11)
            self.assertEqual(result["longest_claimless_run_player_turns"], 11)
            self.assertEqual(
                result["fully_observed_turns_with_progress_by_kind"]["route_occupancy_increased"],
                0,
            )
            self.assertGreater(
                result["nonconsecutive_same_seat_layout_recurrences_without_progress"], 0
            )

            # Compare the original metric on exactly this same legal replay.
            # It mislabeled three turns of cross-route repositioning as progress.
            def old_progress(before, after, claimed):
                events = _progress_events(before, after, claimed)
                events["route_occupancy_increased"] = bool(after["occupancy"] - before["occupancy"])
                return events

            with patch("tools.review_evaluation._progress_events", side_effect=old_progress):
                old = summarize(path)
            self.assertEqual(old["fully_observed_turns_without_progress"], 8)
            self.assertEqual(old["longest_run_without_progress"], 2)
            self.assertEqual(
                {file: file.read_bytes() for file in folder.rglob("*") if file.is_file()}, before
            )

            # Existing CLI accepts the archive directory and labels censored
            # observations separately from completed games.
            with redirect_stdout(StringIO()) as stdout:
                main([str(folder / "records"), "--summary"])
            aggregate = json.loads(stdout.getvalue())
            self.assertEqual(len(aggregate["groups"]), 1)
            self.assertEqual(aggregate["groups"][0]["map"], 1)
            self.assertEqual(aggregate["groups"][0]["player_count"], 3)
            self.assertTrue(aggregate["groups"][0]["censored"])
            self.assertEqual(aggregate["groups"][0]["max_claimless_run_player_turns"], 11)
            self.assertEqual(aggregate["unsupported_records"], [])

    def test_action_opportunity_and_first_upgrade_are_recorded_at_actual_decision(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            game = create_headless_game(1, 3, seed=124)
            player = game.current_player
            route = next(
                candidate
                for candidate in game.selected_map.routes
                if any("Actions" in city.upgrade_city_type for city in candidate.cities)
            )
            route_index = game.selected_map.routes.index(route)
            city_index = next(
                i for i, city in enumerate(route.cities) if "Actions" in city.upgrade_city_type
            )
            upgrade = route.cities[city_index].upgrade_city_type.index("Actions")
            claim_index = DEFAULT_ACTION_CODEC.encode(
                RouteInteraction(route_index, 3 + city_index * 2 + upgrade)
            )
            for post in route.posts:
                post.claim(player, "square")
                player.personal_supply_squares -= 1
            donor_slot = next(
                i for i, (other, post) in enumerate(game._post_catalogue) if other is not route
            )
            game.post_context(donor_slot)[1].claim(player, "square")
            player.personal_supply_squares -= 1
            destination_slot = next(
                i
                for i, (other, post) in enumerate(game._post_catalogue)
                if other is not route and post.owner is None
            )
            start = save_game(game, folder / "start.hansa")
            pickup = DEFAULT_ACTION_CODEC.encode(PostInteraction(donor_slot, PieceShape.TRADER))
            destination = DEFAULT_ACTION_CODEC.encode(
                PostInteraction(destination_slot, PieceShape.TRADER)
            )
            trace = []
            for index in (pickup, destination, claim_index):
                self.assertIn(index, legal_action_indices(game))
                game.apply_ai_action(index)
                trace.append(index)
            result = summarize(_record(folder / "records", start, game, trace))
            seat = result["claim_opportunities_by_seat"][0]
            self.assertEqual(seat["ordinary_action_decisions"], 2)
            self.assertEqual(seat["direct_benefit_claim_available"], 2)
            self.assertEqual(
                seat["choices_when_direct_benefit_claim_available"],
                {"move": 1, "direct_benefit_claim": 1},
            )
            timing = result["actions_upgrade_by_seat"][0]["first_observed_upgrade"]
            self.assertEqual(timing["turn"], 1)
            self.assertEqual(timing["round"], 1)
            self.assertGreater(timing["to_track_index"], timing["from_track_index"])

    def test_displaced_responses_are_not_ordinary_claim_decisions(self):
        with redirect_stdout(StringIO()):
            game = create_headless_game(1, 3, seed=124)
            player = game.players[1]
            game.post_context(1)[1].claim(player, "square")
            player.personal_supply_squares -= 1
            displace = DEFAULT_ACTION_CODEC.encode(PostInteraction(1, PieceShape.TRADER))
            self.assertIn(displace, legal_action_indices(game))
            progress = _ReplayProgress()
            progress.observe(game, displace)
            game.apply_ai_action(displace)
            self.assertEqual(game.active_player, 1)
            response = legal_action_indices(game)[0]
            progress.observe(game, response)
            choices = progress.summary()["claim_opportunities_by_seat"]
            self.assertEqual(choices[0]["ordinary_action_decisions"], 1)
            self.assertEqual(choices[1]["ordinary_action_decisions"], 0)

    def test_archive_keeps_completed_and_censored_games_separate(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            folder = Path(directory)
            trace, terminal = play_supported_match()
            rules = rules_of(trace)
            start_game = create_headless_game(1, 3, seed=124, **rules)
            start = save_game(start_game, folder / "start.hansa")
            trajectory = SimpleNamespace(
                seat_tiers=(1, 2, 3),
                final_scores=tuple(player.final_score for player in terminal.players),
                winner_indices=tuple(player.order - 1 for player in terminal.end_the_game()),
                action_trace=trace.action_trace,
                **rules,
            )
            row = {
                "batch#": 1,
                "game#": 2,
                "run": "evaluation_fresh",
                "scenario": "",
                "map": 1,
                "player_count": 3,
                "evaluation_suite_version": 11,
                "state_seed": 124,
                "action_seed": 124,
                "retry_count": 0,
                "completion_reason": "20_points",
            }
            record_path = save_evaluation_record(folder / "records", start, trajectory, row)
            # A correctly checksummed but structurally incomplete record is not
            # part of either completion cohort and must not abort the others.
            malformed = json.loads(gzip.decompress(record_path.read_bytes()))
            del malformed["start_sha256"]
            raw = json.dumps(malformed).encode()
            bad_path = record_path.parent / f"game-3-{hashlib.sha256(raw).hexdigest()[:16]}.json.gz"
            bad_path.write_bytes(gzip.compress(raw))
            first = trace.action_trace[0]
            start_game.apply_ai_action(first)
            _record(folder / "records", start, start_game, [first])
            with redirect_stdout(StringIO()) as stdout:
                main([str(folder / "records"), "--summary"])
            result = json.loads(stdout.getvalue())
            groups = result["groups"]
            self.assertEqual(len(result["unsupported_records"]), 1)
            self.assertIn("KeyError", result["unsupported_records"][0]["reason"])
            self.assertEqual(len(groups), 2)
            self.assertEqual({group["censored"] for group in groups}, {True, False})
            self.assertEqual({group["records"] for group in groups}, {1})
            completed = next(group for group in groups if not group["censored"])
            self.assertGreater(completed["median_observed_player_turns"], 1)
            self.assertGreater(completed["claim_opportunities"]["legal_claim_available"], 0)
            self.assertTrue(completed["actions_upgrades_by_starting_track_index"])

    def test_direct_benefit_requires_own_points_or_a_known_claim_outcome(self):
        with redirect_stdout(StringIO()):
            game = create_headless_game(1, 3, seed=124)
            player = game.current_player
            opponent = game.players[1]
            route_index, route = next(
                (i, route)
                for i, route in enumerate(game.selected_map.routes)
                if route.bonus_marker is None and route.permanent_bonus_marker is None
            )
            for post in route.posts:
                post.claim(player, "square")
                player.personal_supply_squares -= 1
            for city in route.cities:
                office = city.offices[0]
                office.controller = opponent
                office.owner_piece_shape = office.shape
                office.color = opponent.color
            claim = RouteInteraction(route_index, 0)
            self.assertIn(claim, game.get_legal_actions())
            self.assertFalse(_direct_benefit_claim(game, claim))
            route.assign_map_new_bonus_marker("3Actions")
            self.assertTrue(_direct_benefit_claim(game, claim))

            game = create_headless_game(2, 3, seed=124)
            player = game.current_player
            route_index, route = next(
                (i, route)
                for i, route in enumerate(game.selected_map.routes)
                if route.permanent_bonus_marker is not None
                and route.permanent_bonus_marker.type == "+1Priv"
            )
            for post in route.posts:
                post.claim(player, post.required_shape or "square")
            claim = RouteInteraction(route_index, 0)
            self.assertIn(claim, game.get_legal_actions())
            self.assertTrue(_direct_benefit_claim(game, claim))
            player.privilege = UPGRADE_MAX_VALUES["privilege"]
            self.assertIn(claim, game.get_legal_actions())
            self.assertFalse(_direct_benefit_claim(game, claim))
