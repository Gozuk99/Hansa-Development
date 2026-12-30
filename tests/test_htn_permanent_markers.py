from functools import cache
import pickle
from random import Random
from unittest import TestCase

from game.action_codec import DEFAULT_ACTION_CODEC as codec
from game.action_schema import GREEN_CITY_SLOT_START, green_city_catalogue
from game.game_runner import ReplayRecord, create_headless_game, select_progress_action
from game.income_rules import legacy_partial_bank_all_index, replay_legacy_bank_all_income
from game.invariants import validate_game
from game.structured_actions import (
    CityInteraction,
    ControlInteraction,
    IncomeInteraction,
    PostInteraction,
    RouteInteraction,
)
from game.turn_state import TurnPhase
from notation.export_base import _public_outcome, export_base_game
from notation.htn import parse
from notation.recorded_action import GREEN_CITY_SKIP_INDEX, apply_recorded_action
from notation.replay import _Translator, replay
from notation.setup import board_addresses, city_code

from tests.htn_fixtures import LEGACY_RULES, rules_of


def play_fixture(kind, seed=124, count=3, move_count=1, *, skip_place_two=False, skip_green=False):
    m = 3 if kind in ("Place2ScotlandOrWales", "MoveAny2") else 2
    g = create_headless_game(m, count, seed, **LEGACY_RULES)
    rng = Random(seed)
    trace = []
    events = []
    route = next(
        r
        for r in g.selected_map.routes
        if r.has_permanent_bm_type == kind
        and (kind != "MoveAny2" or "Canterbury" in [c.name for c in r.cities])
    )
    rs, ps = board_addresses(g)
    routes = {i: v for v, i in rs.items()}
    posts = {i: v for v, i in ps.items()}
    moves = 0
    marker_seen = False
    target_index = g.selected_map.routes.index(route)
    for _ in range(700):
        if g.game_end:
            if not marker_seen:
                raise ValueError("Target marker never occurred")
            return ReplayRecord(m, count, seed, tuple(trace), **rules_of(g)), g, events
        actor = g.current_player
        # This seeded archive represents the historic action catalogue, not
        # a newly played game. Keep its original random choice set even when
        # live Bank C now requires every piece in General Stock.
        with replay_legacy_bank_all_income(g):
            legal = g.get_legal_actions()

        def ispost(a):
            return isinstance(a, PostInteraction)

        def pcontext(a):
            return g.post_context(a.post_slot)

        if g.waiting_for_bm_green_city:
            if skip_green:
                assert GREEN_CITY_SKIP_INDEX not in [codec.encode(action) for action in legal]
                apply_recorded_action(g, GREEN_CITY_SKIP_INDEX)
                validate_game(g)
                trace.append(GREEN_CITY_SKIP_INDEX)
                continue
            a = next(
                a
                for a in legal
                if isinstance(a, CityInteraction)
                and a.city_interaction_slot >= GREEN_CITY_SLOT_START
            )
            city, piece = green_city_catalogue(g.selected_map.cities)[
                a.city_interaction_slot - GREEN_CITY_SLOT_START
            ]
            events.append((len(trace) + 1, actor.order, "GC", city_code(city), piece))
        elif g.waiting_for_bm_move_any_2:
            if actor.pieces_to_pickup and moves < move_count:
                candidates = [
                    a
                    for a in legal
                    if ispost(a)
                    and pcontext(a)[1].owner
                    and pcontext(a)[1].owner is not actor
                    and a.shape.value[0]
                    == pcontext(a)[1]
                    .owner_piece_shape.replace("square", "trader")
                    .replace("circle", "merchant")[0]
                ]
                if not candidates:
                    candidates = [a for a in legal if ispost(a) and pcontext(a)[1].owner]
                a = candidates[0] if candidates else ControlInteraction(0)
                if candidates:
                    moves += 1
                    events.append(
                        (
                            len(trace) + 1,
                            actor.order,
                            "M2-pick",
                            posts[a.post_slot],
                            pcontext(a)[1].owner.order,
                        )
                    )
            elif actor.pieces_to_pickup:
                a = ControlInteraction(0)
                events.append((len(trace) + 1, actor.order, "M2-decline-or-stop"))
            else:
                a = next(a for a in legal if ispost(a) and not pcontext(a)[1].owner)
                events.append(
                    (
                        len(trace) + 1,
                        actor.order,
                        "M2-put",
                        posts[a.post_slot],
                        actor.holding_pieces[0][1].order,
                    )
                )
        elif g.pending_britannia_place2 and skip_place_two:
            a = ControlInteraction(0)
            events.append((len(trace) + 1, actor.order, "PW-decline"))
        elif g.pending_route_piece_choices or g.pending_britannia_place2:
            a = max(
                (a for a in legal if isinstance(a, IncomeInteraction)),
                key=lambda a: a.merchant_count,
            )
            events.append((len(trace) + 1, actor.order, "Place2-pick", a.merchant_count))
        elif g.waiting_for_place2_from_route or g.waiting_for_place2_in_scotland_or_wales:
            a = next(a for a in legal if ispost(a) and pcontext(a)[0] is not route)
            events.append(
                (len(trace) + 1, actor.order, "Place2-put", posts[a.post_slot], a.shape.value)
            )
        else:
            a = None
            if not marker_seen and actor.order == 1 and g.turn_phase is TurnPhase.ACTIONS:
                claims = [
                    a
                    for a in legal
                    if isinstance(a, RouteInteraction) and a.route_slot == target_index
                ]
                fill = [
                    a
                    for a in legal
                    if ispost(a)
                    and pcontext(a)[0] is route
                    and not pcontext(a)[1].owner
                    and (pcontext(a)[1].required_shape or a.shape.value == "trader")
                ]
                if claims:
                    a = min(claims, key=lambda a: a.interaction_slot)
                    marker_seen = True
                    events.append(
                        (
                            len(trace) + 1,
                            actor.order,
                            kind,
                            routes[a.route_slot],
                            a.interaction_slot,
                        )
                    )
                elif fill:
                    a = fill[0]
                elif inc := [a for a in legal if isinstance(a, IncomeInteraction)]:
                    a = max(inc, key=lambda a: a.merchant_count)
            if a is None:
                filtered = [
                    a
                    for a in legal
                    if isinstance(a, (ControlInteraction, IncomeInteraction))
                    or (
                        ispost(a)
                        and not pcontext(a)[1].owner
                        and not pcontext(a)[0].has_permanent_bm_type
                    )
                    or (
                        isinstance(a, RouteInteraction)
                        and not g.selected_map.routes[a.route_slot].has_permanent_bm_type
                    )
                ]
                if not filtered:
                    raise ValueError(f"{kind} fixture stalled at {len(trace) + 1}")
                a = codec.decode(
                    select_progress_action(g, [codec.encode(a) for a in filtered], rng)
                )
        if a not in legal:
            raise ValueError(f"bad choice {a} {list(legal)}")
        i = codec.encode(a)
        apply_recorded_action(g, i)
        validate_game(g)
        trace.append(i)
    raise ValueError("Fixture did not finish")


@cache
def completed_permanent_archive_fixture(kind, seed, move_count):
    trace, game, _ = play_fixture(kind, seed, move_count=move_count)
    return (
        trace,
        export_base_game(trace),
        pickle.dumps(_public_outcome(game), protocol=pickle.HIGHEST_PROTOCOL),
        tuple(player.order for player in game.end_the_game()),
    )


class PermanentMarkerExportTests(TestCase):
    def test_green_office_skip_round_trips_without_changing_the_model_mask(self):
        record, expected, _ = play_fixture("ClaimGreenCity", skip_green=True)
        text = export_base_game(record)
        self.assertNotIn(" +GC[", text)
        imported = replay(parse(text)).game
        self.assertTrue(imported.game_end)
        self.assertEqual(_public_outcome(imported), _public_outcome(expected))

        # Older HTN can still explicitly place a Merchant through the replay workflow.
        translator = _Translator(parse(text).headers, None)
        game = translator.game
        player = game.current_player
        game.waiting_for_bm_green_city = True
        player.personal_supply_circles = 1
        translator.permanent("GC[BEL:m]")
        self.assertEqual(translator.cities["BEL"].offices[0].owner_piece_shape, "circle")
        self.assertEqual(player.personal_supply_circles, 0)

    def test_completed_games_preserve_permanent_marker_choices(self):
        cases = (
            ("ClaimGreenCity", 124, 1, (37, 15, 8), 1, "+GC[BEL:t]"),
            ("Place2TradesmenFromRoute", 124, 1, (32, 41, 17), 2, "+P2[m@LUB-WIS.1,t@LUB-WIS.2]"),
            ("MoveAny2", 125, 2, (48, 33, 37), 1, "+M2[COV-NOT.2>CAR-IOM.1,COV-NOT.3>CAR-NEW.1]"),
            ("MoveAny2", 129, 0, (21, 22, 43), 3, None),
            ("MoveAny2", 142, 1, (39, 33, 24), 1, "+M2[COV-NOT.2>CAR-IOM.1]"),
            ("Place2ScotlandOrWales", 135, 1, (30, 44, 45), 3, "+PW[m@CON-IOM.1,m@CON-IOM.2]"),
        )
        for kind, seed, count, scores, winner, suffix in cases:
            with self.subTest(marker=kind, seed=seed):
                trace, text, outcome, _ = completed_permanent_archive_fixture(kind, seed, count)
                if suffix is None:
                    self.assertNotIn("+M2", text)
                else:
                    self.assertIn(suffix, text)
                arrivals = []
                movements = []
                observed = []

                def check_arrivals(_game, item):
                    if suffix is not None and suffix in item.text:
                        observed.extend(arrivals)
                    arrivals.clear()

                imported = replay(
                    parse(text),
                    **rules_of(trace),
                    after_item=check_arrivals,
                    on_post_entry=lambda *event: arrivals.append(event),
                    on_route_move=lambda *event: movements.append(event),
                ).game
                free_moves = [event for event in movements if event[2] != "M"]
                expected_move = {
                    ("MoveAny2", 125): [(1, 2, "M2")],
                    ("MoveAny2", 142): [(1, 1, "M2")],
                }
                self.assertEqual(free_moves, expected_move.get((kind, seed), []))
                expected_posts = {
                    ("ClaimGreenCity", 124): (),
                    ("Place2TradesmenFromRoute", 124): ("LUB-WIS.1", "LUB-WIS.2"),
                    ("MoveAny2", 125): ("CAR-IOM.1", "CAR-NEW.1"),
                    ("MoveAny2", 129): (),
                    ("MoveAny2", 142): ("CAR-IOM.1",),
                    ("Place2ScotlandOrWales", 135): ("CON-IOM.1", "CON-IOM.2"),
                }
                self.assertEqual(tuple(event[2] for event in observed), expected_posts[kind, seed])
                if (kind, seed) == ("MoveAny2", 125):
                    self.assertEqual(
                        observed,
                        [(4, 1, "CAR-IOM.1", 2), (4, 1, "CAR-NEW.1", 2)],
                    )
                self.assertEqual(_public_outcome(imported), pickle.loads(outcome))
                self.assertEqual(tuple(p.final_score for p in imported.players), scores)
                self.assertEqual([p.order for p in imported.end_the_game()], [winner])

    def test_historical_bank_c_seed_keeps_original_choices_and_scores(self):
        record, text, _, _ = completed_permanent_archive_fixture("MoveAny2", 142, 1)
        game = create_headless_game(3, 3, 142, **LEGACY_RULES)
        partials = []
        for step, index in enumerate(record.action_trace, 1):
            if legacy_partial_bank_all_index(game, index):
                player = game.current_player
                partials.append(
                    (
                        step,
                        player.order,
                        player.general_stock_squares,
                        player.general_stock_circles,
                        index,
                    )
                )
                self.assertFalse(game.ai_action_mask()[index])
                self.assertTrue(game.ai_action_mask()[577])
                with replay_legacy_bank_all_income(game):
                    self.assertTrue(game.ai_action_mask()[index])
                self.assertFalse(game.ai_action_mask()[index])
            apply_recorded_action(game, index)
            validate_game(game)
        self.assertEqual(len(record.action_trace), 352)
        self.assertEqual(partials, [(311, 3, 3, 1, 576), (324, 3, 4, 1, 576), (338, 3, 2, 1, 576)])
        self.assertEqual(game.projected_scores(), (39, 33, 24))
        self.assertEqual(replay(parse(text)).game.projected_scores(), (40, 31, 24))

    def test_britannia_place_two_can_be_skipped_and_replayed(self):
        trace, finished, events = play_fixture("Place2ScotlandOrWales", 135, skip_place_two=True)
        self.assertTrue(any(event[2] == "PW-decline" for event in events))
        text = export_base_game(trace)
        self.assertNotIn("+PW", text)
        self.assertEqual(
            _public_outcome(replay(parse(text), **rules_of(trace)).game), _public_outcome(finished)
        )
