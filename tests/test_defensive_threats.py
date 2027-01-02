"""Actual engine receipts for narrowly proved next-seat defensive placement."""

from copy import deepcopy
import pickle
from unittest import TestCase, mock

from game.action_codec import DEFAULT_ACTION_CODEC as CODEC
from game.action_schema import ACTION_SPACE_SIZE
from game.defensive_threats import permanent_move2_bypass, terminal_denial_action
from game.game_runner import create_headless_game
from game.invariants import validate_game
from game.strategic_coach import action_route, strategic_goal_candidates
from game.structured_actions import (
    ControlInteraction,
    PieceShape,
    PostInteraction,
    RouteInteraction,
)
from map_data.constants import DARK_GREEN
from tests.test_marker_resolution import spend_fixture_piece
from tests.test_marker_workflow_serialization import grant_from_pool
from tests.test_strategic_coach import apply, legal, q


def occupy_office(player, city):
    office = next(office for office in city.offices if office.controller is None)
    spend_fixture_piece(player, office.shape)
    office.controller = player
    office.owner_piece_shape = office.shape
    office.color = player.color


def post_index(game, post, shape=PieceShape.TRADER):
    return next(
        (
            index
            for index in legal(game)
            if isinstance(action := CODEC.decode(index), PostInteraction)
            and action.shape is shape
            and game.post_context(action.post_slot)[1] is post
        ),
        None,
    )


def finish_turn(game, avoid):
    # Spend the defender's remaining paid action elsewhere, not in the
    # threatened route, so the test uses an actual legal handoff.
    if game.current_player_index == 0 and game.current_player.actions_remaining:
        index = next(
            i
            for i in legal(game)
            if isinstance(action := CODEC.decode(i), PostInteraction)
            and action.shape is PieceShape.TRADER
            and game.post_context(action.post_slot)[0] is not avoid
            and game.post_context(action.post_slot)[1].owner is None
        )
        apply(game, index)
    if game.current_player_index == 0:
        apply(game, next(i for i in legal(game) if isinstance(CODEC.decode(i), ControlInteraction)))
    assert game.current_player_index == 1


def terminal_fixture(map_num, players, *, missions=False, stock=1, long_map2=False):
    game = create_headless_game(map_num, players, seed=431, use_mission_cards=missions)
    rival = game.players[1]
    if map_num == 2 and not long_map2:
        route = next(
            r for r in game.selected_map.routes if {c.name for c in r.cities} == {"Kulm", "Elbing"}
        )
        occupy_office(rival, route.cities[0])
    else:
        route = next(
            r
            for r in game.selected_map.routes
            if r.region is None
            and not r.permanent_bonus_marker
            and not r.bonus_marker
            and len(r.posts) == 3
            and all(p.required_shape is None for p in r.posts)
            and all(
                c.color != DARK_GREEN
                and c.has_empty_office()
                and c.get_next_open_office_shape() == "square"
                and rival.player_can_claim_office(c.get_next_open_office_color())
                and not c.upgrade_city_type
                and not any(len(rr.posts) <= 2 for rr in c.routes)
                for c in r.cities
            )
        )
        for c in route.cities:
            occupy_office(rival, c)
    for post in route.posts[:-1]:
        spend_fixture_piece(rival, "square")
        post.claim(rival, "square")
    rival.general_stock_squares += rival.personal_supply_squares - stock
    rival.personal_supply_squares = stock
    rival.general_stock_circles += rival.personal_supply_circles
    rival.personal_supply_circles = 0
    rival.score = 19
    validate_game(game)
    return game, route


def move2_fixture(map_num, players, *, ready=True, movable_donor=True):
    game = create_headless_game(map_num, players, seed=431)
    rival = game.players[1]
    target = next(
        r
        for r in game.selected_map.routes
        if action_route(r)
        and r.region is None
        and len(r.posts) == (3 if map_num == 2 else 4)
        and not r.bonus_marker
        and not r.permanent_bonus_marker
    )
    permanent = next(
        r
        for r in game.selected_map.routes
        if r.has_permanent_bm_type == "MoveAny2"
        and (map_num == 2 or any(c.name == "Canterbury" for c in r.cities))
    )
    if map_num == 2:
        rival.perform_upgrade("Book")
    for post in target.posts[:-1]:
        spend_fixture_piece(rival, "square")
        post.claim(rival, "square")
    for post in permanent.posts if ready else permanent.posts[:-1]:
        shape = post.required_shape or "square"
        spend_fixture_piece(rival, shape)
        post.claim(rival, shape)
    donor = next(
        r.posts[0]
        for r in game.selected_map.routes
        if r not in (target, permanent)
        and not r.bonus_marker
        and not r.permanent_bonus_marker
        and r.region is None
        and r.posts[0].region == target.posts[-1].region
        and r.posts[0].required_shape is None
    )
    if movable_donor:
        spend_fixture_piece(rival, "square")
        donor.claim(rival, "square")
    rival.general_stock_squares += rival.personal_supply_squares - 2
    rival.personal_supply_squares = 2
    rival.general_stock_circles += rival.personal_supply_circles
    rival.personal_supply_circles = 0
    validate_game(game)
    return game, target, permanent, donor


class DefensiveThreatTests(TestCase):
    def test_single_block_defers_proved_loss_all_nine_variants(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, route = terminal_fixture(m, n)
                    ri = game.selected_map.routes.index(route)
                    original = pickle.dumps(game)
                    index = terminal_denial_action(game, legal(game), q)
                    self.assertEqual(index, post_index(game, route.posts[-1]))
                    self.assertEqual(original, pickle.dumps(game))
                    self.assertEqual(
                        strategic_goal_candidates(game, legal(game), q)[0].kind, "TerminalDeny"
                    )

                    # Without the block, the real next seat places and wins.
                    unblocked = deepcopy(game)
                    target = unblocked.selected_map.routes[ri]
                    for _ in range(2):
                        unrelated = next(
                            i
                            for i in legal(unblocked)
                            if isinstance(a := CODEC.decode(i), PostInteraction)
                            and a.shape is PieceShape.TRADER
                            and unblocked.post_context(a.post_slot)[0] is not target
                            and unblocked.post_context(a.post_slot)[1].owner is None
                        )
                        apply(unblocked, unrelated)
                    finish_turn(unblocked, target)
                    apply(unblocked, post_index(unblocked, target.posts[-1]))
                    claim = CODEC.encode(RouteInteraction(ri, 0))
                    apply(unblocked, claim)
                    self.assertTrue(unblocked.game_end)
                    self.assertEqual(unblocked.end_the_game(), [unblocked.players[1]])

                    apply(game, index)
                    finish_turn(game, route)
                    self.assertIsNone(post_index(game, route.posts[-1]))
                    self.assertNotIn(claim, legal(game))
                    self.assertFalse(game.game_end)

    def test_shape_cost_and_no_threat_or_held_grant(self):
        game, route = terminal_fixture(2, 3, stock=2)
        self.assertEqual(
            terminal_denial_action(game, legal(game), q),
            post_index(game, route.posts[-1], PieceShape.MERCHANT),
        )
        game, _ = terminal_fixture(2, 3, stock=3)
        self.assertIsNone(terminal_denial_action(game, legal(game), q))
        game, _ = terminal_fixture(2, 3)
        game.players[1].score = 18
        self.assertIsNone(terminal_denial_action(game, legal(game), q))
        # Publicly held rival action grant makes two-action denial uncertain.
        game, _ = terminal_fixture(2, 3)
        marker = grant_from_pool(game, "3Actions")
        game.players[0].bonus_markers.remove(game.players[0].bonus_markers[-1])
        from map_data.map_attributes import BonusMarker

        game.players[1].bonus_markers.append(BonusMarker("3Actions", game.players[1]))
        self.assertIsNotNone(marker)
        validate_game(game)
        self.assertIsNone(terminal_denial_action(game, legal(game), q))

    def test_two_independent_holes_do_not_make_one_block_a_proof(self):
        game, route = terminal_fixture(1, 3)
        rival = game.players[1]
        second = next(
            r
            for r in game.selected_map.routes
            if r is not route
            and len(r.posts) == 3
            and r.region is None
            and not r.bonus_marker
            and not r.permanent_bonus_marker
            and not set(r.cities) & set(route.cities)
            and all(p.required_shape is None for p in r.posts)
            and r.cities[0].has_empty_office()
            and r.cities[0].get_next_open_office_shape() == "square"
            and rival.player_can_claim_office(r.cities[0].get_next_open_office_color())
        )
        for post in second.posts[:-1]:
            spend_fixture_piece(rival, "square")
            post.claim(rival, "square")
        occupy_office(rival, second.cities[0])
        validate_game(game)
        self.assertIsNone(terminal_denial_action(game, legal(game), q))

    def test_alternative_normal_move_can_win_even_if_direct_route_blocked(self):
        game, route = terminal_fixture(2, 3, long_map2=True)
        self.assertIsNone(terminal_denial_action(game, legal(game), q))
        # Without pretending the direct route is the only end trigger,
        # verify the alternative Havelberg printed office point.
        apply(game, post_index(game, route.posts[-1]))
        finish_turn(game, route)
        alternate = next(
            r
            for r in game.selected_map.routes
            if {c.name for c in r.cities} == {"Havelberg", "Perleberg"}
        )
        for post in route.posts[:-1]:
            apply(game, post_index(game, post))
        for post in alternate.posts:
            apply(game, post_index(game, post))
        claim = CODEC.encode(RouteInteraction(game.selected_map.routes.index(alternate), 1))
        apply(game, claim)
        self.assertTrue(game.game_end)
        self.assertEqual(game.end_the_game(), [game.players[1]])

    def test_no_block_when_rival_20_points_still_loses(self):
        game, route = terminal_fixture(2, 3)
        player = game.current_player
        for _ in range(4):
            player.perform_upgrade("Keys")
        for city_name in ("Havelberg", "Perleberg"):
            city = next(c for c in game.selected_map.cities if c.name == city_name)
            occupy_office(player, city)
        player.score = 19
        validate_game(game)
        self.assertIsNone(terminal_denial_action(game, legal(game), q))
        ri = game.selected_map.routes.index(route)
        apply(
            game,
            next(
                i
                for i in legal(game)
                if isinstance(a := CODEC.decode(i), PostInteraction)
                and a.shape is PieceShape.TRADER
                and game.post_context(a.post_slot)[0] is not route
                and game.post_context(a.post_slot)[1].owner is None
            ),
        )
        finish_turn(game, route)
        apply(game, post_index(game, route.posts[-1]))
        apply(game, CODEC.encode(RouteInteraction(ri, 0)))
        self.assertEqual(game.players[1].score, 20)
        self.assertEqual(game.end_the_game(), [player])

    def test_own_ready_printed_office_wins_instead_of_block(self):
        game, route = terminal_fixture(2, 3)
        player = game.current_player
        player.score = 19
        own = next(
            r
            for r in game.selected_map.routes
            if {c.name for c in r.cities} == {"Havelberg", "Perleberg"}
        )
        for post in own.posts:
            spend_fixture_piece(player, "square")
            post.claim(player, "square")
        validate_game(game)
        claim = CODEC.encode(RouteInteraction(game.selected_map.routes.index(own), 1))
        self.assertIn(claim, legal(game))
        copy = deepcopy(game)
        apply(copy, claim)
        self.assertTrue(copy.game_end)
        self.assertEqual(copy.end_the_game(), [copy.players[0]])
        self.assertIsNone(terminal_denial_action(game, legal(game), q))

    def test_legal_wales_block_does_not_mean_rival_can_place_without_permission(self):
        game = create_headless_game(3, 3, seed=431)
        player, rival = game.players[:2]
        route = next(
            r
            for r in game.selected_map.routes
            if {c.name for c in r.cities} == {"Conway", "Chester"}
        )
        cardiff = next(c for c in game.selected_map.cities if c.name == "Cardiff")
        occupy_office(player, cardiff)
        occupy_office(rival, route.cities[0])
        player.sync_map3_priv_actions(game)
        for post in route.posts[:-1]:
            spend_fixture_piece(rival, "square")
            post.claim(rival, "square")
        rival.general_stock_squares += rival.personal_supply_squares - 1
        rival.personal_supply_squares = 1
        rival.general_stock_circles += rival.personal_supply_circles
        rival.personal_supply_circles = 0
        rival.score = 19
        validate_game(game)
        # Defender controls Cardiff and can legally place on the route;
        # rival controls neither Cardiff nor London and cannot use the hole.
        self.assertIsNotNone(post_index(game, route.posts[-1]))
        self.assertIsNone(terminal_denial_action(game, legal(game), q))

    def test_hidden_mission_and_pool_permutation_does_not_change_proof(self):
        game, _ = terminal_fixture(1, 3, missions=True)
        original = pickle.dumps(game)
        index = terminal_denial_action(game, legal(game), q)
        self.assertIsNotNone(index)  # Rival wins regardless of their hidden card.
        self.assertEqual(original, pickle.dumps(game))
        other = deepcopy(game)
        other.selected_map.bonus_marker_pool.reverse()
        other.players[1].mission_card, other.players[2].mission_card = (
            other.players[2].mission_card,
            other.players[1].mission_card,
        )
        self.assertEqual(index, terminal_denial_action(other, legal(other), q))

    def test_permanent_move2_invalidates_only_special_denial_all_six_variants(self):
        for m in (2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, target, permanent, donor = move2_fixture(m, n)
                    original = pickle.dumps(game)
                    block = post_index(game, target.posts[-1], PieceShape.MERCHANT)
                    self.assertIn(block, legal(game))
                    self.assertTrue(permanent_move2_bypass(game, block))
                    self.assertEqual(original, pickle.dumps(game))
                    choices = strategic_goal_candidates(game, legal(game), q)
                    self.assertFalse(
                        any(item.kind == "Deny" and item.action_index == block for item in choices)
                    )
                    # Independently replay the actual bypass.
                    apply(game, block)
                    finish_turn(game, target)
                    ri = game.selected_map.routes.index(permanent)
                    apply(game, CODEC.encode(RouteInteraction(ri, 0)))
                    self.assertTrue(game.waiting_for_bm_move_any_2)
                    apply(game, post_index(game, target.posts[-1], PieceShape.MERCHANT))
                    apply(game, post_index(game, donor))
                    destination = next(
                        i
                        for i in legal(game)
                        if isinstance(a := CODEC.decode(i), PostInteraction)
                        and a.shape is PieceShape.MERCHANT
                        and game.post_context(a.post_slot)[0] is not target
                        and game.post_context(a.post_slot)[1].owner is None
                    )
                    apply(game, destination)
                    apply(game, post_index(game, target.posts[-1]))
                    slot = game.selected_map.routes.index(target)
                    claim = CODEC.encode(
                        next(
                            RouteInteraction(
                                slot, 3 + 2 * endpoint + city.upgrade_city_type.index("Actions")
                            )
                            for endpoint, city in enumerate(target.cities)
                            if "Actions" in city.upgrade_city_type
                        )
                    )
                    apply(game, claim)
                    self.assertEqual(game.players[1].actions, 3)
                    self.assertEqual(game.players[1].paid_actions_spent_this_turn, 2)

    def test_ordinary_denial_preserved_when_permanent_move2_not_ready_or_no_donor(self):
        for options in ({"ready": False}, {"movable_donor": False}):
            game, target, _, _ = move2_fixture(3, 3, **options)
            block = post_index(game, target.posts[-1], PieceShape.MERCHANT)
            self.assertFalse(permanent_move2_bypass(game, block))
            self.assertTrue(
                any(
                    item.kind == "Deny" and item.action_index == block
                    for item in strategic_goal_candidates(game, legal(game), q)
                )
            )

    def test_actual_collector_uses_confirmed_block_without_epsilon_override(self):
        import torch

        from ai.ai_model import HansaNNOutput
        from tests import test_self_play_training as fixtures
        from training.self_play import ActionSelection, SelfPlayTrainer, TrainingConfig

        scores = torch.zeros((1, ACTION_SPACE_SIZE))
        for fixture in (
            lambda: terminal_fixture(2, 3),
            lambda: east_west_terminal_fixture(1, 3)[:2],
        ):
            game, route = fixture()
            index = post_index(game, route.posts[-1])
            for epsilon in (False, True):
                trainer = SelfPlayTrainer(
                    model=fixtures.TinyDualHead(),
                    config=TrainingConfig(
                        route_planning=True, max_actions=1, disable_move_action=False
                    ),
                )

                def choose(_scores, indices, _tier, groups=None, semantic_q_scores=None):
                    group = next(group for group in groups if index not in group)
                    return ActionSelection(
                        group[0], epsilon, 1, len(groups), group, (0.0,) * len(groups)
                    )

                with (
                    mock.patch("training.self_play.load_game", return_value=deepcopy(game)),
                    mock.patch.object(
                        trainer, "_model_outputs", return_value=HansaNNOutput(scores, scores)
                    ),
                    mock.patch.object(trainer, "_select_action", side_effect=choose),
                    mock.patch.object(trainer.optimizer, "step") as optimizer_step,
                ):
                    result = trainer.collect_game(
                        fixtures.STATE, evaluation=True, capture_action_limit=True
                    )
                optimizer_step.assert_not_called()
                self.assertEqual(result.strategic_response_choices, int(not epsilon))
                self.assertEqual(result.action_trace[0] == index, not epsilon)
                self.assertEqual(
                    result.decisions[0].adaptive_goal_kind, None if epsilon else "TerminalDeny"
                )


def east_west_terminal_fixture(m, n):
    owned, endpoints = {
        1: (("Stendal", "Brunswick", "Munster", "Arnheim"), ("Munster", "Minden")),
        2: (("Lubeck", "Waren", "Stettin", "Anklam", "Belgard", "Danzig"), ("Waren", "Mismar")),
        3: (("York", "Nottingham", "Coventry", "Oxford"), ("Coventry", "Cardiff")),
    }[m]
    game = create_headless_game(m, n, seed=431)
    rival = game.players[1]
    if m == 2:
        rival.perform_upgrade("Privilege")
    for name in owned:
        occupy_office(rival, next(c for c in game.selected_map.cities if c.name == name))
    route = next(
        r for r in game.selected_map.routes if {c.name for c in r.cities} == set(endpoints)
    )
    for post in route.posts[:-1]:
        spend_fixture_piece(rival, "square")
        post.claim(rival, "square")
    rival.general_stock_squares += rival.personal_supply_squares - 1
    rival.personal_supply_squares = 1
    rival.general_stock_circles += rival.personal_supply_circles
    rival.personal_supply_circles = 0
    rival.score = 12
    game.current_player.spend_action()
    validate_game(game)
    gap = next(c for c in route.cities if c.name not in owned)
    claim = CODEC.encode(
        RouteInteraction(game.selected_map.routes.index(route), 1 + route.cities.index(gap))
    )
    return game, route, claim


class EastWestTerminalDenialTests(TestCase):
    def test_actual_east_west_ending_deferral_all_nine_variants(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(map=m, players=n):
                    game, route, claim = east_west_terminal_fixture(m, n)
                    original = pickle.dumps(game)
                    block = terminal_denial_action(game, legal(game), q)
                    self.assertEqual(block, post_index(game, route.posts[-1]))
                    self.assertEqual(original, pickle.dumps(game))
                    self.assertEqual(
                        strategic_goal_candidates(game, legal(game), q)[0].kind, "TerminalDeny"
                    )
                    alternate = deepcopy(game)
                    target = alternate.selected_map.routes[game.selected_map.routes.index(route)]
                    finish_turn(alternate, target)
                    apply(alternate, post_index(alternate, target.posts[-1]))
                    apply(alternate, claim)
                    self.assertEqual(alternate.players[1].score, 20)
                    self.assertEqual(alternate.end_the_game(), [alternate.players[1]])
                    apply(game, block)
                    finish_turn(game, route)
                    self.assertNotIn(claim, legal(game))
                    self.assertFalse(game.game_end)

    def test_score_twelve_without_east_west_and_nonending_connection(self):
        game, _ = terminal_fixture(2, 3)
        game.players[1].score = 12
        self.assertIsNone(terminal_denial_action(game, legal(game), q))
        game, route, claim = east_west_terminal_fixture(1, 3)
        game.players[1].score = 11  # Actual claim with one controlled endpoint yields only 19.
        self.assertIsNone(terminal_denial_action(game, legal(game), q))
        finish_turn(game, route)
        apply(game, post_index(game, route.posts[-1]))
        apply(game, claim)
        self.assertEqual(game.players[1].score, 19)
        self.assertFalse(game.game_end)

    def test_second_east_west_gap_route_remains_unblocked(self):
        game, route, _ = east_west_terminal_fixture(1, 3)
        rival = game.players[1]
        alternate = next(
            r
            for r in game.selected_map.routes
            if {c.name for c in r.cities} == {"Minden", "Brunswick"}
        )
        for post in alternate.posts[:-1]:
            spend_fixture_piece(rival, "square")
            post.claim(rival, "square")
        rival.general_stock_squares -= 1
        rival.personal_supply_squares += 1
        validate_game(game)
        self.assertIsNone(terminal_denial_action(game, legal(game), q))
