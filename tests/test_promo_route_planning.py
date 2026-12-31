"""Verify public-marker multiset planning without hidden identity leakage."""

from copy import deepcopy
from unittest import TestCase

import torch
from ai.observation_encoder import ObservationEncoder
from game.adaptive_route_candidates import generate_route_candidates
from game.game_config import GameConfiguration, human_players
from game.loaded_state_validation import validate_loaded_game
from game.route_planning import _observer_knowledge, step_matches
from training.balanced_state_generator import BonusMarkerSetup, bonus_marker_configuration
from tests.test_adaptive_route_candidates import fixture, hidden_pair, raw_legal


class PromoRoutePlanningTests(TestCase):
    def test_public_manual_multiset_all_cells(self):
        encoder = ObservationEncoder()
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                for mode in (BonusMarkerSetup.MIXED, BonusMarkerSetup.ALL_PROMOS):
                    with self.subTest(map=m, players=n, mode=mode):
                        g, target, ability = fixture(m, n)
                        enabled, selection, supply = bonus_marker_configuration(mode, 124)
                        g.selected_map.bonus_marker_pool[:] = supply
                        g.route_planning_standard_supply = False
                        g.configuration = GameConfiguration(
                            map_num=m,
                            player_count=n,
                            player_controls=human_players(n),
                            use_mission_cards=m == 1,
                            use_promo_markers=enabled,
                            promo_marker_mode=selection,
                            promo_markers=supply,
                        )
                        a, b = hidden_pair(g)
                        self.assertTrue(
                            torch.equal(encoder.build(a).features, encoder.build(b).features)
                        )
                        before = encoder.build(a).features.clone()

                        def candidates(board):
                            return generate_route_candidates(
                                board,
                                requested_routes=(target,),
                                requested_ability=ability,
                                legal_for_board=raw_legal,
                            )

                        first = candidates(a)
                        self.assertEqual(first, candidates(b))
                        self.assertTrue(torch.equal(before, encoder.build(a).features))
                        proof = next(
                            c for c in first if c.status == "certified" and c.method == "move"
                        )
                        for g0 in (a, b):
                            c = deepcopy(g0)
                            for binding in proof.bindings:
                                self.assertTrue(step_matches(c, binding, raw_legal(c)))
                                c.apply_ai_action(binding.action_index)
                            validate_loaded_game(c)
                            self.assertEqual(sum(proof.upgrades_delta), 1)

    def test_unknown_composition_uses_public_caps_not_hidden_selection(self):
        for m in (1, 2, 3):
            for n in (3, 4, 5):
                with self.subTest(m=m, n=n):
                    a, target, ability = fixture(m, n)
                    b = deepcopy(a)
                    for g, mode in ((a, BonusMarkerSetup.MIXED), (b, BonusMarkerSetup.ALL_PROMOS)):
                        enabled, _, supply = bonus_marker_configuration(mode, 124)
                        g.route_planning_standard_supply = False
                        g.selected_map.bonus_marker_pool[:] = supply
                        g.configuration = GameConfiguration(
                            map_num=m,
                            player_count=n,
                            player_controls=human_players(n),
                            use_mission_cards=m == 1,
                            use_promo_markers=enabled,
                            promo_marker_mode="random",
                        )
                        validate_loaded_game(g)
                    self.assertNotEqual(
                        a.selected_map.bonus_marker_pool, b.selected_map.bonus_marker_pool
                    )
                    self.assertEqual(_observer_knowledge(a, 0), _observer_knowledge(b, 0))

                    def candidates(g):
                        return generate_route_candidates(
                            g,
                            requested_routes=(target,),
                            requested_ability=ability,
                            legal_for_board=raw_legal,
                        )

                    self.assertTrue(candidates(a))
                    self.assertEqual(candidates(a), candidates(b))
