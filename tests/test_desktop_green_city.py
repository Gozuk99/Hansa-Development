import unittest
from unittest.mock import Mock, patch

from drawing.drawing_utils import draw_end_turn
from drawing.game_window import GameWindow
from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import GREEN_CITY_SLOT_START, green_city_catalogue
from game.game_runner import create_headless_game
from game.game_actions import InvalidActionError
from game.structured_actions import CityInteraction
from notation.recorded_action import GREEN_CITY_SKIP_INDEX


class DesktopGreenCityTests(unittest.TestCase):
    def test_direct_click_uses_square_and_desktop_skip_leaves_model_mask_unchanged(self):
        window = GameWindow.__new__(GameWindow)
        game = window.game = create_headless_game(2, 3, seed=124)
        window.live_rollouts = Mock()
        window._htn_actions = []
        player = game.current_player
        game.waiting_for_bm_green_city = True
        player.personal_supply_squares = 1
        player.personal_supply_circles = 1
        city, _ = green_city_catalogue(game.selected_map.cities)[0]
        position = (city.x_pos + city.width // 2, city.y_pos + city.height // 2)
        square = DEFAULT_ACTION_CODEC.encode(CityInteraction(GREEN_CITY_SLOT_START))
        circle = DEFAULT_ACTION_CODEC.encode(CityInteraction(GREEN_CITY_SLOT_START + 1))

        self.assertTrue(game.ai_action_mask()[circle])
        self.assertFalse(game.ai_action_mask()[GREEN_CITY_SKIP_INDEX])
        desktop = window.legal_actions()
        self.assertNotIn(circle, desktop)
        self.assertIn(GREEN_CITY_SKIP_INDEX, desktop)
        with (
            patch("drawing.drawing_utils.draw_shape"),
            patch("drawing.drawing_utils.draw_text") as draw_text,
        ):
            draw_end_turn(Mock(), game)
        self.assertEqual([call.args[1] for call in draw_text.call_args_list], ["Skip", "Bonus"])
        self.assertEqual(window._model_actions(desktop), desktop[:-1])
        self.assertEqual(window.action_for_click(position, 1, desktop), square)
        self.assertIsNone(window.action_for_click(position, 3, desktop))

        player.personal_supply_squares = 0
        self.assertEqual(window.legal_actions(), [GREEN_CITY_SKIP_INDEX])
        self.assertIsNone(window.action_for_click(position, 1, window.legal_actions()))
        window._apply_action(GREEN_CITY_SKIP_INDEX)
        self.assertFalse(game.waiting_for_bm_green_city)
        self.assertEqual(player.personal_supply_circles, 1)
        self.assertEqual(window._htn_actions, [GREEN_CITY_SKIP_INDEX])

    def test_existing_tribute_response_resolves_before_green_city_skip(self):
        window = GameWindow.__new__(GameWindow)
        game = window.game = create_headless_game(2, 3, seed=124)
        recipient = game.players[1]
        game.waiting_for_bm_green_city = True
        game.pending_tribute_income_owners = [recipient]
        game.active_player = 1

        engine = [index for index, enabled in enumerate(game.ai_action_mask()) if enabled]
        self.assertTrue(engine)
        self.assertEqual(window.legal_actions(), engine)
        self.assertNotIn(GREEN_CITY_SKIP_INDEX, engine)
        with self.assertRaisesRegex(InvalidActionError, "No green-city bonus"):
            game.decline_green_city_bonus()
        game.apply_ai_action(engine[0])
        self.assertFalse(game.pending_tribute_income_owners)
        self.assertTrue(game.green_city_bonus_active)
        self.assertIn(GREEN_CITY_SKIP_INDEX, window.legal_actions())
