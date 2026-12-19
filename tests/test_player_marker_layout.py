import unittest
from types import SimpleNamespace
from unittest.mock import patch

from drawing import drawing_utils


class PlayerMarkerLayoutTests(unittest.TestCase):
    def test_all_held_markers_fit_inside_the_panel_without_overlapping(self):
        for count in (1, 11, 12, 15):
            with self.subTest(count=count):
                markers = [object() for _ in range(count)]
                player = SimpleNamespace(order=2, bonus_markers=markers)
                board = drawing_utils.player_board_layout(100, player)
                with patch.object(drawing_utils, "draw_board_bonus_markers") as draw:
                    drawing_utils.draw_bonus_markers_section(None, board)
                self.assertEqual([call.args[1] for call in draw.call_args_list], markers)
                previous_right = board.x
                for call in draw.call_args_list:
                    x, y = call.args[2]
                    radius = call.kwargs.get("radius", 30)
                    self.assertGreaterEqual(x - radius, previous_right)
                    self.assertLessEqual(y + radius, board.y + board.height)
                    previous_right = x + radius
                self.assertLessEqual(previous_right, board.x + board.width)
                if count == 1:
                    self.assertEqual(draw.call_args.args[2][0], board.x + 40)
