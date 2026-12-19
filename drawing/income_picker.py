"""Mouse controls for choosing exactly how many pieces to take as Income."""

import pygame


class IncomePicker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.is_open = False
        self.amount = (0, 0)
        self.buttons = {}

    def draw(self, screen, font, panel, choices, draw_button):
        if not choices:
            self.reset()
            return
        self.buttons.clear()

        def button(key, label, x, y, width):
            rect = pygame.Rect(panel.x + x, panel.y + y, width, 20)
            draw_button(rect, label)
            self.buttons[key] = rect

        if not self.is_open:
            button("open", "Custom Income", 140, 10, 130)
            return

        for index, name in enumerate(("Traders", "Merchants")):
            y = 108 + 32 * index
            label = font.render(f"{name}: {self.amount[index]}", True, (30, 25, 20))
            screen.blit(label, (panel.x + 10, panel.y + y))
            for change, symbol, x in ((-1, "-", 140), (1, "+", 186)):
                candidate = tuple(
                    value + (change if i == index else 0) for i, value in enumerate(self.amount)
                )
                if candidate == (0, 0) or candidate in choices:
                    button(candidate, symbol, x, y, 38)

        if self.amount in choices:
            button("take", "Take Income", 10, 180, 110)
        button("cancel", "Cancel", 130, 180, 85)

    def click(self, position, mouse_button):
        """Return (consumed, selected_pair); an open picker is modal for moves."""
        key = (
            next(
                (key for key, rect in self.buttons.items() if rect.collidepoint(position)),
                None,
            )
            if mouse_button == 1
            else None
        )
        if key == "open":
            self.is_open = True
        elif key == "take":
            amount = self.amount
            self.reset()
            return True, amount
        elif key == "cancel":
            self.reset()
            return True, None
        elif isinstance(key, tuple):
            self.amount = key
        return self.is_open, None
