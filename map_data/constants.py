CIRCLE_RADIUS = 20
SQUARE_SIZE = 26
BUFFER = 10  # Buffer around the rectangle
SPACING = 10  # Increased spacing between the shapes

MAX_CITIES = 30
MAX_ROUTES = 40
MAX_POSTS = 121

# The input order is part of seeded starting marker assignment.
STARTING_BONUS_MARKER_TYPES = ("Move3", "SwapOffice", "PlaceAdjacent")

# Alphabetized Color variables
BLACK = (0, 0, 0)
BLACKISH_BROWN = (130, 100, 80)
BLUE = (0, 0, 255)
DARK_BLUE = (0, 105, 148)
DARK_GREEN = (34, 139, 34)
DARK_RED = (139, 0, 0)
GREEN = (0, 255, 0)
GREY = (128, 128, 128)
ORANGE = (255, 165, 0)
PINK = (255, 192, 203)
PURPLE = (128, 0, 128)
RED = (255, 0, 0)
TAN = (210, 180, 140)
WHITE = (255, 255, 255)
YELLOW = (255, 255, 0)

COLOR_NAMES = {
    BLACK: "BLACK",
    BLACKISH_BROWN: "BLACKISH_BROWN",
    BLUE: "BLUE",
    DARK_BLUE: "DARK_BLUE",
    DARK_GREEN: "DARK_GREEN",
    DARK_RED: "DARK_RED",
    GREEN: "GREEN",
    GREY: "GREY",
    ORANGE: "ORANGE",
    PINK: "PINK",
    PURPLE: "PURPLE",
    RED: "RED",
    TAN: "TAN",
    WHITE: "WHITE",
    YELLOW: "YELLOW",
}

CITY_KEYS_MAX_VALUES = [1, 2, 2, 3, 4]
PRIVILEGE_COLORS = ["WHITE", "ORANGE", "PINK", "BLACK"]
BOOK_OF_KNOWLEDGE_MAX_VALUES = [2, 3, 4, 5]
ACTIONS_MAX_VALUES = [2, 3, 3, 4, 4, 5]
# 50 is the engine's numeric sentinel for the final "C" (complete/all) space.
BANK_MAX_VALUES = [3, 5, 7, 50]

UPGRADE_METHODS_MAP = {
    "keys": "upgrade_keys",
    "actions": "upgrade_actions",
    "privilege": "upgrade_privilege",
    "book": "upgrade_book",
    "bank": "upgrade_bank",
}
UPGRADE_MAX_VALUES = {
    "keys": CITY_KEYS_MAX_VALUES[-1],
    "privilege": PRIVILEGE_COLORS[-1],
    "book": BOOK_OF_KNOWLEDGE_MAX_VALUES[-1],
    "actions": ACTIONS_MAX_VALUES[-1],
    "bank": BANK_MAX_VALUES[-1],
}
