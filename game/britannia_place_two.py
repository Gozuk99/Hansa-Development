"""Plan the optional Britannia marker without taking pieces from the board."""

from itertools import combinations


def is_regional_destination(post, shape):
    return post.region in ("Scotland", "Wales") and post.required_shape in (None, shape)


def plan_britannia_place_two(game, requested_circles):
    """Choose the first playable pair in the existing stock and board order."""
    if not 0 <= requested_circles <= 2:
        return None
    player = game.current_player
    all_posts = [post for route in game.selected_map.routes for post in route.posts]
    board_circles = [
        post for post in all_posts if post.owner is player and post.owner_piece_shape == "circle"
    ]
    board_squares = [
        post for post in all_posts if post.owner is player and post.owner_piece_shape == "square"
    ]
    pools = (
        ("general_stock", player.general_stock_squares, player.general_stock_circles),
        ("personal_supply", player.personal_supply_squares, player.personal_supply_circles),
        ("board", len(board_squares), len(board_circles)),
    )
    remaining = 2
    quotas = []
    for _, squares, circles in pools:
        quota = min(remaining, squares + circles)
        quotas.append(quota)
        remaining -= quota
    if remaining:
        return None
    empty = [
        post for post in all_posts if not post.is_owned() and post.region in ("Scotland", "Wales")
    ]
    if len(empty) + quotas[2] < 2:
        return None

    for first in range(quotas[0] + 1):
        for second in range(quotas[1] + 1):
            third = requested_circles - first - second
            if not 0 <= third <= quotas[2]:
                continue
            allocations = (first, second, third)
            if any(
                count > circles or quota - count > squares
                for (_, squares, circles), quota, count in zip(pools, quotas, allocations)
            ):
                continue
            supply = tuple(
                (shape, source, None)
                for (source, _, _), quota, count in zip(pools[:2], quotas[:2], allocations[:2])
                for shape in (("circle",) * count + ("square",) * (quota - count))
            )
            for circles in combinations(board_circles, third):
                for squares in combinations(board_squares, quotas[2] - third):
                    vacated = circles + squares
                    board = tuple((post.owner_piece_shape, "board", post) for post in vacated)
                    pair = supply + board
                    targets = (*empty, *vacated)
                    if any(
                        left is not right
                        and is_regional_destination(left, pair[0][0])
                        and is_regional_destination(right, pair[1][0])
                        for left in targets
                        for right in targets
                    ):
                        return pair
    return None
