"""Generate practice boards by legally playing toward full upgrade routes."""

from copy import deepcopy
from random import Random

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_config import GameConfiguration, human_players
from game.game_runner import legal_action_indices, select_progress_action
from game.structured_actions import PostInteraction, RouteInteraction
from game.turn_state import TurnPhase

ABILITIES = {"Keys", "Privilege", "Book", "Actions", "Bank"}


def available_upgrade_claims(game, legal):
    if game.game_end or game.turn_phase is not TurnPhase.ACTIONS:
        return
    seat = game.current_player_index
    for index in legal:
        action = DEFAULT_ACTION_CODEC.decode(index)
        if not isinstance(action, RouteInteraction) or action.interaction_slot < 3:
            continue
        route = game.selected_map.routes[action.route_slot]
        if not route.is_controlled_by(game.current_player):
            continue
        endpoint, choice = divmod(action.interaction_slot - 3, 2)
        city = route.cities[endpoint]
        if choice >= len(city.upgrade_city_type):
            continue
        upgrade = city.upgrade_city_type[choice]
        if upgrade not in ABILITIES:
            continue
        attribute = upgrade.lower()
        trial = deepcopy(game)
        player = trial.players[seat]
        before = getattr(player, attribute)
        before_index = player.keys_index if upgrade == "Keys" else None
        trial.apply_ai_action(index)
        after = getattr(player, attribute)
        after_index = player.keys_index if upgrade == "Keys" else None
        # Consecutive Keys spaces both have a 2x multiplier.
        if before != after or before_index != after_index:
            claim = {
                "seat": seat + 1,
                "route": [city.name for city in route.cities],
                "upgrade": upgrade,
                "action_index": index,
                "before": before,
                "after": after,
            }
            if upgrade == "Keys":
                claim["before_track_index"] = before_index
                claim["after_track_index"] = after_index
            yield claim


def upgrade_practice_positions(map_num, players, *, seed, count):
    results = []
    seen = set()
    # Crowded five-player boards can repeat the same reachable route/upgrade.
    # Extend only the search budget; earlier successful requests stay identical.
    for offset in range(40):
        game_seed = seed + offset
        game = GameConfiguration(
            map_num=map_num,
            player_count=players,
            player_controls=human_players(players),
            seed=game_seed,
        ).create_game()
        game.set_interactive_errors(False)
        rng = Random(game_seed)
        trace = []
        for _ in range(140):
            if game.game_end:
                break
            legal = legal_action_indices(game)
            if not legal:
                break
            for claim in available_upgrade_claims(game, legal):
                key = (tuple(claim["route"]), claim["upgrade"])
                if key in seen:
                    continue
                seen.add(key)
                results.append(({**claim, "action_trace": list(trace)}, deepcopy(game)))
                if len(results) == count:
                    return results
                # Save different boards, not multiple claims from the same board.
                break
            action = select_progress_action(game, legal, rng)
            game.apply_ai_action(action)
            trace.append(action)
    raise ValueError(
        f"Found only {len(results)} distinct claims for Map {map_num}, {players} players"
    )


EARLY_ROUND_LIMIT = 5
EARLY_SCORE_LIMIT = 5
EARLY_INTERACTION_LIMIT = 100


def _early_upgrade_alternative(game, legal, claim, route_slot, rng):
    """Verify a competing claim reward or productive placement, not just skipping."""
    alternatives = []
    for index in legal:
        if index == claim["action_index"]:
            continue
        action = DEFAULT_ACTION_CODEC.decode(index)
        if isinstance(action, RouteInteraction) and (
            action.route_slot != route_slot or action.interaction_slot > 0
        ):
            alternatives.append((0, index))
        elif isinstance(action, PostInteraction):
            route, post = game.post_context(action.post_slot)
            if route is not game.selected_map.routes[route_slot] and post.owner is None:
                alternatives.append((1, index))
    rng.shuffle(alternatives)
    alternatives.sort(key=lambda item: item[0])
    for _, index in alternatives:
        trial = deepcopy(game)
        trial.apply_ai_action(index)
        player = trial.players[claim["seat"] - 1]
        if getattr(player, claim["upgrade"].lower()) != claim["before"]:
            continue
        if claim["upgrade"] == "Keys" and player.keys_index != claim["before_track_index"]:
            continue
        return index
    return None


def generate_early_upgrade_claim(
    map_num,
    players,
    *,
    seed,
    seat=None,
    ability=None,
    use_mission_cards=False,
    use_emperors_favour=False,
    use_promo_markers=False,
):
    """Return one reachable early upgrade choice, or None within fixed search limits.

    The setup seed is exact, and the returned prefix consists only of legal actions.
    The target is used for board preparation, not to force the training decision.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("Choose a nonnegative integer setup seed")
    if seat is not None and not 1 <= seat <= players:
        raise ValueError("Choose a seat on this board")
    if ability is not None and ability not in ABILITIES:
        raise ValueError("Choose an existing upgrade ability")
    game = GameConfiguration(
        map_num=map_num,
        player_count=players,
        player_controls=human_players(players),
        seed=seed,
        use_mission_cards=use_mission_cards,
        use_emperors_favour=use_emperors_favour,
        use_promo_markers=use_promo_markers,
        randomize_starting_bonus_marker_locations=True,
    ).create_game()
    game.set_interactive_errors(False)
    rng = Random(seed)
    actor = rng.randrange(players) if seat is None else seat - 1
    targets = sorted(
        {
            (slot, upgrade)
            for slot, route in enumerate(game.selected_map.routes)
            if route.region is None and route.permanent_bonus_marker is None
            for city in route.cities
            for upgrade in city.upgrade_city_type
            if upgrade in ABILITIES and (ability is None or upgrade == ability)
        }
    )
    if not targets:
        return None
    route_slot, target_upgrade = rng.choice(targets)
    target = game.selected_map.routes[route_slot]
    trace = []
    for _ in range(EARLY_INTERACTION_LIMIT):
        leader = max(player.score for player in game.players)
        if game.game_end or game.round_number > EARLY_ROUND_LIMIT or leader > EARLY_SCORE_LIMIT:
            return None
        legal = legal_action_indices(game)
        if not legal:
            return None
        if game.current_player_index == actor and game.turn_phase is TurnPhase.ACTIONS:
            for claim in available_upgrade_claims(game, legal):
                action = DEFAULT_ACTION_CODEC.decode(claim["action_index"])
                if action.route_slot != route_slot or claim["upgrade"] != target_upgrade:
                    continue
                alternate = _early_upgrade_alternative(game, legal, claim, route_slot, rng)
                if alternate is None:
                    continue
                return (
                    {
                        **claim,
                        "stage": "early",
                        "setup_seed": seed,
                        "round": game.round_number,
                        "leader_points": leader,
                        "alternate_action_index": alternate,
                        "action_trace": trace,
                    },
                    game,
                )

        placements = []
        if game.turn_phase is TurnPhase.ACTIONS:
            for index in legal:
                action = DEFAULT_ACTION_CODEC.decode(index)
                if isinstance(action, PostInteraction):
                    route, post = game.post_context(action.post_slot)
                    if post.owner is None:
                        placements.append((index, route))
        wanted = [
            index
            for index, route in placements
            if game.current_player_index == actor and route is target
        ]
        if wanted:
            index = rng.choice(wanted)
        elif game.round_number == 1 and placements:
            index = rng.choice(placements)[0]
        else:
            index = select_progress_action(game, legal, rng)
        game.apply_ai_action(index)
        trace.append(index)
    return None
