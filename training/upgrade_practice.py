"""Generate practice boards by legally playing toward full upgrade routes."""

from copy import deepcopy
from random import Random

from game.action_codec import DEFAULT_ACTION_CODEC
from game.game_config import GameConfiguration, human_players
from game.game_runner import legal_action_indices, select_progress_action
from game.structured_actions import RouteInteraction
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
