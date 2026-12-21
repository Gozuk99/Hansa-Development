"""Immutable seeded HTN fixtures shared by archive and review tests."""

from functools import cache
from unittest.mock import patch

from game.action_codec import DEFAULT_ACTION_CODEC
from game.action_schema import BONUS_MARKER_SLOT_BY_TYPE
from game.game_runner import run_game, select_progress_action
from game.structured_actions import BonusMarkerInteraction
from notation.export_base import export_base_game


@cache
def base_seed_124_record():
    return run_game(1, 3, 124).replay_record()


@cache
def base_seed_124_htn():
    return export_base_game(base_seed_124_record())


@cache
def favour_htn(seed, purchase):
    from tests.test_htn_favour_export import play_ef_fixture

    record, _ = play_ef_fixture(seed, purchase)
    return export_base_game(record)


@cache
def east_seed_185_htn():
    return export_base_game(run_game(2, 3, 185).replay_record())


@cache
def base_seed_129_develop_record():
    """Same deterministic Develop Ability fixture used by export and analytics tests."""
    develop = DEFAULT_ACTION_CODEC.encode(
        BonusMarkerInteraction(BONUS_MARKER_SLOT_BY_TYPE["UpgradeAbility"])
    )

    def choose(game, legal, rng):
        return develop if develop in legal else select_progress_action(game, legal, rng)

    with patch("game.game_runner.select_progress_action", side_effect=choose):
        return run_game(1, 3, 129).replay_record()


@cache
def base_seed_129_develop_htn():
    return export_base_game(base_seed_129_develop_record())
