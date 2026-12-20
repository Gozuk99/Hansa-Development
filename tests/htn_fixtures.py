"""Immutable seeded HTN fixtures shared by archive and review tests."""

from functools import cache

from game.game_runner import run_game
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
