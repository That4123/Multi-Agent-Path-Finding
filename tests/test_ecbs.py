import time
from math import sqrt

import pytest

from src.benchmark_runner import execute_solver
from src.ecbs import (
    _Constraint, _FocalQueue, _focal_path, _goal_distances, _scan_conflicts,
    independent_lower_bound, solve_ecbs,
)
from src.movingai_parser import MovingAIMap
from src.solution_metrics import solution_cost
from src.solution_validator import validate_solution


def grid(*rows):
    return MovingAIMap(len(rows[0]), len(rows), [[cell == '.' for cell in row] for row in rows])


def test_focal_filters_by_cost_and_reports_bound_before_pop():
    queue = _FocalQueue(1.2)
    discarded = queue.push("discarded", 8, 8, (0,))
    queue.discard(discarded)
    queue.push("best bound", 10, 12, (2,))
    queue.push("too costly at first", 11, 13, (0,))
    queue.push("preferred within bound", 11, 12, (1,))

    assert queue.pop() == ("preferred within bound", 10)
    assert queue.pop() == ("best bound", 10)
    assert queue.pop() == ("too costly at first", 11)


def test_focal_rechecks_eligibility_when_the_bound_drops():
    queue = _FocalQueue(1.2)
    queue.push("first", 10, 11, (0,))
    queue.push("later", 11, 13, (1,))
    assert queue.pop() == ("first", 10)
    queue.push("new minimum", 8, 9, (2,))
    assert queue.pop() == ("new minimum", 8)
    assert queue.pop() == ("later", 11)


def test_scan_counts_repeated_collisions_as_one_pair_and_uses_stay_at_target():
    paths = {"a": [(0, 0)], "b": [(1, 0), (0, 0), (0, 0), (1, 0)]}
    conflict, count = _scan_conflicts(paths)
    assert conflict.first == _Constraint("a", 1, (0, 0))
    assert conflict.second == _Constraint("b", 1, (0, 0))
    assert count == 1


def test_scan_splits_a_swap_into_two_directed_constraints():
    conflict, count = _scan_conflicts({0: [(0, 0), (1, 0)], 1: [(1, 0), (0, 0)]})
    assert conflict.first == _Constraint(0, 0, (0, 0), (1, 0))
    assert conflict.second == _Constraint(1, 0, (1, 0), (0, 0))
    assert count == 1


@pytest.mark.parametrize("constraint", [
    _Constraint(0, 2, (1, 0)),
    _Constraint(0, 2, (1, 0), (1, 0)),
])
def test_focal_path_cannot_stop_before_a_future_goal_constraint(constraint):
    map_data = grid("..")
    goal = (1, 0)
    result = _focal_path(
        map_data, (0, 0), goal, [constraint], [],
        _goal_distances(map_data, goal, False), 1, False, 7, 2,
    )
    assert result.path[-1] == goal
    assert result.cost == result.lower_bound == 3


@pytest.mark.parametrize("weight", [1, 1.01, 1.05, 1.10, 1.20, 1.50])
@pytest.mark.parametrize("map_data,starts,goals,diagonal,optimum", [
    (grid("...", "...", "..."), {0: (0, 1), 1: (1, 0)}, {0: (2, 1), 1: (1, 2)}, False, 5),
    (grid("..", ".."), {0: (0, 0), 1: (1, 0)}, {0: (1, 0), 1: (0, 0)}, False, 4),
    (grid("..", ".."), {0: (0, 0)}, {0: (1, 1)}, True, sqrt(2)),
])
def test_ecbs_returns_valid_paths_with_bounded_soc(map_data, starts, goals, diagonal, optimum, weight):
    paths = solve_ecbs(map_data, starts, goals, w=weight, diagonal=diagonal)
    assert paths is not None
    result = validate_solution(map_data, paths, starts, goals, diagonal)
    assert result.valid, result.errors
    soc = solution_cost(paths, diagonal)
    assert soc >= optimum - 1e-9
    assert soc <= weight * optimum + 1e-9


def test_ecbs_rejects_corner_cutting_and_impossible_swap():
    assert solve_ecbs(grid(".#", "#."), {0: (0, 0)}, {0: (1, 1)}) == {0: [(0, 0), (1, 1)]}
    assert solve_ecbs(
        grid(".#", "#."), {0: (0, 0)}, {0: (1, 1)}, allow_corner_cutting=False
    ) is None
    assert solve_ecbs(grid(".."), {0: (0, 0), 1: (1, 0)}, {0: (1, 0), 1: (0, 0)}) is None


def test_ecbs_handles_agent_already_at_goal_and_independent_bound():
    map_data = grid("..", "..")
    starts = {0: (0, 0), "other": (1, 0)}
    goals = {0: (0, 0), "other": (1, 1)}
    assert solve_ecbs(map_data, starts, goals)[0] == [(0, 0)]
    assert independent_lower_bound(map_data, starts, goals) == 1


def _large_result(map_data, starts, goals):
    return {0: [(i, 0) for i in range(100_000)]}


def _slow_solver(map_data, starts, goals):
    time.sleep(3)
    return {}


def test_spawn_drains_large_result_before_join():
    status, paths, _, error = execute_solver(_large_result, None, {}, {}, timeout_sec=10)
    assert status == "OK", error
    assert len(paths[0]) == 100_000


def test_spawn_reports_a_real_timeout():
    status, paths, _, _ = execute_solver(_slow_solver, None, {}, {}, timeout_sec=0.1)
    assert status == "TIMEOUT"
    assert paths is None
