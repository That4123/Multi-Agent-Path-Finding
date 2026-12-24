"""Tests for Prioritized Planning and the independent lower bound."""

from math import sqrt

import pytest

import src.register_solvers  # noqa: F401
from src.movingai_parser import MovingAIMap
from src.prioritized import independent_lower_bound, prioritized_planning
from src.solution_metrics import path_cost, solution_cost
from src.solution_validator import validate_solution
from src.solver_registry import get_solver


def grid(*rows):
    return MovingAIMap(
        width=len(rows[0]),
        height=len(rows),
        grid=[[cell == "." for cell in row] for row in rows],
    )


OPEN = grid("...", "...", "...")
CORRIDOR = grid("...")


def test_later_robot_gives_way():
    starts, goals = {0: (0, 1), 1: (1, 0)}, {0: (2, 1), 1: (1, 2)}
    paths = prioritized_planning(OPEN, starts, goals)
    assert paths[0] == [(0, 1), (1, 1), (2, 1)]  # first robot: cheapest path
    # Second robot: 2 diagonal moves around the first one instead of 2 straight.
    assert path_cost(paths[1]) == pytest.approx(2 * sqrt(2))
    assert independent_lower_bound(OPEN, starts, goals) == 4
    assert solution_cost(paths) == pytest.approx(2 + 2 * sqrt(2))


def test_result_depends_on_the_order():
    # Robot 1 must drive past the goal of robot 0.
    starts, goals = {0: (1, 0), 1: (0, 0)}, {0: (1, 0), 1: (2, 0)}
    map_data = grid("...", "@@.")
    assert prioritized_planning(map_data, starts, goals, order=[0, 1]) is None

    paths = prioritized_planning(map_data, starts, goals, order=[1, 0])
    assert paths[1] == [(0, 0), (1, 0), (2, 0)]
    assert paths[0] == [(1, 0), (2, 1), (1, 0)]
    assert list(paths) == [0, 1]  # same order as starts


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_incomplete_on_a_solvable_problem(order):
    # Two neighbours must swap places at the end of a corridor. Robot 0 has to
    # hide in the pocket (1, 1), and robot 1 has to drive further than its goal
    # to let robot 0 out again. Here the first robot never gives way.
    map_data = grid("....", "@.@@")
    starts, goals = {0: (2, 0), 1: (3, 0)}, {0: (3, 0), 1: (2, 0)}
    solution = {
        0: [(2, 0), (1, 1), (2, 0), (3, 0)],
        1: [(3, 0), (2, 0), (1, 0), (2, 0)],
    }
    assert validate_solution(map_data, solution, starts, goals).valid
    assert prioritized_planning(map_data, starts, goals, order=order) is None


def test_two_robots_with_the_same_start_or_goal():
    assert prioritized_planning(
        CORRIDOR, {0: (0, 0), 1: (0, 0)}, {0: (1, 0), 1: (2, 0)}
    ) is None
    assert prioritized_planning(
        CORRIDOR, {0: (0, 0), 1: (1, 0)}, {0: (2, 0), 1: (2, 0)}
    ) is None


def test_lower_bound_ignores_other_robots():
    starts, goals = {0: (0, 0), 1: (2, 0)}, {0: (2, 0), 1: (0, 0)}
    assert prioritized_planning(CORRIDOR, starts, goals) is None
    assert independent_lower_bound(CORRIDOR, starts, goals) == 4


def test_lower_bound_uses_diagonal_moves():
    bound = independent_lower_bound(OPEN, {0: (0, 0)}, {0: (2, 1)})
    assert bound == pytest.approx(1 + sqrt(2))


def test_lower_bound_with_unreachable_goal():
    assert independent_lower_bound(grid(".@."), {0: (0, 0)}, {0: (2, 0)}) is None


def test_invalid_input():
    with pytest.raises(ValueError):
        prioritized_planning(OPEN, {0: (0, 0)}, {1: (1, 1)})
    with pytest.raises(ValueError):
        independent_lower_bound(OPEN, {0: (0, 0)}, {1: (1, 1)})
    for order in ([], [0, 0], [0, 1]):
        with pytest.raises(ValueError):
            prioritized_planning(OPEN, {0: (0, 0)}, {0: (1, 1)}, order=order)


def test_registered_for_the_benchmark():
    assert get_solver("PrioritizedPlanning") is prioritized_planning
