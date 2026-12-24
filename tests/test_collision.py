"""Ground-truth collision check, used to cross-check every solver.

find_errors() is written on purpose without using any solver code or
src/solution_validator.py, so a bug there cannot hide itself here.
"""

import random

import pytest

import src.register_solvers  # noqa: F401
from src.movingai_parser import MovingAIMap
from src.prioritized import prioritized_planning
from src.solution_validator import validate_solution
from src.solver_registry import get_all_solvers


def grid(*rows):
    return MovingAIMap(
        width=len(rows[0]),
        height=len(rows),
        grid=[[cell == "." for cell in row] for row in rows],
    )


def find_errors(map_data, paths, starts, goals):
    """Return a list of everything that is wrong with a solution."""
    if set(paths) != set(starts):
        return ["wrong set of robots"]
    if any(len(path) == 0 for path in paths.values()):
        return ["empty path"]

    # Robots that finish early stay on their goal, so make all paths equally
    # long by repeating the last cell.
    length = max(len(path) for path in paths.values())
    full = {
        agent: list(path) + [path[-1]] * (length - len(path))
        for agent, path in paths.items()
    }
    errors = []

    for agent, path in full.items():
        if path[0] != starts[agent]:
            errors.append(f"robot {agent}: wrong start")
        if path[-1] != goals[agent]:
            errors.append(f"robot {agent}: wrong goal")
        for t, (x, y) in enumerate(path):
            if not map_data.is_walkable(x, y):
                errors.append(f"robot {agent}: wall at time {t}")
            if t > 0:
                before_x, before_y = path[t - 1]
                if max(abs(x - before_x), abs(y - before_y)) > 1:
                    errors.append(f"robot {agent}: illegal move at time {t}")

    agents = list(full)
    for i, a in enumerate(agents):
        for b in agents[i + 1:]:
            for t in range(length):
                if full[a][t] == full[b][t]:
                    errors.append(f"robots {a}, {b}: vertex at time {t}")
                elif t > 0 and (
                    full[a][t] == full[b][t - 1]
                    and full[b][t] == full[a][t - 1]
                ):
                    errors.append(f"robots {a}, {b}: swap at time {t}")
    return errors


OPEN = grid("...", "...", "...")


def check(paths, map_data=OPEN):
    """Check paths using their own endpoints as starts and goals."""
    return find_errors(
        map_data,
        paths,
        {agent: path[0] for agent, path in paths.items()},
        {agent: path[-1] for agent, path in paths.items()},
    )


def test_accepts_a_correct_solution():
    assert check({0: [(0, 0), (1, 0)], 1: [(0, 2), (1, 2), (2, 2)]}) == []


def test_diagonal_moves_are_allowed():
    assert check({0: [(0, 0), (1, 1)]}) == []
    assert check({0: [(0, 0), (1, 1)]}, grid(".@", "@.")) == []  # sneaking
    assert check({0: [(0, 0), (1, 1)], 1: [(1, 0), (0, 1)]}) == []  # crossing


def test_following_and_rotating_are_allowed():
    assert check({0: [(1, 0), (2, 0)], 1: [(0, 0), (1, 0)]}) == []
    assert check({
        0: [(0, 0), (1, 0)],
        1: [(1, 0), (1, 1)],
        2: [(1, 1), (0, 1)],
        3: [(0, 1), (0, 0)],
    }) == []


@pytest.mark.parametrize("paths, message", [
    ({0: [(0, 1), (1, 1), (2, 1)], 1: [(1, 0), (1, 1), (1, 2)]},
     "robots 0, 1: vertex at time 1"),
    ({0: [(0, 0), (1, 0)], 1: [(1, 0), (0, 0)]},
     "robots 0, 1: swap at time 1"),
    # Robot 0 is parked on (1, 0) when robot 1 drives through it.
    ({0: [(1, 0)], 1: [(0, 0), (1, 0), (2, 0)]},
     "robots 0, 1: vertex at time 1"),
    ({0: [(0, 0), (1, 1)], 1: [(1, 1), (0, 0)]},
     "robots 0, 1: swap at time 1"),
    ({0: [(0, 0), (2, 0)]}, "robot 0: illegal move at time 1"),
    ({0: [(0, 0), (1, 2)]}, "robot 0: illegal move at time 1"),
    ({0: [(0, 0), (-1, 0)]}, "robot 0: wall at time 1"),
])
def test_detects_errors(paths, message):
    assert check(paths) == [message]


def test_detects_missing_robot_and_wrong_endpoints():
    starts, goals = {0: (0, 0), 1: (2, 2)}, {0: (1, 0), 1: (2, 2)}
    assert find_errors(OPEN, {0: [(0, 0), (1, 0)]}, starts, goals) == [
        "wrong set of robots"
    ]
    paths = {0: [(0, 1), (1, 1)], 1: [(2, 2)]}
    assert find_errors(OPEN, paths, starts, goals) == [
        "robot 0: wrong start", "robot 0: wrong goal"
    ]


def passes_a_corner(map_data, path):
    """Does a diagonal move of this path touch the corner of an obstacle?"""
    return any(
        not map_data.is_walkable(x1, y2) or not map_data.is_walkable(x2, y1)
        for (x1, y1), (x2, y2) in zip(path, path[1:])
    )


def solvable_instances(count, seed=2026):
    """Small random problems that every solver must be able to solve."""
    rng = random.Random(seed)
    while count > 0:
        map_data = grid(*(
            "".join("@" if rng.random() < 0.15 else "." for _ in range(6))
            for _ in range(6)
        ))
        cells = [
            (x, y) for x in range(6) for y in range(6)
            if map_data.is_walkable(x, y)
        ]
        starts = dict(enumerate(rng.sample(cells, 5)))
        goals = dict(enumerate(rng.sample(cells, 5)))
        # CBS never stops on unsolvable problems, so keep only problems with a
        # known solution. It must not pass a corner, so that solvers which
        # forbid this can also be checked for collisions.
        paths = prioritized_planning(map_data, starts, goals)
        if paths is not None and not any(
            passes_a_corner(map_data, path) for path in paths.values()
        ):
            count -= 1
            yield map_data, starts, goals


@pytest.mark.parametrize("name", sorted(get_all_solvers()))
def test_every_registered_solver_is_collision_free(name):
    solver = get_all_solvers()[name]
    for map_data, starts, goals in solvable_instances(40):
        paths = solver(map_data, starts, goals)
        assert paths is not None
        assert find_errors(map_data, paths, starts, goals) == []
        # The validator used by the benchmark must agree.
        assert validate_solution(
            map_data, paths, starts, goals, diagonal=True
        ).valid
