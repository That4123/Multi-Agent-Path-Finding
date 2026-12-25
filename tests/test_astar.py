"""Tests for Space-Time A* and the Reservation Table."""

import itertools
import random
from math import sqrt

import pytest

from src.movingai_parser import MovingAIMap
from src.solution_metrics import path_cost
from src.space_time_astar import (
    ReservationTable,
    distances_to_goal,
    space_time_astar,
)


def grid(*rows):
    return MovingAIMap(
        width=len(rows[0]),
        height=len(rows),
        grid=[[cell == "." for cell in row] for row in rows],
    )


def reserved(*paths):
    table = ReservationTable()
    for path in paths:
        table.reserve(path)
    return table


def test_heuristic_goes_around_walls():
    distances = distances_to_goal(grid("...", ".@.", ".@."), (2, 2))
    assert distances[(2, 2)] == 0
    # 2 straight and 2 diagonal moves; without the walls it would be 2.
    assert distances[(0, 2)] == pytest.approx(2 + 2 * sqrt(2))
    assert (1, 1) not in distances


def test_shortest_path_without_other_robots():
    path = space_time_astar(grid("..."), (0, 0), (2, 0))
    assert path == [(0, 0), (1, 0), (2, 0)]


def test_start_equals_goal():
    assert space_time_astar(grid("..."), (1, 0), (1, 0)) == [(1, 0)]


def test_moves_diagonally():
    path = space_time_astar(grid("...", "...", "..."), (0, 0), (2, 2))
    assert path == [(0, 0), (1, 1), (2, 2)]


@pytest.mark.parametrize("rows", [
    (".@", ".."),  # past the corner of one obstacle
    ("..", "@."),
    (".@", "@."),  # between two obstacles
])
def test_sneaks_past_obstacles(rows):
    map_data = grid(*rows)
    assert space_time_astar(map_data, (0, 0), (1, 1)) == [(0, 0), (1, 1)]
    assert distances_to_goal(map_data, (1, 1))[(0, 0)] == sqrt(2)


def test_takes_the_cheapest_path_not_the_fastest():
    # The other robot zigzags in front of us. We can zigzag too: 4 timesteps,
    # but 4 diagonal moves cost 5.66. Waiting once and driving straight takes
    # 5 timesteps and costs only 5.
    table = reserved([(1, 1), (1, 0), (2, 1), (3, 0), (3, 1)])
    path = space_time_astar(grid(".....", "....."), (0, 0), (4, 0), table)
    assert path_cost(path) == 5
    assert len(path) - 1 == 5


@pytest.mark.parametrize("start, goal", [
    ((0, 0), (2, 0)),  # goal behind a wall
    ((1, 0), (2, 0)),  # start inside a wall
    ((0, 0), (1, 0)),  # goal inside a wall
    ((0, 0), (9, 9)),  # goal outside the map
])
def test_unreachable(start, goal):
    assert space_time_astar(grid(".@."), start, goal) is None


def test_waits_for_a_crossing_robot():
    # The other robot is on our goal (1, 1) at time 1 and then drives on.
    table = reserved([(0, 1), (1, 1), (2, 1)])
    path = space_time_astar(grid("@.@", "..."), (1, 0), (1, 1), table)
    assert path == [(1, 0), (1, 0), (1, 1)]


def test_takes_a_detour_when_waiting_is_more_expensive():
    # The other robot leaves (2, 1) at time 5: waiting for it costs 7, driving
    # around it costs 2 straight and 2 diagonal moves.
    table = reserved([(2, 1)] * 5 + [(2, 2)])
    path = space_time_astar(
        grid(".....", ".....", "....."), (0, 1), (4, 1), table
    )
    assert path_cost(path) == pytest.approx(2 + 2 * sqrt(2))


def test_start_already_occupied():
    table = reserved([(0, 0), (1, 0), (2, 0)])
    assert space_time_astar(grid("...", "..."), (0, 0), (0, 1), table) is None


def test_swapping_is_forbidden_but_following_is_allowed():
    table = reserved([(1, 0), (0, 0)])
    assert not table.is_allowed((0, 0), (1, 0), 1)

    table = reserved([(1, 1), (0, 0)])
    assert not table.is_allowed((0, 0), (1, 1), 1)  # diagonal swap

    table = reserved([(1, 0), (2, 0)])
    assert table.is_allowed((0, 0), (1, 0), 1)


def test_crossing_diagonal_moves_are_allowed():
    # Same rule as src/solution_validator.py: no shared cell and no swap.
    table = reserved([(1, 0), (0, 1)])
    path = space_time_astar(grid("..", ".."), (0, 0), (1, 1), table)
    assert path == [(0, 0), (1, 1)]


def test_parked_robot_blocks_its_goal_forever():
    table = reserved([(1, 0)])
    assert table.is_occupied((1, 0), 1000)
    assert space_time_astar(grid("..."), (0, 0), (2, 0), table) is None


def test_does_not_park_where_another_robot_passes_later():
    # The other robot drives through our goal (1, 0) at time 3.
    table = reserved([(4, 0), (3, 0), (2, 0), (1, 0), (0, 0)])
    path = space_time_astar(grid(".....", "@.@@@"), (1, 0), (1, 0), table)
    assert path[-1] == (1, 0)
    assert path[3] != (1, 0)
    assert path_cost(path) == 4  # back on the goal as soon as it is free


def test_search_stops_when_the_goal_is_walled_in():
    # A parked robot closes the only way to the goal on a 60 x 60 map. The
    # search has no time limit, so it must stop by itself.
    rows = ["." * 60 for _ in range(58)] + ["@" * 59 + ".", "@" * 59 + "."]
    table = reserved([(59, 57), (59, 58)])
    assert space_time_astar(grid(*rows), (0, 0), (59, 59), table) is None


def test_empty_path_is_rejected():
    with pytest.raises(ValueError):
        ReservationTable().reserve([])


def cheapest_cost(map_data, start, goal, others, last_step):
    """Slow reference: the cheapest cost of every cell, one step at a time."""

    def at(path, t):
        return path[min(t, len(path) - 1)]

    if any(at(path, 0) == start for path in others):
        return None

    layers = [{start: 0.0}]
    for t in range(1, last_step + 1):
        layer = {}
        for (x, y), cost in layers[-1].items():
            for nxt in itertools.product((x - 1, x, x + 1), (y - 1, y, y + 1)):
                if map_data.is_walkable(*nxt) and not any(
                    at(path, t) == nxt
                    or (at(path, t - 1) == nxt and at(path, t) == (x, y))
                    for path in others
                ):
                    new_cost = cost + path_cost([(x, y), nxt])
                    layer[nxt] = min(new_cost, layer.get(nxt, new_cost))
        layers.append(layer)

    return min((
        layer[goal] for t, layer in enumerate(layers)
        if goal in layer and all(
            at(path, later) != goal
            for path in others
            for later in range(t, last_step + 1)
        )
    ), default=None)


def test_matches_slow_reference_on_random_maps():
    rng = random.Random(261)
    found = missing = 0

    for _ in range(600):
        width, height = rng.randint(1, 5), rng.randint(2, 5)
        map_data = grid(*(
            "".join("@" if rng.random() < 0.4 else "." for _ in range(width))
            for _ in range(height)
        ))
        cells = [
            (x, y) for x in range(width) for y in range(height)
            if map_data.is_walkable(x, y)
        ]
        robots = rng.randint(1, 4)
        if len(cells) < robots:
            continue

        table, others = ReservationTable(), []
        for start, goal in zip(
            rng.sample(cells, robots), rng.sample(cells, robots)
        ):
            path = space_time_astar(map_data, start, goal, table)
            last_step = table.last_time + len(cells) + 1
            expected = cheapest_cost(map_data, start, goal, others, last_step)
            if path is None:
                assert expected is None
                missing += 1
                break
            assert path_cost(path) == pytest.approx(expected)
            found += 1
            table.reserve(path)
            others.append(path)

    assert found > 500 and missing > 50  # both outcomes were really tested
