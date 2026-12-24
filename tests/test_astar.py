"""Tests for Space-Time A* and the Reservation Table."""

import random

import pytest

from src.movingai_parser import MovingAIMap
from src.space_time_astar import (
    ACTIONS,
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
    assert distances[(0, 2)] == 6  # Manhattan distance would say 2
    assert (1, 1) not in distances


def test_shortest_path_without_other_robots():
    path = space_time_astar(grid("..."), (0, 0), (2, 0))
    assert path == [(0, 0), (1, 0), (2, 0)]


def test_start_equals_goal():
    assert space_time_astar(grid("..."), (1, 0), (1, 0)) == [(1, 0)]


def test_no_diagonal_moves():
    path = space_time_astar(grid("..", ".."), (0, 0), (1, 1))
    assert len(path) - 1 == 2


@pytest.mark.parametrize("start, goal", [
    ((0, 0), (2, 0)),  # goal behind a wall
    ((1, 0), (2, 0)),  # start inside a wall
    ((0, 0), (1, 0)),  # goal inside a wall
    ((0, 0), (9, 9)),  # goal outside the map
])
def test_unreachable(start, goal):
    assert space_time_astar(grid(".@."), start, goal) is None


def test_waits_for_a_crossing_robot():
    # The other robot is on (1, 1) at time 1, exactly when we want it.
    table = reserved([(1, 0), (1, 1), (1, 2)])
    path = space_time_astar(grid("@.@", "...", "@.@"), (0, 1), (2, 1), table)
    assert path == [(0, 1), (0, 1), (1, 1), (2, 1)]


def test_takes_a_detour_when_waiting_is_slower():
    # The other robot leaves (2, 1) at time 5: waiting for it costs 7 steps,
    # driving around it costs 6.
    table = reserved([(2, 1)] * 5 + [(2, 2)])
    path = space_time_astar(
        grid(".....", ".....", "....."), (0, 1), (4, 1), table
    )
    assert len(path) - 1 == 6


def test_start_already_occupied():
    table = reserved([(0, 0), (1, 0), (2, 0)])
    assert space_time_astar(grid("...", "..."), (0, 0), (0, 1), table) is None


def test_swapping_is_forbidden_but_following_is_allowed():
    table = reserved([(1, 0), (0, 0)])
    assert not table.is_allowed((0, 0), (1, 0), 1)

    table = reserved([(1, 0), (2, 0)])
    assert table.is_allowed((0, 0), (1, 0), 1)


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
    assert len(path) - 1 == 4  # back on the goal as soon as it is free


def test_search_stops_when_the_goal_is_walled_in():
    # A parked robot closes the only way to the goal on a 60 x 60 map. The
    # search has no time limit, so it must stop by itself.
    rows = ["." * 60 for _ in range(58)] + ["@" * 59 + ".", "@" * 59 + "."]
    table = reserved([(59, 57), (59, 58)])
    assert space_time_astar(grid(*rows), (0, 0), (59, 59), table) is None


def test_empty_path_is_rejected():
    with pytest.raises(ValueError):
        ReservationTable().reserve([])


def earliest_arrival(map_data, start, goal, others, last_step):
    """Slow reference: list every reachable cell, one timestep at a time."""

    def at(path, t):
        return path[min(t, len(path) - 1)]

    if any(at(path, 0) == start for path in others):
        return None

    layers = [{start}]
    for t in range(1, last_step + 1):
        layer = set()
        for x, y in layers[-1]:
            for dx, dy in ACTIONS:
                nxt = (x + dx, y + dy)
                if map_data.is_walkable(*nxt) and not any(
                    at(path, t) == nxt
                    or (at(path, t - 1) == nxt and at(path, t) == (x, y))
                    for path in others
                ):
                    layer.add(nxt)
        layers.append(layer)

    for t, layer in enumerate(layers):
        if goal in layer and all(
            at(path, later) != goal
            for path in others
            for later in range(t, last_step + 1)
        ):
            return t
    return None


def test_matches_slow_reference_on_random_maps():
    rng = random.Random(261)
    found = missing = 0

    for _ in range(600):
        width, height = rng.randint(2, 5), rng.randint(2, 5)
        map_data = grid(*(
            "".join("@" if rng.random() < 0.25 else "." for _ in range(width))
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
            expected = earliest_arrival(
                map_data, start, goal, others, last_step
            )
            if path is None:
                assert expected is None
                missing += 1
                break
            assert len(path) - 1 == expected
            found += 1
            table.reserve(path)
            others.append(path)

    assert found > 500 and missing > 50  # both outcomes were really tested
