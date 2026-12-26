"""Baseline solver: Prioritized Planning, and the independent A* lower bound.

Prioritized Planning plans one robot at a time. Each robot takes the cheapest
path that avoids the robots planned before it, and is never replanned. This is
fast, but it is neither optimal nor complete: an early robot can block a later
one even when the whole problem has a solution.

This is Cooperative A* (CA*) from Silver (2005), with the true-distance
heuristic of Hierarchical Cooperative A* (HCA*).
"""

from src.space_time_astar import (
    ReservationTable,
    distances_to_goal,
    space_time_astar,
)


def prioritized_planning(
    map_data, starts, goals, order=None, diagonal=True,
    allow_corner_cutting=True,
):
    """Plan all robots one by one.

    starts, goals: {agent_id: (x, y)}.
    order: agent IDs from highest to lowest priority. The default is the order
    of the starts dictionary.

    Returns {agent_id: [(x, y), ...]}, or None if some robot has no path. None
    only means that this order failed, not that the problem is unsolvable.
    """
    if set(starts) != set(goals):
        raise ValueError("Starts and goals must have the same agent IDs")

    order = list(starts) if order is None else list(order)
    if len(order) != len(starts) or set(order) != set(starts):
        raise ValueError("Order must contain every agent ID exactly once")

    reservations = ReservationTable()
    paths = {}

    for agent in order:
        path = space_time_astar(
            map_data,
            starts[agent],
            goals[agent],
            reservations,
            diagonal=diagonal,
            allow_corner_cutting=allow_corner_cutting,
        )
        if path is None:
            return None
        reservations.reserve(path)
        paths[agent] = path

    return {agent: paths[agent] for agent in starts}


def independent_lower_bound(
    map_data, starts, goals, diagonal=True, allow_corner_cutting=True
):
    """Total cost if every robot ignores the others and takes its cheapest path.

    No valid solution can have a smaller sum of costs. Returns None if some
    robot cannot reach its goal at all.
    """
    if set(starts) != set(goals):
        raise ValueError("Starts and goals must have the same agent IDs")

    total = 0.0
    for agent, start in starts.items():
        distance = distances_to_goal(
            map_data,
            goals[agent],
            diagonal=diagonal,
            allow_corner_cutting=allow_corner_cutting,
        ).get(tuple(start))
        if distance is None:
            return None
        total += distance
    return total
