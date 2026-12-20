
"""Prioritized Planning with Space-Time A* for MAPF."""

import heapq
import math
from itertools import count


# 8 directions + wait
MOVES = [
    (0, 0),
    (1, 0), (-1, 0),
    (0, 1), (0, -1),
    (1, 1), (1, -1),
    (-1, 1), (-1, -1),
]


def octile_distance(a, b):
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)


def move_cost(a, b):
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])

    if dx == 1 and dy == 1:
        return math.sqrt(2)

    return 1.0


def can_move_diagonal(map_data, current, nxt):
    """Prevent diagonal corner cutting."""
    x1, y1 = current
    x2, y2 = nxt

    dx = x2 - x1
    dy = y2 - y1

    if abs(dx) == 1 and abs(dy) == 1:
        return (
            map_data.is_walkable(x1 + dx, y1)
            and map_data.is_walkable(x1, y1 + dy)
        )

    return True


def reserved_position(paths, t):
    """Return positions occupied by previously planned agents at t."""
    occupied = set()

    for path in paths.values():
        if path:
            occupied.add(path[min(t, len(path) - 1)])

    return occupied


def edge_is_reserved(paths, current, nxt, t):
    """Check whether another agent traverses the reverse edge."""
    for path in paths.values():
        if not path:
            continue

        other_now = path[min(t, len(path) - 1)]
        other_next = path[min(t + 1, len(path) - 1)]

        if other_now == nxt and other_next == current:
            if current != nxt:
                return True

    return False


def space_time_astar(
    map_data,
    start,
    goal,
    planned_paths,
    max_time
):
    """Find a path while avoiding previously planned agents."""

    start = tuple(start)
    goal = tuple(goal)

    if not map_data.is_walkable(*start):
        return None

    if not map_data.is_walkable(*goal):
        return None

    # Another agent may already occupy this start at t=0.
    if start in reserved_position(planned_paths, 0):
        return None

    start_state = (start[0], start[1], 0)

    tie_breaker = count()
    frontier = [
        (octile_distance(start, goal), 0.0,
         next(tie_breaker), start_state)
    ]

    best_cost = {start_state: 0.0}
    parent = {}

    while frontier:
        _, g, _, state = heapq.heappop(frontier)

        x, y, t = state
        current = (x, y)

        if g > best_cost.get(state, float("inf")) + 1e-9:
            continue

        if current == goal:
            path = []
            cursor = state

            while cursor in parent:
                path.append((cursor[0], cursor[1]))
                cursor = parent[cursor]

            path.append(start)
            path.reverse()
            return path

        if t >= max_time:
            continue

        next_t = t + 1

        occupied_next = reserved_position(
            planned_paths, next_t
        )

        for dx, dy in MOVES:
            nxt = (x + dx, y + dy)

            if not map_data.is_walkable(*nxt):
                continue

            if not can_move_diagonal(map_data, current, nxt):
                continue

            if nxt in occupied_next:
                continue

            if edge_is_reserved(
                planned_paths, current, nxt, t
            ):
                continue

            new_g = g + move_cost(current, nxt)
            next_state = (nxt[0], nxt[1], next_t)

            if new_g + 1e-9 >= best_cost.get(
                next_state, float("inf")
            ):
                continue

            best_cost[next_state] = new_g
            parent[next_state] = state

            f = new_g + octile_distance(nxt, goal)

            heapq.heappush(
                frontier,
                (f, new_g, next(tie_breaker), next_state)
            )

    return None


def prioritized_planning(
    map_data,
    starts,
    goals,
    max_time=None
):
    """Plan agents sequentially in dictionary insertion order.

    Returns:
        {agent_id: [(x, y), ...]} on success.
        None if this priority ordering cannot find a solution.
    """

    if set(starts) != set(goals):
        raise ValueError("Starts and goals must have the same agent IDs")

    if max_time is None:
        max_time = max(
            32,
            map_data.width * map_data.height * 4
        )

    planned_paths = {}

    for agent in starts:
        path = space_time_astar(
            map_data=map_data,
            start=starts[agent],
            goal=goals[agent],
            planned_paths=planned_paths,
            max_time=max_time,
        )

        if path is None:
            return None

        planned_paths[agent] = path

    return planned_paths
