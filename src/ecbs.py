"""Enhanced Conflict-Based Search for the repository's MAPF model."""
from __future__ import annotations


from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import count
from math import fsum, isfinite, perm

from src.cbs import find_conflicts
from src.core import position_at as _position_at
from src.prioritized import independent_lower_bound as _tv1_lower_bound
from src.simple_solver import MOVES, can_move_diagonal, move_cost
from src.space_time_astar import EPSILON as _EPSILON, distances_to_goal


@dataclass(frozen=True)
class _Constraint:
    agent: object
    time: int
    position: tuple
    destination: tuple | None = None


@dataclass(frozen=True)
class _Conflict:
    first: _Constraint
    second: _Constraint


@dataclass(frozen=True)
class _LowLevelResult:
    path: list
    cost: float
    lower_bound: float


@dataclass(frozen=True)
class _CTNode:
    constraints: frozenset
    paths: dict
    results: dict
    cost: float
    lower_bound: float


class _FocalQueue:
    """OPEN is keyed by bound; FOCAL admits entries by eligibility cost."""

    def __init__(self, weight):
        self.weight = weight
        self._ids = count()
        self._open = []
        self._focal = []
        self._active = {}
        self._threshold = None

    def __bool__(self):
        return bool(self._active)

    def push(self, item, lower_bound, eligibility_cost, priority):
        entry_id = next(self._ids)
        self._active[entry_id] = (item, eligibility_cost, priority)
        heappush(self._open, (lower_bound, entry_id))
        if self._threshold is not None and eligibility_cost <= self._threshold:
            heappush(self._focal, (priority, entry_id))
        return entry_id

    def discard(self, entry_id):
        self._active.pop(entry_id, None)

    def pop(self):
        while self._open[0][1] not in self._active:
            heappop(self._open)
        lower_bound = self._open[0][0]
        threshold = self.weight * lower_bound + _EPSILON
        if threshold != self._threshold:
            self._threshold = threshold
            self._focal = [
                (priority, entry_id)
                for entry_id, (_, cost, priority) in self._active.items()
                if cost <= threshold
            ]
            heapify(self._focal)

        while self._focal:
            _, entry_id = heappop(self._focal)
            if entry_id in self._active:
                item, _, _ = self._active.pop(entry_id)
                return item, lower_bound
        raise AssertionError("Nonempty OPEN has no eligible FOCAL entry")


def _neighbors(map_data, position, diagonal, allow_corner_cutting=True):
    x, y = position
    for dx, dy in MOVES:
        if not diagonal and dx and dy:
            continue
        destination = x + dx, y + dy
        if map_data.is_walkable(*destination) and (
            allow_corner_cutting
            or can_move_diagonal(map_data, position, destination)
        ):
            yield destination, move_cost(position, destination)


def _goal_distances(map_data, goal, diagonal, allow_corner_cutting=True):
    return distances_to_goal(
        map_data,
        goal,
        diagonal=diagonal,
        allow_corner_cutting=allow_corner_cutting,
    )


def _scan_conflicts(paths):
    conflicts = find_conflicts(paths)
    if not conflicts:
        return None, 0
    conflicting_pairs = {(c.agent_1, c.agent_2) for c in conflicts}
    earliest = min(
        conflicts,
        key=lambda c: (
            c.time if c.type == "vertex" else c.time - 1,
            0 if c.type == "vertex" else 1,
        ),
    )
    if earliest.type == "vertex":
        first_conflict = _Conflict(
            _Constraint(earliest.agent_1, earliest.time, earliest.u),
            _Constraint(earliest.agent_2, earliest.time, earliest.u),
        )
    else:
        departure = earliest.time - 1
        first_conflict = _Conflict(
            _Constraint(earliest.agent_1, departure, earliest.u, earliest.v),
            _Constraint(earliest.agent_2, departure, earliest.v, earliest.u),
        )
    return first_conflict, len(conflicting_pairs)


@dataclass(frozen=True)
class _Label:
    position: tuple
    time: int
    cost: float
    conflicts: int
    parent: '_Label | None'


def _focal_path(
    map_data, start, goal, constraints, other_paths, distances, w, diagonal,
    horizon, walkable_count, allow_corner_cutting=True,
):
    vertices = set()
    edges = set()
    last_constraint = 0
    last_goal_block = -1
    for constraint in constraints:
        position, destination, time = (
            constraint.position, constraint.destination, constraint.time
        )
        if destination is None:
            vertices.add((position, time))
            last_constraint = max(last_constraint, time)
            if position == goal:
                last_goal_block = max(last_goal_block, time)
        else:
            edges.add((position, destination, time))
            last_constraint = max(last_constraint, time + 1)
            if position == goal == destination:
                last_goal_block = max(last_goal_block, time)

    if start not in distances or (start, 0) in vertices:
        return None
    end_time = min(horizon, last_constraint + walkable_count - 1)
    frontier = _FocalQueue(w)
    best = {}
    last_other_time = max((len(path) - 1 for path in other_paths), default=0)
    goal_tail = [0] * (last_other_time + 1)
    for time in range(last_other_time - 1, -1, -1):
        goal_tail[time] = goal_tail[time + 1] + sum(
            _position_at(path, time + 1) == goal for path in other_paths
        )

    def offer(label):
        state = label.position, label.time
        previous = best.get(state)
        score = label.cost, label.conflicts
        if previous is not None:
            previous_cost, previous_conflicts, entry_id = previous
            if label.cost > previous_cost + _EPSILON or (
                abs(label.cost - previous_cost) <= _EPSILON
                and label.conflicts >= previous_conflicts
            ):
                return
            frontier.discard(entry_id)
        estimate = label.cost + distances[label.position]
        priority = label.conflicts
        if label.position == goal and label.time > last_goal_block:
            priority += goal_tail[min(label.time, last_other_time)]
        entry_id = frontier.push(label, estimate, estimate, (priority, estimate))
        best[state] = (*score, entry_id)

    initial_conflicts = sum(path[0] == start for path in other_paths)
    offer(_Label(start, 0, 0.0, initial_conflicts, None))
    while frontier:
        label, lower_bound = frontier.pop()
        if label.position == goal and label.time > last_goal_block:
            path = []
            cursor = label
            while cursor is not None:
                path.append(cursor.position)
                cursor = cursor.parent
            path.reverse()
            return _LowLevelResult(path, label.cost, lower_bound)
        if label.time >= end_time:
            continue
        time = label.time + 1
        for destination, step_cost in _neighbors(
            map_data, label.position, diagonal, allow_corner_cutting
        ):
            if (
                destination not in distances
                or (destination, time) in vertices
                or (label.position, destination, label.time) in edges
            ):
                continue
            conflicts = label.conflicts
            for path in other_paths:
                other_position = _position_at(path, time)
                conflicts += destination == other_position
                conflicts += (
                    label.position != destination
                    and label.position == other_position
                    and destination == _position_at(path, label.time)
                )
            offer(_Label(destination, time, label.cost + step_cost, conflicts, label))
    return None


def solve_ecbs(
    map_data, starts, goals, *, w=1.10, diagonal=True,
    allow_corner_cutting=True,
):
    """Return conflict-free paths with SOC bounded by w times the optimum."""
    if set(starts) != set(goals):
        raise ValueError("Starts and goals must have the same agent IDs")
    if not isfinite(w) or w < 1:
        raise ValueError("ECBS weight must be finite and at least 1")
    if not starts:
        return {}

    starts = {agent: tuple(position) for agent, position in starts.items()}
    goals = {agent: tuple(position) for agent, position in goals.items()}
    if len(set(starts.values())) != len(starts) or len(set(goals.values())) != len(goals):
        return None
    if any(not map_data.is_walkable(*position) for position in starts.values()):
        return None
    distances = {
        goal: _goal_distances(map_data, goal, diagonal, allow_corner_cutting)
        for goal in goals.values()
    }
    walkable_count = sum(sum(row) for row in map_data.grid)
    agent_count = len(starts)
    # Removing a repeated joint state (positions and finished flags) never adds cost.
    horizon = perm(walkable_count, agent_count) * (2 ** agent_count) - 1

    def replan(agent, constraints, paths):
        goal = goals[agent]
        return _focal_path(
            map_data, starts[agent], goal,
            [constraint for constraint in constraints if constraint.agent == agent],
            [path for other, path in paths.items() if other != agent],
            distances[goal], w, diagonal, horizon, walkable_count,
            allow_corner_cutting=allow_corner_cutting,
        )

    frontier = _FocalQueue(w)

    def enqueue(constraints, paths, results):
        node = _CTNode(
            constraints, paths, results,
            fsum(result.cost for result in results.values()),
            fsum(result.lower_bound for result in results.values()),
        )
        conflict, pair_count = _scan_conflicts(paths)
        frontier.push(
            (node, conflict), node.lower_bound, node.cost, (pair_count, node.cost)
        )

    paths = {}
    results = {}
    constraints = frozenset()
    for agent in starts:
        result = replan(agent, constraints, paths)
        if result is None:
            return None
        paths[agent] = result.path
        results[agent] = result
    enqueue(constraints, paths, results)

    while frontier:
        (node, conflict), _ = frontier.pop()
        if conflict is None:
            return node.paths
        for constraint in (conflict.first, conflict.second):
            agent = constraint.agent
            child_constraints = node.constraints.union((constraint,))
            result = replan(agent, child_constraints, node.paths)
            if result is not None:
                child_paths = node.paths.copy()
                child_paths[agent] = result.path
                child_results = node.results.copy()
                child_results[agent] = result
                enqueue(child_constraints, child_paths, child_results)
    return None


def independent_lower_bound(
    map_data, starts, goals, *, diagonal=True, allow_corner_cutting=True
):
    """Sum the independent shortest-path costs, ignoring agent conflicts."""
    return _tv1_lower_bound(
        map_data,
        starts,
        goals,
        diagonal=diagonal,
        allow_corner_cutting=allow_corner_cutting,
    )
