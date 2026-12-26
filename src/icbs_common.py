"""Shared ICBS helpers built on TV1 (space_time_astar) and TV2 (core/cbs).

Reuses:
- ``src.space_time_astar``: ``EPSILON``, ``distances_to_goal``
- ``src.core``: ``Conflict``, ``Constraint``, ``position_at``, ``sum_of_costs``
- ``src.cbs``: ``conflicts_between``, ``make_constraint``
- ``src.constrained_astar``: ``SearchTimeout``, ``find_path``
- ``src.solution_metrics``: ``path_cost``

Movement model: wait 1, straight 1, diagonal sqrt(2); corner cutting is
controlled by ``allow_corner_cutting`` (default ``True``).
"""

import math

from src.cbs import conflicts_between as pair_conflicts, make_constraint
from src.constrained_astar import SearchTimeout
from src.core import Conflict, Constraint, position_at, sum_of_costs
from src.simple_solver import MOVES, can_move_diagonal
from src.solution_metrics import path_cost
from src.space_time_astar import EPSILON as EPS, distances_to_goal

SQRT2 = math.sqrt(2)

__all__ = [
    "Conflict",
    "Constraint",
    "EPS",
    "Graph",
    "SQRT2",
    "SearchTimeout",
    "diagonal_steps",
    "make_constraint",
    "pair_conflicts",
    "path_cost",
    "position_at",
    "split_constraints",
    "sum_of_costs",
]


def diagonal_steps(path):
    """Number of diagonal moves in a path."""
    return sum(
        1
        for i in range(len(path) - 1)
        if path[i][0] != path[i + 1][0] and path[i][1] != path[i + 1][1]
    )


class Graph:
    """Grid graph with cached neighbours and TV1 goal distances."""

    def __init__(self, map_data, diagonal=True, allow_corner_cutting=True):
        self.map_data = map_data
        self.diagonal = diagonal
        self.allow_corner_cutting = allow_corner_cutting
        self._neighbors = {}
        self._distances = {}

    def neighbors(self, cell):
        """List of ``(destination, cost, is_diagonal)``, without waiting."""
        cached = self._neighbors.get(cell)
        if cached is not None:
            return cached
        x, y = cell
        result = []
        for dx, dy in MOVES:
            if dx == 0 and dy == 0:
                continue
            is_diagonal = dx != 0 and dy != 0
            if is_diagonal and not self.diagonal:
                continue
            destination = (x + dx, y + dy)
            if not self.map_data.is_walkable(*destination):
                continue
            if (
                is_diagonal
                and not self.allow_corner_cutting
                and not can_move_diagonal(self.map_data, cell, destination)
            ):
                continue
            result.append(
                (destination, SQRT2 if is_diagonal else 1.0, is_diagonal)
            )
        self._neighbors[cell] = result
        return result

    def distances(self, goal):
        """Cached TV1 Dijkstra distances from ``goal``."""
        cached = self._distances.get(goal)
        if cached is not None:
            return cached
        distances = distances_to_goal(
            self.map_data,
            goal,
            diagonal=self.diagonal,
            allow_corner_cutting=self.allow_corner_cutting,
        )
        self._distances[goal] = distances
        return distances


def split_constraints(constraints):
    """Turn TV2 ``Constraint`` objects of one agent into lookup sets.

    Returns ``(vertex, edge, last_time)`` where ``vertex`` holds
    ``(cell, time)`` and ``edge`` holds ``(u, v, arrival_time)``.
    """
    vertex = set()
    edge = set()
    last_time = 0
    for constraint in constraints:
        if constraint.v is None:
            vertex.add((constraint.u, constraint.time))
        else:
            edge.add((constraint.u, constraint.v, constraint.time))
        last_time = max(last_time, constraint.time)
    return vertex, edge, last_time
