"""Space-Time A* and the Reservation Table (Silver, 2005).

Rules shared by the whole module:
- A cell is (x, y). A robot moves to one of the 8 cells around it or waits.
  Every action takes one timestep.
- A straight move and a wait cost 1, a diagonal move costs sqrt(2). This is
  the cost used by src/solution_metrics.py.
- Only the cell a robot moves to must be free. So a robot may go diagonally
  past the corner of an obstacle, and even between two obstacles.
- Two robots may not be in the same cell at the same time, and may not swap
  cells. Two diagonal moves that cross each other are allowed, as in
  src/solution_validator.py.
- path[t] is the robot's cell at timestep t.
- A robot that has finished its path stays on its goal forever, so it keeps
  blocking that cell.
"""

import heapq
import math

# (dx, dy, cost)
MOVES = [
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
    (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2)),
]
ACTIONS = [(0, 0, 1.0)] + MOVES  # (0, 0) is the wait action

# Adding sqrt(2) in a different order can change the last digits of a cost.
# Differences smaller than this are only rounding errors.
EPSILON = 1e-9


def distances_to_goal(
    map_data, goal, diagonal=True, allow_corner_cutting=True
):
    """Return {cell: cost of the cheapest path to goal}, ignoring other robots.

    This is Dijkstra's algorithm starting from the goal. Cells that cannot
    reach the goal are left out. Space-Time A* uses the result as its
    heuristic: other robots can only make a path more expensive, so it never
    overestimates (admissible), and one action never lowers it by more than
    the cost of that action (consistent).
    """
    goal = tuple(goal)
    if not map_data.is_walkable(*goal):
        return {}

    distances = {goal: 0.0}
    queue = [(0.0, goal)]

    while queue:
        distance, (x, y) = heapq.heappop(queue)
        if distance > distances[(x, y)]:
            continue  # a cheaper way to this cell was found later

        for dx, dy, cost in MOVES:
            if not diagonal and dx and dy:
                continue
            cell = (x + dx, y + dy)
            if not map_data.is_walkable(*cell):
                continue
            if not allow_corner_cutting and dx and dy:
                if not (
                    map_data.is_walkable(x + dx, y)
                    and map_data.is_walkable(x, y + dy)
                ):
                    continue
            new_distance = distance + cost
            if new_distance + EPSILON < distances.get(cell, math.inf):
                distances[cell] = new_distance
                heapq.heappush(queue, (new_distance, cell))

    return distances


class ReservationTable:
    """Remembers where the already planned robots are at every timestep.

    Everything is stored in hash tables, so each check takes O(1) time on
    average, no matter how many robots have been planned.
    """

    def __init__(self):
        self._cells = set()      # (cell, t): the cell is occupied at time t
        self._moves = set()      # (u, v, t): a robot goes u -> v, arriving at t
        self._parked = {}        # goal cell -> time the robot stops there
        self._last_visit = {}    # cell -> last time a path uses the cell
        self.last_time = 0       # after this, no planned robot moves any more

    def reserve(self, path):
        """Add the path of one planned robot."""
        if not path:
            raise ValueError("Cannot reserve an empty path")

        for t, cell in enumerate(path):
            self._cells.add((cell, t))
            self._last_visit[cell] = max(t, self._last_visit.get(cell, t))
            if t > 0 and path[t - 1] != cell:
                self._moves.add((path[t - 1], cell, t))

        arrival = len(path) - 1
        self._parked[path[-1]] = arrival
        self.last_time = max(self.last_time, arrival)

    def is_occupied(self, cell, t):
        """Is a planned robot on this cell at time t?"""
        if (cell, t) in self._cells:
            return True
        return cell in self._parked and t >= self._parked[cell]

    def is_allowed(self, u, v, t):
        """Can a robot go u -> v (or wait, if u == v), arriving at time t?"""
        if self.is_occupied(v, t):
            return False  # vertex conflict
        return u == v or (v, u, t) not in self._moves  # swapping conflict

    def can_park(self, cell, t):
        """Can a robot stop on this cell at time t and stay there forever?"""
        return cell not in self._parked and t > self._last_visit.get(cell, -1)


def space_time_astar(
    map_data,
    start,
    goal,
    reservations=None,
    distances=None,
    diagonal=True,
    allow_corner_cutting=True,
):
    """Find a cheapest path that avoids all reservations.

    Returns [start, ..., goal], or None if no such path exists.

    distances: result of distances_to_goal(map_data, goal), if the caller
    already has it.
    """
    start, goal = tuple(start), tuple(goal)

    if reservations is None:
        reservations = ReservationTable()
    if distances is None:
        distances = distances_to_goal(
            map_data,
            goal,
            diagonal=diagonal,
            allow_corner_cutting=allow_corner_cutting,
        )

    if start not in distances or reservations.is_occupied(start, 0):
        return None

    # After last_time nothing moves any more, so time no longer matters and
    # all later timesteps can share one state. This keeps the search finite:
    # it always stops, without needing a max_time limit.
    last_time = reservations.last_time

    # Heap entries are (f, h, cost so far, t, cell, parent state): smallest
    # f = cost so far + h first, and among equal f the state that is closest to
    # the goal. f is rounded so that rounding errors cannot hide a tie.
    h = distances[start]
    frontier = [(round(h, 9), h, 0.0, 0, start, None)]
    best_cost = {(start, 0): 0.0}
    parents = {}  # expanded state -> the state it was reached from

    while frontier:
        _, _, cost_so_far, t, cell, parent = heapq.heappop(frontier)
        state = (cell, min(t, last_time))

        if state in parents:
            continue
        parents[state] = parent

        if cell == goal and reservations.can_park(goal, t):
            return _build_path(parents, state)

        for dx, dy, cost in ACTIONS:
            if not diagonal and dx and dy:
                continue
            nxt = (cell[0] + dx, cell[1] + dy)

            # distances only holds walkable cells that can reach the goal.
            if nxt not in distances:
                continue
            if not allow_corner_cutting and dx and dy:
                if not (
                    map_data.is_walkable(cell[0] + dx, cell[1])
                    and map_data.is_walkable(cell[0], cell[1] + dy)
                ):
                    continue
            if not reservations.is_allowed(cell, nxt, t + 1):
                continue

            next_state = (nxt, min(t + 1, last_time))
            new_cost = cost_so_far + cost
            if new_cost + EPSILON >= best_cost.get(next_state, math.inf):
                continue

            best_cost[next_state] = new_cost
            h = distances[nxt]
            heapq.heappush(
                frontier,
                (round(new_cost + h, 9), h, new_cost, t + 1, nxt, state),
            )

    return None


def _build_path(parents, state):
    """Follow the parents from the goal back to the start."""
    path = []
    while state is not None:
        path.append(state[0])
        state = parents[state]
    path.reverse()
    return path
