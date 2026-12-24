"""Space-Time A* and the Reservation Table (Silver, 2005).

Rules shared by the whole module:
- A cell is (x, y). A robot moves in 4 directions or waits; every action
  takes one timestep and costs 1.
- path[t] is the robot's cell at timestep t.
- A robot that has finished its path stays on its goal forever, so it keeps
  blocking that cell.
"""

import heapq
from collections import deque

MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]
ACTIONS = [(0, 0)] + MOVES  # (0, 0) is the wait action


def distances_to_goal(map_data, goal):
    """Return {cell: number of steps to goal}, ignoring all other robots.

    This is a BFS starting from the goal. Cells that cannot reach the goal are
    left out. Space-Time A* uses the result as its heuristic: other robots can
    only make a path longer, so it never overestimates (admissible), and it
    changes by at most 1 per step (consistent).
    """
    goal = tuple(goal)
    if not map_data.is_walkable(*goal):
        return {}

    distances = {goal: 0}
    queue = deque([goal])

    while queue:
        x, y = queue.popleft()
        for dx, dy in MOVES:
            cell = (x + dx, y + dy)
            if cell not in distances and map_data.is_walkable(*cell):
                distances[cell] = distances[(x, y)] + 1
                queue.append(cell)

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
    map_data, start, goal, reservations=None, distances=None
):
    """Find a shortest path that avoids all reservations.

    Returns [start, ..., goal], or None if no such path exists.

    distances: result of distances_to_goal(map_data, goal), if the caller
    already has it.
    """
    start, goal = tuple(start), tuple(goal)

    if reservations is None:
        reservations = ReservationTable()
    if distances is None:
        distances = distances_to_goal(map_data, goal)

    if start not in distances or reservations.is_occupied(start, 0):
        return None

    # After last_time nothing moves any more, so time no longer matters and
    # all later timesteps can share one state. This keeps the search finite:
    # it always stops, without needing a max_time limit.
    last_time = reservations.last_time

    # Every action costs 1, so the cost so far (g) is simply the time t.
    # Heap entries are (f, -t, cell, parent state): smallest f = t + h first,
    # and among equal f the state that is closest to the goal.
    frontier = [(distances[start], 0, start, None)]
    best_time = {(start, 0): 0}
    parents = {}  # expanded state -> the state it was reached from

    while frontier:
        _, negative_time, cell, parent = heapq.heappop(frontier)
        t = -negative_time
        state = (cell, min(t, last_time))

        if state in parents:
            continue
        parents[state] = parent

        if cell == goal and reservations.can_park(goal, t):
            return _build_path(parents, state)

        for dx, dy in ACTIONS:
            nxt = (cell[0] + dx, cell[1] + dy)

            # distances only holds walkable cells that can reach the goal.
            if nxt not in distances:
                continue
            if not reservations.is_allowed(cell, nxt, t + 1):
                continue

            next_state = (nxt, min(t + 1, last_time))
            if t + 1 >= best_time.get(next_state, float("inf")):
                continue

            best_time[next_state] = t + 1
            heapq.heappush(
                frontier,
                (t + 1 + distances[nxt], -(t + 1), nxt, state),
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
