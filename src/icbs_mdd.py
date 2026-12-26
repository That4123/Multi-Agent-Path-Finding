"""Multi-value Decision Diagrams (MDDs) and conflict classification for ICBS.

The MDD of an agent for cost ``C`` is the set of *all* paths of cost exactly
``C`` that obey the agent's constraints, stored layer by layer (one layer per
timestep).

Diagonal moves (cost sqrt(2)) need one extra idea. Because sqrt(2) is
irrational, two paths have the same cost only if they have the same number of
diagonal moves ``D`` and the same number of other moves ``S``. They therefore
also have the same length ``T = S + D``, so layer ``t`` still means timestep
``t``. But two prefixes that reach the same cell at the same time with a
different number of diagonal moves cost different amounts, so they must not
be merged: an MDD node is ``(cell, time, diagonals_so_far)``. For the
classification below only the set of cells in each layer matters.
"""

from src.icbs_common import EPS, SQRT2, diagonal_steps, path_cost, split_constraints

CARDINAL = 0
SEMI_CARDINAL = 1
NON_CARDINAL = 2

TYPE_NAMES = {
    CARDINAL: "cardinal",
    SEMI_CARDINAL: "semi-cardinal",
    NON_CARDINAL: "non-cardinal",
}


class MDD:
    """Cells that an agent may occupy at each timestep on a cost-``C`` path."""

    __slots__ = ("layers", "goal", "_goal_layer")

    def __init__(self, layers, goal):
        self.layers = layers
        self.goal = goal
        self._goal_layer = frozenset((goal,))

    @property
    def length(self):
        """Number of timesteps ``T`` of every path in the MDD."""
        return len(self.layers) - 1

    def cells(self, time):
        """Cells in layer ``time``; after arrival the agent sits on its goal."""
        if time < len(self.layers):
            return self.layers[time]
        return self._goal_layer

    def forced_vertex(self, cell, time):
        """True if every path is in ``cell`` at ``time``."""
        layer = self.cells(time)
        return len(layer) == 1 and cell in layer

    def forced_edge(self, u, v, time):
        """True if every path moves ``u -> v`` arriving at ``time``."""
        before = self.cells(time - 1)
        after = self.cells(time)
        return len(before) == 1 and u in before and len(after) == 1 and v in after


def build_mdd(graph, start, goal, constraints, path, distances=None):
    """Build the MDD of every path that costs as much as ``path``.

    ``path`` must be an optimal path of the agent under ``constraints``; only
    its cost, length and number of diagonal moves are used.
    """
    if distances is None:
        distances = graph.distances(goal)
    total_steps = len(path) - 1
    total_diagonals = diagonal_steps(path)
    limit = path_cost(path) + EPS
    vertex, edge, _ = split_constraints(constraints)

    layer = {(start, 0)}
    parents = [None]
    for t in range(total_steps):
        arrival = t + 1
        reached = {}
        for cell, used in layer:
            options = [(cell, 1.0, False)]
            options.extend(graph.neighbors(cell))
            for destination, _, is_diagonal in options:
                diagonals = used + (1 if is_diagonal else 0)
                if diagonals > total_diagonals:
                    continue
                if (destination, arrival) in vertex:
                    continue
                if destination != cell and (cell, destination, arrival) in edge:
                    continue
                remaining = distances.get(destination)
                if remaining is None:
                    continue
                spent = (arrival - diagonals) + diagonals * SQRT2
                if spent + remaining > limit:
                    continue
                reached.setdefault((destination, diagonals), []).append((cell, used))
        parents.append(reached)
        layer = set(reached)

    final = (goal, total_diagonals)
    if final not in layer:
        return None

    layers = [None] * (total_steps + 1)
    marked = {final}
    for t in range(total_steps, 0, -1):
        layers[t] = frozenset(cell for cell, _ in marked)
        previous = set()
        for state in marked:
            previous.update(parents[t][state])
        marked = previous
    layers[0] = frozenset((start,))
    return MDD(layers, goal)


def classify(conflict, mdd_1, mdd_2):
    """Cardinal, semi-cardinal or non-cardinal (Boyarski et al., 2015).

    A conflict is *cardinal* if resolving it raises the cost for both agents
    (both are forced through the conflicting cell/edge), *semi-cardinal* if
    only one is forced, and *non-cardinal* otherwise.
    """
    if conflict.type == "vertex":
        forced_1 = mdd_1.forced_vertex(conflict.u, conflict.time)
        forced_2 = mdd_2.forced_vertex(conflict.u, conflict.time)
    else:
        forced_1 = mdd_1.forced_edge(conflict.u, conflict.v, conflict.time)
        forced_2 = mdd_2.forced_edge(conflict.v, conflict.u, conflict.time)
    return NON_CARDINAL - (int(forced_1) + int(forced_2))
