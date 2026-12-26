"""ICBS: Improved Conflict-Based Search (TV4).

Optimal sum-of-costs MAPF solver that improves Conflict-Based Search (Sharon
et al., 2015) with three techniques:

1. **Conflict prioritization** (Boyarski et al., 2015). Every conflict is
   classified with the agents' MDDs. A *cardinal* conflict raises the cost of
   both children, a *semi-cardinal* one raises one child and a *non-cardinal*
   one raises neither. Cardinal conflicts are split first, because they raise
   the lower bound of the search the fastest.
2. **Bypassing** (Boyarski et al., 2015). For a non-cardinal or semi-cardinal
   conflict, try to replan one agent with a path of the same cost that has
   fewer conflicts. If that works, the CT node is improved in place and not
   split. See ``icbs_bypass``.
3. **Merge search** (MA-CBS, Sharon et al., 2012). The search counts how often
   two (meta-)agents conflict along a branch. When the count reaches the
   threshold ``B`` they are merged into one meta-agent, which is then planned
   jointly (by an inner ICBS run). With ``merge_restart`` the search restarts
   from a new root with the coarser partition; otherwise the merged node is
   replanned in place.

All three keep the search complete and optimal for the cost of
``solution_metrics`` (wait 1, straight 1, diagonal sqrt(2)).

Meta-agents are classified as non-cardinal: the MDD classification is defined
for single agents, and a wrong guess here only changes the order of the search.
"""

import time as _time
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count

from src.cbs import conflicts_between, make_constraint
from src.constrained_astar import SearchTimeout, find_path
from src.core import sum_of_costs
from src.icbs_bypass import try_bypass
from src.icbs_common import Graph, path_cost
from src.icbs_mdd import (
    CARDINAL,
    NON_CARDINAL,
    SEMI_CARDINAL,
    build_mdd,
    classify,
)


@dataclass
class ICBSResult:
    """Outcome and statistics of one run.

    status: "SOLVED", "NO_SOLUTION" or "TIMEOUT".
    """

    status: str
    solution: object = None
    cost: object = None
    expanded: int = 0
    generated: int = 0
    low_level_calls: int = 0
    bypasses: int = 0
    merges: int = 0
    cardinal: int = 0
    semi_cardinal: int = 0
    non_cardinal: int = 0
    final_partition: list = field(default_factory=list)
    runtime_sec: float = 0.0


class _Node:
    """A node of the Constraint Tree. Agents are indices 0..n-1 here."""

    __slots__ = (
        "constraints", "paths", "cost", "conflicts", "mdds",
        "partition", "group_of", "counts",
    )


def _group_pair(group_a, group_b):
    return (group_a, group_b) if group_a < group_b else (group_b, group_a)


class _Search:
    def __init__(
        self, map_data, agents, starts, goals, diagonal, allow_corner_cutting,
        bypass, prioritize, merge_threshold, merge_restart, time_limit,
    ):
        self.agents = agents
        self.starts = starts
        self.goals = goals
        self.graph = Graph(map_data, diagonal, allow_corner_cutting)
        self.distances = [self.graph.distances(goal) for goal in goals]
        self.bypass = bypass
        self.prioritize = prioritize
        self.merge_threshold = merge_threshold
        self.merge_restart = merge_restart
        self.deadline = (
            None if time_limit is None else _time.perf_counter() + time_limit
        )
        self.result = ICBSResult("NO_SOLUTION")

    # ------------------------------------------------------------------ utils

    def _check_time(self):
        if self.deadline is not None and _time.perf_counter() > self.deadline:
            raise SearchTimeout()

    @staticmethod
    def _conflicts_for(paths, changed):
        """Conflicts that involve at least one agent of ``changed``."""
        changed = set(changed)
        found = []
        for a in changed:
            path_a = paths[a]
            for b, path_b in paths.items():
                if b == a or (b in changed and b < a):
                    continue
                found.extend(conflicts_between(a, path_a, b, path_b))
        return found

    def _update_conflicts(self, old, paths, changed):
        changed = set(changed)
        kept = [
            c for c in old
            if c.agent_1 not in changed and c.agent_2 not in changed
        ]
        kept.extend(self._conflicts_for(paths, changed))
        kept.sort(key=lambda c: c.time)
        return kept

    def _count_conflicts(self, paths, changed):
        return len(self._conflicts_for(paths, changed))

    # ------------------------------------------------------------- low level

    def _plan_group(self, group, constraints, paths, external):
        """Optimal paths for one (meta-)agent, or None.

        Returns ``{agent: path}``. Equal-cost choices prefer fewer conflicts
        with the paths of all other agents (``paths`` and ``external``).
        """
        members = set(group)
        mine = [c for c in constraints if c.agent_id in members]
        others = [p for a, p in paths.items() if a not in members]
        others.extend(external)
        if len(group) == 1:
            agent = group[0]
            self.result.low_level_calls += 1
            path = find_path(
                self.graph.map_data,
                self.starts[agent],
                self.goals[agent],
                mine,
                self.distances[agent],
                others,
                diagonal=self.graph.diagonal,
                allow_corner_cutting=self.graph.allow_corner_cutting,
                deadline=self.deadline,
            )
            return None if path is None else {agent: path}

        # Meta-agent: solve the members jointly (no further merging).
        partition = tuple((agent,) for agent in group)
        status, payload, _ = self._run(
            partition, tuple(mine), others, False, {}
        )
        return payload if status == "solved" else None

    def _mdd(self, node, agent):
        mdd = node.mdds.get(agent)
        if mdd is None:
            mine = [c for c in node.constraints if c.agent_id == agent]
            mdd = build_mdd(
                self.graph, self.starts[agent], self.goals[agent], mine,
                node.paths[agent], self.distances[agent],
            )
            node.mdds[agent] = mdd
        return mdd

    # ------------------------------------------------------------ high level

    def _make_root(self, partition, constraints, external, counts):
        paths = {}
        for group in partition:
            planned = self._plan_group(group, constraints, paths, external)
            if planned is None:
                return None
            paths.update(planned)
        node = _Node()
        node.constraints = tuple(constraints)
        node.paths = paths
        node.cost = sum_of_costs(paths)
        node.conflicts = self._update_conflicts([], paths, paths.keys())
        node.mdds = {}
        node.partition = partition
        node.group_of = {a: g for g in partition for a in g}
        node.counts = dict(counts)
        self.result.generated += 1
        return node

    def _push(self, heap, tie, node):
        heappush(
            heap, (round(node.cost, 9), len(node.conflicts), next(tie), node)
        )

    def _select(self, node):
        """Pick the conflict to resolve: cardinal first, then by time."""
        conflicts = node.conflicts
        if not self.prioritize:
            return conflicts[0], None
        best = None
        for conflict in conflicts:
            group_1 = node.group_of[conflict.agent_1]
            group_2 = node.group_of[conflict.agent_2]
            kind = NON_CARDINAL
            if len(group_1) == 1 and len(group_2) == 1:
                mdd_1 = self._mdd(node, conflict.agent_1)
                mdd_2 = self._mdd(node, conflict.agent_2)
                if mdd_1 is not None and mdd_2 is not None:
                    kind = classify(conflict, mdd_1, mdd_2)
            if kind == CARDINAL:
                return conflict, kind
            if best is None or kind < best[1]:
                best = (conflict, kind)
        return best

    def _try_bypass(self, node, conflict, external):
        def replan(agent, candidate_constraints):
            return self._plan_group(
                node.group_of[agent], candidate_constraints, node.paths,
                external,
            )

        outcome = try_bypass(
            node.paths, node.constraints, conflict, replan, make_constraint,
            conflict_count_fn=self._count_conflicts,
        )
        if not outcome.applied:
            return False
        node.paths = outcome.solution
        node.cost = outcome.new_cost
        node.conflicts = self._update_conflicts(
            node.conflicts, node.paths, outcome.changed_agents
        )
        self.result.bypasses += 1
        return True

    def _resolve(self, node, external):
        """Bypass conflicts while possible; return the conflict to split."""
        while node.conflicts:
            conflict, kind = self._select(node)
            if (
                self.bypass
                and kind != CARDINAL
                and self._try_bypass(node, conflict, external)
            ):
                continue
            return conflict, kind
        return None, None

    def _child(self, node, agent, constraint, counts, external):
        group = node.group_of[agent]
        constraints = node.constraints + (constraint,)
        planned = self._plan_group(group, constraints, node.paths, external)
        if planned is None:
            return None
        child = _Node()
        child.constraints = constraints
        child.paths = dict(node.paths)
        child.paths.update(planned)
        child.cost = (
            node.cost
            - sum(path_cost(node.paths[a]) for a in group)
            + sum(path_cost(p) for p in planned.values())
        )
        child.conflicts = self._update_conflicts(
            node.conflicts, child.paths, group
        )
        child.mdds = dict(node.mdds)
        for member in group:
            child.mdds.pop(member, None)
        child.partition = node.partition
        child.group_of = node.group_of
        child.counts = counts
        self.result.generated += 1
        return child

    @staticmethod
    def _merged(node, group_a, group_b):
        """Partition and conflict counts after merging two meta-agents."""
        merged = tuple(sorted(group_a + group_b))
        partition = tuple(
            sorted(
                [g for g in node.partition if g not in (group_a, group_b)]
                + [merged]
            )
        )
        counts = {}
        pair = _group_pair(group_a, group_b)
        for (g1, g2), value in node.counts.items():
            if (g1, g2) == pair:
                continue
            g1 = merged if g1 in (group_a, group_b) else g1
            g2 = merged if g2 in (group_a, group_b) else g2
            key = _group_pair(g1, g2)
            counts[key] = counts.get(key, 0) + value
        return merged, partition, counts

    def _run(self, partition, constraints, external, allow_merge, counts):
        """CBS-style search over ``partition`` (a tuple of agent groups).

        Returns ``("solved", paths, None)``, ``("none", None, None)`` or, when
        a merge restarts the search, ``("restart", partition, counts)``.
        """
        root = self._make_root(partition, constraints, external, counts)
        if root is None:
            return "none", None, None
        heap = []
        tie = count()
        self._push(heap, tie, root)

        while heap:
            self._check_time()
            node = heappop(heap)[-1]
            self.result.expanded += 1

            conflict, kind = self._resolve(node, external)
            if conflict is None:
                return "solved", node.paths, None

            group_1 = node.group_of[conflict.agent_1]
            group_2 = node.group_of[conflict.agent_2]
            pair = _group_pair(group_1, group_2)

            if (
                allow_merge
                and self.merge_threshold is not None
                and node.counts.get(pair, 0) >= self.merge_threshold
            ):
                merged, new_partition, new_counts = self._merged(
                    node, group_1, group_2
                )
                self.result.merges += 1
                if self.merge_restart:
                    return "restart", new_partition, new_counts
                planned = self._plan_group(
                    merged, node.constraints, node.paths, external
                )
                if planned is None:
                    continue
                node.paths = dict(node.paths)
                node.paths.update(planned)
                node.cost = sum_of_costs(node.paths)
                node.conflicts = self._update_conflicts(
                    node.conflicts, node.paths, merged
                )
                node.mdds = {
                    a: m for a, m in node.mdds.items() if a not in merged
                }
                node.partition = new_partition
                node.group_of = {a: g for g in new_partition for a in g}
                node.counts = new_counts
                self._push(heap, tie, node)
                continue

            if kind == CARDINAL:
                self.result.cardinal += 1
            elif kind == SEMI_CARDINAL:
                self.result.semi_cardinal += 1
            else:
                self.result.non_cardinal += 1

            child_counts = dict(node.counts)
            child_counts[pair] = child_counts.get(pair, 0) + 1
            for agent in (conflict.agent_1, conflict.agent_2):
                child = self._child(
                    node, agent, make_constraint(conflict, agent),
                    child_counts, external,
                )
                if child is not None:
                    self._push(heap, tie, child)
        return "none", None, None

    def solve(self):
        began = _time.perf_counter()
        result = self.result
        partition = tuple((i,) for i in range(len(self.agents)))
        counts = {}
        try:
            while True:
                status, payload, extra = self._run(
                    partition, (), [], True, counts
                )
                if status == "restart":
                    partition, counts = payload, extra
                    continue
                break
            if status == "solved":
                result.status = "SOLVED"
                result.solution = {
                    self.agents[i]: payload[i] for i in range(len(self.agents))
                }
                result.cost = sum_of_costs(payload)
            else:
                result.status = "NO_SOLUTION"
        except SearchTimeout:
            result.status = "TIMEOUT"
        result.final_partition = [
            [self.agents[i] for i in group] for group in partition
        ]
        result.runtime_sec = _time.perf_counter() - began
        return result


def icbs(
    map_data,
    starts,
    goals,
    *,
    diagonal=True,
    allow_corner_cutting=True,
    bypass=True,
    prioritize=True,
    merge_threshold=10,
    merge_restart=True,
    time_limit=None,
):
    """Run ICBS and return an ``ICBSResult`` with statistics.

    starts, goals: {agent_id: (x, y)}.
    diagonal: allow 8-direction moves (cost sqrt(2) for diagonals).
    allow_corner_cutting: allow diagonal moves past obstacle corners.
    bypass: enable bypassing.
    prioritize: enable MDD-based conflict prioritization.
    merge_threshold: ``B`` of MA-CBS; ``None`` disables merging. Two
        meta-agents are merged once they have conflicted ``B`` times on the
        current branch (``B = 0`` merges at the first conflict).
    merge_restart: restart from a new root after a merge (True) or replan the
        merged node in place (False).
    time_limit: seconds, or None.

    With ``bypass=False, prioritize=False, merge_threshold=None`` this is
    plain optimal CBS.
    """
    if set(starts) != set(goals):
        raise ValueError("Starts and goals must have the same agent IDs")
    if merge_threshold is not None and merge_threshold < 0:
        raise ValueError("merge_threshold must be non-negative or None")

    agents = list(starts)
    start_cells = [tuple(starts[a]) for a in agents]
    goal_cells = [tuple(goals[a]) for a in agents]

    if not agents:
        return ICBSResult("SOLVED", solution={}, cost=0.0)
    if len(set(start_cells)) != len(agents) or len(set(goal_cells)) != len(agents):
        return ICBSResult("NO_SOLUTION")
    walkable = map_data.is_walkable
    if any(not walkable(*c) for c in start_cells + goal_cells):
        return ICBSResult("NO_SOLUTION")

    search = _Search(
        map_data, agents, start_cells, goal_cells, diagonal,
        allow_corner_cutting, bypass, prioritize, merge_threshold,
        merge_restart, time_limit,
    )
    return search.solve()


def solve_icbs(
    map_data, starts, goals, diagonal=True, allow_corner_cutting=True,
    **options
):
    """Solver interface of the project: ``{agent: path}`` or ``None``.

    ``options`` are the keyword arguments of ``icbs`` (``bypass``,
    ``prioritize``, ``merge_threshold``, ``merge_restart``, ``time_limit``).
    """
    return icbs(
        map_data, starts, goals, diagonal=diagonal,
        allow_corner_cutting=allow_corner_cutting, **options
    ).solution
