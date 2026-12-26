"""Bypass (Boyarski et al., 2015): resolve a conflict without splitting.

Instead of branching on a conflict, try to replan one of the two agents so
that it avoids the conflict with a path of the *same cost*. If that new path
also reduces the number of conflicts, adopt it inside the current CT node and
keep going; no child node is created.

Two details matter for correctness:

* The node keeps its own constraints. The constraint of the tried branch is
  only used to find the new path. Adding it to the node would throw away the
  solutions in which the *other* agent is the one that avoids the conflict,
  and the search would no longer be optimal.
* Accepting any equal-cost path is not enough: the number of conflicts must
  strictly decrease (``conflict_count_fn``), otherwise bypassing could cycle.

The primitive is solver-agnostic. ``replan(agent_id, candidate_constraints)``
may return a single path, or a ``{agent: path}`` dict when the agent belongs
to a meta-agent that is replanned as a group.
"""

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional

from src.core import sum_of_costs as _sum_of_costs
from src.solution_metrics import path_cost as _geometric_path_cost


@dataclass
class BypassResult:
    applied: bool
    solution: Optional[Dict[Any, Any]] = None
    constraints: Optional[List[Any]] = None  # constraints of the tried branch (info only)
    new_cost: Optional[float] = None
    replanned_agent: Optional[Any] = None
    changed_agents: Optional[FrozenSet[Any]] = None


def path_cost(path):
    """Geometric cost of a path: wait 1, straight 1, diagonal sqrt(2)."""
    return _geometric_path_cost(path)


def solution_cost(solution):
    return _sum_of_costs(solution)


def try_bypass(solution, constraints, conflict, replan, make_constraint,
               cost_fn=solution_cost, conflict_count_fn=None, tol=1e-9):
    """Try both CBS branches; accept an equal-cost replan with fewer conflicts.

    replan(agent_id, candidate_constraints) -> path, {agent: path} or None
    make_constraint(conflict, agent_id) -> constraint
    conflict_count_fn(solution, agents) -> number of conflicts that involve
        any of ``agents``. If it is None only the cost is compared.

    The caller must refresh the conflicts of the node after a success and
    must not create child nodes for the bypassed conflict.
    """
    old_cost = cost_fn(solution)
    old_count = None
    for agent_id in (conflict.agent_1, conflict.agent_2):
        new_constraints = list(constraints) + [make_constraint(conflict, agent_id)]
        replanned = replan(agent_id, new_constraints)
        if replanned is None:
            continue
        updates = replanned if isinstance(replanned, dict) else {agent_id: replanned}
        new_solution = dict(solution)
        new_solution.update(updates)
        new_cost = cost_fn(new_solution)
        if abs(new_cost - old_cost) > tol:
            continue
        if conflict_count_fn is not None:
            changed = set(updates)
            if old_count is None:
                old_count = conflict_count_fn(solution, changed)
            if conflict_count_fn(new_solution, changed) >= old_count:
                continue
        return BypassResult(True, new_solution, new_constraints, new_cost,
                            agent_id, frozenset(updates))
    return BypassResult(False)


def apply_bypass_to_node(node, conflict, replan, make_constraint,
                         cost_fn=solution_cost, conflict_count_fn=None):
    """Bypass on a node with ``solution``, ``constraints`` and ``cost``.

    Only the paths and the cost change; the node's constraints stay as they are.
    """
    result = try_bypass(node.solution, node.constraints, conflict,
                        replan, make_constraint, cost_fn, conflict_count_fn)
    if result.applied:
        node.solution = result.solution
        node.cost = result.new_cost
    return result
