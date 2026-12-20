"""Solver-agnostic Bypass primitive; integrate after agreeing team APIs."""
from copy import deepcopy
from dataclasses import dataclass
from typing import Optional, Dict, Any, List

@dataclass
class BypassResult:
    applied: bool
    solution: Optional[Dict[Any, Any]] = None
    constraints: Optional[List[Any]] = None
    new_cost: Optional[float] = None
    replanned_agent: Optional[int] = None

def path_cost(path):
    # A path with T moves contains T+1 positions.
    return max(0, len(path) - 1)

def solution_cost(solution):
    return sum(path_cost(path) for path in solution.values())

def try_bypass(solution, constraints, conflict, replan, make_constraint,
               cost_fn=solution_cost):
    """Try either CBS branch; accept only a conflict-avoiding equal-cost replan.

    replan(agent_id, candidate_constraints) -> path or None
    make_constraint(conflict, agent_id) -> constraint
    On success caller must refresh conflicts on the modified node and continue
    without creating a child CT node.
    """
    old_cost = cost_fn(solution)
    for agent_id in (conflict.agent_1, conflict.agent_2):
        new_constraints = list(constraints) + [make_constraint(conflict, agent_id)]
        new_path = replan(agent_id, new_constraints)
        if new_path is None:
            continue
        new_solution = deepcopy(solution)
        new_solution[agent_id] = new_path
        new_cost = cost_fn(new_solution)
        if new_cost == old_cost:
            return BypassResult(True, new_solution, new_constraints,
                                 new_cost, agent_id)
    return BypassResult(False)

def apply_bypass_to_node(node, conflict, replan, make_constraint,
                         cost_fn=solution_cost):
    result = try_bypass(node.solution, node.constraints, conflict,
                        replan, make_constraint, cost_fn)
    if result.applied:
        node.solution = result.solution
        node.constraints = result.constraints
        node.cost = result.new_cost
    return result
