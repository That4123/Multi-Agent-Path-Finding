
"""Register all team MAPF solvers."""

from src.ecbs import solve_ecbs
from src.prioritized import prioritized_planning
from src.solver_registry import register_solver


register_solver(
    "PrioritizedPlanning",
    prioritized_planning
)


# TODO: Register TV2
# register_solver("TV2", tv2_adapter)

register_solver("ECBS", solve_ecbs)
