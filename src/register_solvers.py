
"""Register all team MAPF solvers."""

from src.ecbs import solve_ecbs
from src.simple_solver import prioritized_planning
from src.solver_registry import register_solver


register_solver(
    "PrioritizedPlanning",
    prioritized_planning
)


# TODO: Register TV1
# register_solver("TV1", tv1_adapter)

# TODO: Register TV2
# register_solver("TV2", tv2_adapter)

register_solver("ECBS", solve_ecbs)
