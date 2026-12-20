
"""Register all team MAPF solvers."""

from src.solver_registry import register_solver
from src.cbs import solve_cbs
from src.simple_solver import prioritized_planning


register_solver(
    "PrioritizedPlanning",
    prioritized_planning
)


# TODO: Register TV1
# register_solver("TV1", tv1_adapter)

# TV2: Conflict-Based Search (optimal)
register_solver("CBS", solve_cbs)

# TODO: Register TV3
# register_solver("TV3", tv3_adapter)
