
"""Register all team MAPF solvers."""

from src.cbs import solve_cbs
from src.ecbs import solve_ecbs
from src.icbs import solve_icbs
from src.prioritized import prioritized_planning
from src.solver_registry import register_solver


# TV1: Prioritized Planning (baseline)
register_solver(
    "PrioritizedPlanning",
    prioritized_planning
)

# TV2: Conflict-Based Search (optimal)
register_solver("CBS", solve_cbs)

# TV3: Enhanced CBS (bounded-suboptimal)
register_solver("ECBS", solve_ecbs)

# TV4: ICBS (conflict prioritization + bypassing + merge search)
register_solver("ICBS", solve_icbs)
