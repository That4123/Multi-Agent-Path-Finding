
"""Registry for all MAPF solvers."""

SOLVERS = {}


def register_solver(name, solver):
    """Register a solver."""
    if not name:
        raise ValueError("Solver name cannot be empty")

    if name in SOLVERS:
        raise ValueError(
            "Solver '{}' is already registered".format(name)
        )

    if not callable(solver):
        raise TypeError("Solver must be callable")

    SOLVERS[name] = solver


def get_solver(name):
    """Get a solver by name."""
    if name not in SOLVERS:
        raise KeyError(
            "Unknown solver '{}'. Available: {}".format(
                name, list(SOLVERS.keys())
            )
        )

    return SOLVERS[name]


def get_all_solvers():
    """Return a copy of all registered solvers."""
    return SOLVERS.copy()
