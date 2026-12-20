
"""Metrics for MAPF solutions. Compatible with Python 3.9."""

import math


def path_cost(path, diagonal=True):
    """Calculate the cost of one agent's path.

    Cardinal move = 1
    Diagonal move = sqrt(2)
    Wait = 1
    """
    if not path:
        raise ValueError("Path cannot be empty")

    total = 0.0

    for i in range(len(path) - 1):
        x1, y1 = path[i]
        x2, y2 = path[i + 1]

        dx = abs(x2 - x1)
        dy = abs(y2 - y1)

        if dx == 0 and dy == 0:
            total += 1.0
        elif diagonal and dx == 1 and dy == 1:
            total += math.sqrt(2)
        elif dx + dy == 1:
            total += 1.0
        else:
            raise ValueError(
                "Invalid movement from {} to {}".format(
                    path[i], path[i + 1]
                )
            )

    return total


def solution_cost(paths, diagonal=True):
    """Calculate Sum of Costs (SOC) for all agents."""
    if not paths:
        raise ValueError("No paths provided")

    return sum(
        path_cost(path, diagonal)
        for path in paths.values()
    )


def optimality_gap(solution_soc, optimal_soc):
    """Calculate relative optimality gap as a percentage.

    Gap = (solution SOC - optimal SOC) / optimal SOC * 100

    optimal_soc must be a valid optimal MAPF SOC or a
    proven lower bound, not a single-agent .scen distance.
    """
    if optimal_soc is None:
        return None

    if optimal_soc < 0 or solution_soc < 0:
        raise ValueError("Costs cannot be negative")

    if optimal_soc == 0:
        return 0.0 if solution_soc == 0 else None

    if solution_soc + 1e-9 < optimal_soc:
        raise ValueError(
            "Solution cost is below the supplied optimal reference"
        )

    return (
        (solution_soc - optimal_soc) / optimal_soc
    ) * 100.0
