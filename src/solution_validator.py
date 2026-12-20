
"""Independent solution validator for Multi-Agent Path Finding (MAPF)."""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any

from src.movingai_parser import MovingAIMap

Position = Tuple[int, int]
Path = List[Position]
Paths = Dict[Any, Path]


@dataclass
class ValidationResult:
    valid: bool
    errors: List[str] = field(default_factory=list)

    def __str__(self):
        if self.valid:
            return "VALID: All MAPF constraints satisfied."

        return "INVALID:\n" + "\n".join(
            "- " + error for error in self.errors
        )


def validate_solution(
    map_data: MovingAIMap,
    paths: Paths,
    expected_starts: Optional[Dict[Any, Position]] = None,
    expected_goals: Optional[Dict[Any, Position]] = None,
    diagonal: bool = True,
) -> ValidationResult:
    """Validate a MAPF solution.

    Assumptions:
    - Coordinates use (x, y).
    - Paths contain one position per timestep.
    - Agents wait at their final position after reaching the goal.
    - Diagonal movement is allowed by default.
    """

    errors = []

    if not paths:
        return ValidationResult(
            valid=False,
            errors=["No agent paths provided."]
        )

    # 1. Validate individual paths.
    for agent, path in paths.items():

        if not isinstance(path, (list, tuple)) or len(path) == 0:
            errors.append(
                "Agent {} has an empty or invalid path.".format(agent)
            )
            continue

        for t, position in enumerate(path):

            if (
                not isinstance(position, (list, tuple))
                or len(position) != 2
            ):
                errors.append(
                    "Agent {} has invalid coordinate at timestep {}."
                    .format(agent, t)
                )
                continue

            x, y = position

            if not map_data.is_walkable(x, y):
                errors.append(
                    "Agent {} enters obstacle or leaves map "
                    "at timestep {}: {}".format(agent, t, position)
                )

        # Check movement between consecutive positions.
        for t in range(len(path) - 1):
            p1 = path[t]
            p2 = path[t + 1]

            if (
                not isinstance(p1, (list, tuple))
                or not isinstance(p2, (list, tuple))
                or len(p1) != 2
                or len(p2) != 2
            ):
                continue

            dx = abs(p2[0] - p1[0])
            dy = abs(p2[1] - p1[1])

            if dx == 0 and dy == 0:
                continue  # Waiting is allowed.

            if diagonal:
                allowed = max(dx, dy) == 1
            else:
                allowed = dx + dy == 1

            if not allowed:
                errors.append(
                    "Agent {} has invalid movement from {} to {} "
                    "at timestep {}.".format(agent, p1, p2, t)
                )

        # Check Start and Goal.
        if expected_starts and agent in expected_starts:
            if tuple(path[0]) != tuple(expected_starts[agent]):
                errors.append(
                    "Agent {} starts at {}, expected {}."
                    .format(agent, path[0], expected_starts[agent])
                )

        if expected_goals and agent in expected_goals:
            if tuple(path[-1]) != tuple(expected_goals[agent]):
                errors.append(
                    "Agent {} ends at {}, expected {}."
                    .format(agent, path[-1], expected_goals[agent])
                )

    # 2. Check collisions.
    max_time = max(
        (len(path) for path in paths.values()),
        default=0
    )

    agents = list(paths.keys())

    def position_at(path, t):
        # Agent waits at its final position.
        return path[min(t, len(path) - 1)]

    for t in range(max_time):

        # Vertex collision.
        occupied = {}

        for agent in agents:
            path = paths[agent]

            if not path:
                continue

            pos = position_at(path, t)

            if pos in occupied:
                errors.append(
                    "Vertex collision at timestep {}: "
                    "agents {} and {} at {}."
                    .format(t, occupied[pos], agent, pos)
                )
            else:
                occupied[pos] = agent

        # Edge collision.
        if t == max_time - 1:
            continue

        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):

                a1 = agents[i]
                a2 = agents[j]

                p1 = paths[a1]
                p2 = paths[a2]

                if not p1 or not p2:
                    continue

                a1_now = position_at(p1, t)
                a1_next = position_at(p1, t + 1)

                a2_now = position_at(p2, t)
                a2_next = position_at(p2, t + 1)

                if (
                    a1_now == a2_next
                    and a2_now == a1_next
                    and a1_now != a1_next
                ):
                    errors.append(
                        "Edge collision at timestep {}: "
                        "agents {} and {} swap positions."
                        .format(t, a1, a2)
                    )

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors
    )
