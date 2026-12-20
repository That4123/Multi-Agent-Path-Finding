
"""Parser for MovingAI .map and .scen files."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass
class Scenario:
    bucket: int
    map_name: str
    width: int
    height: int
    start: Tuple[int, int]
    goal: Tuple[int, int]
    optimal_length: float


@dataclass
class MovingAIMap:
    width: int
    height: int
    grid: List[List[bool]]

    def is_walkable(self, x: int, y: int) -> bool:
        """Return True if cell (x, y) is inside the map and walkable."""
        return (
            0 <= x < self.width
            and 0 <= y < self.height
            and self.grid[y][x]
        )


def load_map(path):
    """Read a MovingAI .map file.

    True = walkable
    False = obstacle
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()

    try:
        header_end = next(
            i for i, line in enumerate(lines)
            if line.strip().lower() == "map"
        )

        metadata = {}
        for line in lines[:header_end]:
            parts = line.split()
            if len(parts) == 2:
                metadata[parts[0].lower()] = parts[1]

        width = int(metadata["width"])
        height = int(metadata["height"])

        map_rows = lines[header_end + 1:header_end + 1 + height]

        if len(map_rows) != height:
            raise ValueError("Incorrect number of map rows")

        if any(len(row) != width for row in map_rows):
            raise ValueError("Incorrect map row width")

        # MovingAI: ., G, S are walkable.
        # @, O, T, W are obstacles.
        walkable_chars = {".", "G", "S"}

        grid = [
            [cell in walkable_chars for cell in row]
            for row in map_rows
        ]

        return MovingAIMap(
            width=width,
            height=height,
            grid=grid
        )

    except (StopIteration, KeyError, ValueError) as error:
        raise ValueError(
            "Invalid MovingAI map file: {}".format(path)
        ) from error


def load_scenarios(path):
    """Read a MovingAI .scen file."""
    scenarios = []

    lines = Path(path).read_text(encoding="utf-8").splitlines()

    for line_number, line in enumerate(lines, start=1):
        line = line.strip()

        if not line or line.startswith("version"):
            continue

        parts = line.split()

        if len(parts) != 9:
            raise ValueError(
                "Invalid scenario at line {}".format(line_number)
            )

        try:
            scenario = Scenario(
                bucket=int(parts[0]),
                map_name=parts[1],
                width=int(parts[2]),
                height=int(parts[3]),
                start=(int(parts[4]), int(parts[5])),
                goal=(int(parts[6]), int(parts[7])),
                optimal_length=float(parts[8])
            )
        except ValueError as error:
            raise ValueError(
                "Invalid scenario values at line {}".format(line_number)
            ) from error

        scenarios.append(scenario)

    return scenarios


def validate_scenarios(map_data, scenarios):
    """Check scenario dimensions, coordinates and walkability."""
    for index, scenario in enumerate(scenarios):
        if (
            scenario.width != map_data.width
            or scenario.height != map_data.height
        ):
            raise ValueError(
                "Scenario {} has incorrect map dimensions".format(index)
            )

        sx, sy = scenario.start
        gx, gy = scenario.goal

        if not map_data.is_walkable(sx, sy):
            raise ValueError(
                "Scenario {} has invalid or blocked start".format(index)
            )

        if not map_data.is_walkable(gx, gy):
            raise ValueError(
                "Scenario {} has invalid or blocked goal".format(index)
            )

    return True
