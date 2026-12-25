"""Kiểu dữ liệu dùng chung cho các bộ giải MAPF.

Quy ước của dự án:
- Luật di chuyển và chi phí theo src/space_time_astar.py: robot đi 8 hướng hoặc
  đứng chờ; đi thẳng và chờ tốn 1, đi chéo tốn sqrt(2). Mọi hành động đều mất
  đúng một bước thời gian, nên chi phí và thời gian là hai đại lượng khác nhau.
- Tọa độ là (x, y).
- path[t] là vị trí của robot ở thời điểm t.
- Robot tới đích thì đứng lại đó và vẫn chiếm ô đích.
"""

from dataclasses import dataclass
from math import fsum
from typing import Any, Dict, List, Optional, Tuple

from src.solution_metrics import path_cost

Position = Tuple[int, int]
Path = List[Position]


@dataclass(frozen=True)
class State:
    """Vị trí (x, y) của một robot tại một thời điểm."""

    x: int
    y: int
    time: int


@dataclass(frozen=True)
class Constraint:
    """Điều cấm đối với một robot.

    - v is None: cấm ở ô u tại thời điểm time.
    - v khác None: cấm đi u -> v trong khoảng từ time - 1 đến time.
    """

    agent_id: Any
    u: Position
    v: Optional[Position]
    time: int


@dataclass(frozen=True)
class Conflict:
    """Va chạm giữa hai robot.

    - type == "vertex": cả hai cùng ở ô u tại thời điểm time (v is None).
    - type == "edge": agent_1 đi u -> v, agent_2 đi v -> u, cùng tới lúc time.
    """

    agent_1: Any
    agent_2: Any
    u: Position
    v: Optional[Position]
    time: int
    type: str


@dataclass
class HighLevelNode:
    """Một nút của cây ràng buộc (Constraint Tree)."""

    constraints: List[Constraint]
    solution: Dict[Any, Path]
    cost: float


def sum_of_costs(solution):
    """Tổng chi phí của mọi robot."""
    return fsum(path_cost(path) for path in solution.values())


def position_at(path, time):
    """Vị trí tại một thời điểm; sau khi tới đích thì đứng yên ở đích."""
    return path[min(time, len(path) - 1)]
