"""Conflict-Based Search (CBS): bộ giải MAPF tối ưu theo sum-of-costs.

Theo Algorithm 2 trong: G. Sharon, R. Stern, A. Felner, N. R. Sturtevant,
"Conflict-based search for optimal multi-agent pathfinding", AIJ 219, 2015.
"""

import heapq
import time
from dataclasses import dataclass
from itertools import combinations, count
from typing import Any, Dict, Optional

from src.constrained_astar import find_path
from src.core import (
    Conflict,
    Constraint,
    HighLevelNode,
    Path,
    sum_of_costs,
)
from src.space_time_astar import distances_to_goal


@dataclass
class CBSResult:
    """Kết quả và số liệu của một lần chạy.

    status: "SOLVED", "NO_SOLUTION" hoặc "TIMEOUT".
    """

    status: str
    solution: Optional[Dict[Any, Path]] = None
    cost: Optional[float] = None
    expanded: int = 0
    generated: int = 0
    runtime_sec: float = 0.0
    low_level_sec: float = 0.0


def conflicts_between(agent_1, path_1, agent_2, path_2):
    """Mọi va chạm đỉnh và đổi chỗ giữa hai robot, xếp theo thời gian."""
    # Robot tới đích trước thì đứng yên ở đích: kéo dài đường ngắn hơn.
    length = max(len(path_1), len(path_2))
    path_1 = path_1 + [path_1[-1]] * (length - len(path_1))
    path_2 = path_2 + [path_2[-1]] * (length - len(path_2))

    conflicts = [
        Conflict(agent_1, agent_2, cell, None, t, "vertex")
        for t, (cell, other) in enumerate(zip(path_1, path_2))
        if cell == other
    ]
    conflicts += [
        Conflict(agent_1, agent_2, u, v, t, "edge")
        for t, (u, v, other_u, other_v) in enumerate(
            zip(path_1, path_1[1:], path_2, path_2[1:]), start=1
        )
        if u == other_v and v == other_u and u != v
    ]
    conflicts.sort(key=lambda conflict: conflict.time)
    return conflicts


def find_conflicts(solution):
    """Mọi va chạm giữa mọi cặp robot, xếp theo thời gian."""
    conflicts = []
    for (a, path_a), (b, path_b) in combinations(solution.items(), 2):
        conflicts += conflicts_between(a, path_a, b, path_b)
    conflicts.sort(key=lambda conflict: conflict.time)
    return conflicts


def update_conflicts(conflicts, solution, agent):
    """Danh sách va chạm sau khi chỉ mình agent đổi đường.

    Va chạm giữa các robot khác giữ nguyên, nên không cần kiểm tra lại.
    """
    updated = [
        c for c in conflicts if agent != c.agent_1 and agent != c.agent_2
    ]
    for other, path in solution.items():
        if other != agent:
            updated += conflicts_between(agent, solution[agent], other, path)
    updated.sort(key=lambda conflict: conflict.time)
    return updated


def make_constraint(conflict, agent_id):
    """Ràng buộc cấm agent_id lặp lại phần của nó trong va chạm."""
    if conflict.type == "vertex":
        return Constraint(agent_id, conflict.u, None, conflict.time)

    if agent_id == conflict.agent_1:
        return Constraint(agent_id, conflict.u, conflict.v, conflict.time)

    # agent_2 đi ngược chiều với agent_1.
    return Constraint(agent_id, conflict.v, conflict.u, conflict.time)


def cbs(
    map_data,
    starts,
    goals,
    time_limit=None,
    avoid_conflicts=True,
    diagonal=True,
    allow_corner_cutting=True,
):
    """Chạy CBS và trả về CBSResult.

    time_limit: số giây tối đa, None là không giới hạn. Nếu bài toán vô nghiệm,
    CBS có thể chạy mãi (Sharon et al. 2015, mục 5.2.2), nên hãy đặt giới hạn
    khi chưa chắc có nghiệm.

    avoid_conflicts: khi có nhiều đường rẻ nhất, tầng thấp chọn đường ít
    va chạm với robot khác. Đặt False để đo tác dụng của nó (ablation); cả hai
    cách đều cho nghiệm tối ưu.
    """
    if set(starts) != set(goals):
        raise ValueError("Starts and goals must have the same agent IDs")

    began = time.perf_counter()
    result = CBSResult(status="NO_SOLUTION")

    def finish(status):
        result.status = status
        result.runtime_sec = time.perf_counter() - began
        return result

    starts = {agent: tuple(cell) for agent, cell in starts.items()}
    goals = {agent: tuple(cell) for agent, cell in goals.items()}

    # Hai robot chung điểm xuất phát hoặc chung đích thì chắc chắn vô nghiệm.
    if (
        len(set(starts.values())) < len(starts)
        or len(set(goals.values())) < len(goals)
    ):
        return finish("NO_SOLUTION")

    h = {
        agent: distances_to_goal(
            map_data,
            goals[agent],
            diagonal=diagonal,
            allow_corner_cutting=allow_corner_cutting,
        )
        for agent in goals
    }

    def replan(agent, constraints, solution):
        """Tìm đường cho agent; solution chứa đường của các robot khác."""
        low_level_began = time.perf_counter()
        own = [c for c in constraints if c.agent_id == agent]
        others = [
            path for other, path in solution.items() if other != agent
        ] if avoid_conflicts else []
        path = find_path(
            map_data,
            starts[agent],
            goals[agent],
            own,
            h[agent],
            others,
            diagonal=diagonal,
            allow_corner_cutting=allow_corner_cutting,
        )
        result.low_level_sec += time.perf_counter() - low_level_began
        return path

    # OPEN xếp theo: chi phí, rồi số va chạm, rồi thứ tự tạo (FIFO).
    # Chi phí được làm tròn để sai số của sqrt(2) không che mất thế hòa.
    open_heap = []
    order = count()

    def push(node, conflicts):
        heapq.heappush(
            open_heap,
            (round(node.cost, 9), len(conflicts), next(order), node, conflicts),
        )
        result.generated += 1

    # Nút gốc: mỗi robot đi đường rẻ nhất, chưa có ràng buộc.
    root_solution = {}
    for agent in starts:
        path = replan(agent, [], root_solution)
        if path is None:
            return finish("NO_SOLUTION")
        root_solution[agent] = path
    push(
        HighLevelNode([], root_solution, sum_of_costs(root_solution)),
        find_conflicts(root_solution),
    )

    while open_heap:
        if time_limit is not None and time.perf_counter() - began > time_limit:
            return finish("TIMEOUT")

        _, _, _, node, conflicts = heapq.heappop(open_heap)
        result.expanded += 1

        if not conflicts:
            result.solution = node.solution
            result.cost = node.cost
            return finish("SOLVED")

        # Tách nhánh ở va chạm sớm nhất: mỗi nút con cấm một trong hai robot.
        conflict = conflicts[0]
        for agent in (conflict.agent_1, conflict.agent_2):
            constraints = node.constraints + [make_constraint(conflict, agent)]
            path = replan(agent, constraints, node.solution)
            if path is None:
                continue

            solution = dict(node.solution)
            solution[agent] = path
            push(
                HighLevelNode(constraints, solution, sum_of_costs(solution)),
                update_conflicts(conflicts, solution, agent),
            )

    return finish("NO_SOLUTION")


def solve_cbs(
    map_data, starts, goals, diagonal=True, allow_corner_cutting=True
):
    """Giao diện chung của nhóm: trả về {agent: path} hoặc None."""
    return cbs(
        map_data,
        starts,
        goals,
        diagonal=diagonal,
        allow_corner_cutting=allow_corner_cutting,
    ).solution
