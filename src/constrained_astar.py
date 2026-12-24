"""Tầng thấp của CBS: Space-Time A* cho một robot, tuân theo ràng buộc.

Khác với space_time_astar trong simple_solver.py (né đường của robot khác),
hàm ở đây chỉ quan tâm tới các ràng buộc của chính robot đang xét.
"""

import heapq
import math
from collections import Counter, deque

from src.core import position_at

MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]
ACTIONS = [(0, 0), *MOVES]  # gồm cả đứng chờ


def neighbors(map_data, cell):
    """Các ô kề đi được, theo 4 hướng."""
    x, y = cell
    for dx, dy in MOVES:
        nxt = (x + dx, y + dy)
        if map_data.is_walkable(*nxt):
            yield nxt


def distances_to_goal(map_data, goal):
    """BFS từ đích: {ô: số bước ít nhất để tới đích}. Đây là heuristic h."""
    if not map_data.is_walkable(*goal):
        return {}

    distance = {goal: 0}
    queue = deque([goal])

    while queue:
        cell = queue.popleft()
        for nxt in neighbors(map_data, cell):
            if nxt not in distance:
                distance[nxt] = distance[cell] + 1
                queue.append(nxt)

    return distance


class OtherPaths:
    """Bảng tra: robot khác đang ở đâu và đi nước nào tại mỗi thời điểm.

    Đây là "conflict avoidance table" trong Sharon et al. 2015, mục 4.3.
    Chỉ dựng dữ liệu cho những thời điểm A* thực sự hỏi tới.
    """

    def __init__(self, paths):
        self.paths = paths
        self.last_time = max((len(path) - 1 for path in paths), default=0)
        self.tables = {}

    def count_conflicts(self, cell, nxt, time):
        """Số va chạm nếu đi cell -> nxt và tới nơi lúc time."""
        # Sau last_time + 1, mọi robot khác đều đã đứng yên.
        time = min(time, self.last_time + 1)
        if time not in self.tables:
            self.tables[time] = self._build(time)
        cells, moves = self.tables[time]
        return cells[nxt] + moves[(nxt, cell)]

    def _build(self, time):
        cells, moves = Counter(), Counter()
        for path in self.paths:
            u, v = position_at(path, time - 1), position_at(path, time)
            cells[v] += 1
            if u != v:
                moves[(u, v)] += 1
        return cells, moves


def find_path(map_data, start, goal, constraints=(), h=None, other_paths=()):
    """Tìm đường ngắn nhất thỏa mọi ràng buộc, hoặc None nếu không có.

    constraints: các Constraint của riêng robot này.
    h: kết quả distances_to_goal(map_data, goal), truyền vào để khỏi tính lại.
    other_paths: đường của các robot khác. Chỉ dùng để chọn giữa các đường
        dài bằng nhau: ưu tiên đường ít va chạm. Độ dài kết quả không đổi.
    """
    if h is None:
        h = distances_to_goal(map_data, goal)

    if start not in h:
        return None

    banned_cells = {(c.u, c.time) for c in constraints if c.v is None}
    banned_moves = {(c.u, c.v, c.time) for c in constraints if c.v is not None}

    if (start, 0) in banned_cells:
        return None

    # Chỉ được dừng hẳn ở đích sau ràng buộc cuối cùng tại ô đích.
    last_goal_ban = max(
        (time for cell, time in banned_cells if cell == goal), default=-1
    )

    # Sau ràng buộc cuối cùng, robot cần thêm ít hơn len(h) bước để tới đích.
    max_time = max((c.time for c in constraints), default=0) + len(h)

    others = OtherPaths(other_paths) if other_paths else None

    # Phần tử heap: (f, số va chạm, -t, ô, trạng thái cha).
    # f đứng đầu nên đường tìm được luôn ngắn nhất; số va chạm chỉ phá thế hòa.
    # Mỗi hành động tốn 1 nên g luôn bằng t.
    open_heap = [(h[start], 0, 0, start, None)]
    fewest_conflicts = {(start, 0): 0}
    parent = {}

    while open_heap:
        _, conflicts, negative_time, cell, came_from = heapq.heappop(open_heap)
        time = -negative_time
        state = (cell, time)

        if state in parent:
            continue
        parent[state] = came_from

        if cell == goal and time > last_goal_ban:
            return _build_path(parent, state)

        if time >= max_time:
            continue

        next_time = time + 1
        x, y = cell

        for dx, dy in ACTIONS:
            nxt = (x + dx, y + dy)
            next_state = (nxt, next_time)

            # h chứa đúng những ô đi được và tới được đích.
            if nxt not in h or next_state in banned_cells:
                continue
            if (cell, nxt, next_time) in banned_moves:
                continue

            new_conflicts = conflicts
            if others is not None:
                new_conflicts += others.count_conflicts(cell, nxt, next_time)

            if new_conflicts >= fewest_conflicts.get(next_state, math.inf):
                continue

            fewest_conflicts[next_state] = new_conflicts
            heapq.heappush(
                open_heap,
                (next_time + h[nxt], new_conflicts, -next_time, nxt, state),
            )

    return None


def _build_path(parent, state):
    """Đi ngược từ đích về điểm xuất phát."""
    path = []
    while state is not None:
        path.append(state[0])
        state = parent[state]
    path.reverse()
    return path
