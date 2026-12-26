"""Tầng thấp của CBS: Space-Time A* cho một robot, tuân theo ràng buộc.

Khác với space_time_astar trong space_time_astar.py (né đường của robot khác),
hàm ở đây chỉ quan tâm tới các ràng buộc của chính robot đang xét.
Luật di chuyển, chi phí và heuristic dùng chung với src/space_time_astar.py.
"""

import heapq
import math
import time as _time
from collections import Counter
from itertools import count

from src.core import position_at
from src.space_time_astar import ACTIONS, EPSILON, distances_to_goal


class SearchTimeout(Exception):
    """Raised when low-level search exceeds its deadline."""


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


def find_path(
    map_data,
    start,
    goal,
    constraints=(),
    h=None,
    other_paths=(),
    diagonal=True,
    allow_corner_cutting=True,
    deadline=None,
):
    """Tìm đường rẻ nhất thỏa mọi ràng buộc, hoặc None nếu không có.

    constraints: các Constraint của riêng robot này.
    h: kết quả distances_to_goal(map_data, goal), truyền vào để khỏi tính lại.
    other_paths: đường của các robot khác. Chỉ dùng để chọn giữa các đường
        có chi phí bằng nhau: ưu tiên đường ít va chạm. Chi phí không đổi.
    diagonal: cho phép đi 8 hướng (True) hoặc chỉ 4 hướng (False).
    allow_corner_cutting: cho phép đi chéo sát góc vật cản (True) hay không.
    deadline: mốc perf_counter() tối đa; vượt quá sẽ ném SearchTimeout.
    """
    if h is None:
        h = distances_to_goal(
            map_data,
            goal,
            diagonal=diagonal,
            allow_corner_cutting=allow_corner_cutting,
        )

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

    # Phần tử heap: (f, số va chạm, h, thứ tự, g, thời điểm, ô, trạng thái cha).
    # f đứng đầu nên đường tìm được luôn rẻ nhất; số va chạm chỉ phá thế hòa.
    # Đi chéo tốn sqrt(2) nhưng vẫn mất một bước, nên phải lưu g tách khỏi thời
    # điểm. f được làm tròn để sai số số thực không che mất thế hòa.
    order = count()
    open_heap = [
        (round(h[start], 9), 0, h[start], next(order), 0.0, 0, start, None)
    ]
    best = {(start, 0): (0.0, 0)}  # trạng thái -> (g, số va chạm) tốt nhất
    parent = {}
    pops = 0

    while open_heap:
        _, conflicts, _, _, g, time, cell, came_from = heapq.heappop(open_heap)
        state = (cell, time)

        if state in parent:
            continue
        parent[state] = came_from

        pops += 1
        if (
            deadline is not None
            and (pops == 1 or pops % 1024 == 0)
            and _time.perf_counter() > deadline
        ):
            raise SearchTimeout()

        if cell == goal and time > last_goal_ban:
            return _build_path(parent, state)

        if time >= max_time:
            continue

        next_time = time + 1
        x, y = cell

        for dx, dy, cost in ACTIONS:
            if not diagonal and dx and dy:
                continue
            nxt = (x + dx, y + dy)
            next_state = (nxt, next_time)

            # h chứa đúng những ô đi được và tới được đích.
            if nxt not in h or next_state in banned_cells:
                continue
            if not allow_corner_cutting and dx and dy:
                if not (
                    map_data.is_walkable(x + dx, y)
                    and map_data.is_walkable(x, y + dy)
                ):
                    continue
            if (cell, nxt, next_time) in banned_moves:
                continue

            new_g = g + cost
            new_conflicts = conflicts
            if others is not None:
                new_conflicts += others.count_conflicts(cell, nxt, next_time)

            best_g, best_conflicts = best.get(next_state, (math.inf, math.inf))
            if new_g > best_g + EPSILON:
                continue
            if new_g > best_g - EPSILON and new_conflicts >= best_conflicts:
                continue

            best[next_state] = (new_g, new_conflicts)
            heapq.heappush(open_heap, (
                round(new_g + h[nxt], 9), new_conflicts, h[nxt], next(order),
                new_g, next_time, nxt, state,
            ))

    return None


def _build_path(parent, state):
    """Đi ngược từ đích về điểm xuất phát."""
    path = []
    while state is not None:
        path.append(state[0])
        state = parent[state]
    path.reverse()
    return path
