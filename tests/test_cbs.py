"""Test cho CBS. Chạy: python -m unittest tests.test_cbs -v"""

import heapq
import itertools
import random
import unittest

import src.register_solvers  # noqa: F401
from src.cbs import (
    cbs,
    find_conflicts,
    make_constraint,
    solve_cbs,
    update_conflicts,
)
from src.constrained_astar import distances_to_goal, find_path, neighbors
from src.core import Conflict, Constraint
from src.movingai_parser import MovingAIMap
from src.simple_solver import prioritized_planning
from src.solution_validator import validate_solution
from src.solver_registry import get_solver


def grid(*rows):
    return MovingAIMap(
        width=len(rows[0]),
        height=len(rows),
        grid=[[cell == "." for cell in row] for row in rows],
    )


OPEN_3X3 = grid("...", "...", "...")
CORRIDOR = grid("...")
POCKET = grid(".....", "@@.@@")


def optimal_cost(map_data, starts, goals):
    """Vét cạn: A* trên vị trí của tất cả robot cùng lúc.

    done[i] nghĩa là robot i đã dừng hẳn ở đích và không tốn chi phí nữa.
    """
    agents = list(starts)
    h = [distances_to_goal(map_data, goals[a]) for a in agents]
    goal = tuple(goals[a] for a in agents)
    begin = tuple(starts[a] for a in agents)
    none_done = (False,) * len(agents)
    heap = [(sum(h[i][c] for i, c in enumerate(begin)), 0, begin, none_done)]
    closed = set()

    while heap:
        _, cost, cells, done = heapq.heappop(heap)
        if (cells, done) in closed:
            continue
        closed.add((cells, done))
        if all(done):
            return cost

        stop_options = [
            [True] if done[i]
            else [False, True] if cells[i] == goal[i]
            else [False]
            for i in range(len(agents))
        ]
        for stop in itertools.product(*stop_options):
            if all(stop):
                heapq.heappush(heap, (cost, cost, cells, stop))
                continue
            move_options = [
                [cells[i]] if stop[i]
                else [cells[i], *neighbors(map_data, cells[i])]
                for i in range(len(agents))
            ]
            for nxt in itertools.product(*move_options):
                if len(set(nxt)) < len(nxt):
                    continue
                if any(
                    nxt[i] == cells[j] and nxt[j] == cells[i]
                    for i, j in itertools.combinations(range(len(agents)), 2)
                ):
                    continue
                new_cost = cost + stop.count(False)
                f = new_cost + sum(h[i][c] for i, c in enumerate(nxt))
                heapq.heappush(heap, (f, new_cost, nxt, stop))
    return None


class TestFindPath(unittest.TestCase):

    def test_shortest_path_without_constraints(self):
        path = find_path(OPEN_3X3, (0, 1), (2, 1))
        self.assertEqual(path, [(0, 1), (1, 1), (2, 1)])

    def test_heuristic_goes_around_obstacles(self):
        h = distances_to_goal(grid("...", ".@.", ".@."), (2, 2))
        self.assertEqual(h[(0, 2)], 6)
        self.assertNotIn((1, 1), h)

    def test_vertex_constraint_forces_a_wait(self):
        ban = Constraint(0, (1, 0), None, 1)
        path = find_path(CORRIDOR, (0, 0), (2, 0), [ban])
        self.assertEqual(path, [(0, 0), (0, 0), (1, 0), (2, 0)])

    def test_edge_constraint_only_blocks_that_direction_and_time(self):
        ban = Constraint(0, (0, 0), (1, 0), 1)
        self.assertEqual(len(find_path(CORRIDOR, (0, 0), (2, 0), [ban])), 4)

        reverse = Constraint(0, (1, 0), (0, 0), 1)
        self.assertEqual(len(find_path(CORRIDOR, (0, 0), (2, 0), [reverse])), 3)

    def test_cannot_stop_at_goal_before_last_goal_constraint(self):
        ban = Constraint(0, (2, 0), None, 5)
        path = find_path(CORRIDOR, (0, 0), (2, 0), [ban])
        self.assertEqual(len(path) - 1, 6)
        self.assertNotEqual(path[5], (2, 0))

    def test_prefers_fewer_conflicts_among_equally_short_paths(self):
        other = [(0, 1), (0, 1), (0, 1)]
        path = find_path(OPEN_3X3, (0, 0), (1, 1), other_paths=[other])
        self.assertEqual(path, [(0, 0), (1, 0), (1, 1)])

        # Đường duy nhất bị chặn: vẫn đi đường ngắn nhất, không đi vòng.
        path = find_path(OPEN_3X3, (0, 0), (0, 2), other_paths=[other])
        self.assertEqual(len(path) - 1, 2)

    def test_unreachable_goal(self):
        self.assertIsNone(find_path(grid(".@."), (0, 0), (2, 0)))


class TestConflicts(unittest.TestCase):

    def test_vertex_conflict(self):
        found = find_conflicts({
            0: [(0, 1), (1, 1), (2, 1)],
            1: [(1, 0), (1, 1), (1, 2)],
        })
        self.assertEqual(found, [Conflict(0, 1, (1, 1), None, 1, "vertex")])

    def test_edge_conflict_and_opposite_constraints(self):
        paths = {0: [(0, 0), (1, 0)], 1: [(1, 0), (0, 0)]}
        found = find_conflicts(paths)
        self.assertEqual(found, [Conflict(0, 1, (0, 0), (1, 0), 1, "edge")])
        for agent in (0, 1):
            ban = make_constraint(found[0], agent)
            self.assertEqual([ban.u, ban.v], paths[agent])

    def test_agent_waiting_at_goal_still_blocks(self):
        found = find_conflicts({
            0: [(1, 0), (2, 0)],
            1: [(0, 0), (1, 0), (2, 0), (3, 0)],
        })
        self.assertEqual(found, [Conflict(0, 1, (2, 0), None, 2, "vertex")])

    def test_following_is_allowed(self):
        self.assertEqual(
            find_conflicts({0: [(1, 0), (2, 0)], 1: [(0, 0), (1, 0)]}), []
        )


    def test_incremental_update_equals_full_check(self):
        rng = random.Random(7)

        def random_path():
            path = [(rng.randrange(3), rng.randrange(3))]
            for _ in range(rng.randrange(8)):
                path.append(rng.choice(
                    [path[-1], *neighbors(OPEN_3X3, path[-1])]
                ))
            return path

        def as_set(conflicts):
            return {
                (frozenset([(c.agent_1, c.u), (c.agent_2, c.v or c.u)]),
                 c.time, c.type)
                for c in conflicts
            }

        for _ in range(200):
            solution = {agent: random_path() for agent in range(4)}
            before = find_conflicts(solution)
            agent = rng.randrange(4)
            solution[agent] = random_path()
            updated = update_conflicts(before, solution, agent)
            full = find_conflicts(solution)
            self.assertEqual(len(updated), len(full))
            self.assertEqual(as_set(updated), as_set(full))
            times = [c.time for c in updated]
            self.assertEqual(times, sorted(times))


class TestCBS(unittest.TestCase):

    def assert_solved(self, map_data, starts, goals, cost):
        result = cbs(map_data, starts, goals, time_limit=20)
        self.assertEqual(result.status, "SOLVED")
        self.assertEqual(result.cost, cost)
        check = validate_solution(
            map_data, result.solution, starts, goals, diagonal=False
        )
        self.assertTrue(check.valid, check.errors)
        return result

    def test_crossing(self):
        result = self.assert_solved(
            OPEN_3X3, {0: (0, 1), 1: (1, 0)}, {0: (2, 1), 1: (1, 2)}, 5
        )
        self.assertEqual(result.expanded, 2)

    def test_swap_that_prioritized_planning_cannot_solve(self):
        starts, goals = {0: (0, 0), 1: (4, 0)}, {0: (4, 0), 1: (0, 0)}
        self.assertIsNone(
            prioritized_planning(POCKET, starts, goals, max_time=50)
        )
        self.assert_solved(POCKET, starts, goals, 11)

    def test_agent_must_leave_its_goal(self):
        self.assert_solved(
            POCKET, {0: (1, 0), 1: (0, 0)}, {0: (2, 0), 1: (4, 0)}, 7
        )

    def test_agent_already_at_goal(self):
        self.assert_solved(OPEN_3X3, {0: (1, 1)}, {0: (1, 1)}, 0)

    def test_obviously_unsolvable(self):
        for starts, goals in (
            ({0: (0, 0), 1: (0, 0)}, {0: (1, 0), 1: (2, 0)}),
            ({0: (0, 0), 1: (1, 0)}, {0: (2, 0), 1: (2, 0)}),
        ):
            self.assertEqual(cbs(CORRIDOR, starts, goals).status, "NO_SOLUTION")

    def test_unsolvable_swap_stops_at_time_limit(self):
        result = cbs(
            CORRIDOR, {0: (0, 0), 1: (2, 0)}, {0: (2, 0), 1: (0, 0)},
            time_limit=0.3,
        )
        self.assertEqual(result.status, "TIMEOUT")
        self.assertIsNone(result.solution)

    def test_registered_with_team_interface(self):
        self.assertIs(get_solver("CBS"), solve_cbs)
        paths = solve_cbs(OPEN_3X3, {0: (0, 0)}, {0: (2, 0)})
        self.assertEqual(paths, {0: [(0, 0), (1, 0), (2, 0)]})

    def test_matches_brute_force_on_random_maps(self):
        rng = random.Random(2026)
        checked = 0

        while checked < 60:
            map_data = grid(*(
                "".join("@" if rng.random() < 0.2 else "." for _ in range(4))
                for _ in range(4)
            ))
            free = [
                (x, y) for x in range(4) for y in range(4)
                if map_data.is_walkable(x, y)
            ]
            k = rng.choice((2, 3))
            if len(free) <= k:
                continue
            starts = dict(enumerate(rng.sample(free, k)))
            goals = dict(enumerate(rng.sample(free, k)))
            if any(
                starts[a] not in distances_to_goal(map_data, goals[a])
                for a in starts
            ):
                continue

            best = optimal_cost(map_data, starts, goals)
            if best is None:
                continue  # Vô nghiệm: CBS sẽ chạy mãi.

            with self.subTest(grid=map_data.grid, starts=starts, goals=goals):
                self.assert_solved(map_data, starts, goals, best)
                plain = cbs(
                    map_data, starts, goals,
                    time_limit=20, avoid_conflicts=False,
                )
                self.assertEqual(plain.cost, best)
            checked += 1


if __name__ == "__main__":
    unittest.main()
