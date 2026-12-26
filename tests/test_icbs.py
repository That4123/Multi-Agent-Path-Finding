import math
import random
import unittest
from types import SimpleNamespace

from src.constrained_astar import SearchTimeout, find_path
from src.ecbs import solve_ecbs
from src.icbs import icbs, solve_icbs
from src.icbs_bypass import apply_bypass_to_node, try_bypass
from src.icbs_common import (
    Conflict,
    Constraint,
    Graph,
    make_constraint,
    pair_conflicts,
    path_cost,
)
from src.icbs_mdd import (
    CARDINAL,
    NON_CARDINAL,
    SEMI_CARDINAL,
    build_mdd,
    classify,
)
from src.movingai_parser import MovingAIMap
from src.solution_metrics import solution_cost
from src.solution_validator import validate_solution


def make_map(rows):
    return MovingAIMap(
        len(rows[0]), len(rows), [[c == "." for c in row] for row in rows]
    )


T_MAP = make_map(["...", "@.@"])  # corridor with one pocket at (1, 1)
OPEN_MAP = make_map(["....", "....", "...."])

VARIANTS = {
    "cbs": dict(bypass=False, prioritize=False, merge_threshold=None),
    "prioritize": dict(bypass=False, merge_threshold=None),
    "bypass": dict(prioritize=False, merge_threshold=None),
    "icbs": dict(merge_threshold=None),
    "merge_restart": dict(merge_threshold=0),
    "merge_inplace": dict(merge_threshold=1, merge_restart=False),
    "full": dict(),
}


class TestLowLevel(unittest.TestCase):
    def test_unconstrained_path_is_shortest(self):
        path = find_path(OPEN_MAP, (0, 0), (3, 2), [], diagonal=True, allow_corner_cutting=False)
        self.assertAlmostEqual(path_cost(path), 2 + math.sqrt(2) * 2 - 1 + 0, places=6)

    def test_vertex_constraint_is_respected(self):
        free = find_path(OPEN_MAP, (0, 0), (3, 0), [], diagonal=True, allow_corner_cutting=False)
        blocked = Constraint(0, free[1], None, 1)
        path = find_path(OPEN_MAP, (0, 0), (3, 0), [blocked], diagonal=True, allow_corner_cutting=False)
        self.assertNotEqual(path[1], free[1])

    def test_edge_constraint_is_respected(self):
        corridor = make_map(["..."])
        path = find_path(corridor, (0, 0), (2, 0), [Constraint(0, (0, 0), (1, 0), 1)], diagonal=False)
        self.assertEqual(path, [(0, 0), (0, 0), (1, 0), (2, 0)])

    def test_goal_constraint_delays_arrival(self):
        corridor = make_map(["..."])
        path = find_path(corridor, (0, 0), (1, 0), [Constraint(0, (1, 0), None, 3)], diagonal=False)
        # The agent must not be on its goal at t=3, so it may only finish later.
        self.assertGreater(len(path) - 1, 3)
        self.assertEqual(path[-1], (1, 0))
        self.assertNotEqual(path[3], (1, 0))

    def test_unreachable_returns_none(self):
        self.assertIsNone(find_path(make_map([".@."]), (0, 0), (2, 0), []))

    def test_tie_break_avoids_other_agent(self):
        others = [[(1, 0)] * 4]  # another agent parks at (1, 0)
        path = find_path(OPEN_MAP, (0, 0), (2, 1), [], other_paths=others, diagonal=False)
        self.assertEqual(len(path) - 1, 3)  # still a shortest path
        self.assertNotIn((1, 0), path)

    def test_timeout_is_raised(self):
        big = make_map(["." * 60] * 60)
        with self.assertRaises(SearchTimeout):
            find_path(big, (0, 0), (59, 59), [], deadline=-1.0)


class TestConflicts(unittest.TestCase):
    def test_vertex_conflict(self):
        found = pair_conflicts(0, [(0, 0), (1, 0)], 1, [(2, 0), (1, 0)])
        self.assertEqual(found, [Conflict(0, 1, (1, 0), None, 1, "vertex")])

    def test_edge_conflict(self):
        found = pair_conflicts(0, [(0, 0), (1, 0)], 1, [(1, 0), (0, 0)])
        self.assertEqual(found, [Conflict(0, 1, (0, 0), (1, 0), 1, "edge")])

    def test_finished_agent_blocks_its_goal(self):
        found = pair_conflicts(0, [(0, 0)], 1, [(1, 0), (0, 0)])
        self.assertEqual([c.time for c in found], [1])

    def test_diagonal_crossing_is_allowed(self):
        self.assertEqual(
            pair_conflicts(0, [(0, 0), (1, 1)], 1, [(1, 0), (0, 1)]), []
        )

    def test_make_constraint(self):
        edge = Conflict(0, 1, (0, 0), (1, 0), 2, "edge")
        self.assertEqual(make_constraint(edge, 0), Constraint(0, (0, 0), (1, 0), 2))
        self.assertEqual(make_constraint(edge, 1), Constraint(1, (1, 0), (0, 0), 2))
        vertex = Conflict(0, 1, (3, 3), None, 2, "vertex")
        self.assertEqual(make_constraint(vertex, 1), Constraint(1, (3, 3), None, 2))


class TestMDD(unittest.TestCase):
    def test_corridor_mdd_is_a_single_line(self):
        graph = Graph(make_map(["....."]), diagonal=True)
        path = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
        mdd = build_mdd(graph, (0, 0), (4, 0), [], path)
        self.assertEqual([set(layer) for layer in mdd.layers], [{(i, 0)} for i in range(5)])
        self.assertTrue(mdd.forced_vertex((2, 0), 2))
        self.assertTrue(mdd.forced_edge((2, 0), (3, 0), 3))

    def test_open_room_mdd_has_alternatives(self):
        graph = Graph(OPEN_MAP, diagonal=False)
        path = [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2)]
        mdd = build_mdd(graph, (0, 0), (3, 2), [], path)
        self.assertEqual(mdd.length, 5)
        self.assertGreater(len(mdd.cells(2)), 1)
        self.assertEqual(set(mdd.cells(0)), {(0, 0)})
        self.assertEqual(set(mdd.cells(5)), {(3, 2)})

    def test_mdd_cells_after_arrival_are_the_goal(self):
        graph = Graph(make_map(["..."]), diagonal=False)
        mdd = build_mdd(graph, (0, 0), (2, 0), [], [(0, 0), (1, 0), (2, 0)])
        self.assertEqual(set(mdd.cells(10)), {(2, 0)})

    def test_mdd_obeys_constraints(self):
        graph = Graph(OPEN_MAP, diagonal=False)
        constraints = [Constraint(0, (1, 0), None, 1)]
        path = find_path(OPEN_MAP, (0, 0), (3, 0), constraints, diagonal=False)
        mdd = build_mdd(graph, (0, 0), (3, 0), constraints, path)
        for t in range(mdd.length + 1):
            self.assertFalse(t == 1 and (1, 0) in mdd.cells(t))

    def test_diagonal_costs_are_not_mixed(self):
        # Two diagonals cost 2*sqrt(2) ~ 2.83; no combination of unit moves
        # has that cost, so the MDD contains only the diagonal path.
        graph = Graph(OPEN_MAP, diagonal=True)
        path = [(0, 0), (1, 1), (2, 2)]
        mdd = build_mdd(graph, (0, 0), (2, 2), [], path)
        self.assertEqual([set(layer) for layer in mdd.layers],
                         [{(0, 0)}, {(1, 1)}, {(2, 2)}])

    def test_mdd_contains_every_equal_cost_path(self):
        graph = Graph(OPEN_MAP, diagonal=True)
        path = [(0, 0), (1, 0), (2, 1)]  # straight then diagonal
        mdd = build_mdd(graph, (0, 0), (2, 1), [], path)
        # the diagonal can also come first, and both orders have equal cost
        self.assertEqual(set(mdd.cells(1)), {(1, 0), (1, 1)})

    def test_classification(self):
        graph = Graph(make_map(["....."]), diagonal=False)
        line = build_mdd(graph, (0, 0), (4, 0), [], [(i, 0) for i in range(5)])
        room = Graph(OPEN_MAP, diagonal=False)
        wide = build_mdd(
            room, (0, 0), (3, 2), [],
            [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2)],
        )
        vertex = Conflict(0, 1, (1, 0), None, 1, "vertex")
        self.assertEqual(classify(vertex, line, line), CARDINAL)
        self.assertEqual(classify(vertex, line, wide), SEMI_CARDINAL)
        self.assertEqual(classify(vertex, wide, wide), NON_CARDINAL)
        back = build_mdd(graph, (3, 0), (0, 0), [], [(3 - i, 0) for i in range(4)])
        edge = Conflict(0, 1, (1, 0), (2, 0), 2, "edge")
        self.assertEqual(classify(edge, line, back), CARDINAL)


class TestBypass(unittest.TestCase):
    def setUp(self):
        self.conflict = SimpleNamespace(agent_1=0, agent_2=1)
        self.solution = {0: [(0, 0), (1, 0)], 1: [(1, 0), (1, 1)]}

    @staticmethod
    def _replan(agent, constraints):
        return [(0, 0), (0, 1)] if agent == 0 else None

    def test_requires_fewer_conflicts_when_counter_given(self):
        result = try_bypass(
            self.solution, [], self.conflict, self._replan,
            lambda c, a: ("c", a), conflict_count_fn=lambda sol, agents: 1,
        )
        self.assertFalse(result.applied)

    def test_accepts_when_conflicts_decrease(self):
        counts = iter([2, 1])
        result = try_bypass(
            self.solution, [], self.conflict, self._replan,
            lambda c, a: ("c", a), conflict_count_fn=lambda sol, agents: next(counts),
        )
        self.assertTrue(result.applied)
        self.assertEqual(result.changed_agents, frozenset({0}))

    def test_group_replan_is_supported(self):
        def replan(agent, constraints):
            return {0: [(0, 0), (0, 1)], 1: [(1, 0), (1, 1)]}
        result = try_bypass(
            self.solution, [], self.conflict, replan, lambda c, a: ("c", a)
        )
        self.assertTrue(result.applied)
        self.assertEqual(result.changed_agents, frozenset({0, 1}))

    def test_node_constraints_are_not_modified(self):
        node = SimpleNamespace(solution=self.solution, constraints=["old"], cost=2)
        result = apply_bypass_to_node(
            node, self.conflict, self._replan, lambda c, a: ("c", a)
        )
        self.assertTrue(result.applied)
        self.assertEqual(node.constraints, ["old"])
        self.assertEqual(node.solution[0], [(0, 0), (0, 1)])


class TestICBS(unittest.TestCase):
    def check_valid(self, map_data, starts, goals, result, diagonal=True):
        validation = validate_solution(
            map_data, result.solution, expected_starts=starts,
            expected_goals=goals, diagonal=diagonal,
        )
        self.assertTrue(validation.valid, str(validation))
        self.assertAlmostEqual(
            solution_cost(result.solution, diagonal=diagonal), result.cost, places=6
        )

    def test_no_conflict_instance(self):
        starts, goals = {0: (0, 0), 1: (0, 2)}, {0: (3, 0), 1: (3, 2)}
        result = icbs(OPEN_MAP, starts, goals)
        self.assertEqual(result.status, "SOLVED")
        self.assertAlmostEqual(result.cost, 6.0)
        self.check_valid(OPEN_MAP, starts, goals, result)

    def test_swap_needs_the_pocket(self):
        starts, goals = {0: (0, 0), 1: (2, 0)}, {0: (2, 0), 1: (0, 0)}
        expected = 2 + 2 * math.sqrt(2)
        for name, options in VARIANTS.items():
            with self.subTest(variant=name):
                result = icbs(T_MAP, starts, goals, **options)
                self.assertEqual(result.status, "SOLVED")
                self.assertAlmostEqual(result.cost, expected)
                self.check_valid(T_MAP, starts, goals, result)
        no_cut = icbs(T_MAP, starts, goals, allow_corner_cutting=False)
        self.assertAlmostEqual(no_cut.cost, 7.0)

    def test_unsolvable_instance(self):
        # Two agents must swap inside a one-cell-wide corridor.
        corridor = make_map(["..."])
        result = icbs(
            corridor, {0: (0, 0), 1: (2, 0)}, {0: (2, 0), 1: (0, 0)},
            time_limit=10,
        )
        self.assertIn(result.status, ("NO_SOLUTION", "TIMEOUT"))
        self.assertIsNone(solve_icbs(
            make_map(["@.."]), {0: (0, 0)}, {0: (2, 0)}
        ))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            icbs(OPEN_MAP, {0: (0, 0)}, {1: (1, 1)})
        self.assertEqual(icbs(OPEN_MAP, {}, {}).solution, {})
        self.assertEqual(
            icbs(OPEN_MAP, {0: (0, 0), 1: (0, 0)}, {0: (1, 1), 1: (2, 2)}).status,
            "NO_SOLUTION",
        )

    def test_four_connected_mode(self):
        starts, goals = {0: (0, 0)}, {0: (3, 2)}
        result = icbs(OPEN_MAP, starts, goals, diagonal=False)
        self.assertAlmostEqual(result.cost, 5.0)
        self.check_valid(OPEN_MAP, starts, goals, result, diagonal=False)
        diagonal = icbs(OPEN_MAP, starts, goals, diagonal=True)
        self.assertAlmostEqual(diagonal.cost, 1 + 2 * math.sqrt(2))

    def test_corner_cutting_flag(self):
        from src.prioritized import prioritized_planning

        corner_map = make_map([".@", "@."])
        starts, goals = {0: (0, 0)}, {0: (1, 1)}

        # Default for ICBS, ECBS, and TV1: corner cutting is allowed.
        allowed = icbs(corner_map, starts, goals, diagonal=True)
        self.assertEqual(allowed.status, "SOLVED")
        self.assertEqual(allowed.solution, {0: [(0, 0), (1, 1)]})
        self.assertAlmostEqual(allowed.cost, math.sqrt(2))
        self.check_valid(corner_map, starts, goals, allowed, diagonal=True)
        self.assertEqual(
            solve_ecbs(corner_map, starts, goals, w=1.0),
            {0: [(0, 0), (1, 1)]},
        )

        # With allow_corner_cutting=False, all solvers forbid corner cutting.
        blocked = icbs(
            corner_map, starts, goals, diagonal=True, allow_corner_cutting=False
        )
        self.assertEqual(blocked.status, "NO_SOLUTION")
        self.assertIsNone(
            solve_ecbs(
                corner_map, starts, goals, w=1.0, allow_corner_cutting=False
            )
        )
        self.assertIsNone(
            prioritized_planning(
                corner_map, starts, goals, allow_corner_cutting=False
            )
        )

    def test_zero_time_limit_times_out(self):
        starts, goals = {0: (0, 0), 1: (2, 0)}, {0: (2, 0), 1: (0, 0)}
        result = icbs(T_MAP, starts, goals, time_limit=0)
        self.assertEqual(result.status, "TIMEOUT")
        self.assertIsNone(result.solution)

    def test_statistics_are_reported(self):
        starts, goals = {0: (0, 0), 1: (2, 0)}, {0: (2, 0), 1: (0, 0)}
        result = icbs(T_MAP, starts, goals, merge_threshold=None)
        self.assertGreater(result.cardinal, 0)
        self.assertGreater(result.expanded, 0)
        self.assertEqual(result.final_partition, [[0], [1]])

    def test_merge_creates_meta_agents(self):
        starts, goals = {0: (0, 0), 1: (2, 0)}, {0: (2, 0), 1: (0, 0)}
        for restart in (True, False):
            with self.subTest(restart=restart):
                result = icbs(
                    T_MAP, starts, goals, merge_threshold=0, merge_restart=restart
                )
                self.assertEqual(result.status, "SOLVED")
                self.assertGreater(result.merges, 0)
                self.assertAlmostEqual(result.cost, 2 + 2 * math.sqrt(2))
                self.assertEqual(sorted(sum(result.final_partition, [])), [0, 1])

    def test_invalid_merge_threshold(self):
        with self.assertRaises(ValueError):
            icbs(OPEN_MAP, {0: (0, 0)}, {0: (1, 1)}, merge_threshold=-1)

    def test_bypass_and_prioritization_reduce_search(self):
        # Many agents in a small room: improvements should expand fewer nodes.
        rng = random.Random(3)
        cells = [(x, y) for y in range(3) for x in range(4)]
        expanded = {"cbs": 0, "icbs": 0}
        for _ in range(10):
            starts = dict(enumerate(rng.sample(cells, 5)))
            goals = dict(enumerate(rng.sample(cells, 5)))
            for name in expanded:
                result = icbs(OPEN_MAP, starts, goals, time_limit=30, **VARIANTS[name])
                expanded[name] += result.expanded
        self.assertLessEqual(expanded["icbs"], expanded["cbs"])

    def test_random_instances_all_variants_agree_with_optimal_ecbs(self):
        rng = random.Random(11)
        checked = 0
        for _ in range(12):
            width = height = rng.choice([4, 5])
            grid = [[rng.random() > 0.12 for _ in range(width)] for _ in range(height)]
            map_data = MovingAIMap(width, height, grid)
            cells = [
                (x, y) for y in range(height) for x in range(width)
                if map_data.is_walkable(x, y)
            ]
            n = rng.choice([2, 3, 4])
            if len(cells) < n:
                continue
            starts = dict(enumerate(rng.sample(cells, n)))
            goals = dict(enumerate(rng.sample(cells, n)))
            reference = solve_ecbs(map_data, starts, goals, w=1.0, diagonal=True)
            for name, options in VARIANTS.items():
                result = icbs(map_data, starts, goals, time_limit=30, **options)
                if reference is None:
                    self.assertEqual(result.status, "NO_SOLUTION", name)
                    continue
                self.assertEqual(result.status, "SOLVED", name)
                self.check_valid(map_data, starts, goals, result)
                self.assertAlmostEqual(
                    result.cost, solution_cost(reference), places=6, msg=name
                )
                checked += 1
        self.assertGreater(checked, 0)


class TestRegistration(unittest.TestCase):
    def test_icbs_is_registered(self):
        import src.register_solvers  # noqa: F401
        from src.solver_registry import get_solver

        solver = get_solver("ICBS")
        paths = solver(T_MAP, {0: (0, 0), 1: (2, 0)}, {0: (2, 0), 1: (0, 0)})
        self.assertAlmostEqual(solution_cost(paths), 2 + 2 * math.sqrt(2))


if __name__ == "__main__":
    unittest.main()
