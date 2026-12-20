
import math
import unittest

from src.solution_metrics import (
    path_cost,
    solution_cost,
    optimality_gap
)


class TestSolutionMetrics(unittest.TestCase):

    def test_cardinal_path(self):
        path = [(0, 0), (1, 0), (2, 0)]
        self.assertAlmostEqual(path_cost(path), 2.0)

    def test_diagonal_path(self):
        path = [(0, 0), (1, 1)]
        self.assertAlmostEqual(path_cost(path), math.sqrt(2))

    def test_wait_cost(self):
        path = [(0, 0), (0, 0), (1, 0)]
        self.assertAlmostEqual(path_cost(path), 2.0)

    def test_solution_cost(self):
        paths = {
            0: [(0, 0), (1, 0)],
            1: [(0, 1), (1, 1), (2, 1)]
        }
        self.assertAlmostEqual(solution_cost(paths), 3.0)

    def test_optimality_gap(self):
        self.assertAlmostEqual(
            optimality_gap(110, 100),
            10.0
        )

    def test_optimal_solution(self):
        self.assertAlmostEqual(
            optimality_gap(100, 100),
            0.0
        )

    def test_unknown_optimum(self):
        self.assertIsNone(optimality_gap(100, None))


if __name__ == "__main__":
    unittest.main()
