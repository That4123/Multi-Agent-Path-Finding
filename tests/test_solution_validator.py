
import unittest

from src.movingai_parser import load_map
from src.solution_validator import validate_solution


class TestSolutionValidator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.map_data = load_map("data/custom/tiny.map")

    def test_valid_solution(self):
        paths = {
            0: [(0, 0), (1, 0), (2, 0)],
            1: [(0, 2), (1, 2), (2, 2)]
        }

        result = validate_solution(self.map_data, paths)
        self.assertTrue(result.valid)

    def test_vertex_collision(self):
        paths = {
            0: [(0, 0), (1, 0)],
            1: [(2, 0), (1, 0)]
        }

        result = validate_solution(self.map_data, paths)
        self.assertFalse(result.valid)
        self.assertTrue(
            any("Vertex collision" in e for e in result.errors)
        )

    def test_edge_collision(self):
        paths = {
            0: [(0, 0), (1, 0)],
            1: [(1, 0), (0, 0)]
        }

        result = validate_solution(self.map_data, paths)
        self.assertFalse(result.valid)
        self.assertTrue(
            any("Edge collision" in e for e in result.errors)
        )

    def test_obstacle_collision(self):
        paths = {
            0: [(0, 1), (1, 1), (2, 1)]
        }

        result = validate_solution(self.map_data, paths)
        self.assertFalse(result.valid)
        self.assertTrue(
            any("obstacle" in e for e in result.errors)
        )

    def test_invalid_movement(self):
        paths = {
            0: [(0, 0), (3, 0)]
        }

        result = validate_solution(self.map_data, paths)
        self.assertFalse(result.valid)

    def test_wrong_start_and_goal(self):
        paths = {
            0: [(1, 0), (2, 0)]
        }

        result = validate_solution(
            self.map_data,
            paths,
            expected_starts={0: (0, 0)},
            expected_goals={0: (6, 0)}
        )

        self.assertFalse(result.valid)


if __name__ == "__main__":
    unittest.main()
