
import unittest
from src.movingai_parser import (
    load_map,
    load_scenarios,
    validate_scenarios
)


class TestMovingAIParser(unittest.TestCase):

    def setUp(self):
        self.map_data = load_map("data/custom/tiny.map")
        self.scenarios = load_scenarios("data/custom/tiny.scen")

    def test_map_dimensions(self):
        self.assertEqual(self.map_data.width, 7)
        self.assertEqual(self.map_data.height, 5)

    def test_obstacle(self):
        self.assertFalse(self.map_data.is_walkable(1, 1))
        self.assertTrue(self.map_data.is_walkable(0, 0))

    def test_scenario_count(self):
        self.assertEqual(len(self.scenarios), 3)

    def test_start_goal(self):
        self.assertEqual(self.scenarios[0].start, (0, 0))
        self.assertEqual(self.scenarios[0].goal, (6, 0))

    def test_validate_scenarios(self):
        self.assertTrue(
            validate_scenarios(self.map_data, self.scenarios)
        )


if __name__ == "__main__":
    unittest.main()
