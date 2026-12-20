import unittest
from types import SimpleNamespace
from src.icbs_bypass import try_bypass

class TestBypass(unittest.TestCase):
    def test_same_cost_is_accepted(self):
        c = SimpleNamespace(agent_1=0, agent_2=1)
        sol = {0: [(0,0),(1,0)], 1: [(1,0),(1,1)]}
        def replan(agent, constraints):
            return [(0,0),(0,1)] if agent == 0 else None
        r = try_bypass(sol, [], c, replan, lambda c,a: ("constraint",a))
        self.assertTrue(r.applied)
        self.assertEqual(r.new_cost, 2)

    def test_more_expensive_path_is_rejected(self):
        c = SimpleNamespace(agent_1=0, agent_2=1)
        sol = {0: [(0,0),(1,0)], 1: [(1,0),(1,1)]}
        def replan(agent, constraints):
            return [(0,0),(0,1),(1,1)] if agent == 0 else None
        r = try_bypass(sol, [], c, replan, lambda c,a: ("constraint",a))
        self.assertFalse(r.applied)

if __name__ == "__main__":
    unittest.main()
