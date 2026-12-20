import tempfile, unittest
from pathlib import Path
from src.benchmark import load_map, load_scenarios, validate_scenarios

class TestParser(unittest.TestCase):
    def test_tiny_instance(self):
        with tempfile.TemporaryDirectory() as d:
            mp, sp = Path(d)/"tiny.map", Path(d)/"tiny.scen"
            mp.write_text(
                            "type octile\n"
                            "height 2\n"
                            "width 3\n"
                            "map\n"
                            "...\n"
                            ".@.\n"
                        )
            sp.write_text(
                            "version 1\n"
                            "0 tiny.map 3 2 0 0 2 0 2\n"
                        )
            rows = load_map(mp); scen = load_scenarios(sp)
            self.assertEqual(validate_scenarios(rows, scen), [])

if __name__ == "__main__":
    unittest.main()
