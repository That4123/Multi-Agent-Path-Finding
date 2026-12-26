"""Tests for MovingAI dataset discovery and scenario/benchmark selection."""

import unittest
from types import SimpleNamespace

from scripts.run_benchmark import _agent_counts_for_type, _select_map_configs
from src.movingai_dataset import (
    discover_datasets,
    format_datasets_table,
    get_dataset,
    resolve_scenario,
)
from src.movingai_parser import load_map, load_scenarios, validate_scenarios


class TestMovingAIDataset(unittest.TestCase):
    def test_discover_all_four_maps_and_ignore_stray_files(self):
        datasets = discover_datasets("data/movingAI")
        self.assertEqual(
            set(datasets.keys()),
            {"maze-32-32-4", "random-32-32-10", "room-32-32-4", "warehouse"},
        )
        for name, ds in datasets.items():
            self.assertTrue(ds.map_path.is_file(), f"Missing map for {name}")
            self.assertEqual(
                len(ds.scenario_ids("even")),
                25,
                f"Expected 25 even scenarios for {name}",
            )
            self.assertEqual(
                len(ds.scenario_ids("random")),
                25,
                f"Expected 25 random scenarios for {name}",
            )

    def test_get_dataset_by_folder_and_map_stem(self):
        by_folder = get_dataset("warehouse")
        by_stem = get_dataset("warehouse-10-20-10-2-1")
        self.assertEqual(by_folder.map_path, by_stem.map_path)
        self.assertEqual(by_folder.name, "warehouse")

    def test_resolve_scenario_and_validate(self):
        for ds_name in ("maze-32-32-4", "random-32-32-10", "room-32-32-4", "warehouse"):
            for scen_type in ("even", "random"):
                map_path, scen_path = resolve_scenario(ds_name, scen_type, 1)
                map_data = load_map(map_path)
                scenarios = load_scenarios(scen_path)[:5]
                self.assertEqual(len(scenarios), 5)
                self.assertTrue(validate_scenarios(map_data, scenarios))

    def test_format_datasets_table(self):
        table = format_datasets_table("data/movingAI")
        for name in ("maze-32-32-4", "random-32-32-10", "room-32-32-4", "warehouse"):
            self.assertIn(name, table)

    def test_agent_counts_for_type_precedence(self):
        map_cfg = {
            "name": "warehouse",
            "dataset": "warehouse",
            "agent_counts": {"even": [4, 8], "random": [6, 12]},
        }
        base_args = SimpleNamespace(agents=None, even_agents=None, random_agents=None)
        self.assertEqual(_agent_counts_for_type(map_cfg, "even", base_args), [4, 8])
        self.assertEqual(_agent_counts_for_type(map_cfg, "random", base_args), [6, 12])

        global_override = SimpleNamespace(agents=[5, 10], even_agents=None, random_agents=None)
        self.assertEqual(_agent_counts_for_type(map_cfg, "even", global_override), [5, 10])
        self.assertEqual(_agent_counts_for_type(map_cfg, "random", global_override), [5, 10])

        per_type_override = SimpleNamespace(agents=[5, 10], even_agents=[3, 7], random_agents=[9, 15])
        self.assertEqual(_agent_counts_for_type(map_cfg, "even", per_type_override), [3, 7])
        self.assertEqual(_agent_counts_for_type(map_cfg, "random", per_type_override), [9, 15])

    def test_select_map_configs_supports_folder_and_stem(self):
        args = SimpleNamespace(
            maps=["maze-32-32-4", "warehouse-10-20-10-2-1"],
            movingai_root="data/movingAI",
        )
        selected = _select_map_configs(args)
        self.assertEqual([m["name"] for m in selected], ["maze-32-32-4", "warehouse"])


if __name__ == "__main__":
    unittest.main()
