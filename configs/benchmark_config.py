"""Central configuration for MovingAI MAPF benchmark experiments.

Each entry in ``MAPS`` references a dataset folder under ``MOVINGAI_ROOT``
(auto-discovered via ``src.movingai_dataset``):
- ``dataset`` (or ``name``): folder name under ``data/movingAI/``
  (e.g. ``"maze-32-32-4"``, ``"random-32-32-10"``, ``"room-32-32-4"``, ``"warehouse"``).
- ``scenario_types`` (optional): subset of ``["even", "random"]`` (defaults to ``SCENARIO_TYPES``).
- ``agent_counts`` (optional): either a single list ``[5, 10, 15, 20]`` applied
  to all scenario types, or a dict ``{"even": [...], "random": [...]}`` for
  separate agent lists per scenario type.
- ``scenario_ids`` (optional): explicit list of ``.scen`` IDs (e.g. ``[1, 2, 3]``).
- ``instances`` (optional): number of ``.scen`` files per (scenario_type, agent_count)
  when ``scenario_ids`` is not set (defaults to ``INSTANCES_PER_COUNT``).
- ``timeout_sec`` (optional): per-run timeout override (defaults to ``TIMEOUT_SEC``).

Legacy entries with explicit ``map_file`` + ``scenario_glob`` / ``scenario_file``
are also still supported by ``scripts/run_benchmark.py``.
"""

MOVINGAI_ROOT = "data/movingAI"

# Scenario families to evaluate for each map ("even", "random", or both)
SCENARIO_TYPES = ["even", "random"]

# Global default agent lists per scenario type (used when a map entry omits agent_counts)
AGENT_COUNTS = [5, 10, 15, 20]
AGENT_COUNTS_BY_TYPE = {
    "even": [5, 10, 15, 20],
    "random": [5, 10, 15, 20],
}

MAPS = [
    {
        "name": "random-32-32-10",
        "dataset": "random-32-32-10",
        "scenario_types": ["even", "random"],
        "agent_counts": {
            "even": [5, 10, 15, 20],
            "random": [5, 10, 15, 20],
        },
    },
    {
        "name": "maze-32-32-4",
        "dataset": "maze-32-32-4",
        "scenario_types": ["even", "random"],
        "agent_counts": {
            "even": [5, 10, 15, 20],
            "random": [5, 10, 15, 20],
        },
    },
    {
        "name": "room-32-32-4",
        "dataset": "room-32-32-4",
        "scenario_types": ["even", "random"],
        "agent_counts": {
            "even": [5, 10, 15, 20],
            "random": [5, 10, 15, 20],
        },
    },
    {
        "name": "warehouse",
        "dataset": "warehouse",
        "scenario_types": ["even", "random"],
        "agent_counts": {
            "even": [5, 10, 20, 30],
            "random": [5, 10, 20, 30],
        },
    },
]

# Number of MAPF instances (.scen files) per (map, scenario_type, agent_count)
INSTANCES_PER_COUNT = 5

# Legacy single-file scenario selection:
# 1    = sliding windows (overlapping instances)
# None = non-overlapping groups of k scenarios
SCENARIO_STRIDE = None

# Run each instance multiple times
REPEATS = 1

# Solver names must exist in solver registry
ALGORITHMS = [
    "PrioritizedPlanning",
    "CBS",
    "ECBS",
    "ICBS",
]

OUTPUT_CSV = "results/benchmark_raw.csv"
SUMMARY_CSV = "results/benchmark_summary.csv"

TIMEOUT_SEC = 60
DIAGONAL_MOVEMENT = True
ALLOW_CORNER_CUTTING = True
