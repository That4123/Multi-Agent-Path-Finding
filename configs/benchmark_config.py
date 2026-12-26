
"""Central configuration for MAPF experiments."""

MAPS = [
    {
        "name": "map1",
        "map_file": "data/custom/tiny.map",
        "scenario_file": "data/custom/tiny.scen",
        "scenario_start": 0,
    },
    # {
    #     "name": "map2",
    #     "map_file": "data/movingai/map2.map",
    #     "scenario_file": "data/movingai/map2.scen",
    #     "scenario_start": 0,
    # },
]

# Number of agents to test
AGENT_COUNTS = [5, 10, 20, 30]

# Number of different MAPF instances per agent count
INSTANCES_PER_COUNT = 10

# Scenario selection:
# 1  = sliding windows (overlapping instances)
# k  = non-overlapping groups of k scenarios
SCENARIO_STRIDE = None

# Run each instance multiple times
REPEATS = 5

# Solver names must exist in solver registry
ALGORITHMS = [
    "PrioritizedPlanning",
    # "TV1",
    # "TV2",
    # "TV3",
    # "ECBS",
    # "ICBS",
]

OUTPUT_CSV = "results/benchmark_summary.csv"

TIMEOUT_SEC = 60
DIAGONAL_MOVEMENT = True
ALLOW_CORNER_CUTTING = True