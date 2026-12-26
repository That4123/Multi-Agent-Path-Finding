"""Default configuration for scripts/run_demo.py.

Switch MovingAI test scenarios by changing DATASET, SCEN_TYPE, and SCEN_ID
below, or override them on the command line:

    python -m scripts.run_demo --dataset maze-32-32-4 --scen-type even --scen-id 1 --agents 10
    python -m scripts.run_demo --dataset warehouse --scen-type random --scen-id 3 --agents 20 --algorithm ECBS
    python -m scripts.run_demo --list
"""

MOVINGAI_ROOT = "data/movingAI"

# Available datasets under data/movingAI:
#   "maze-32-32-4", "random-32-32-10", "room-32-32-4", "warehouse"
DATASET = "random-32-32-10"
SCEN_TYPE = "even"  # "even" or "random"
SCEN_ID = 1         # 1..25

ALGORITHM = "PrioritizedPlanning"
NUM_AGENTS = 10

DIAGONAL_MOVEMENT = True
ALLOW_CORNER_CUTTING = True

# Visualization
SHOW_ANIMATION = True
ANIMATION_INTERVAL = 65
FRAMES_PER_STEP = 3
OUTPUT_GIF = "results/mapf_demo.gif"
