# MAPF – Multi-Agent Path Finding

A Python-based implementation and benchmarking framework for **Multi-Agent Path Finding (MAPF)**. The project explores multiple MAPF algorithms, evaluates their performance on MovingAI benchmark maps, and provides tools for scenario generation, solution validation, visualization, and result analysis.

## 1. Project Overview

Multi-Agent Path Finding (MAPF) is the problem of finding collision-free paths for multiple agents moving simultaneously in a shared environment.

Each agent is assigned:
- A start position.
- A goal position.
- A path from its start to its goal.

A valid MAPF solution must satisfy:
- **Obstacle avoidance:** Agents cannot move through blocked cells.
- **Vertex conflict avoidance:** Two agents cannot occupy the same cell at the same timestep.
- **Edge conflict avoidance:** Two agents cannot swap positions during the same timestep.
- **Goal completion:** Each agent must eventually reach its assigned goal.

This project implements and compares four approaches:

| Team Member | Algorithm | Main Responsibility |
|---|---|---|
| TV1 | Prioritized Planning | Sequential path planning using Space-Time A* and a reservation table |
| TV2 | Conflict-Based Search (CBS) | Optimal conflict resolution using a Conflict Tree |
| TV3 | Enhanced CBS (ECBS) | Bounded-suboptimal search using OPEN and FOCAL lists |
| TV4 | ICBS | Improved CBS with conflict prioritization, bypassing and merge search (MA-CBS), together with the benchmarking framework |

## 2. Project Structure

```text
mapf_tv4_starter/
│
├── configs/                       # Configuration files
│
├── data/
│   ├── custom/                    # Custom maps and scenarios
│   │   ├── tiny.map
│   │   ├── tiny.scen
│   │   └── random-32-32-10.map
│   │
│   └── movingAI/                  # MovingAI benchmark datasets
│
├── results/                       # Benchmark outputs and visualizations
│
├── scripts/
│   ├── analyze_results.py         # Analyze benchmark results
│   ├── generate_scenarios.py      # Generate MAPF scenarios
│   ├── run_benchmark.py           # Run algorithm benchmarks
│   └── run_demo.py                # Run a MAPF demonstration
│
├── src/
│   ├── benchmark.py               # Benchmark utilities
│   ├── benchmark_runner.py        # Benchmark execution pipeline
│   ├── icbs.py                    # ICBS: prioritization + bypass + merge search
│   ├── icbs_bypass.py             # Bypass primitive
│   ├── icbs_common.py             # ICBS helpers built on TV1/TV2
│   ├── icbs_mdd.py                # MDDs and conflict classification
│   ├── movingai_parser.py         # Parse MovingAI maps and scenarios
│   ├── register_solvers.py        # Register available solvers
│   ├── simple_solver.py           # Prioritized Planning and Space-Time A*
│   ├── simulation.py              # MAPF simulation utilities
│   ├── solution_metrics.py        # Calculate solution metrics
│   ├── solution_validator.py      # Validate MAPF solutions
│   ├── solver_registry.py         # Solver registration and lookup
│   └── visualizer.py              # Visualize MAPF solutions
│
├── tests/                         # Unit and integration tests
│
└── README.md
```

## 3. Algorithm Overview

### TV1 – Prioritized Planning

Prioritized Planning plans paths for agents sequentially according to a predefined priority order.

1. Select an agent according to its priority.
2. Find a path using Space-Time A*.
3. Reserve the planned path.
4. Plan the next agent while avoiding previously reserved paths.

**Space-Time A*** searches over states represented by `(x, y, t)`, considering both spatial positions and timesteps.

### TV2 – Conflict-Based Search (CBS)

CBS uses a two-level search strategy:

- **High-Level Search:** Builds a Conflict Tree (CT), detects conflicts, and branches by adding constraints.
- **Low-Level Search:** Replans an individual agent's path while respecting its constraints.

CBS aims to find an optimal conflict-free solution under the selected cost objective.

### TV3 – Enhanced CBS (ECBS)

ECBS improves search efficiency by using bounded-suboptimal search.

- Uses OPEN and FOCAL lists.
- Uses a weight parameter `w` to control the suboptimality bound.
- Uses a conflict-based heuristic to guide high-level search.

Its solution cost is bounded by:

\[
Cost(ECBS) \leq w \cdot Cost(OPT)
\]

Run the ECBS demo and the six-weight study from the repository root:

```bash
python -m scripts.run_demo --algorithm ECBS --weight 1.10 --agents 5 --no-animate
python -m scripts.run_ecbs_study
```

Both commands default to eight directions. Add `--no-diagonal` for a
four-neighbor run. To save the animation, replace `--no-animate` with
`--animate --output results/ecbs_demo.gif`. For a larger paired study, pass
`--map`, repeat `--scen` once per scenario file, and set `--agents` and
`--output`. Each file contributes the same first `--agents` rows to every
weight. The study defaults to a 60-second timeout and separates the gap to
optimal SOC from the gap to the independent shortest-path lower bound.

For the TV3 presentation, explain how OPEN supplies the lower bound and
FOCAL prioritizes fewer conflicts, then show the animation and compare SOC
and runtime on the same instance. Once the team's optimal CBS is registered,
include it with `--cbs NAME`, using identical movement rules for both solvers.
If CBS or the warehouse dataset is unavailable, present the ECBS demo on
bundled data and mark the warehouse comparison as unmeasured. `ECBS w=1`
is not a separate CBS runtime baseline, and a timeout is not proof of
infeasibility.

### TV4 – ICBS (conflict prioritization, bypassing, merge search)

ICBS is an optimal sum-of-costs solver built on CBS. It supports the repository's full movement model (wait 1, straight 1, diagonal √2, corner cutting controlled by `allow_corner_cutting`, default `True`) and adds three techniques that can be switched on and off independently:

| Technique | Module | Idea |
|---|---|---|
| Conflict prioritization | `src/icbs_mdd.py` | Each agent's MDD (all paths of its current cost) classifies a conflict as **cardinal** (raises the cost of both children), **semi-cardinal** or **non-cardinal**. Cardinal conflicts are split first. |
| Bypassing | `src/icbs_bypass.py` | For a non-cardinal or semi-cardinal conflict, replan one agent with a path of the **same cost and fewer conflicts** and keep the CT node instead of splitting it. The node's constraints are left unchanged, which keeps the search optimal. |
| Merge search (MA-CBS) | `src/icbs.py` | Count conflicts between each pair of (meta-)agents along a branch. When the count reaches `B` (`merge_threshold`), merge them into a meta-agent that is planned jointly, and restart (`merge_restart=True`) or replan the node in place. |

Other files: `src/icbs_common.py` (grid graph and helpers reusing TV1's `distances_to_goal` and TV2's `core`, `cbs`, and `constrained_astar.find_path`).

Diagonal moves need a small change to the MDD: two paths have the same cost only if they have the same number of diagonal moves (√2 is irrational), so an MDD node is `(cell, time, diagonals_so_far)`. Layer `t` still means timestep `t`.

Meta-agents are classified as non-cardinal (the MDD classification is defined for single agents), which only affects the order of the search.

```python
from src.icbs import icbs

result = icbs(map_data, starts, goals,
              diagonal=True,          # 8-direction moves
              bypass=True,            # bypassing
              prioritize=True,        # MDD conflict prioritization
              merge_threshold=10,     # MA-CBS B; None disables merging
              merge_restart=True,     # restart after a merge
              time_limit=60)
result.status      # "SOLVED", "NO_SOLUTION" or "TIMEOUT"
result.solution    # {agent: path}
result.cost, result.expanded, result.bypasses, result.merges, result.cardinal
```

`icbs(..., bypass=False, prioritize=False, merge_threshold=None)` is plain optimal CBS, which is a useful ablation baseline.

```bash
python -m scripts.run_demo --algorithm ICBS --agents 10 --no-animate
python -m scripts.run_demo --algorithm ICBS --agents 10 --no-animate --no-diagonal
python -m scripts.run_demo --algorithm ICBS --agents 10 --no-animate --merge-threshold 5
```

TV4 is also responsible for the shared benchmarking and evaluation pipeline.

## 4. Installation

Clone the repository:

```bash
git clone <repository-url>
cd mapf_tv4_starter
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project's dependencies according to its dependency file, if provided.

Check the Python version:

```bash
python3 --version
```

## 5. Dataset

The project supports custom maps and MovingAI benchmark datasets.

### MovingAI Format

**`.map` files**

Describe the grid environment, including:
- Map dimensions.
- Obstacles.
- Traversable cells.

**`.scen` files**

Contain single-agent start and goal pairs. Each row represents an individual pathfinding scenario.

For MAPF experiments, multiple start-goal pairs can be grouped into one multi-agent instance.

### Custom Dataset

Example files:

```text
data/custom/
├── tiny.map
├── tiny.scen
└── random-32-32-10.map
```

The `tiny` dataset can be used for debugging and testing. Larger maps can be used for performance evaluation.

## 6. Running the Project

### Run a Demo

```bash
python3 -m scripts.run_demo
```

To inspect available arguments:

```bash
python3 -m scripts.run_demo --help
```

The demo loads a map and scenario, executes a selected solver, validates the solution, and can visualize the resulting paths.

### Run Benchmarks

```bash
python3 -m scripts.run_benchmark
```

Inspect available benchmark options:

```bash
python3 -m scripts.run_benchmark --help
```

The benchmark pipeline is designed to:
1. Load maps and scenarios.
2. Generate or select MAPF instances with different agent counts.
3. Execute the registered algorithms on the same test instances.
4. Measure runtime and solution quality.
5. Validate the resulting paths.
6. Export benchmark results to CSV.

### Analyze Results

```bash
python3 -m scripts.analyze_results
```

Use the script's help option to inspect supported input and output arguments:

```bash
python3 -m scripts.analyze_results --help
```

## 7. Solver Interface

All algorithms should follow a common interface to support the shared benchmark runner.

```python
def solve(map_data, starts, goals):
    """
    Solve a MAPF instance.

    Args:
        map_data: Parsed map representation.
        starts: Dictionary mapping agent IDs to start positions.
        goals: Dictionary mapping agent IDs to goal positions.

    Returns:
        Dictionary mapping agent IDs to paths.

        Example:
        {
            0: [(0, 0), (1, 0), (2, 0)],
            1: [(3, 3), (3, 2), (2, 2)]
        }

        Returns None if no solution is found.
    """
```

Each path is a sequence of grid coordinates:

```python
[(x0, y0), (x1, y1), ..., (x_goal, y_goal)]
```

Solvers are registered through `src/register_solvers.py` and managed by `src/solver_registry.py`.

## 8. Evaluation Metrics

The benchmark framework can evaluate algorithms using metrics such as:

| Metric | Description |
|---|---|
| Success Rate | Percentage of instances solved successfully |
| Runtime | Time required to find a solution |
| Makespan | Maximum number of timesteps among all agent paths |
| Sum of Costs (SOC) | Sum of individual agent path costs |
| Validity | Whether the solution satisfies MAPF constraints |
| Optimality Gap | Difference between the solution cost and a known optimal cost, when available |

For diagonal movement, the path cost can assign:
- Cardinal move: 1
- Diagonal move: \(\sqrt{2}\)
- Wait action: 1

**Note:** MovingAI scenario optimal lengths are single-agent path costs. They should not be treated as optimal MAPF Sum of Costs.

## 9. Testing

Run the test suite using:

```bash
python3 -m pytest -v
```

Tests should cover:
- MovingAI map and scenario parsing.
- Pathfinding correctness.
- Vertex and edge conflict detection.
- Solution validation.
- Solver behavior.
- Benchmark execution and result generation.

## 10. Benchmark Reproducibility

For fair comparisons, all algorithms should be evaluated using:
- The same maps and scenario instances.
- The same agent counts.
- The same movement rules.
- The same timeout settings.
- The same cost calculation and validation rules.

Benchmark configurations should be kept separate from algorithm implementations to make experiments reproducible and easy to modify.

## 11. References

- Sharon, G. et al. (2015). Conflict-Based Search for Optimal Multi-Agent Pathfinding.
- Boyarski, E. et al. (2015). ICBS: Improved Conflict-Based Search Algorithm for Multi-Agent Pathfinding. IJCAI.
- Sharon, G. et al. (2012). Meta-agent Conflict-Based Search for Optimal Multi-Agent Path Finding. SoCS.
- Cohen, L. et al. (2016). Improved Solvers for Bounded-Suboptimal Multi-Agent Path Finding.
- Stern, R. et al. (2019). Multi-Agent Pathfinding: Definitions, Variants, and Benchmarks.
- Moving AI Lab: https://movingai.com/benchmarks/

---

**Project:** Multi-Agent Path Finding (MAPF)  
**Language:** Python  
**Dataset:** MovingAI Benchmark and Custom Maps  
**Main Focus:** MAPF Algorithms, Benchmarking, and Performance Evaluation
