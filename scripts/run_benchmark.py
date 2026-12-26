
"""Run the complete MAPF benchmark suite."""

import inspect
from functools import partial

from src.movingai_parser import load_map, load_scenarios
from src.solver_registry import get_solver, get_all_solvers
from src.benchmark_runner import run_benchmark, save_results

# Register team solvers
import src.register_solvers

from configs.benchmark_config import (
    MAPS,
    AGENT_COUNTS,
    INSTANCES_PER_COUNT,
    SCENARIO_STRIDE,
    REPEATS,
    TIMEOUT_SEC,
    ALGORITHMS,
    OUTPUT_CSV,
    DIAGONAL_MOVEMENT,
    ALLOW_CORNER_CUTTING,
)


def with_movement(solver, diagonal, allow_corner_cutting=True):
    """Pass the benchmark's movement rules to solvers that accept them."""
    try:
        parameters = inspect.signature(solver).parameters
    except (TypeError, ValueError):
        return solver
    kwargs = {}
    if "diagonal" in parameters:
        kwargs["diagonal"] = diagonal
    if "allow_corner_cutting" in parameters:
        kwargs["allow_corner_cutting"] = allow_corner_cutting
    if kwargs:
        return partial(solver, **kwargs)
    return solver


def run_suite():

    registered = get_all_solvers()

    for name in ALGORITHMS:
        if name not in registered:
            raise ValueError(
                "Solver '{}' is not registered".format(name)
            )

    all_results = []

    for map_config in MAPS:

        map_name = map_config["name"]

        print("\n" + "=" * 60)
        print("MAP:", map_name)
        print("=" * 60)

        map_data = load_map(map_config["map_file"])
        scenarios = load_scenarios(
            map_config["scenario_file"]
        )

        scenario_start = map_config.get(
            "scenario_start", 0
        )

        for agent_count in AGENT_COUNTS:

            stride = (
                SCENARIO_STRIDE
                if SCENARIO_STRIDE is not None
                else agent_count
            )

            for instance_index in range(
                INSTANCES_PER_COUNT
            ):

                start_index = (
                    scenario_start + instance_index * stride
                )

                selected = scenarios[
                    start_index:start_index + agent_count
                ]

                if len(selected) < agent_count:
                    print(
                        "Insufficient scenarios. Stop at:",
                        start_index
                    )
                    break

                print(
                    "\nInstance {} | {} agents".format(
                        instance_index + 1,
                        agent_count
                    )
                )

                for algorithm_name in ALGORITHMS:

                    solver = with_movement(
                        get_solver(algorithm_name),
                        DIAGONAL_MOVEMENT,
                        ALLOW_CORNER_CUTTING,
                    )

                    results = run_benchmark(
                        algorithm_name=algorithm_name,
                        solver=solver,
                        map_data=map_data,
                        scenarios=selected,
                        agent_counts=[agent_count],
                        output_csv=None,
                        repeats=REPEATS,
                        map_name=map_name,
                        scenario_id=start_index,
                        timeout_sec=TIMEOUT_SEC,
                        diagonal=DIAGONAL_MOVEMENT,
                    )

                    all_results.extend(results)

    save_results(all_results, OUTPUT_CSV)

    print("\nBenchmark completed.")
    print("Total records:", len(all_results))
    print("Saved to:", OUTPUT_CSV)


if __name__ == "__main__":
    run_suite()
