
"""Generic benchmark runner for MAPF solvers."""

import csv
import time
import multiprocessing as mp
from pathlib import Path
from queue import Empty

from src.solution_validator import validate_solution
from src.solution_metrics import solution_cost, optimality_gap


def _solver_worker(queue, solver, map_data, starts, goals):
    """Execute solver in a child process."""
    try:
        paths = solver(map_data, starts, goals)
        queue.put(("OK", paths))
    except Exception as error:
        queue.put(("ERROR", str(error)))


def execute_solver(
    solver,
    map_data,
    starts,
    goals,
    timeout_sec=None
):
    """Execute one solver with optional process timeout."""

    if timeout_sec is None:
        start_time = time.perf_counter()

        try:
            paths = solver(map_data, starts, goals)
            runtime = time.perf_counter() - start_time
            return "OK", paths, runtime, ""

        except Exception as error:
            runtime = time.perf_counter() - start_time
            return "ERROR", None, runtime, str(error)

    # Use spawn for cross-platform compatibility.
    context = mp.get_context("spawn")
    queue = context.Queue()

    process = context.Process(
        target=_solver_worker,
        args=(queue, solver, map_data, starts, goals)
    )

    start_time = time.perf_counter()
    process.start()
    deadline = start_time + timeout_sec
    # Drain the queue before joining: a child can block flushing a large result.
    try:
        while True:
            remaining = deadline - time.perf_counter()
            try:
                status, payload = queue.get(timeout=max(0, min(remaining, 0.05)))
                break
            except Empty:
                if time.perf_counter() >= deadline:
                    return "TIMEOUT", None, time.perf_counter() - start_time, "Timeout exceeded"
                if not process.is_alive():
                    try:
                        status, payload = queue.get_nowait()
                    except Empty:
                        status, payload = "ERROR", "Solver process exited without result"
                    break

        runtime = time.perf_counter() - start_time
        if status == "ERROR":
            return "ERROR", None, runtime, payload
        return "OK", payload, runtime, ""
    finally:
        process.join(max(0, deadline - time.perf_counter()))
        if process.is_alive():
            process.terminate()
            process.join()
        queue.close()


def run_benchmark(
    algorithm_name,
    solver,
    map_data,
    scenarios,
    agent_counts,
    output_csv=None,
    repeats=1,
    optimal_soc_lookup=None,
    map_name="unknown",
    scenario_id=0,
    scenario_type="unknown",
    timeout_sec=None,
    diagonal=True,
):
    """Run one solver on a set of MAPF instances."""

    results = []

    if repeats <= 0:
        raise ValueError("repeats must be positive")

    for agent_count in agent_counts:

        if agent_count <= 0:
            raise ValueError("agent_counts must be positive")

        if len(scenarios) != agent_count:
            raise ValueError(
                "Number of scenarios must equal agent_count"
            )

        selected = scenarios

        starts = {
            i: scenario.start
            for i, scenario in enumerate(selected)
        }

        goals = {
            i: scenario.goal
            for i, scenario in enumerate(selected)
        }

        optimal_soc = None

        if optimal_soc_lookup is not None:
            optimal_soc = optimal_soc_lookup(
                agent_count,
                selected
            )

        for trial in range(repeats):

            status, paths, runtime, error = execute_solver(
                solver,
                map_data,
                starts,
                goals,
                timeout_sec
            )

            record = {
                "algorithm": algorithm_name,
                "map_name": map_name,
                "scenario_type": scenario_type,
                "scenario_id": scenario_id,
                "agents": agent_count,
                "trial": trial + 1,
                "status": status,
                "runtime_sec": runtime,
                "soc": None,
                "optimality_gap_pct": None,
                "errors": error,
            }

            if status == "OK":

                if paths is None:
                    record["status"] = "NO_SOLUTION"
                    record["errors"] = "Solver returned None"

                else:
                    validation = validate_solution(
                        map_data,
                        paths,
                        expected_starts=starts,
                        expected_goals=goals,
                        diagonal=diagonal,
                    )

                    if not validation.valid:
                        record["status"] = "INVALID"
                        record["errors"] = " | ".join(
                            validation.errors
                        )

                    else:
                        record["status"] = "SUCCESS"

                        try:
                            soc = solution_cost(
                                paths,
                                diagonal=diagonal
                            )

                            record["soc"] = soc
                            record["optimality_gap_pct"] = (
                                optimality_gap(
                                    soc,
                                    optimal_soc
                                )
                            )

                        except Exception as error:
                            record["status"] = "INVALID"
                            record["soc"] = None
                            record["errors"] = str(error)

            results.append(record)

            scen_label = (
                "{} [{} #{}]".format(map_name, scenario_type, scenario_id)
                if scenario_type != "unknown"
                else map_name
            )
            print(
                "{} | {} | {} agents | trial {} | {} | {:.4f}s".format(
                    algorithm_name,
                    scen_label,
                    agent_count,
                    trial + 1,
                    record["status"],
                    runtime,
                )
            )

    if output_csv is not None:
        save_results(results, output_csv)

    return results


def save_results(results, output_csv, overwrite=False):
    """Save benchmark results to CSV."""

    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "algorithm",
        "map_name",
        "scenario_type",
        "scenario_id",
        "agents",
        "trial",
        "status",
        "runtime_sec",
        "soc",
        "optimality_gap_pct",
        "errors",
    ]

    mode = "w" if overwrite else "a"
    write_header = overwrite or not output.exists() or output.stat().st_size == 0

    with output.open(
        mode,
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
        )

        if write_header:
            writer.writeheader()

        writer.writerows(results)
