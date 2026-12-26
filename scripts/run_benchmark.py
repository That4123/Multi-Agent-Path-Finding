"""Run the MAPF benchmark suite across MovingAI maps, even/random scenarios, and agent lists."""

import argparse
import glob
import inspect
import re
from functools import partial

from src.benchmark_runner import run_benchmark, save_results
from src.movingai_dataset import (
    SCENARIO_TYPES as VALID_SCENARIO_TYPES,
    discover_datasets,
    format_datasets_table,
    get_dataset,
)
from src.movingai_parser import load_map, load_scenarios
from src.solver_registry import get_all_solvers, get_solver

# Register team solvers
import src.register_solvers  # noqa: F401

from configs.benchmark_config import (
    AGENT_COUNTS,
    AGENT_COUNTS_BY_TYPE,
    ALGORITHMS,
    ALLOW_CORNER_CUTTING,
    DIAGONAL_MOVEMENT,
    INSTANCES_PER_COUNT,
    MAPS,
    MOVINGAI_ROOT,
    OUTPUT_CSV,
    REPEATS,
    SCENARIO_STRIDE,
    SCENARIO_TYPES,
    SUMMARY_CSV,
    TIMEOUT_SEC,
)
from scripts.analyze_results import analyze_results


def _natural_key(text):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(text))
    ]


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


def _agent_counts_for_type(map_config, scen_type, args):
    """Determine the list of agent counts for one (map_config, scen_type)."""
    if scen_type == "even" and args.even_agents is not None:
        return list(args.even_agents)
    if scen_type == "random" and args.random_agents is not None:
        return list(args.random_agents)
    if args.agents is not None:
        return list(args.agents)

    configured = map_config.get("agent_counts")
    if isinstance(configured, dict):
        if scen_type in configured:
            return list(configured[scen_type])
    elif configured is not None:
        return list(configured)

    if scen_type in AGENT_COUNTS_BY_TYPE:
        return list(AGENT_COUNTS_BY_TYPE[scen_type])
    return list(AGENT_COUNTS)


def _resolve_legacy_instances(map_config, agent_count, max_instances):
    """Yield (scenario_id, selected_scenarios) for legacy map_file configs."""
    if "scenario_glob" in map_config or "scenario_files" in map_config:
        if "scenario_files" in map_config:
            files = list(map_config["scenario_files"])
        else:
            files = sorted(
                glob.glob(map_config["scenario_glob"]), key=_natural_key
            )
        if not files:
            print("No scenario files matched:", map_config.get("scenario_glob"))
            return
        for idx, scen_path in enumerate(files[:max_instances], start=1):
            scenarios = load_scenarios(scen_path)
            if len(scenarios) < agent_count:
                print(
                    "Skipping {} (only {} scenarios for {} agents)".format(
                        scen_path, len(scenarios), agent_count
                    )
                )
                continue
            yield idx, scenarios[:agent_count]
        return

    scenarios = load_scenarios(map_config["scenario_file"])
    scenario_start = map_config.get("scenario_start", 0)
    stride = SCENARIO_STRIDE if SCENARIO_STRIDE is not None else agent_count
    for instance_index in range(max_instances):
        start_index = scenario_start + instance_index * stride
        selected = scenarios[start_index:start_index + agent_count]
        if len(selected) < agent_count:
            print("Insufficient scenarios. Stop at:", start_index)
            break
        yield start_index, selected


def _select_map_configs(args):
    """Select map configs from benchmark_config.py or discovered MovingAI folders."""
    if args.maps is None:
        return list(MAPS)

    by_name = {m["name"]: m for m in MAPS}
    by_dataset = {m["dataset"]: m for m in MAPS if "dataset" in m}
    discovered = discover_datasets(args.movingai_root)

    selected = []
    unknown = []
    for name in args.maps:
        if name in by_name:
            selected.append(by_name[name])
        elif name in by_dataset:
            selected.append(by_dataset[name])
        elif name in discovered:
            selected.append({"name": name, "dataset": name})
        else:
            # Also allow matching by map stem (e.g. warehouse-10-20-10-2-1)
            stem_match = next(
                (ds for ds in discovered.values() if ds.map_stem == name),
                None,
            )
            if stem_match is not None:
                selected.append(
                    by_dataset.get(
                        stem_match.name,
                        {"name": stem_match.name, "dataset": stem_match.name},
                    )
                )
            else:
                unknown.append(name)

    if unknown:
        available = sorted(set(by_name.keys()) | set(discovered.keys()))
        raise ValueError(
            "Unknown map/dataset name(s): {}. Available: {}".format(
                unknown, available
            )
        )
    return selected


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the MAPF benchmark suite across MovingAI maps and scenarios."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available MovingAI datasets and exit",
    )
    parser.add_argument(
        "--movingai-root",
        default=MOVINGAI_ROOT,
        help="Root directory containing MovingAI datasets (default: {})".format(
            MOVINGAI_ROOT
        ),
    )
    parser.add_argument(
        "--maps",
        nargs="+",
        help="Subset of map/dataset names to run (e.g. maze-32-32-4 warehouse)",
    )
    parser.add_argument(
        "--scen-types",
        nargs="+",
        choices=VALID_SCENARIO_TYPES,
        help="Scenario types to benchmark: even, random, or both",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        help="Subset of registered solver names to run",
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        type=int,
        help="Override agent counts for all selected scenario types",
    )
    parser.add_argument(
        "--even-agents",
        nargs="+",
        type=int,
        help="Override agent counts specifically for 'even' scenarios",
    )
    parser.add_argument(
        "--random-agents",
        nargs="+",
        type=int,
        help="Override agent counts specifically for 'random' scenarios",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        type=int,
        help="Specific MovingAI scenario IDs to run (e.g. --scenarios 1 2 3)",
    )
    parser.add_argument(
        "--instances",
        type=int,
        help="Number of .scen files per (scenario_type, agent_count) when --scenarios is omitted",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=REPEATS,
        help="Trials per instance (default: {})".format(REPEATS),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        help="Override timeout in seconds per run (default: {})".format(TIMEOUT_SEC),
    )
    parser.add_argument(
        "--diagonal",
        action=argparse.BooleanOptionalAction,
        default=DIAGONAL_MOVEMENT,
        help="Enable 8-direction movement (default: {})".format(DIAGONAL_MOVEMENT),
    )
    parser.add_argument(
        "--allow-corner-cutting",
        action=argparse.BooleanOptionalAction,
        default=ALLOW_CORNER_CUTTING,
        help="Allow diagonal corner cutting (default: {})".format(ALLOW_CORNER_CUTTING),
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_CSV,
        help="Raw benchmark CSV path (default: {})".format(OUTPUT_CSV),
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to --output CSV instead of overwriting it",
    )
    parser.add_argument(
        "--summary-output",
        default=SUMMARY_CSV,
        help="Summary comparison CSV path (default: {})".format(SUMMARY_CSV),
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip automatic summary analysis after the benchmark finishes",
    )
    return parser.parse_args()


def _run_dataset_map(map_config, algorithms, args):
    """Run benchmarks for a MovingAI dataset folder entry."""
    dataset = get_dataset(map_config["dataset"], root=args.movingai_root)
    map_name = map_config.get("name", dataset.name)
    scen_types = (
        list(args.scen_types)
        if args.scen_types is not None
        else list(map_config.get("scenario_types", SCENARIO_TYPES))
    )
    scen_ids = (
        list(args.scenarios)
        if args.scenarios is not None
        else map_config.get("scenario_ids")
    )
    max_instances = (
        args.instances
        if args.instances is not None
        else map_config.get("instances", INSTANCES_PER_COUNT)
    )
    timeout_sec = (
        args.timeout
        if args.timeout is not None
        else map_config.get("timeout_sec", TIMEOUT_SEC)
    )

    print("\n" + "=" * 68)
    print("DATASET: {} ({})".format(map_name, dataset.map_path))
    print("=" * 68)

    map_data = load_map(dataset.map_path)
    collected = []

    for scen_type in scen_types:
        scen_entries = dataset.get_scenario_paths(
            scen_type,
            scen_ids=scen_ids,
            limit=None if scen_ids is not None else max_instances,
        )
        if not scen_entries:
            print("No '{}' scenarios found for {}".format(scen_type, map_name))
            continue

        agent_counts = _agent_counts_for_type(map_config, scen_type, args)
        loaded_scenarios = [
            (sid, path, load_scenarios(path)) for sid, path in scen_entries
        ]

        print(
            "\n--- {} | scenario_type={} | agents={} | {} scenario(s) ---".format(
                map_name, scen_type, agent_counts, len(loaded_scenarios)
            )
        )

        for agent_count in agent_counts:
            for sid, scen_path, scenarios in loaded_scenarios:
                if len(scenarios) < agent_count:
                    print(
                        "Skipping {} (only {} scenarios for {} agents)".format(
                            scen_path, len(scenarios), agent_count
                        )
                    )
                    continue

                selected = scenarios[:agent_count]
                print(
                    "\n{} | {} #{} | {} agents".format(
                        map_name, scen_type, sid, agent_count
                    )
                )

                for algorithm_name in algorithms:
                    solver = with_movement(
                        get_solver(algorithm_name),
                        args.diagonal,
                        args.allow_corner_cutting,
                    )

                    results = run_benchmark(
                        algorithm_name=algorithm_name,
                        solver=solver,
                        map_data=map_data,
                        scenarios=selected,
                        agent_counts=[agent_count],
                        output_csv=None,
                        repeats=args.repeats,
                        map_name=map_name,
                        scenario_id=sid,
                        scenario_type=scen_type,
                        timeout_sec=timeout_sec,
                        diagonal=args.diagonal,
                    )
                    collected.extend(results)

    return collected


def _run_legacy_map(map_config, algorithms, args):
    """Run benchmarks for a legacy explicit map_file config entry."""
    map_name = map_config["name"]
    scen_type = map_config.get("scenario_type", "custom")
    agent_counts = _agent_counts_for_type(map_config, scen_type, args)
    max_instances = (
        args.instances
        if args.instances is not None
        else map_config.get("instances", INSTANCES_PER_COUNT)
    )
    timeout_sec = (
        args.timeout
        if args.timeout is not None
        else map_config.get("timeout_sec", TIMEOUT_SEC)
    )

    print("\n" + "=" * 68)
    print("MAP:", map_name)
    print("=" * 68)

    map_data = load_map(map_config["map_file"])
    collected = []

    for agent_count in agent_counts:
        for scenario_id, selected in _resolve_legacy_instances(
            map_config, agent_count, max_instances
        ):
            print("\nInstance {} | {} agents".format(scenario_id, agent_count))
            for algorithm_name in algorithms:
                solver = with_movement(
                    get_solver(algorithm_name),
                    args.diagonal,
                    args.allow_corner_cutting,
                )
                results = run_benchmark(
                    algorithm_name=algorithm_name,
                    solver=solver,
                    map_data=map_data,
                    scenarios=selected,
                    agent_counts=[agent_count],
                    output_csv=None,
                    repeats=args.repeats,
                    map_name=map_name,
                    scenario_id=scenario_id,
                    scenario_type=scen_type,
                    timeout_sec=timeout_sec,
                    diagonal=args.diagonal,
                )
                collected.extend(results)

    return collected


def run_suite(args=None):
    if args is None:
        args = parse_args()

    if args.list:
        print(format_datasets_table(args.movingai_root))
        return []

    registered = get_all_solvers()
    algorithms = args.algorithms if args.algorithms is not None else ALGORITHMS
    for name in algorithms:
        if name not in registered:
            raise ValueError(
                "Solver '{}' is not registered. Available: {}".format(
                    name, sorted(registered)
                )
            )

    selected_maps = _select_map_configs(args)
    all_results = []

    for map_config in selected_maps:
        if "dataset" in map_config:
            all_results.extend(_run_dataset_map(map_config, algorithms, args))
        else:
            all_results.extend(_run_legacy_map(map_config, algorithms, args))

    save_results(all_results, args.output, overwrite=not args.append)

    print("\nBenchmark completed.")
    print("Total records:", len(all_results))
    print("Saved raw CSV to:", args.output)

    if not args.no_summary and all_results:
        print("\n" + "=" * 68)
        print("BENCHMARK COMPARISON SUMMARY")
        print("=" * 68)
        analyze_results(args.output, args.summary_output)

    return all_results


if __name__ == "__main__":
    run_suite()
