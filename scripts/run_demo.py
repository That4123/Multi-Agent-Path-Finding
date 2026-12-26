"""Run a single MAPF solver demo on a MovingAI (or custom) scenario."""

import argparse
import time

import src.register_solvers  # noqa: F401

from configs import demo_config as config
from src.movingai_dataset import (
    SCENARIO_TYPES,
    format_datasets_table,
    resolve_scenario,
)
from src.movingai_parser import load_map, load_scenarios
from src.simulation import animate_solution
from src.solution_metrics import solution_cost
from src.solution_validator import validate_solution
from src.solver_registry import get_solver


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a MAPF solver demo on MovingAI benchmark scenarios."
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List available MovingAI datasets under --movingai-root and exit",
    )
    parser.add_argument(
        "--movingai-root",
        default=config.MOVINGAI_ROOT,
        help="Root directory containing MovingAI map folders (default: {})".format(
            config.MOVINGAI_ROOT
        ),
    )
    parser.add_argument(
        "--dataset",
        default=config.DATASET,
        help="MovingAI dataset name or map stem (default: {})".format(
            config.DATASET
        ),
    )
    parser.add_argument(
        "--scen-type",
        choices=SCENARIO_TYPES,
        default=config.SCEN_TYPE,
        help="MovingAI scenario family: even or random (default: {})".format(
            config.SCEN_TYPE
        ),
    )
    parser.add_argument(
        "--scen-id",
        type=int,
        default=config.SCEN_ID,
        help="MovingAI scenario index, e.g. 1..25 (default: {})".format(
            config.SCEN_ID
        ),
    )

    # Optional explicit file overrides (e.g. for custom .map/.scen files)
    parser.add_argument(
        "--map",
        default=None,
        help="Explicit path to a .map file (overrides --dataset when paired with --scen)",
    )
    parser.add_argument(
        "--scen",
        default=None,
        help="Explicit path to a .scen file (overrides --dataset/--scen-type/--scen-id)",
    )

    parser.add_argument(
        "--algorithm",
        default=config.ALGORITHM,
        help="Registered solver name (default: {})".format(config.ALGORITHM),
    )
    parser.add_argument(
        "--agents",
        type=int,
        default=config.NUM_AGENTS,
        help="Number of agents to take from the scenario (default: {})".format(
            config.NUM_AGENTS
        ),
    )
    parser.add_argument(
        "--diagonal",
        action=argparse.BooleanOptionalAction,
        default=config.DIAGONAL_MOVEMENT,
        help="Allow 8-direction movement (default: {})".format(
            config.DIAGONAL_MOVEMENT
        ),
    )
    parser.add_argument(
        "--allow-corner-cutting",
        action=argparse.BooleanOptionalAction,
        default=getattr(config, "ALLOW_CORNER_CUTTING", True),
        help="Allow diagonal moves past obstacle corners (default: True)",
    )
    parser.add_argument(
        "--animate",
        action=argparse.BooleanOptionalAction,
        default=config.SHOW_ANIMATION,
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output animation path. If omitted, auto-generates "
            "results/<algorithm>_<dataset>_<scen_type>_<scen_id>_<agents>agents.gif"
        ),
    )
    parser.add_argument("--weight", type=float, help="ECBS weight (default: 1.10)")
    parser.add_argument(
        "--merge-threshold",
        type=int,
        help="ICBS merge threshold B (default: 10; negative disables merging)",
    )

    args = parser.parse_args()
    if (args.map is None) != (args.scen is None):
        parser.error("Provide both --map and --scen together, or omit both to use --dataset")
    if args.weight is not None and args.algorithm != "ECBS":
        parser.error("--weight requires --algorithm ECBS")
    if args.merge_threshold is not None and args.algorithm != "ICBS":
        parser.error("--merge-threshold requires --algorithm ICBS")
    return args


def _resolve_paths(args):
    if args.map is not None and args.scen is not None:
        return args.map, args.scen, None
    map_path, scen_path = resolve_scenario(
        args.dataset,
        scen_type=args.scen_type,
        scen_id=args.scen_id,
        root=args.movingai_root,
    )
    label = "{} ({} #{})".format(args.dataset, args.scen_type, args.scen_id)
    return str(map_path), str(scen_path), label


def _default_output_path(args, map_path, scen_path, dataset_label):
    if args.output is not None:
        return args.output
    from pathlib import Path
    out_dir = Path(config.OUTPUT_GIF).parent
    algo_part = args.algorithm.lower()
    if args.algorithm == "ECBS":
        weight = 1.10 if args.weight is None else args.weight
        algo_part = "{}_w{:.2f}".format(algo_part, weight)
    if dataset_label:
        scen_part = "{}_{}_{}".format(args.dataset, args.scen_type, args.scen_id)
    else:
        scen_part = "{}_{}".format(Path(map_path).stem, Path(scen_path).stem)
    return str(out_dir / "{}_{}_{}agents.gif".format(algo_part, scen_part, args.agents))


def main():
    args = parse_args()

    if args.list:
        print(format_datasets_table(args.movingai_root))
        return

    map_path, scen_path, dataset_label = _resolve_paths(args)

    map_data = load_map(map_path)
    scenarios = load_scenarios(scen_path)

    if args.agents <= 0:
        raise ValueError("--agents must be positive")

    if len(scenarios) < args.agents:
        raise ValueError(
            "Not enough scenarios in {} ({} available, {} requested)".format(
                scen_path, len(scenarios), args.agents
            )
        )

    selected = scenarios[:args.agents]
    starts = {i: item.start for i, item in enumerate(selected)}
    goals = {i: item.goal for i, item in enumerate(selected)}

    print("Algorithm:", args.algorithm)
    if dataset_label:
        print("Dataset:", dataset_label)
    print("Map:", map_path)
    print("Scenario:", scen_path)
    print("Number of agents:", args.agents)

    solver = get_solver(args.algorithm)

    start_time = time.perf_counter()
    if args.algorithm == "ECBS":
        weight = 1.10 if args.weight is None else args.weight
        paths = solver(
            map_data,
            starts,
            goals,
            w=weight,
            diagonal=args.diagonal,
            allow_corner_cutting=args.allow_corner_cutting,
        )
    elif args.algorithm == "ICBS":
        options = {}
        if args.merge_threshold is not None:
            options["merge_threshold"] = (
                None if args.merge_threshold < 0 else args.merge_threshold
            )
        paths = solver(
            map_data,
            starts,
            goals,
            diagonal=args.diagonal,
            allow_corner_cutting=args.allow_corner_cutting,
            **options,
        )
    elif args.algorithm in ("PrioritizedPlanning", "CBS"):
        paths = solver(
            map_data,
            starts,
            goals,
            diagonal=args.diagonal,
            allow_corner_cutting=args.allow_corner_cutting,
        )
    else:
        paths = solver(map_data, starts, goals)
    runtime = time.perf_counter() - start_time

    if paths is None:
        print("No solution found.")
        return

    validation = validate_solution(
        map_data,
        paths,
        expected_starts=starts,
        expected_goals=goals,
        diagonal=args.diagonal,
    )

    print("\nValidation:", validation)

    if not validation.valid:
        return

    soc = solution_cost(paths, diagonal=args.diagonal)

    print("\nRuntime: {:.6f} seconds".format(runtime))
    print("SOC: {:.3f}".format(soc))

    if args.animate:
        algo_label = args.algorithm
        if args.algorithm == "ECBS":
            weight = 1.10 if args.weight is None else args.weight
            algo_label = "ECBS (w={:.2f})".format(weight)

        movement_label = "8-dir" if args.diagonal else "4-dir"
        if dataset_label:
            subtitle = "Map: {} | Scenario: {} #{} | Agents: {} | {}".format(
                args.dataset, args.scen_type, args.scen_id, args.agents, movement_label
            )
        else:
            from pathlib import Path
            subtitle = "Map: {} | Scenario: {} | Agents: {} | {}".format(
                Path(map_path).name, Path(scen_path).name, args.agents, movement_label
            )

        output_path = _default_output_path(args, map_path, scen_path, dataset_label)
        print("Saving animation to:", output_path)

        animate_solution(
            map_data,
            paths,
            interval=config.ANIMATION_INTERVAL,
            frames_per_step=config.FRAMES_PER_STEP,
            save_path=output_path,
            algorithm_name=algo_label,
            total_cost=soc,
            subtitle=subtitle,
        )


if __name__ == "__main__":
    main()
