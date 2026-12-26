import argparse
import time

import src.register_solvers

from configs import demo_config as config
from src.movingai_parser import load_map, load_scenarios
from src.solution_validator import validate_solution
from src.solution_metrics import solution_cost
from src.simulation import animate_solution
from src.solver_registry import get_solver


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run MAPF solver demo"
    )

    parser.add_argument("--map", default=config.MAP_PATH)
    parser.add_argument("--scen", default=config.SCEN_PATH)

    parser.add_argument(
        "--algorithm",
        default=config.ALGORITHM
    )

    parser.add_argument(
        "--agents",
        type=int,
        default=config.NUM_AGENTS
    )

    parser.add_argument(
        "--diagonal",
        action=argparse.BooleanOptionalAction,
        default=config.DIAGONAL_MOVEMENT
    )

    parser.add_argument(
        "--allow-corner-cutting",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow diagonal moves past obstacle corners (default: True)",
    )

    parser.add_argument(
        "--animate",
        action=argparse.BooleanOptionalAction,
        default=config.SHOW_ANIMATION
    )

    parser.add_argument(
        "--output",
        default=config.OUTPUT_GIF
    )

    parser.add_argument("--weight", type=float, help="ECBS weight (default: 1.10)")
    parser.add_argument(
        "--merge-threshold",
        type=int,
        help="ICBS merge threshold B (default: 10; negative disables merging)",
    )
    args = parser.parse_args()
    if args.weight is not None and args.algorithm != "ECBS":
        parser.error("--weight requires --algorithm ECBS")
    if args.merge_threshold is not None and args.algorithm != "ICBS":
        parser.error("--merge-threshold requires --algorithm ICBS")
    return args


def main():
    args = parse_args()

    map_data = load_map(args.map)
    scenarios = load_scenarios(args.scen)

    if args.agents <= 0:
        raise ValueError("--agents must be positive")

    if len(scenarios) < args.agents:
        raise ValueError("Not enough scenarios for requested agents")

    selected = scenarios[:args.agents]

    starts = {
        i: item.start
        for i, item in enumerate(selected)
    }

    goals = {
        i: item.goal
        for i, item in enumerate(selected)
    }

    print("Algorithm:", args.algorithm)
    print("Map:", args.map)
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
            **options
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
        diagonal=args.diagonal
    )

    print("\nValidation:", validation)

    if not validation.valid:
        return

    soc = solution_cost(
        paths,
        diagonal=args.diagonal
    )

    print("\nRuntime: {:.6f} seconds".format(runtime))
    print("SOC: {:.3f}".format(soc))

    if args.animate:
        animate_solution(
            map_data,
            paths,
            interval=config.ANIMATION_INTERVAL,
            frames_per_step=config.FRAMES_PER_STEP,
            save_path=args.output
        )


if __name__ == "__main__":
    main()
