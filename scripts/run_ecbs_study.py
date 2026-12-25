"""Run a paired ECBS weight study using the shared benchmark runner."""

import argparse
import csv
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import median, quantiles

import src.register_solvers  # noqa: F401 - populate the shared solver registry
from src.benchmark_runner import run_benchmark
from src.ecbs import independent_lower_bound, solve_ecbs
from src.movingai_parser import load_map, load_scenarios, validate_scenarios
from src.solution_metrics import optimality_gap
from src.solver_registry import get_all_solvers, get_solver


WEIGHTS = (1.00, 1.01, 1.05, 1.10, 1.20, 1.50)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=Path("data/custom/tiny.map"))
    parser.add_argument("--scen", type=Path, action="append", help="Repeat for each paired instance")
    parser.add_argument("--agents", type=int, default=5)
    parser.add_argument("--weights", type=float, nargs="+", default=WEIGHTS)
    parser.add_argument("--diagonal", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--cbs", help="Registry name for an optimal CBS using the same movement rules")
    parser.add_argument("--output", type=Path, default=Path("results/ecbs_study.csv"))
    args = parser.parse_args()
    if args.agents <= 0:
        parser.error("--agents must be positive")
    if not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if any(not isfinite(w) or w < 1 for w in args.weights):
        parser.error("--weights must be finite and at least 1")
    if len(set(args.weights)) != len(args.weights):
        parser.error("--weights must not contain duplicate values")
    if args.cbs in ("ECBS", "PrioritizedPlanning"):
        parser.error("--cbs requires a registered optimal CBS, not another solver")
    if args.cbs is not None and args.cbs not in get_all_solvers():
        parser.error(f"CBS solver {args.cbs!r} is not registered")
    return args


def run_study(args):
    map_data = load_map(args.map)
    scenario_files = args.scen or [Path("data/custom/tiny.scen")]
    instances = []
    for scenario_file in scenario_files:
        scenarios = load_scenarios(scenario_file)[:args.agents]
        if len(scenarios) != args.agents:
            raise ValueError(f"Not enough agents in {scenario_file}")
        validate_scenarios(map_data, scenarios)
        instances.append((scenario_file, scenarios))

    settings = [
        ("ECBS", weight, partial(solve_ecbs, w=weight, diagonal=args.diagonal))
        for weight in args.weights
    ]
    if args.cbs:
        settings.insert(0, (args.cbs, None, get_solver(args.cbs)))

    rows = []
    for index, (scenario_file, scenarios) in enumerate(instances):
        starts = {i: item.start for i, item in enumerate(scenarios)}
        goals = {i: item.goal for i, item in enumerate(scenarios)}
        lower_bound = independent_lower_bound(map_data, starts, goals, diagonal=args.diagonal)
        results = []
        for name, weight, solver in settings:
            (record,) = run_benchmark(
                name, solver, map_data, scenarios, [args.agents],
                map_name=args.map.stem, scenario_id=index,
                timeout_sec=args.timeout, diagonal=args.diagonal,
            )
            del record["optimality_gap_pct"]
            record.update(
                scenario_file=str(scenario_file), weight=weight, diagonal=args.diagonal,
                timeout_sec=args.timeout, independent_lower_bound=lower_bound,
            )
            results.append(record)

        cbs_soc = next((row["soc"] for row in results if row["weight"] is None), None)
        ecbs_one_soc = next((row["soc"] for row in results if row["weight"] == 1), None)
        if cbs_soc is not None:
            optimal_soc, source = cbs_soc, args.cbs
        elif ecbs_one_soc is not None:
            optimal_soc, source = ecbs_one_soc, "ECBS w=1"
        else:
            optimal_soc, source = None, None
        for row in results:
            soc = row["soc"]
            row.update(
                optimal_soc=optimal_soc,
                optimal_reference=source,
                gap_vs_optimal_pct=optimality_gap(soc, optimal_soc) if soc is not None else None,
                gap_vs_independent_lb_pct=(
                    optimality_gap(soc, lower_bound) if soc is not None else None
                ),
            )
        rows.extend(results)
    return rows


def main():
    args = parse_args()
    rows = run_study(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for algorithm, weight in dict.fromkeys((row["algorithm"], row["weight"]) for row in rows):
        group = [row for row in rows if (row["algorithm"], row["weight"]) == (algorithm, weight)]
        runtimes = [row["runtime_sec"] for row in group if row["status"] == "SUCCESS"]
        label = algorithm if weight is None else f"{algorithm} w={weight:.2f}"
        summary = f"{label}: {len(runtimes)}/{len(group)} successful ({len(runtimes)/len(group):.1%})"
        if runtimes:
            if len(runtimes) == 1:
                iqr = 0.0
            else:
                first, _, third = quantiles(runtimes, n=4, method="inclusive")
                iqr = third - first
            summary += f", median={median(runtimes):.3f}s, IQR={iqr:.3f}s (successful runs)"
        print(summary)
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    main()
