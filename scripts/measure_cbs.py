"""Đo CBS trên một bản đồ MovingAI với số robot tăng dần.

Mỗi file .scen là một kịch bản; mức k robot lấy k dòng đầu tiên của file.
Kết quả được ghi vào CSV ngay sau từng ca. Chạy lại cùng lệnh thì script bỏ qua
các ca đã đo, nên có thể dừng bằng Ctrl+C rồi chạy tiếp.

Ví dụ:
    python -m scripts.measure_cbs --map data/movingAI/random-32-32-20.map
"""

import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np

from src.cbs import cbs
from src.movingai_parser import load_map, load_scenarios, validate_scenarios
from src.solution_validator import validate_solution

COLUMNS = [
    "map", "scenario", "agents", "timeout_sec", "status",
    "runtime_sec", "soc", "expanded", "generated", "low_level_pct",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Measure CBS on one map")
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument(
        "--scen-dir", type=Path, default=Path("data/movingAI/scen-random")
    )
    parser.add_argument(
        "--scen-prefix",
        help="Tên đứng trước '-random-1.scen'; mặc định là tên bản đồ",
    )
    parser.add_argument(
        "--agents", type=int, nargs="+", default=[10, 20, 30, 40, 50, 60]
    )
    parser.add_argument("--scenarios", type=int, default=25)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument(
        "--output", type=Path, default=Path("results/cbs_measure.csv")
    )
    parser.add_argument(
        "--no-avoid-conflicts", action="store_true",
        help="Tắt ưu tiên đường ít va chạm (ablation); nhớ đổi --output",
    )
    args = parser.parse_args()

    if min(args.agents) <= 0 or args.scenarios <= 0 or args.timeout <= 0:
        parser.error("--agents, --scenarios and --timeout must be positive")
    if not args.map.is_file() or args.map.stat().st_size == 0:
        parser.error(f"Map is missing or empty: {args.map}")
    return args


def load_done(path):
    """Các ca đã đo: {(map, scenario, agents, timeout): dòng CSV}."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        return {
            (row["map"], int(row["scenario"]), int(row["agents"]),
             float(row["timeout_sec"])): row
            for row in csv.DictReader(file)
        }


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def measure(map_data, tasks, timeout, avoid_conflicts):
    """Chạy CBS một lần. Thời gian không gồm đọc file và kiểm tra nghiệm."""
    starts = {i: task.start for i, task in enumerate(tasks)}
    goals = {i: task.goal for i, task in enumerate(tasks)}
    result = cbs(
        map_data, starts, goals,
        time_limit=timeout, avoid_conflicts=avoid_conflicts,
    )

    status = result.status
    if result.solution is not None and not validate_solution(
        map_data, result.solution, starts, goals, diagonal=True
    ).valid:
        status = "INVALID"

    return {
        "status": status,
        "runtime_sec": round(result.runtime_sec, 4),
        "soc": round(result.cost, 6) if status == "SOLVED" else "",
        "expanded": result.expanded,
        "generated": result.generated,
        "low_level_pct": round(
            100 * result.low_level_sec / result.runtime_sec, 1
        ) if result.runtime_sec else 0,
    }


def print_summary(rows_by_agents, timeout):
    print(f"\nTime is in seconds; unsolved cases count as {timeout:g}.")
    print(f"{'agents':>6} {'solved':>8} {'median':>8} {'Q1':>8} {'Q3':>8}")
    for agents, rows in rows_by_agents.items():
        solved = sum(row["status"] == "SOLVED" for row in rows)
        times = [
            min(float(row["runtime_sec"]), timeout)
            if row["status"] == "SOLVED" else timeout
            for row in rows
        ]
        q1, q3 = np.percentile(times, [25, 75])
        print(
            f"{agents:>6} {f'{solved}/{len(rows)}':>8} "
            f"{median(times):>8.2f} {q1:>8.2f} {q3:>8.2f}"
        )


def main():
    args = parse_args()
    prefix = args.scen_prefix or args.map.stem
    map_data = load_map(args.map)

    scenarios = {}
    for number in range(1, args.scenarios + 1):
        path = args.scen_dir / f"{prefix}-random-{number}.scen"
        if not path.is_file():
            raise SystemExit(f"Scenario file not found: {path}")
        scenarios[number] = load_scenarios(path)
        validate_scenarios(map_data, scenarios[number])

    available = min(len(tasks) for tasks in scenarios.values())
    if max(args.agents) > available:
        raise SystemExit(f"Scenario files only have {available} agents")

    done = load_done(args.output)
    rows_by_agents = {}

    try:
        for agents in sorted(set(args.agents)):
            rows = []
            for number, tasks in scenarios.items():
                key = (prefix, number, agents, args.timeout)
                row = done.get(key)
                if row is None:
                    row = {
                        "map": prefix, "scenario": number, "agents": agents,
                        "timeout_sec": args.timeout,
                        **measure(
                            map_data, tasks[:agents], args.timeout,
                            not args.no_avoid_conflicts,
                        ),
                    }
                    append_row(args.output, row)
                rows.append(row)
                rows_by_agents[agents] = rows
                print(
                    f"{prefix} | {agents} agents | scenario {number} | "
                    f"{row['status']} | {float(row['runtime_sec']):.2f}s",
                    flush=True,
                )

            if not any(row["status"] == "SOLVED" for row in rows):
                print(f"No case solved with {agents} agents, stopping.")
                break
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue.")

    print_summary(rows_by_agents, args.timeout)
    print("Saved to:", args.output)


if __name__ == "__main__":
    main()
