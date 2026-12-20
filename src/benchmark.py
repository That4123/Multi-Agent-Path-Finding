from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import median
import numpy as np

@dataclass(frozen=True)
class Scenario:
    bucket: int
    map_name: str
    width: int
    height: int
    start: tuple[int, int]
    goal: tuple[int, int]
    optimal_length: float

def load_map(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    try:
        i = next(i for i, line in enumerate(lines) if line.strip().lower() == "map")
        height = int(next(x.split()[1] for x in lines[:i] if x.lower().startswith("height ")))
        width = int(next(x.split()[1] for x in lines[:i] if x.lower().startswith("width ")))
    except (StopIteration, ValueError, IndexError) as e:
        raise ValueError(f"Invalid MovingAI map: {path}") from e
    rows = lines[i+1:i+1+height]
    if len(rows) != height or any(len(r) != width for r in rows):
        raise ValueError("Map dimensions do not match header")
    return rows

def walkable(rows, x, y):
    return 0 <= y < len(rows) and 0 <= x < len(rows[y]) and rows[y][x] in {".", "G", "S", " "}

def load_scenarios(path, limit=None):
    result = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("version"):
            continue
        f = line.split()
        if len(f) < 9:
            raise ValueError(f"Malformed .scen row: {line}")
        result.append(Scenario(int(f[0]), f[1], int(f[2]), int(f[3]),
                               (int(f[4]), int(f[5])), (int(f[6]), int(f[7])),
                               float(f[8])))
        if limit and len(result) >= limit:
            break
    return result

def validate_scenarios(rows, scenarios):
    errors = []
    for i, s in enumerate(scenarios):
        if not walkable(rows, *s.start):
            errors.append(f"scenario {i}: invalid/blocked start {s.start}")
        if not walkable(rows, *s.goal):
            errors.append(f"scenario {i}: invalid/blocked goal {s.goal}")
    return errors

def runtime_summary(seconds):
    if not seconds:
        return {"median": None, "q1": None, "q3": None, "iqr": None}
    q1, q3 = np.percentile(seconds, [25, 75])
    return {"median": float(median(seconds)), "q1": float(q1),
            "q3": float(q3), "iqr": float(q3-q1)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", required=True)
    p.add_argument("--scen", required=True)
    p.add_argument("--limit", type=int, default=25)
    a = p.parse_args()
    rows = load_map(a.map)
    scenarios = load_scenarios(a.scen, a.limit)
    errors = validate_scenarios(rows, scenarios)
    print(f"Map size: {len(rows[0])} x {len(rows)}")
    print(f"Scenarios: {len(scenarios)}")
    if errors:
        print("\\n".join(errors))
        raise SystemExit(1)
    print("Dataset validation: PASS")

if __name__ == "__main__":
    main()
