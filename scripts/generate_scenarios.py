from pathlib import Path

MAP_NAME = "tiny.map"
WIDTH = 7
HEIGHT = 5

# Mỗi phần tử là (start_x, start_y, goal_x, goal_y)
agents = [
    (0, 0, 6, 0),
    (0, 2, 6, 2),
    (0, 4, 6, 4),
]

output = Path("data/custom/tiny.scen")
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", encoding="utf-8") as f:
    f.write("version 1\n")

    for sx, sy, gx, gy in agents:
        optimal_length = abs(gx - sx) + abs(gy - sy)

        f.write(
            f"0 {MAP_NAME} {WIDTH} {HEIGHT} "
            f"{sx} {sy} {gx} {gy} {optimal_length}\n"
        )

print(f"Created {output}")