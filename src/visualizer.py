"""Simple MAPF animation. paths={agent_id: [(x,y), ...]}."""
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def animate_paths(paths, grid_rows, interval_ms=350, save_path=None):
    if not paths:
        raise ValueError("paths must not be empty")
    fig, ax = plt.subplots()
    h, w = len(grid_rows), len(grid_rows[0])
    bx, by = [], []
    for y, row in enumerate(grid_rows):
        for x, cell in enumerate(row):
            if cell not in {".", "G", "S", " "}:
                bx.append(x); by.append(y)
    ax.scatter(bx, by, marker="s", s=80, color="black")
    ax.set(xlim=(-.5, w-.5), ylim=(h-.5, -.5), xticks=range(w), yticks=range(h))
    ax.set_aspect("equal"); ax.grid(True, alpha=.2)
    max_t = max(map(len, paths.values()))
    dots = ax.scatter([], [], s=100)
    def update(t):
        coords = [p[min(t, len(p)-1)] for p in paths.values()]
        dots.set_offsets(coords)
        return (dots,)
    anim = FuncAnimation(fig, update, frames=max_t, interval=interval_ms, blit=True)
    if save_path:
        anim.save(save_path)
    return anim
