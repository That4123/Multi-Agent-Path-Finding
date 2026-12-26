
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from matplotlib.colors import ListedColormap
from pathlib import Path

# Stronger, high-contrast colors
COLORS = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Green
    "#CC79A7",  # Purple
    "#E69F00",  # Orange
    "#332288",  # Indigo
]


def animate_solution(
    map_data,
    paths,
    interval=65,
    frames_per_step=3,
    save_path=None,
    algorithm_name=None,
    total_cost=None,
    subtitle=None,
):
    if not paths:
        raise ValueError("No paths to visualize")

    agent_ids = list(paths.keys())
    max_steps = max(len(p) for p in paths.values())

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Map: obstacles dark, free cells white
    grid = np.array(map_data.grid, dtype=int)

    ax.imshow(
        grid,
        cmap=ListedColormap(["#AEB7C2", "#FFFFFF"]),
        origin="upper",
        interpolation="none",
        vmin=0,
        vmax=1,
        zorder=0
    )

    # Show grid cells clearly
    ax.set_xticks(np.arange(-0.5, map_data.width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, map_data.height, 1), minor=True)

    ax.grid(
        which="minor",
        color="#C7CDD4",
        linewidth=0.65,
        alpha=0.9
    )

    ax.tick_params(
        which="both",
        bottom=False,
        left=False,
        labelbottom=False,
        labelleft=False
    )

    ax.set_xlim(-0.5, map_data.width - 0.5)
    ax.set_ylim(map_data.height - 0.5, -0.5)
    ax.set_aspect("equal")

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Start and goal markers
    for i, agent_id in enumerate(agent_ids):
        path = paths[agent_id]
        color = COLORS[i % len(COLORS)]

        sx, sy = path[0]
        gx, gy = path[-1]

        ax.scatter(
            sx, sy,
            marker="s",
            s=85,
            color=color,
            edgecolors="black",
            linewidths=0.8,
            zorder=3
        )

        ax.scatter(
            gx, gy,
            marker="*",
            s=190,
            color=color,
            edgecolors="black",
            linewidths=0.6,
            zorder=3
        )

    # Robot and path trail
    robots = {}
    trails = {}

    for i, agent_id in enumerate(agent_ids):
        color = COLORS[i % len(COLORS)]

        robot = Circle(
            (0, 0),
            radius=0.29,
            facecolor=color,
            edgecolor="white",
            linewidth=1.8,
            zorder=6
        )
        ax.add_patch(robot)

        label = ax.text(
            0, 0, str(agent_id),
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            fontweight="bold",
            zorder=7
        )

        trail, = ax.plot(
            [], [],
            color=color,
            linewidth=2.8,
            alpha=0.9,
            solid_capstyle="round",
            zorder=4
        )

        robots[agent_id] = (robot, label)
        trails[agent_id] = trail

    header = algorithm_name if algorithm_name else "Multi-Agent Path Finding"
    cost_suffix = (
        " | Total Cost: {:.3f}".format(total_cost)
        if total_cost is not None
        else ""
    )

    title = ax.set_title(
        "{}{} | Step 0.0".format(header, cost_suffix),
        fontsize=14,
        fontweight="bold",
        color="#222222",
        pad=26 if subtitle else 14
    )

    if subtitle:
        ax.text(
            0.5,
            1.012,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10,
            color="#555555",
        )

    total_frames = (max_steps - 1) * frames_per_step + 1

    def update(frame):
        timestep = frame // frames_per_step

        for agent_id in agent_ids:
            path = paths[agent_id]

            index = min(int(timestep), len(path) - 1)
            alpha = timestep - index

            if index >= len(path) - 1:
                x, y = path[-1]
            else:
                x1, y1 = path[index]
                x2, y2 = path[index + 1]

                x = x1 + (x2 - x1) * alpha
                y = y1 + (y2 - y1) * alpha

            robot, label = robots[agent_id]
            robot.center = (x, y)
            label.set_position((x, y))

            # Draw only the traveled path
            completed = min(int(timestep), len(path) - 1)
            trail_path = path[:completed + 1]

            trails[agent_id].set_data(
                [p[0] for p in trail_path],
                [p[1] for p in trail_path]
            )

        title.set_text(
            "{}{} | Step {:.1f}".format(header, cost_suffix, timestep)
        )

        return (
            [item for pair in robots.values() for item in pair]
            + list(trails.values())
            + [title]
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=total_frames,
        interval=interval,
        blit=True,
        repeat=False,
        cache_frame_data=False
    )

    plt.tight_layout()

    if save_path:
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        if output.suffix.lower() == ".gif":
            animation.save(
                str(output),
                writer="pillow",
                fps=1000 / interval
            )
        elif output.suffix.lower() == ".mp4":
            animation.save(
                str(output),
                writer="ffmpeg",
                fps=1000 / interval
            )

    plt.show()
    return animation
