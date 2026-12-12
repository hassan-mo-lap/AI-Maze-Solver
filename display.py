import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


def draw_maze(maze, path=None, title="AI Maze Solver"):

    grid = np.zeros((maze.rows, maze.cols))

    for row in range(maze.rows):
        for col in range(maze.cols):

            cell = maze.grid[row][col]

            if cell == 1:
                grid[row][col] = 1

            elif cell == 5:
                grid[row][col] = 2

    colors = [
        "white",
        "#333333",
        "#FFB347"
    ]

    cmap = ListedColormap(colors)

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.imshow(grid, cmap=cmap, vmin=0, vmax=2)

    if path:
        path_x = [position[1] for position in path]
        path_y = [position[0] for position in path]

        ax.plot(
            path_x,
            path_y,
            color="blue",
            marker="o",
            linewidth=3,
            markersize=7,
            label="Robot Path"
        )

    for row in range(maze.rows):
        for col in range(maze.cols):

            cell = maze.grid[row][col]

            if cell == "S":
                ax.text(
                    col, row, "S",
                    ha="center",
                    va="center",
                    fontsize=16,
                    fontweight="bold",
                    color="green"
                )

            elif cell == "G":
                ax.text(
                    col, row, "G",
                    ha="center",
                    va="center",
                    fontsize=16,
                    fontweight="bold",
                    color="red"
                )

            elif cell == 5:
                ax.text(
                    col, row, "5",
                    ha="center",
                    va="center",
                    fontsize=16,
                    fontweight="bold",
                    color="black"
                )

    ax.set_xticks(np.arange(-0.5, maze.cols, 1))
    ax.set_yticks(np.arange(-0.5, maze.rows, 1))

    ax.set_xticklabels([])
    ax.set_yticklabels([])

    ax.grid(True, color="gray", linewidth=1.5)

    legend_items = [
        Patch(facecolor="white", edgecolor="black", label="Free Cell"),
        Patch(facecolor="#333333", label="Wall"),
        Patch(facecolor="#FFB347", label="High Cost Cell"),
        Patch(facecolor="blue", label="Robot Path")
    ]

    ax.legend(handles=legend_items, loc="upper left",
              bbox_to_anchor=(1, 1))

    ax.set_title(title, fontsize=18, fontweight="bold")

    plt.tight_layout()
    plt.show()