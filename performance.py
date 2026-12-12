import time


def measure_algorithm(algorithm, maze):

    explored_nodes = 0

    original_get_neighbors = maze.get_neighbors

    def counted_get_neighbors(position):
        nonlocal explored_nodes

        explored_nodes += 1

        return original_get_neighbors(position)

    maze.get_neighbors = counted_get_neighbors

    start_time = time.perf_counter()

    result = algorithm(maze)

    end_time = time.perf_counter()

    maze.get_neighbors = original_get_neighbors

    execution_time = (end_time - start_time) * 1000

    return result, execution_time, explored_nodes
import matplotlib.pyplot as plt


def plot_comparison(results):

    names = list(results.keys())

    moves = [results[name]["Moves"] for name in names]
    costs = [results[name]["Cost"] for name in names]
    times = [results[name]["Time"] for name in names]
    explored = [results[name]["Explored"] for name in names]

    metrics = [
        ("Number of Moves", moves),
        ("Total Path Cost", costs),
        ("Execution Time (ms)", times),
        ("Explored Nodes / States", explored)
    ]

    for title, values in metrics:

        plt.figure(figsize=(9, 5))

        bars = plt.bar(names, values)

        plt.title(title, fontsize=16)
        plt.xlabel("Algorithms")
        plt.ylabel(title)

        plt.bar_label(bars, fmt="%.2f", padding=3)

        plt.tight_layout()
        plt.show()