from algorithms.bfs import bfs
from algorithms.dfs import dfs
from algorithms.ucs import ucs
from algorithms.astar import astar

from environment.maze import Maze
from learning.q_learning import QLearning

from visualization.display import draw_maze
from visualization.performance import measure_algorithm, plot_comparison


maze = Maze()

print("AI Maze Solver")
print("----------------")

maze.display()

print("\nStart:", maze.start)
print("Goal:", maze.goal)


results = {}


def get_path(result):
    if isinstance(result, tuple):
        return result[0]

    return result


def calculate_cost(path):
    if not path:
        return 0

    return sum(
        maze.get_cost(position)
        for position in path[1:]
    )


algorithms = {
    "BFS": bfs,
    "DFS": dfs,
    "UCS": ucs,
    "A*": astar
}


for name, algorithm in algorithms.items():

    result, execution_time, explored_nodes = measure_algorithm(
        algorithm, maze
    )

    path = get_path(result)

    if path:
        moves = len(path) - 1
        cost = calculate_cost(path)

        results[name] = {
            "Moves": moves,
            "Cost": cost,
            "Time": execution_time,
            "Explored": explored_nodes
        }

        print(f"\n{name} Result:")
        print("Path:", path)
        print("Number of moves:", moves)
        print("Total Cost:", cost)
        print("Execution Time:", round(execution_time, 4), "ms")
        print("Explored Nodes:", explored_nodes)

        draw_maze(maze, path, f"{name} Path")

    else:
        print(f"\n{name}: No path found!")


print("\nQ-Learning Training:")

agent = QLearning(maze)

result, execution_time, explored_nodes = measure_algorithm(
    lambda m: (
        agent.train(episodes=1000),
        agent.get_learned_path()
    )[1],
    maze
)

learned_path = result

if learned_path:

    moves = len(learned_path) - 1
    cost = calculate_cost(learned_path)

    results["Q-Learning"] = {
        "Moves": moves,
        "Cost": cost,
        "Time": execution_time,
        "Explored": len(agent.q_table)
    }

    print("\nQ-Learning Result:")
    print("Learned Path:", learned_path)
    print("Number of moves:", moves)
    print("Total Cost:", cost)
    print("Training Time:", round(execution_time, 4), "ms")
    print("Learned States:", len(agent.q_table))

    draw_maze(maze, learned_path, "Q-Learning Path")

else:
    print("The agent has not learned a successful path yet.")


print("\n========== PERFORMANCE COMPARISON ==========")

print(
    f"{'Algorithm':<15}"
    f"{'Moves':<10}"
    f"{'Cost':<10}"
    f"{'Time (ms)':<15}"
    f"{'Explored':<10}"
)

print("-" * 60)

for name, data in results.items():

    print(
        f"{name:<15}"
        f"{data['Moves']:<10}"
        f"{data['Cost']:<10}"
        f"{data['Time']:<15.4f}"
        f"{data['Explored']:<10}"
    )


print("\nGenerating Performance Charts...")

plot_comparison(results)

print("\nPerformance Comparison Completed!")