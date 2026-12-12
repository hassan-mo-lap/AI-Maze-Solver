import heapq


def heuristic(position, goal):
    row1, col1 = position
    row2, col2 = goal

    return abs(row1 - row2) + abs(col1 - col2)


def astar(maze):
    priority_queue = [
        (heuristic(maze.start, maze.goal), 0, [maze.start])
    ]

    visited = {}

    while priority_queue:
        f_cost, g_cost, path = heapq.heappop(priority_queue)

        current = path[-1]

        if current == maze.goal:
            return path, g_cost

        if current in visited and visited[current] <= g_cost:
            continue

        visited[current] = g_cost

        for neighbor in maze.get_neighbors(current):
            new_g = g_cost + maze.get_cost(neighbor)
            new_f = new_g + heuristic(neighbor, maze.goal)

            new_path = path + [neighbor]

            heapq.heappush(
                priority_queue,
                (new_f, new_g, new_path)
            )

    return None, float('inf')