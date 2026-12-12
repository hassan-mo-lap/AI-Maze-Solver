import heapq


def ucs(maze):
    priority_queue = [(0, [maze.start])]
    visited = {}

    while priority_queue:
        cost, path = heapq.heappop(priority_queue)
        current = path[-1]

        if current == maze.goal:
            return path, cost

        if current in visited and visited[current] <= cost:
            continue

        visited[current] = cost

        for neighbor in maze.get_neighbors(current):
            new_cost = cost + maze.get_cost(neighbor)
            new_path = path + [neighbor]

            heapq.heappush(
                priority_queue,
                (new_cost, new_path)
            )

    return None, float('inf')