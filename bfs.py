from collections import deque


def bfs(maze):
    queue = deque([[maze.start]])
    visited = {maze.start}

    while queue:
        path = queue.popleft()
        current = path[-1]

        if current == maze.goal:
            return path

        for neighbor in maze.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                new_path = path + [neighbor]
                queue.append(new_path)

    return None