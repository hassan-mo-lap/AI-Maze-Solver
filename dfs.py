def dfs(maze):
    stack = [[maze.start]]
    visited = {maze.start}

    while stack:
        path = stack.pop()
        current = path[-1]

        if current == maze.goal:
            return path

        for neighbor in maze.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                new_path = path + [neighbor]
                stack.append(new_path)

    return None