class Maze:
    def __init__(self):
        self.grid = [
            ['S', 0, 0, 1, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [0, 0, 5, 0, 0, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 'G']
        ]

        self.start = (0, 0)
        self.goal = (5, 5)

        self.rows = len(self.grid)
        self.cols = len(self.grid[0])

    def is_valid(self, position):
        row, col = position

        if row < 0 or row >= self.rows:
            return False

        if col < 0 or col >= self.cols:
            return False

        if self.grid[row][col] == 1:
            return False

        return True

    def get_neighbors(self, position):
        row, col = position

        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        neighbors = []

        for dr, dc in directions:
            new_position = (row + dr, col + dc)

            if self.is_valid(new_position):
                neighbors.append(new_position)

        return neighbors

    def get_cost(self, position):
        row, col = position
        cell = self.grid[row][col]

        if cell == 5:
            return 5

        return 1

    def display(self):
        for row in self.grid:
            print(" ".join(str(cell) for cell in row))