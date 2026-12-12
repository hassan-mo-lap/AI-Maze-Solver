import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
import random

from matplotlib.colors import ListedColormap

from environment.maze import Maze

from algorithms.bfs import bfs
from algorithms.dfs import dfs
from algorithms.ucs import ucs
from algorithms.astar import astar

from learning.q_learning import QLearning


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Maze Solver",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f6f8fc;
}

h1 {
    color: #1f3b73;
}

h2 {
    color: #244b8a;
}

.stButton>button {
    width: 100%;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# RANDOM MAZE GENERATOR
# ==========================================

def generate_random_maze(difficulty):

    settings = {
        "Easy": (6, 0.15),
        "Medium": (10, 0.25),
        "Hard": (15, 0.35)
    }

    rows, wall_probability = settings[difficulty]
    cols = rows

    for attempt in range(300):

        grid = []

        for row in range(rows):

            current_row = []

            for col in range(cols):

                if random.random() < wall_probability:
                    current_row.append(1)
                else:
                    current_row.append(0)

            grid.append(current_row)

        grid[0][0] = "S"
        grid[rows - 1][cols - 1] = "G"

        new_maze = Maze()

        new_maze.grid = grid
        new_maze.start = (0, 0)
        new_maze.goal = (rows - 1, cols - 1)
        new_maze.rows = rows
        new_maze.cols = cols

        path = bfs(new_maze)

        if path:

            path_cells = set(path)

            free_cells = [
                (r, c)
                for r in range(rows)
                for c in range(cols)
                if grid[r][c] == 0
                and (r, c) not in path_cells
            ]

            number_of_special_cells = min(2, len(free_cells))

            if number_of_special_cells > 0:

                special_cells = random.sample(
                    free_cells,
                    number_of_special_cells
                )

                for row, col in special_cells:
                    grid[row][col] = 5

            return new_maze

    # Fallback maze if generation fails

    grid = [
        [0 for _ in range(cols)]
        for _ in range(rows)
    ]

    grid[0][0] = "S"
    grid[rows - 1][cols - 1] = "G"

    new_maze = Maze()

    new_maze.grid = grid
    new_maze.start = (0, 0)
    new_maze.goal = (rows - 1, cols - 1)
    new_maze.rows = rows
    new_maze.cols = cols

    return new_maze


# ==========================================
# COPY MAZE
# ==========================================

def copy_maze(original):

    new_maze = Maze()

    new_maze.grid = [
        row.copy()
        for row in original.grid
    ]

    new_maze.start = original.start
    new_maze.goal = original.goal
    new_maze.rows = original.rows
    new_maze.cols = original.cols

    return new_maze


# ==========================================
# CALCULATE PATH COST
# ==========================================

def calculate_cost(path, current_maze):

    if not path:
        return 0

    total_cost = 0

    for position in path[1:]:

        total_cost += current_maze.get_cost(position)

    return total_cost


# ==========================================
# DRAW MAZE
# ==========================================

def draw_maze(current_maze, path=None):

    rows = current_maze.rows
    cols = current_maze.cols

    grid = np.zeros((rows, cols))

    for r in range(rows):

        for c in range(cols):

            cell = current_maze.grid[r][c]

            if cell == 1:
                grid[r][c] = 1

            elif cell == 5:
                grid[r][c] = 2

    fig, ax = plt.subplots(
        figsize=(
            max(7, cols * 0.65),
            max(6, rows * 0.55)
        )
    )

    cmap = ListedColormap([
        "white",
        "black",
        "orange"
    ])

    ax.imshow(
        grid,
        cmap=cmap,
        vmin=0,
        vmax=2
    )

    # Draw grid lines

    ax.set_xticks(np.arange(-0.5, cols, 1))
    ax.set_yticks(np.arange(-0.5, rows, 1))

    ax.grid(
        color="gray",
        linewidth=1
    )

    ax.set_xticklabels([])
    ax.set_yticklabels([])

    # Draw start and goal

    start_row, start_col = current_maze.start
    goal_row, goal_col = current_maze.goal

    ax.text(
        start_col,
        start_row,
        "S",
        ha="center",
        va="center",
        color="green",
        fontsize=max(9, 18 - rows // 2),
        fontweight="bold"
    )

    ax.text(
        goal_col,
        goal_row,
        "G",
        ha="center",
        va="center",
        color="red",
        fontsize=max(9, 18 - rows // 2),
        fontweight="bold"
    )

    # Draw expensive cells

    for r in range(rows):

        for c in range(cols):

            if current_maze.grid[r][c] == 5:

                ax.text(
                    c,
                    r,
                    "5",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=max(8, 15 - rows // 2),
                    fontweight="bold"
                )

    # Draw path

    if path:

        path_rows = [position[0] for position in path]
        path_cols = [position[1] for position in path]

        ax.plot(
            path_cols,
            path_rows,
            color="blue",
            linewidth=3,
            marker="o",
            markersize=4
        )

        # Draw robot at last position

        robot_row, robot_col = path[-1]

        ax.scatter(
            robot_col,
            robot_row,
            color="red",
            s=150,
            marker="o",
            edgecolors="black",
            zorder=5
        )

    ax.set_title(
        "AI Maze Solver",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    return fig


# ==========================================
# RUN ALGORITHM
# ==========================================

def run_algorithm(name, current_maze):

    if name == "BFS":

        return bfs(current_maze)

    elif name == "DFS":

        return dfs(current_maze)

    elif name == "UCS":

        result = ucs(current_maze)

        if result:
            return result[0]

        return None

    elif name == "A*":

        result = astar(current_maze)

        if result:
            return result[0]

        return None

    elif name == "Q-Learning":

        agent = QLearning(current_maze)

        episodes = max(
            1000,
            current_maze.rows * current_maze.cols * 30
        )

        agent.train(
            episodes=episodes
        )

        return agent.get_learned_path()

    return None


# ==========================================
# SESSION STATE
# ==========================================

if "maze" not in st.session_state:

    st.session_state.maze = Maze()


if "simulation_path" not in st.session_state:

    st.session_state.simulation_path = None


# ==========================================
# HEADER
# ==========================================

st.title("🤖 AI Maze Solver")

st.markdown("""
### Intelligent Robot Navigation Using AI Search Algorithms

This project demonstrates how different Artificial Intelligence
algorithms can help a robot find its way through a maze.
""")

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Control Panel")

st.sidebar.subheader("Maze Settings")

difficulty = st.sidebar.selectbox(
    "Difficulty Level",
    ["Easy", "Medium", "Hard"]
)

if st.sidebar.button("Generate New Maze"):

    st.session_state.maze = generate_random_maze(difficulty)

    st.session_state.simulation_path = None

    st.rerun()


st.sidebar.divider()

st.sidebar.subheader("Algorithm Settings")

selected_algorithm = st.sidebar.selectbox(
    "Select Algorithm",
    [
        "BFS",
        "DFS",
        "UCS",
        "A*",
        "Q-Learning"
    ]
)

animation_speed = st.sidebar.slider(
    "Animation Speed",
    min_value=0.05,
    max_value=1.0,
    value=0.3,
    step=0.05
)


# ==========================================
# MAZE SIMULATION
# ==========================================

st.header("🎮 Maze Simulation")

current_maze = st.session_state.maze

st.write(
    f"Current Maze Size: {current_maze.rows} × {current_maze.cols}"
)

st.write(
    "Orange cells represent expensive cells with cost 5."
)

maze_placeholder = st.empty()

maze_placeholder.pyplot(
    draw_maze(current_maze)
)

if st.button("▶️ Run Simulation"):

    start_time = time.perf_counter()

    path = run_algorithm(
        selected_algorithm,
        current_maze
    )

    end_time = time.perf_counter()

    execution_time = (end_time - start_time) * 1000

    st.session_state.simulation_path = path

    if path:

        moves = len(path) - 1

        total_cost = calculate_cost(
            path,
            current_maze
        )

        st.success("Goal Reached Successfully!")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Algorithm",
            selected_algorithm
        )

        col2.metric(
            "Moves",
            moves
        )

        col3.metric(
            "Total Cost",
            total_cost
        )

        col4.metric(
            "Execution Time",
            f"{execution_time:.2f} ms"
        )

        st.subheader("🤖 Robot Animation")

        progress_bar = st.progress(0)

        for i in range(len(path)):

            current_path = path[:i + 1]

            fig = draw_maze(
                current_maze,
                current_path
            )

            maze_placeholder.pyplot(fig)

            plt.close(fig)

            progress_bar.progress(
                (i + 1) / len(path)
            )

            time.sleep(animation_speed)

        st.balloons()

        st.success("Robot reached the goal!")

    else:

        st.error(
            "No path found! Try another algorithm or generate a new maze."
        )


# ==========================================
# PERFORMANCE COMPARISON
# ==========================================

st.divider()

st.header("📊 Performance Comparison")

st.write("""
Compare the performance of all five algorithms
using the same maze.
""")

if st.button("Compare All Algorithms"):

    algorithms = [
        "BFS",
        "DFS",
        "UCS",
        "A*",
        "Q-Learning"
    ]

    results = []

    progress = st.progress(0)

    for index, algorithm_name in enumerate(algorithms):

        test_maze = copy_maze(current_maze)

        start_time = time.perf_counter()

        path = run_algorithm(
            algorithm_name,
            test_maze
        )

        end_time = time.perf_counter()

        execution_time = (
            end_time - start_time
        ) * 1000

        if path:

            moves = len(path) - 1

            cost = calculate_cost(
                path,
                test_maze
            )

        else:

            moves = None
            cost = None

        results.append({
            "Algorithm": algorithm_name,
            "Moves": moves,
            "Cost": cost,
            "Time (ms)": round(execution_time, 2)
        })

        progress.progress(
            (index + 1) / len(algorithms)
        )

    df = pd.DataFrame(results)

    st.subheader("Comparison Results")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Q-Learning execution time includes its training process. "
        "Other algorithms measure a single search run. "
        "Therefore, execution times are not directly equivalent."
    )

    # Moves Chart

    st.subheader("Moves Comparison")

    moves_df = df.dropna(subset=["Moves"])

    if not moves_df.empty:

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.bar(
            moves_df["Algorithm"],
            moves_df["Moves"]
        )

        ax.set_ylabel("Number of Moves")
        ax.set_title("Moves Comparison")

        st.pyplot(fig)

        plt.close(fig)

    # Cost Chart

    st.subheader("Cost Comparison")

    cost_df = df.dropna(subset=["Cost"])

    if not cost_df.empty:

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.bar(
            cost_df["Algorithm"],
            cost_df["Cost"]
        )

        ax.set_ylabel("Total Cost")
        ax.set_title("Cost Comparison")

        st.pyplot(fig)

        plt.close(fig)

    # Execution Time Chart

    st.subheader("Execution Time Comparison")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        df["Algorithm"],
        df["Time (ms)"]
    )

    ax.set_ylabel("Time (ms)")
    ax.set_title("Execution Time Comparison")

    st.pyplot(fig)

    plt.close(fig)


# ==========================================
# PROJECT INFORMATION
# ==========================================

st.divider()

st.header("📚 Project Information")

tab1, tab2, tab3 = st.tabs([
    "Project Overview",
    "Algorithms",
    "Challenges & Solutions"
])


# ==========================================
# TAB 1: PROJECT OVERVIEW
# ==========================================

with tab1:

    st.subheader("Project Overview")

    st.write("""
    AI Maze Solver is an Artificial Intelligence project
    that simulates a robot navigating through a maze.

    The robot starts from a specific position and tries
    to reach the goal while avoiding obstacles.

    The project uses different search algorithms to
    compare their performance and efficiency.
    """)

    st.subheader("Project Objectives")

    st.markdown("""
    - Implement different AI search algorithms.
    - Find paths from the start to the goal.
    - Compare algorithm performance.
    - Calculate path cost and execution time.
    - Visualize robot movement through animation.
    - Demonstrate Reinforcement Learning using Q-Learning.
    """)

    st.subheader("Maze Elements")

    st.markdown("""
    - **S:** Starting point.
    - **G:** Goal point.
    - **Black:** Walls and obstacles.
    - **Orange:** Expensive cells with cost 5.
    - **White:** Normal cells with cost 1.
    - **Blue Line:** Robot's path.
    - **Red Circle:** Robot position.
    """)


# ==========================================
# TAB 2: ALGORITHMS
# ==========================================

with tab2:

    st.subheader("Implemented Algorithms")

    st.markdown("""
    **1. Breadth-First Search (BFS)**

    Explores the maze level by level and finds
    a path with the minimum number of moves
    in an unweighted maze.

    **2. Depth-First Search (DFS)**

    Explores one direction as far as possible
    before backtracking.

    **3. Uniform Cost Search (UCS)**

    Expands the path with the lowest accumulated cost.

    **4. A* Search**

    Combines the actual path cost with a heuristic
    to guide the search toward the goal.

    **5. Q-Learning**

    A Reinforcement Learning algorithm that learns
    which actions are better through rewards and penalties.
    """)


# ==========================================
# TAB 3: CHALLENGES AND SOLUTIONS
# ==========================================

with tab3:

    st.subheader("Challenges & Proposed Solutions")

    st.markdown("""
    **Challenge 1: Finding a valid path**

    Random walls can block the way to the goal.

    **Solution:**
    Use BFS to check whether the generated maze
    contains a valid path.

    **Challenge 2: Different path costs**

    Some cells have higher costs than normal cells.

    **Solution:**
    Use UCS and A* to find lower-cost paths.

    **Challenge 3: Comparing algorithms**

    Each algorithm works differently.

    **Solution:**
    Compare the number of moves, total cost,
    and execution time.

    **Challenge 4: Learning in larger mazes**

    Q-Learning needs more training in larger environments.

    **Solution:**
    Increase the number of training episodes
    according to maze size.
    """)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">

    AI Maze Solver Project

    Artificial Intelligence Search Algorithms

    </div>
    """,
    unsafe_allow_html=True
)