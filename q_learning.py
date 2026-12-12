import random


class QLearning:

    def __init__(self, maze):

        self.maze = maze

        self.actions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        self.q_table = {}

        self.learning_rate = 0.1
        self.discount_factor = 0.9

        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

        self.goal_reward = 100
        self.step_penalty = -1
        self.wall_penalty = -10
        self.revisit_penalty = -3

        self.max_steps = maze.rows * maze.cols * 4

    # ======================================
    # GET Q VALUE
    # ======================================

    def get_q_value(self, state, action):

        if state not in self.q_table:

            self.q_table[state] = [
                0.0,
                0.0,
                0.0,
                0.0
            ]

        return self.q_table[state][action]

    # ======================================
    # GET NEXT STATE
    # ======================================

    def get_next_state(self, state, action):

        row, col = state

        dr, dc = self.actions[action]

        return (
            row + dr,
            col + dc
        )

    # ======================================
    # GET VALID ACTIONS
    # ======================================

    def get_valid_actions(self, state):

        valid_actions = []

        for action in range(len(self.actions)):

            next_state = self.get_next_state(
                state,
                action
            )

            if self.maze.is_valid(next_state):

                valid_actions.append(action)

        return valid_actions

    # ======================================
    # CHOOSE ACTION
    # ======================================

    def choose_action(self, state):

        valid_actions = self.get_valid_actions(state)

        if not valid_actions:

            return None

        # Exploration

        if random.random() < self.epsilon:

            return random.choice(valid_actions)

        # Exploitation

        q_values = [
            self.get_q_value(state, action)
            for action in valid_actions
        ]

        max_value = max(q_values)

        best_actions = [
            action
            for action in valid_actions
            if self.get_q_value(state, action) == max_value
        ]

        return random.choice(best_actions)

    # ======================================
    # GET REWARD
    # ======================================

    def get_reward(self, next_state, visited=None):

        if not self.maze.is_valid(next_state):

            return self.wall_penalty

        if next_state == self.maze.goal:

            return self.goal_reward

        reward = -self.maze.get_cost(next_state)

        if visited and next_state in visited:

            reward += self.revisit_penalty

        return reward

    # ======================================
    # TRAIN Q-LEARNING
    # ======================================

    def train(self, episodes=1000, max_steps=None):

        if max_steps is None:

            max_steps = self.max_steps

        for episode in range(episodes):

            state = self.maze.start

            visited = {state}

            for step in range(max_steps):

                action = self.choose_action(state)

                if action is None:

                    break

                next_state = self.get_next_state(
                    state,
                    action
                )

                reward = self.get_reward(
                    next_state,
                    visited
                )

                old_value = self.get_q_value(
                    state,
                    action
                )

                # Calculate future value

                if next_state == self.maze.goal:

                    future_value = 0

                else:

                    valid_next_actions = self.get_valid_actions(
                        next_state
                    )

                    if valid_next_actions:

                        future_value = max(
                            self.get_q_value(
                                next_state,
                                a
                            )
                            for a in valid_next_actions
                        )

                    else:

                        future_value = 0

                # Q-Learning Update

                new_value = old_value + self.learning_rate * (
                    reward
                    + self.discount_factor * future_value
                    - old_value
                )

                self.q_table[state][action] = new_value

                if next_state == self.maze.goal:

                    break

                state = next_state

                visited.add(state)

            # Epsilon Decay

            self.epsilon = max(
                self.epsilon_min,
                self.epsilon * self.epsilon_decay
            )

        return self.q_table

    # ======================================
    # GET LEARNED PATH
    # ======================================

    def get_learned_path(self, max_steps=None):

        if max_steps is None:

            max_steps = self.max_steps

        state = self.maze.start

        path = [state]

        visited = {state}

        for step in range(max_steps):

            valid_actions = self.get_valid_actions(state)

            # Avoid revisiting previous states

            available_actions = []

            for action in valid_actions:

                next_state = self.get_next_state(
                    state,
                    action
                )

                if next_state not in visited:

                    available_actions.append(action)

            if not available_actions:

                return None

            # Select the action with highest Q-value

            q_values = [
                self.get_q_value(state, action)
                for action in available_actions
            ]

            max_value = max(q_values)

            best_actions = [
                action
                for action in available_actions
                if self.get_q_value(state, action) == max_value
            ]

            action = random.choice(best_actions)

            next_state = self.get_next_state(
                state,
                action
            )

            path.append(next_state)

            if next_state == self.maze.goal:

                return path

            visited.add(next_state)

            state = next_state

        return None