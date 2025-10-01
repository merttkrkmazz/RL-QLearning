"""
    Name: Mert
    Surname: Korkmaz
    Student ID: S034587
"""

from Environment import Environment
from rl_agents.RLAgent import RLAgent
import numpy as np
import matplotlib.pyplot as plt

class QLearningAgent(RLAgent):
    epsilon: float          #: Current epsilon value for epsilon-greedy
    epsilon_decay: float    #: Decay ratio for epsilon
    epsilon_min: float      #: Minimum epsilon value
    alpha: float            #: Alpha value for soft-update
    max_episode: int        #: Maximum iteration
    Q: np.ndarray           #: Q-Table as Numpy Array

    def __init__(self, env: Environment, seed: int, discount_rate: float, epsilon: float, epsilon_decay: float,
                 epsilon_min: float, alpha: float, max_episode: int):
        """
            Initiate the Agent with hyperparameters.

            :param env: The Environment where the Agent plays.
            :param seed: Seed for random
            :param discount_rate: Discount rate of cumulative rewards. Must be between 0.0 and 1.0
            :param epsilon: Initial epsilon value for e-greedy
            :param epsilon_decay: epsilon = epsilon * epsilonDecay after all e-greedy. Less than 1.0
            :param epsilon_min: Minimum epsilon to avoid overestimation. Must be positive or zero
            :param max_episode: Maximum episode for training
            :param alpha: To update Q values softly. 0 < alpha <= 1.0
        """
        super().__init__(env, discount_rate, seed)

        assert epsilon >= 0.0, "epsilon must be >= 0"
        self.epsilon = epsilon

        assert 0.0 <= epsilon_decay <= 1.0, "epsilonDecay must be in range [0.0, 1.0]"
        self.epsilon_decay = epsilon_decay

        assert epsilon_min >= 0.0, "epsilonMin must be >= 0"
        self.epsilon_min = epsilon_min

        assert 0.0 < alpha <= 1.0, "alpha must be in range (0.0, 1.0]"
        self.alpha = alpha

        assert max_episode > 0, "Maximum episode must be > 0"
        self.max_episode = max_episode

        # You can make change on Q-Table, this is an example
        self.Q = np.zeros((self.state_size, self.action_size), dtype=np.float32)

        # Tracks rewards and TD errors for graphing
        self.rewards = []
        self.td_errors = []

    def train(self, **kwargs):

        for episode in range(self.max_episode):
            state = self.env.reset()
            done = False
            total_reward = 0
            max_td_error = 0

            while not done:
                action = self.act(state, is_training=True)

                result = self.env.move(action)
                next_state = result[0]
                reward = result[1]
                done = result[2]

                best_next_action = np.argmax(self.Q[next_state])
                td_error = reward + self.discount_rate * self.Q[next_state, best_next_action] - self.Q[state, action]

                self.Q[state, action] += self.alpha * td_error

                max_td_error = max(max_td_error, abs(td_error))

                total_reward += reward

                state = next_state

            self.rewards.append(total_reward)
            self.td_errors.append(max_td_error)

            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # self.generate_graphs()

    def act(self, state: int, is_training: bool) -> int:

        if is_training and self.rnd.random() < self.epsilon:
            return self.rnd.randint(0, self.action_size - 1)
        else:
            return np.argmax(self.Q[state])

    # def generate_graphs(self):
    #
    #     # Total Reward Change Over Episodes
    #     plt.figure(figsize=(10, 6))
    #     plt.plot(range(len(self.rewards)), self.rewards, label='Total Reward', color='blue')
    #     plt.xlabel('Episodes')
    #     plt.ylabel('Total Reward')
    #     plt.title('Total Reward Change Over Episodes')
    #     plt.legend()
    #     plt.grid()
    #     plt.show()
    #
    #     # Maximum TD Error Per Episode
    #     plt.figure(figsize=(10, 6))
    #     plt.plot(range(len(self.td_errors)), self.td_errors, label='Max TD Error', color='red')
    #     plt.xlabel('Episodes')
    #     plt.ylabel('Maximum TD Error')
    #     plt.title('Maximum TD Error Over Episodes')
    #     plt.legend()
    #     plt.grid()
    #     plt.show()
    #
    #     # Maximum Q-Values Heatmap with Actions
    #     grid_size = int(np.sqrt(self.state_size))
    #     max_q_values = np.max(self.Q, axis=1).reshape((grid_size, grid_size))
    #     optimal_actions = np.argmax(self.Q, axis=1).reshape((grid_size, grid_size))
    #
    #     plt.figure(figsize=(8, 8))
    #     plt.imshow(max_q_values, cmap='coolwarm', interpolation='nearest')
    #     plt.colorbar(label='Max Q-Value')
    #     plt.title('Max Q-Value Heatmap with Optimal Actions')
    #
    #     for i in range(grid_size):
    #         for j in range(grid_size):
    #             action = optimal_actions[i, j]
    #             if action == 0:
    #                 plt.arrow(j, i, 0, -0.4, color='black', head_width=0.1, head_length=0.1)
    #             elif action == 1:
    #                 plt.arrow(j, i, -0.4, 0, color='black', head_width=0.1, head_length=0.1)
    #             elif action == 2:
    #                 plt.arrow(j, i, 0, 0.4, color='black', head_width=0.1, head_length=0.1)
    #             elif action == 3:
    #                 plt.arrow(j, i, 0.4, 0, color='black', head_width=0.1, head_length=0.1)
    #
    #     plt.show()