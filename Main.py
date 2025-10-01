"""
    Name: Mert
    Surname: Korkmaz
    Student ID:
"""

import os.path

import rl_agents
from Environment import Environment
import time


GRID_DIR = "grid_worlds/"


if __name__ == "__main__":
    file_name = input("Enter file name: ")

    assert os.path.exists(os.path.join(GRID_DIR, file_name)), "Invalid File"

    env = Environment(os.path.join(GRID_DIR, file_name))

    agent = rl_agents.QLearningAgent(
        env=env,
        seed=42,
        discount_rate=0.99,
        epsilon=1.0,
        epsilon_decay=0.99,
        epsilon_min=0.01,
        alpha=0.1,
        max_episode=200
    )

    actions = ["UP", "LEFT", "DOWN", "RIGHT"]

    print("*" * 50)
    print()

    env.reset()

    start_time = time.time_ns()

    agent.train()

    end_time = time.time_ns()

    path, score = agent.validate()

    print("Actions:", [actions[i] for i in path])
    print("Score:", score)
    print("Elapsed Time (ms):", (end_time - start_time) * 1e-3)

    print("*" * 50)
