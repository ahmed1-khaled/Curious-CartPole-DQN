"""Greedy evaluation helpers; evaluation never explores."""

from __future__ import annotations

import numpy as np
import gymnasium as gym
import torch.nn as nn


def evaluate_rewards(
    env: gym.Env,
    q_network: nn.Module,
    episodes: int = 10,
    seed: int = 1000,
) -> list[float]:
    """Evaluate a policy for fixed episode seeds and return its episode scores."""
    if episodes < 1:
        raise ValueError("episodes must be at least 1")

    total_rewards: list[float] = []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        episode_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            action = q_network.act(state, epsilon=0.0)  # type: ignore[attr-defined]
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)

        total_rewards.append(episode_reward)

    return total_rewards


def validate_agent(
    env: gym.Env,
    q_network: nn.Module,
    episodes: int = 10,
    seed: int = 1000,
) -> float:
    """Return the mean greedy reward over a validation set."""
    return float(np.mean(evaluate_rewards(env, q_network, episodes, seed)))
