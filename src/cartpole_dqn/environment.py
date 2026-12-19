"""Environment construction and random-policy baseline."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


def make_env(render_mode: str | None = None) -> gym.Env:
    """Create a CartPole-v1 environment.

    Args:
        render_mode: None for headless runs, or "human" for a visible window.
    """
    return gym.make("CartPole-v1", render_mode=render_mode)


def describe_environment(env: gym.Env, seed: int = 42) -> dict[str, Any]:
    """Reset once and return the main environment properties."""
    observation, _ = env.reset(seed=seed)
    return {
        "observation_shape": env.observation_space.shape,
        "action_count": env.action_space.n,
        "initial_observation": observation.tolist(),
        "max_episode_steps": env.spec.max_episode_steps,
        "observation_low": env.observation_space.low.tolist(),
        "observation_high": env.observation_space.high.tolist(),
    }


def run_random_agent(
    env: gym.Env,
    episodes: int = 5,
    seed: int = 42,
    verbose: bool = False,
) -> list[float]:
    """Run a uniformly random policy and return the reward for each episode."""
    if episodes < 1:
        raise ValueError("episodes must be at least 1")

    rewards: list[float] = []
    env.action_space.seed(seed)

    for episode in range(episodes):
        _, _ = env.reset(seed=seed + episode)
        episode_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            action = env.action_space.sample()
            _, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)

        rewards.append(episode_reward)
        if verbose:
            print(f"Episode {episode + 1}: reward = {episode_reward:.1f}")

    return rewards
