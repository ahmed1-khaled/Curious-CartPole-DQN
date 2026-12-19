"""DQN optimisation and episode-level training loop."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim

from .evaluation import validate_agent
from .networks import DQN
from .replay_buffer import ReplayBuffer


ValidationCallback = Callable[[int, float, DQN, list[float], list[tuple[int, float]]], None]
EpisodeCallback = Callable[[int, float, float, float], None]


def train_batch(
    q_network: DQN,
    target_network: DQN,
    optimizer: optim.Optimizer,
    replay_buffer: ReplayBuffer,
    batch_size: int,
    gamma: float,
) -> float:
    """Apply one gradient update using a sampled batch and a target network."""
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
    states_t = torch.as_tensor(states, dtype=torch.float32)
    actions_t = torch.as_tensor(actions, dtype=torch.long).unsqueeze(1)
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32).unsqueeze(1)
    next_states_t = torch.as_tensor(next_states, dtype=torch.float32)
    dones_t = torch.as_tensor(dones, dtype=torch.float32).unsqueeze(1)

    current_q = q_network(states_t).gather(1, actions_t)
    with torch.no_grad():
        next_q = target_network(next_states_t).max(dim=1, keepdim=True).values
        target_q = rewards_t + gamma * next_q * (1.0 - dones_t)

    loss = nn.MSELoss()(current_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=1.0)
    optimizer.step()
    return float(loss.item())


def train_dqn(
    env: gym.Env,
    *,
    eval_env: gym.Env,
    episodes: int = 500,
    hidden_dim: int = 128,
    lr: float = 1e-3,
    buffer_capacity: int = 10_000,
    batch_size: int = 64,
    gamma: float = 0.99,
    target_update_freq: int = 10,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.01,
    epsilon_decay: float = 200.0,
    validation_interval: int = 50,
    model_class: type[DQN] = DQN,
    seed: int = 42,
    on_validation: ValidationCallback | None = None,
    on_episode: EpisodeCallback | None = None,
    verbose: bool = True,
) -> tuple[DQN, list[float], list[tuple[int, float]], list[float]]:
    """Train DQN and return (model, train rewards, validation rewards, episode losses).

    The provided eval_env is separate from env so validation resets do not interfere
    with the training episode stream. Validation uses fixed seeds starting at 1000.
    """
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if not 0 <= epsilon_end <= epsilon_start <= 1:
        raise ValueError("epsilon must satisfy 0 <= epsilon_end <= epsilon_start <= 1")
    if epsilon_decay <= 0 or validation_interval < 1 or target_update_freq < 1:
        raise ValueError("decay and update intervals must be positive")

    np.random.seed(seed)
    torch.manual_seed(seed)
    state_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n)

    q_network = model_class(state_dim, action_dim, hidden_dim)
    target_network = model_class(state_dim, action_dim, hidden_dim)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_capacity)

    training_rewards: list[float] = []
    validation_rewards: list[tuple[int, float]] = []
    losses: list[float] = []

    for episode in range(episodes):
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * math.exp(
            -episode / epsilon_decay
        )
        state, _ = env.reset(seed=seed + episode)
        episode_reward = 0.0
        terminated = truncated = False
        episode_losses: list[float] = []

        while not (terminated or truncated):
            action = q_network.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            replay_buffer.push(
                state, action, reward, next_state, terminated or truncated
            )
            state = next_state
            episode_reward += float(reward)

            if len(replay_buffer) >= batch_size:
                batch_loss = train_batch(
                    q_network, target_network, optimizer,
                    replay_buffer, batch_size, gamma
                )
                episode_losses.append(batch_loss)

        # Synchronise the target network at a fixed episode interval.
        if episode % target_update_freq == 0:
            target_network.load_state_dict(q_network.state_dict())

        mean_loss = float(np.mean(episode_losses)) if episode_losses else float("nan")
        training_rewards.append(episode_reward)
        losses.append(mean_loss)

        if on_episode is not None:
            on_episode(episode, episode_reward, mean_loss, epsilon)

        if episode % validation_interval == 0 or episode == episodes - 1:
            val_reward = validate_agent(eval_env, q_network, episodes=5, seed=1000)
            validation_rewards.append((episode, val_reward))
            if on_validation is not None:
                on_validation(
                    episode, val_reward, q_network,
                    training_rewards, validation_rewards
                )
            if verbose:
                print(
                    f"Episode {episode}: Train={episode_reward:.1f}, "
                    f"Val={val_reward:.1f}, Epsilon={epsilon:.3f}"
                )

    return q_network, training_rewards, validation_rewards, losses
