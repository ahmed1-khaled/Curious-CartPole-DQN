"""Circular experience replay buffer used by DQN."""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """Store transitions and sample uniformly without replacement."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity = int(capacity)
        self.buffer: list[tuple[np.ndarray, int, float, np.ndarray, bool] | None] = []
        self.position = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Insert a transition; overwrite the oldest item when full."""
        transition = (
            np.asarray(state, dtype=np.float32).copy(),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32).copy(),
            bool(done),
        )
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (states, actions, rewards, next_states, dones) arrays."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if batch_size > len(self.buffer):
            raise ValueError(
                f"Cannot sample {batch_size} transitions from {len(self.buffer)} stored items"
            )

        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[index] for index in indices]
        # Stored entries are guaranteed non-None by push().
        states, actions, rewards, next_states, dones = zip(*batch)  # type: ignore[arg-type]
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)
