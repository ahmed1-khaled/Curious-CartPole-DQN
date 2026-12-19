"""Q-network architectures and epsilon-greedy action selection."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class DQN(nn.Module):
    """Baseline MLP: state -> hidden -> hidden -> action values."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        if state_dim < 1 or action_dim < 1 or hidden_dim < 1:
            raise ValueError("Network dimensions must be positive")
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return one Q-value per available action."""
        return self.network(state)

    def act(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """Choose a random action with probability epsilon; otherwise be greedy."""
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")
        action_count = self.network[-1].out_features
        if epsilon > 0.0 and np.random.random() < epsilon:
            return int(np.random.randint(action_count))

        with torch.no_grad():
            state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            q_values = self.forward(state_tensor)
            return int(q_values.argmax(dim=1).item())


class DeepDQN(DQN):
    """Deeper comparison model: 4 -> 256 -> 128 -> 64 -> actions."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        # hidden_dim is accepted to keep the trainer's model factory uniform.
        super().__init__(state_dim, action_dim, hidden_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )


class WideDQN(DQN):
    """Wider comparison model: 4 -> 512 -> actions."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        # hidden_dim is accepted to keep the trainer's model factory uniform.
        super().__init__(state_dim, action_dim, hidden_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
        )


ARCHITECTURES = {
    "Shallow": DQN,
    "Deep": DeepDQN,
    "Wide": WideDQN,
}
