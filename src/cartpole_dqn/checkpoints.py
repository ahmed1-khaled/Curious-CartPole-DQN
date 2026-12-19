"""Save and load model weights with the configuration needed to rebuild a network."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch

from .networks import ARCHITECTURES, DQN


def save_model(
    q_network: DQN,
    training_rewards: Iterable[float],
    validation_rewards: Iterable[tuple[int, float]],
    path: str | Path = "models/cartpole_dqn.pth",
    *,
    state_dim: int = 4,
    action_dim: int = 2,
    hidden_dim: int = 128,
    architecture: str = "Shallow",
) -> None:
    """Write a self-describing PyTorch checkpoint."""
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {architecture}")

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": q_network.state_dict(),
            "training_rewards": [float(value) for value in training_rewards],
            "validation_rewards": [
                (int(episode), float(reward)) for episode, reward in validation_rewards
            ],
            "config": {
                "state_dim": int(state_dim),
                "action_dim": int(action_dim),
                "hidden_dim": int(hidden_dim),
                "architecture": architecture,
            },
        },
        checkpoint_path,
    )


def load_model(
    path: str | Path = "models/cartpole_dqn.pth",
) -> tuple[DQN, list[float], list[tuple[int, float]]]:
    """Rebuild a model from checkpoint metadata, load its weights, and set eval mode."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    architecture = config["architecture"]
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Checkpoint uses unsupported architecture: {architecture}")

    model_class = ARCHITECTURES[architecture]
    model = model_class(
        config["state_dim"], config["action_dim"], config["hidden_dim"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    training_rewards = [float(value) for value in checkpoint["training_rewards"]]
    validation_rewards = [
        (int(episode), float(reward))
        for episode, reward in checkpoint["validation_rewards"]
    ]
    return model, training_rewards, validation_rewards
