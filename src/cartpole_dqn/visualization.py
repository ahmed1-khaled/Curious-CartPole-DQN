"""Training curves, policy heatmaps, and experiment comparison plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .networks import DQN


def plot_training_progress(
    training_rewards: list[float],
    validation_rewards: list[tuple[int, float]],
    losses: list[float],
    output_path: str | Path = "results/figures/learning_curves.png",
) -> Path:
    """Save four complementary views of the baseline training run."""
    if not training_rewards:
        raise ValueError("training_rewards cannot be empty")
    if not validation_rewards:
        raise ValueError("validation_rewards cannot be empty")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(training_rewards, alpha=0.65)
    axes[0, 0].set(title="Training Reward by Episode", xlabel="Episode", ylabel="Reward")

    window = min(20, len(training_rewards))
    moving_avg = np.convolve(
        training_rewards, np.ones(window, dtype=float) / window, mode="valid"
    )
    axes[0, 1].plot(range(window - 1, len(training_rewards)), moving_avg)
    axes[0, 1].set(
        title=f"Moving Average (window={window})",
        xlabel="Episode",
        ylabel="Average reward",
    )

    val_episodes, val_values = zip(*validation_rewards)
    axes[1, 0].plot(val_episodes, val_values, marker="o")
    axes[1, 0].axhline(
        y=195, linestyle="--", label="Assignment reference (195)"
    )
    axes[1, 0].set(
        title="Greedy Validation Performance",
        xlabel="Training episode",
        ylabel="Mean reward",
    )
    axes[1, 0].legend()

    axes[1, 1].plot(losses)
    axes[1, 1].set(title="Mean TD Loss", xlabel="Episode", ylabel="MSE loss")

    fig.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def visualize_policy(
    q_network: DQN,
    output_path: str | Path = "results/figures/policy_heatmap.png",
    grid_size: int = 20,
) -> Path:
    """Plot greedy actions across cart position and pole angle.

    Cart velocity and pole angular velocity are fixed at zero for this 2-D slice
    of the full four-dimensional state space.
    """
    positions = np.linspace(-2.4, 2.4, grid_size)
    angles = np.linspace(-0.2, 0.2, grid_size)
    policy = np.zeros((len(positions), len(angles)), dtype=int)

    q_network.eval()
    with torch.no_grad():
        for i, position in enumerate(positions):
            for j, angle in enumerate(angles):
                state = torch.tensor([[position, 0.0, angle, 0.0]], dtype=torch.float32)
                policy[i, j] = int(q_network(state).argmax(dim=1).item())

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(
        policy.T,
        origin="lower",
        cmap="coolwarm",
        extent=[-2.4, 2.4, -0.2, 0.2],
        aspect="auto",
        vmin=0,
        vmax=1,
    )
    fig.colorbar(image, ax=ax, ticks=[0, 1], label="Action (0 = left, 1 = right)")
    ax.set_xlabel("Cart position")
    ax.set_ylabel("Pole angle (radians)")
    ax.set_title("Greedy Policy Slice (velocities fixed at zero)")
    fig.tight_layout()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def plot_experiment_comparisons(
    hyperparameter_csv: str | Path,
    architecture_csv: str | Path,
    output_dir: str | Path = "results/figures",
) -> list[Path]:
    """Create bar charts from the recorded CSV outputs without retraining."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    hp = pd.read_csv(hyperparameter_csv)
    arch = pd.read_csv(architecture_csv)
    created: list[Path] = []

    if not hp.empty:
        labels = [
            f"lr={row.lr:g}\nh={int(row.hidden_dim)}\nB={int(row.buffer_size)}"
            for row in hp.itertuples()
        ]
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(labels, hp["best_val"])
        ax.set_ylabel("Best validation reward")
        ax.set_title("Hyperparameter Sweep: Best Validation Reward")
        ax.tick_params(axis="x", labelsize=8)
        fig.tight_layout()
        path = output / "hyperparameter_results.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        created.append(path)

    if not arch.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(arch["architecture"], arch["best_val"])
        ax.set_ylabel("Best validation reward")
        ax.set_title("Architecture Comparison: Best Validation Reward")
        fig.tight_layout()
        path = output / "architecture_results.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        created.append(path)

    return created
