"""Evaluate a saved checkpoint without training a new policy."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from cartpole_dqn import load_model, make_env
from cartpole_dqn.evaluation import evaluate_rewards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "models" / "cartpole_dqn.pth"),
        help="Path to a saved checkpoint",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2000)
    args = parser.parse_args()

    model, _, _ = load_model(args.checkpoint)
    env = make_env()
    try:
        rewards = evaluate_rewards(env, model, episodes=args.episodes, seed=args.seed)
    finally:
        env.close()

    for index, reward in enumerate(rewards, start=1):
        print(f"Episode {index:02d}: {reward:.0f}")
    print(f"Mean reward: {np.mean(rewards):.2f}")
    print(f"Std. deviation: {np.std(rewards, ddof=1) if len(rewards) > 1 else 0.0:.2f}")
    print(f"Checkpoint: {Path(args.checkpoint).resolve()}")


if __name__ == "__main__":
    main()
