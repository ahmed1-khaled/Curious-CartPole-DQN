"""Train a fresh baseline model and save its actual outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from cartpole_dqn import ARCHITECTURES, load_model, make_env, save_model, train_dqn
from cartpole_dqn.demo import record_demo
from cartpole_dqn.evaluation import evaluate_rewards
from cartpole_dqn.visualization import plot_training_progress, visualize_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--buffer-capacity", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "runs" / "baseline")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = ROOT / "models"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    env, eval_env = make_env(), make_env()
    best_reward = -float("inf")
    best_episode: int | None = None

    config = {
        "episodes": args.episodes,
        "lr": args.lr,
        "hidden_dim": args.hidden_dim,
        "buffer_capacity": args.buffer_capacity,
        "batch_size": args.batch_size,
        "gamma": 0.99,
        "seed": args.seed,
        "architecture": "Shallow",
        "backend": "gymnasium",
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    with (
        (args.output_dir / "training.csv").open("w", newline="", encoding="utf-8") as train_file,
        (args.output_dir / "validation.csv").open("w", newline="", encoding="utf-8") as val_file,
    ):
        train_writer = csv.writer(train_file)
        val_writer = csv.writer(val_file)
        train_writer.writerow(["episode", "reward", "loss", "epsilon"])
        val_writer.writerow(["episode", "reward"])

        def on_episode(episode: int, reward: float, loss: float, epsilon: float) -> None:
            train_writer.writerow([episode + 1, reward, loss, epsilon])
            train_file.flush()

        def on_validation(
            episode: int,
            reward: float,
            model,
            training_rewards: list[float],
            validation_rewards: list[tuple[int, float]],
        ) -> None:
            nonlocal best_reward, best_episode
            val_writer.writerow([episode + 1, reward])
            val_file.flush()
            if reward > best_reward:
                best_reward = reward
                best_episode = episode + 1
                save_model(
                    model,
                    training_rewards,
                    validation_rewards,
                    args.output_dir / "best.pth",
                    hidden_dim=args.hidden_dim,
                    architecture="Shallow",
                )
                save_model(
                    model,
                    training_rewards,
                    validation_rewards,
                    checkpoint_dir / "cartpole_dqn.pth",
                    hidden_dim=args.hidden_dim,
                    architecture="Shallow",
                )

        try:
            model, train_rewards, val_rewards, losses = train_dqn(
                env,
                eval_env=eval_env,
                episodes=args.episodes,
                hidden_dim=args.hidden_dim,
                lr=args.lr,
                buffer_capacity=args.buffer_capacity,
                batch_size=args.batch_size,
                model_class=ARCHITECTURES["Shallow"],
                seed=args.seed,
                on_episode=on_episode,
                on_validation=on_validation,
                verbose=not args.quiet,
            )
            save_model(
                model,
                train_rewards,
                val_rewards,
                args.output_dir / "final.pth",
                hidden_dim=args.hidden_dim,
                architecture="Shallow",
            )
            save_model(
                model,
                train_rewards,
                val_rewards,
                checkpoint_dir / "cartpole_dqn_last.pth",
                hidden_dim=args.hidden_dim,
                architecture="Shallow",
            )

            best_model, _, _ = load_model(checkpoint_dir / "cartpole_dqn.pth")
            test_env = make_env()
            try:
                final_test = evaluate_rewards(test_env, model, episodes=10, seed=2000)
                best_test = evaluate_rewards(test_env, best_model, episodes=10, seed=2000)
            finally:
                test_env.close()

            hits = np.flatnonzero(np.asarray(train_rewards) > 195.0)
            summary = {
                **config,
                "best_validation_reward": float(best_reward),
                "best_checkpoint_episode": best_episode,
                "final_20_training_mean": float(np.mean(train_rewards[-20:])),
                "first_episode_above_195": int(hits[0]) + 1 if len(hits) else None,
                "final_checkpoint_test_mean": float(np.mean(final_test)),
                "best_checkpoint_test_mean": float(np.mean(best_test)),
                "test_episodes": 10,
                "test_seed_start": 2000,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "runtime_seconds": round(time.monotonic() - started, 2),
                "note": "Single training seed; validation/test scores are sample estimates.",
            }
            (args.output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            plot_training_progress(
                train_rewards, val_rewards, losses,
                ROOT / "results" / "figures" / "learning_curves.png",
            )
            visualize_policy(best_model, ROOT / "results" / "figures" / "policy_heatmap.png")
            record_demo(
                checkpoint_dir / "cartpole_dqn.pth",
                seed=2000,
                output=ROOT / "results" / "videos" / "trained_agent.gif",
            )
            print(json.dumps(summary, indent=2))
        finally:
            env.close()
            eval_env.close()


if __name__ == "__main__":
    main()
