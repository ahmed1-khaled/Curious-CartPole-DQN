"""Run the recorded hyperparameter and architecture comparisons."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from cartpole_dqn import ARCHITECTURES, make_env, save_model, train_dqn
from cartpole_dqn.visualization import plot_experiment_comparisons


def summarise(rewards: list[float], validation: list[tuple[int, float]]) -> dict:
    import numpy as np

    hits = np.flatnonzero(np.asarray(rewards) > 195.0)
    return {
        "best_val": max((score for _, score in validation), default=float("nan")),
        "final_train": float(np.mean(rewards[-20:])),
        "convergence_episode": int(hits[0]) + 1 if len(hits) else None,
    }


def save_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_one(episodes: int, seed: int, lr: float, hidden: int, capacity: int, architecture: str):
    env, eval_env = make_env(), make_env()
    try:
        return train_dqn(
            env, eval_env=eval_env, episodes=episodes, lr=lr, hidden_dim=hidden,
            buffer_capacity=capacity, seed=seed, model_class=ARCHITECTURES[architecture],
            verbose=False,
        )
    finally:
        env.close()
        eval_env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["all", "hyperparameters", "architectures"], default="all")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)

    result_dir = ROOT / "results"
    models_dir = ROOT / "models"
    result_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    if args.only in ("all", "hyperparameters"):
        configs = [
            (lr, hidden, 10_000)
            for lr in (1e-2, 1e-3, 1e-4)
            for hidden in (64, 128, 256)
        ] + [(1e-3, 128, capacity) for capacity in (1_000, 50_000)]
        rows = []
        for index, (lr, hidden, capacity) in enumerate(configs, start=1):
            print(f"[HP {index}/{len(configs)}] lr={lr:g}, hidden={hidden}, buffer={capacity}", flush=True)
            _, rewards, validation, _ = run_one(
                args.episodes, args.seed, lr, hidden, capacity, "Shallow"
            )
            rows.append({
                "lr": lr, "hidden_dim": hidden, "buffer_size": capacity,
                **summarise(rewards, validation),
            })
            save_rows(result_dir / "hyperparameter_results.csv", rows)

    if args.only in ("all", "architectures"):
        rows = []
        for name, model_class in ARCHITECTURES.items():
            print(f"[ARCH] {name}", flush=True)
            model, rewards, validation, _ = run_one(
                args.episodes, args.seed, 1e-3, 128, 10_000, name
            )
            save_model(
                model, rewards, validation,
                models_dir / f"{name.lower()}_dqn.pth",
                hidden_dim=128, architecture=name,
            )
            rows.append({
                "architecture": name,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                **summarise(rewards, validation),
            })
            save_rows(result_dir / "architecture_results.csv", rows)

    hp = result_dir / "hyperparameter_results.csv"
    arch = result_dir / "architecture_results.csv"
    if hp.exists() and arch.exists():
        plot_experiment_comparisons(hp, arch, result_dir / "figures")
    print("Experiments finished. Review the generated CSVs and plots before interpreting them.")


if __name__ == "__main__":
    main()
