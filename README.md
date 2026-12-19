# Curious CartPole — Deep Q-Network

[![Tests](https://github.com/ahmed1-khaled/Curious-CartPole-DQN/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmed1-khaled/Curious-CartPole-DQN/actions/workflows/tests.yml) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

A study-oriented implementation of **Deep Q-Learning (DQN)** for Gymnasium's
`CartPole-v1`, built for a Computational Cognitive Science course project.
The repository includes a modular Python implementation, recorded training and
experiment results, visualizations, an executed project notebook, a guided
notebook, Arabic study notes, and lightweight automated tests.

> **Reproducibility note:** results below describe the recorded runs included
> with this repository. They are not a guarantee that a fresh training run will
> achieve the same reward. Each experiment used a single seed, so the comparisons
> should be treated as exploratory rather than statistically conclusive.

## Recorded results

| Experiment | Recorded result |
|---|---:|
| Random-policy baseline, 5 episodes (seeds 42–46) | Mean reward **31.6** |
| Random policy, 10 held-out episodes (seeds 2000–2009) | Mean reward **23.2** |
| Best validation-selected DQN checkpoint, same 10 held-out episodes | Mean reward **500.0** |
| Final-episode DQN checkpoint, same held-out episodes | Mean reward **375.1** |
| Baseline training budget | 500 episodes |
| Baseline model parameters | 17,410 |
| Validation-selected checkpoint | Recorded at episode 451; validation mean 500.0 |

CartPole gives +1 reward per time step and caps an episode at 500 steps. A
500-point mean on a ten-episode sample is the maximum possible for that sample,
not proof of perfect performance on all possible starting states.

## Visual results

### Training behaviour

![Learning curves](results/figures/learning_curves.png)

### Learned action policy

![Policy heatmap](results/figures/policy_heatmap.png)

The heatmap is a two-dimensional slice: cart velocity and pole angular velocity
are held at zero while position and angle vary.

### Experiment comparisons

![Hyperparameter sweep](results/figures/hyperparameter_results.png)

![Architecture comparison](results/figures/architecture_results.png)

Each chart reflects one recorded run per configuration; see the CSV files and limitations below before drawing conclusions.

### Recorded demonstrations

| Random policy | Trained DQN |
|---|---|
| ![Random CartPole policy](results/videos/random_agent.gif) | ![Trained DQN policy](results/videos/trained_agent.gif) |

The GIFs are visualizations of observed environment states. They are included as
compact demonstrations and are not raw Gymnasium screen recordings.

## Project layout

- `src/cartpole_dqn/` — environment, replay buffer, networks, training,
  checkpoint utilities, evaluation, plotting, and GIF demo.
- `notebooks/CartPole_6_Tasks_8_Members.ipynb` — full executed team notebook
  with saved outputs and the six task sections.
- `notebooks/CartPole_DQN_Walkthrough.ipynb` — shorter guided notebook with
  explanations and small exercises.
- `docs/STUDY_GUIDE_AR.md` — Arabic A-to-Z explanation, equations, cognitive
  science connections, and oral-exam prompts.
- `docs/PROJECT_REPORT.md` — project overview, method, recorded results, and
  limitations, without student IDs.
- `results/` — curated result tables, figures, logs, and demonstrations.
- `tests/` — quick unit and smoke tests.
- `scripts/` — entry points for fresh baseline training and experiments.

## Quick start

Python 3.10 or later is recommended. Create a virtual environment first:

```bash
python -m venv .venv
```

Activate it in your shell, then install the project and development tools:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On Windows PowerShell, you may call the environment's interpreter directly
without activating it:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

## Explore the saved checkpoint

```bash
python scripts/evaluate_checkpoint.py --checkpoint models/cartpole_dqn.pth --episodes 10
```

The script prints each episode reward and the mean. It loads the committed
validation-selected baseline checkpoint; it does not train a new model.

## Train from scratch

A fresh baseline run uses 500 episodes by default and writes new checkpoints,
CSV logs, a summary, plots, and a demo:

```bash
python scripts/train_baseline.py --episodes 500 --seed 42
```

For a quick smoke run only, pass `--episodes 5`. A smoke run verifies the
pipeline but **does not** establish that the agent has learned to balance the pole.

## Re-run the experiments

The full sweep is more computationally expensive: it runs 11 hyperparameter
configurations plus three architecture configurations for 200 episodes each.
It is opt-in and is never started by importing the package.

```bash
python scripts/run_experiments.py --only hyperparameters --episodes 200 --seed 42
python scripts/run_experiments.py --only architectures --episodes 200 --seed 42
python scripts/run_experiments.py --only all --episodes 200 --seed 42
```

One run per configuration is a useful classroom comparison, not a robust
statistical benchmark. For stronger conclusions, repeat configurations over
multiple seeds and compare means and uncertainty intervals.

## Run tests

```bash
python -m pytest -q
python -m compileall -q src scripts tests
```

GitHub Actions runs these checks on pushes to `main` and pull requests.

## The six project tasks

1. **Environment and random baseline** — inspect CartPole's observations,
   actions, reward, and episode limits.
2. **DQN building blocks** — implement a circular replay buffer, a Q-network,
   and checkpoint save/load.
3. **Bellman update and training** — optimise Q-values with a target network,
   replayed mini-batches, and epsilon-greedy exploration.
4. **Visualisation and analysis** — plot learning curves and inspect a policy
   slice over cart position and pole angle.
5. **Experiments** — compare learning rates, hidden widths, replay capacities,
   and three network architectures.
6. **Integration and cognitive discussion** — test components and explain
   computational analogies to reward prediction errors, memory replay, and
   action-value learning.

## Cognitive science connections

The project uses reinforcement-learning mechanisms as computational models.
Temporal-difference error can be compared conceptually with reward-prediction
error signals; replay can be compared with memory replay; epsilon-greedy action
selection exposes an exploration/exploitation trade-off. These are **analogies,
not claims that a DQN is biologically equivalent to a human brain**. The Arabic
study guide discusses each connection and its limits.

## References

- [Gymnasium: CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- Mnih et al. (2015), *Human-level control through deep reinforcement learning*,
  Nature. [DOI: 10.1038/nature14236](https://doi.org/10.1038/nature14236)
- Watkins & Dayan (1992), *Q-learning*. Machine Learning.
  [DOI: 10.1007/BF00992698](https://doi.org/10.1007/BF00992698)

## Attribution and reuse

This is an academic group project. The report and notebooks in this public
repository omit student ID numbers. No open-source license is granted; review
[LICENSE-NOTE.md](LICENSE-NOTE.md) and obtain permission from contributors and
the course instructor before redistribution or relicensing.
