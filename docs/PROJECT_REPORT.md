# The Curious CartPole — Project Report

## Overview

This academic project implements a Deep Q-Network (DQN) agent for Gymnasium's CartPole-v1 environment. It demonstrates environment inspection, a random-policy baseline, experience replay, Bellman targets, target-network updates, epsilon-greedy exploration, checkpoint selection, visualization, a hyperparameter sweep, and a network-architecture comparison.

## Problem formulation

The observation contains four continuous values: cart position, cart velocity, pole angle, and pole angular velocity. The action space contains two discrete choices: push left or push right. The environment returns +1 for each surviving time step and caps each episode at 500 steps.

The goal is to learn a policy that maximizes cumulative reward. Since the state is continuous, the project approximates action values using a neural network rather than a tabular Q-function.

## Method

The baseline Q-network has the architecture 4 → 128 → 128 → 2. The agent uses a circular replay buffer, epsilon-greedy exploration, a discount factor of 0.99, mini-batches of 64 transitions, Adam optimization, mean-squared temporal difference error, gradient clipping at 1.0, and a target network synchronized every 10 training episodes. Epsilon starts at 1.0 and follows an exponential decay schedule with a minimum value of 0.01.

At regular intervals, the current policy is evaluated greedily on a separate environment. The highest-scoring validation checkpoint and the final model are saved separately. A held-out seed range is used for the recorded final comparison.

## Recorded outcomes

| Metric | Recorded value |
|---|---:|
| Baseline training episodes | 500 |
| Baseline seed | 42 |
| Learning rate | 0.001 |
| Hidden width | 128 |
| Replay capacity | 10,000 |
| Batch size | 64 |
| Discount factor | 0.99 |
| Trainable parameters | 17,410 |
| Random-policy mean, initial 5 episodes | 31.6 |
| Random-policy mean, held-out seeds 2000–2009 | 23.2 |
| Best-checkpoint mean, same held-out seeds | 500.0 |
| Final-checkpoint mean, same held-out seeds | 375.1 |
| Best recorded validation mean | 500.0 |
| Best recorded validation checkpoint | Episode 451 |

The best-checkpoint mean of 500.0 is the maximum possible over the recorded ten held-out episodes. This is a result for this sample, not a guarantee of generalization to every seed. The validation score varied substantially during training, and the last-episode model underperformed the selected checkpoint.

## Hyperparameter experiment

Eleven single-seed configurations varied learning rate, hidden-layer width, and replay capacity. The highest recorded validation score in that sweep was 369.2 for learning rate 0.0001, hidden width 128, and replay capacity 10,000. Results are provided in ../results/hyperparameter_results.csv.

## Architecture experiment

Each architecture was trained for 200 episodes under the shared nominal configuration. Recorded results:

| Architecture | Parameters | Best validation reward | Mean reward over final 20 training episodes | First training episode above 195 |
|---|---:|---:|---:|---:|
| Shallow | 17,410 | 369.0 | 75.85 | 170 |
| Deep | 42,562 | 183.4 | 77.20 | Not observed |
| Wide | 3,586 | 230.8 | 120.75 | 165 |

Each configuration was run with one seed. Therefore, the comparison is exploratory and does not establish that one architecture is universally better. The “first episode above 195” metric indicates the first crossing of a reference threshold; it is not a measure of sustained convergence.

## Visual analysis

The learning curves show that episodic reward and greedy validation reward can vary substantially during training. The policy heatmap samples the greedy action over cart position and pole angle while holding both velocity terms at zero. That is a useful local view, but it is only a two-dimensional slice of the full four-dimensional state space.

The random and DQN GIFs visualize the states observed during each policy trajectory. They are state-based renderings, not raw screen recordings.

## Cognitive-science discussion

The project offers five computational parallels:

1. **Reward prediction error:** the temporal-difference error measures a discrepancy between expected and target action value. It can be compared conceptually with reward-prediction-error signals, including dopamine-related findings, without asserting biological identity.
2. **Experience replay:** storing and revisiting transitions resembles the general idea of memory replay, but a replay buffer is not a biological memory system.
3. **Exploration and exploitation:** epsilon-greedy behavior exposes the tension between gathering new experience and using learned values. Human exploration is richer than random action selection.
4. **Value-based decisions:** comparing Q-values is a computational example of choosing between actions based on estimated outcomes.
5. **Model-free and model-based control:** this DQN learns from experience without explicitly planning through a learned environment model; this is one computational contrast relevant to theories of habit and planning.

These connections are explanatory analogies, not claims that DQN reproduces the human brain.

## Limitations

- Each reported training configuration uses one random seed.
- Validation averages are based on five episodes in the recorded pipeline.
- The reward can be noisy across episodes; one maximum score does not establish robust performance.
- Hyperparameter and architecture experiments ran for 200 episodes, while the baseline ran for 500; those budgets should be considered when comparing them.
- The policy heatmap holds two state dimensions fixed.
- The GIF uses drawings generated from observed state vectors.
- The 195 reward level is the assignment's reference threshold; an episode's maximum possible reward in CartPole-v1 is 500.

## Reproduction

Install the package using the instructions in the root README, then run the checkpoint evaluation script for a fast check. A new baseline training run and the experiment sweeps are available in scripts/. The recorded outputs are kept alongside the notebook for comparison.

## References

- Gymnasium, [CartPole-v1 documentation](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- Mnih et al. (2015), [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236)
- Watkins & Dayan (1992), [Q-learning](https://doi.org/10.1007/BF00992698)

## Academic attribution

This repository is a cleaned, study-oriented presentation of a group coursework project. Student ID numbers are intentionally omitted from the public-facing documentation. See ../LICENSE-NOTE.md for the current reuse status.
