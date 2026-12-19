from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cartpole_dqn import ARCHITECTURES, DQN, ReplayBuffer, load_model, make_env, save_model, train_dqn
from cartpole_dqn.training import train_batch


class TestCartPoleDQN(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def test_environment_contract(self) -> None:
        env = make_env()
        try:
            state, _ = env.reset(seed=42)
            self.assertEqual(state.shape, (4,))
            self.assertEqual(env.action_space.n, 2)
            next_state, reward, terminated, truncated, _ = env.step(0)
            self.assertEqual(next_state.shape, (4,))
            self.assertEqual(reward, 1.0)
            self.assertIsInstance(terminated, bool)
            self.assertIsInstance(truncated, bool)
        finally:
            env.close()

    def test_replay_buffer_overwrites_oldest_and_samples_shapes(self) -> None:
        buffer = ReplayBuffer(4)
        for value in range(7):
            buffer.push(np.full(4, value), value % 2, 1.0, np.full(4, value + 1), False)

        self.assertEqual(len(buffer), 4)
        states, actions, rewards, next_states, dones = buffer.sample(4)
        self.assertEqual(set(states[:, 0].astype(int)), {3, 4, 5, 6})
        self.assertEqual(states.shape, (4, 4))
        self.assertEqual(next_states.shape, (4, 4))
        self.assertEqual(actions.shape, (4,))
        self.assertEqual(rewards.shape, (4,))
        self.assertEqual(dones.shape, (4,))

    def test_replay_buffer_rejects_oversized_sample(self) -> None:
        buffer = ReplayBuffer(2)
        with self.assertRaises(ValueError):
            buffer.sample(1)

    def test_network_architectures_and_action_selection(self) -> None:
        for model_class in ARCHITECTURES.values():
            model = model_class(4, 2, 64)
            self.assertEqual(tuple(model(torch.zeros(3, 4)).shape), (3, 2))
            self.assertIn(model.act(np.zeros(4, dtype=np.float32), epsilon=0.0), (0, 1))
            self.assertIn(model.act(np.zeros(4, dtype=np.float32), epsilon=1.0), (0, 1))

    def test_checkpoint_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            for name, model_class in ARCHITECTURES.items():
                model = model_class(4, 2, 64)
                path = Path(temporary_directory) / f"{name.lower()}.pth"
                save_model(model, [1.0, 2.0], [(0, 1.5)], path,
                           hidden_dim=64, architecture=name)
                loaded, train_rewards, val_rewards = load_model(path)
                torch.testing.assert_close(model(torch.ones(2, 4)), loaded(torch.ones(2, 4)))
                self.assertEqual(train_rewards, [1.0, 2.0])
                self.assertEqual(val_rewards, [(0, 1.5)])

    def test_bellman_update_changes_only_online_network(self) -> None:
        online, target = DQN(4, 2, 16), DQN(4, 2, 16)
        target.load_state_dict(online.state_dict())
        optimizer = torch.optim.Adam(online.parameters(), lr=1e-3)
        replay = ReplayBuffer(10)
        for index in range(8):
            replay.push(np.zeros(4), index % 2, 1.0, np.ones(4), True)

        online_before = [parameter.detach().clone() for parameter in online.parameters()]
        target_before = [parameter.detach().clone() for parameter in target.parameters()]
        loss = train_batch(online, target, optimizer, replay, 8, gamma=0.99)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(any(
            not torch.equal(before, after)
            for before, after in zip(online_before, online.parameters())
        ))
        self.assertTrue(all(
            torch.equal(before, after)
            for before, after in zip(target_before, target.parameters())
        ))

    def test_short_training_smoke(self) -> None:
        env, eval_env = make_env(), make_env()
        try:
            model, rewards, validation, losses = train_dqn(
                env, eval_env=eval_env, episodes=3, hidden_dim=16,
                batch_size=8, buffer_capacity=100, seed=17, verbose=False
            )
            self.assertEqual(len(rewards), 3)
            self.assertEqual(len(losses), 3)
            self.assertEqual(len(validation), 2)
            self.assertTrue(all(1 <= reward <= 500 for reward in rewards))
            self.assertEqual(tuple(model(torch.zeros(2, 4)).shape), (2, 2))
        finally:
            env.close()
            eval_env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
