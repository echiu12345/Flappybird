"""Check continuation across cells and preservation of the learning semantics."""

import json
import random
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from notebook_training import NotebookConfig, NotebookTrainingSession


class NotebookTrainingTests(unittest.TestCase):
    def config(self, **overrides):
        return NotebookConfig(**{
            "hidden_dim": 8, "batch_size": 4, "memory_size": 100,
            "learning_starts": 4, "max_steps": 15, "device_name": "cpu",
            "checkpoint_interval": 20, "eval_episodes": 2,
            **overrides,
        })

    def test_split_segments_match_one_continuous_run(self):
        for double_dqn in (False, True):
            with self.subTest(double_dqn=double_dqn), tempfile.TemporaryDirectory() as directory:
                cfg = self.config(double_dqn=double_dqn)
                whole = NotebookTrainingSession(cfg, Path(directory) / "whole")
                try:
                    whole.train_segment(40)
                    expected = [p.detach().clone() for p in whole.agent.policy_dqn.parameters()]
                    expected_rows = whole.rows.copy()
                    expected_state = whole.state.copy()
                finally:
                    whole.close()
                split = NotebookTrainingSession(cfg, Path(directory) / "split")
                try:
                    split.train_segment(13)
                    optimizer = split.agent.optimizer
                    split.train_segment(27)
                    self.assertIs(split.agent.optimizer, optimizer)
                    self.assertEqual(split.global_step, 40)
                    self.assertEqual(split.rows, expected_rows)
                    np.testing.assert_array_equal(split.state, expected_state)
                    for actual, reference in zip(split.agent.policy_dqn.parameters(), expected):
                        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                    self.assertEqual([r["training_steps"] for r in split.eval_rows], [20, 40])
                    self.assertTrue((split.model_dir / "best_flappy_bird_dqn.pt").is_file())
                    saved = json.loads((split.output / "summary.json").read_text())
                    self.assertEqual(saved["total_steps"], 40)
                finally:
                    split.close()

    def test_truncation_preserves_bootstrap_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            session = NotebookTrainingSession(self.config(max_steps=1), Path(directory) / "run")
            try:
                session.train_segment(3)
                self.assertEqual(len(session.rows), 3)
                self.assertTrue(all(r["truncated"] for r in session.rows))
                self.assertTrue(all(not transition[-1] for transition in session.agent.memory.memory))
            finally:
                session.close()
            with self.assertRaises(RuntimeError):
                session.train_segment(1)

    def test_existing_run_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "keep.txt"
            marker.write_text("preserve")
            with self.assertRaises(FileExistsError):
                NotebookTrainingSession(self.config(), directory)
            self.assertEqual(marker.read_text(), "preserve")

    def test_evaluation_does_not_change_training_state_or_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            session = NotebookTrainingSession(self.config(), Path(directory) / "run")
            try:
                session.train_segment(7)
                state = session.state.copy()
                status = session.status()
                python_rng = random.getstate()
                numpy_rng = np.random.get_state()
                torch_rng = torch.get_rng_state().clone()
                parameters = [p.detach().clone() for p in session.agent.policy_dqn.parameters()]
                session.evaluate()
                self.assertEqual(random.getstate(), python_rng)
                after_numpy = np.random.get_state()
                self.assertEqual(after_numpy[0], numpy_rng[0])
                np.testing.assert_array_equal(after_numpy[1], numpy_rng[1])
                self.assertEqual(after_numpy[2:], numpy_rng[2:])
                torch.testing.assert_close(torch.get_rng_state(), torch_rng)
                np.testing.assert_array_equal(session.state, state)
                for key in ("total_steps", "epsilon", "replay_size", "partial_episode_steps"):
                    self.assertEqual(session.status()[key], status[key])
                for parameter, reference in zip(session.agent.policy_dqn.parameters(), parameters):
                    torch.testing.assert_close(parameter, reference, rtol=0, atol=0)
                self.assertTrue(session.agent.policy_dqn.training)
            finally:
                session.close()


if __name__ == "__main__":
    unittest.main()
