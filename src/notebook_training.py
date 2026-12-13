"""Stateful, step-budgeted training for the accompanying Jupyter notebook.

Reuses the project's agent and greedy evaluator. A session survives across cells
in the same kernel. Saved .pt files are inference weights, not resumable sessions.
"""

import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from agent import DQNAgent
from environment import make_env
from runtime import configure_runtime
from train import evaluate_greedy, plot_checkpoint_evaluation, plot_training_metrics


@dataclass(frozen=True)
class NotebookConfig:
    double_dqn: bool = False
    seed: int = 42
    hidden_dim: int = 256
    learning_rate: float = 1e-4
    gamma: float = 0.99
    memory_size: int = 100000
    batch_size: int = 128
    tau: float = 0.005
    epsilon_start: float = 0.1
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.999
    learning_starts: int = 1000
    train_frequency: int = 4
    max_steps: int = 10000
    checkpoint_interval: int = 100000
    eval_episodes: int = 100
    eval_seed: int = 10000
    threads: int = 1
    device_name: str | None = None

    def __post_init__(self):
        for name in (
            "hidden_dim", "memory_size", "batch_size", "train_frequency",
            "max_steps", "checkpoint_interval", "eval_episodes", "threads",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.memory_size < self.batch_size:
            raise ValueError("memory_size must be >= batch_size.")
        if self.learning_starts < 0 or self.learning_rate <= 0:
            raise ValueError("Invalid learning_starts or learning_rate.")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Require 0 <= epsilon_end <= epsilon_start <= 1.")
        if not 0 < self.epsilon_decay <= 1 or not 0 < self.tau <= 1:
            raise ValueError("epsilon_decay and tau must be in (0, 1].")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1].")


class NotebookTrainingSession:
    """Keep the environment, optimizer, replay and counters across cell runs."""

    def __init__(self, config=None, output_dir=None):
        self.config = config or NotebookConfig()
        cfg = self.config
        self.algorithm = "Double DQN" if cfg.double_dqn else "DQN"
        prefix = "ddqn" if cfg.double_dqn else "dqn"
        self.output = Path(output_dir) if output_dir is not None else (
            Path(__file__).resolve().parents[1] / "data" / "experiments"
            / f"notebook_{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        )
        # Each session owns a new directory; never overwrite a previous run.
        self.output.mkdir(parents=True, exist_ok=False)
        self.model_dir = (self.output / "models") if output_dir is not None else (
            Path(__file__).resolve().parents[1] / "models" / self.output.name)
        self.report_dir = (self.output / "reports") if output_dir is not None else (
            Path(__file__).resolve().parents[1] / "reports" / "figures" / self.output.name)
        self.model_dir.mkdir(parents=True, exist_ok=False)
        self.report_dir.mkdir(parents=True, exist_ok=False)
        (self.output / "checkpoints").mkdir()
        (self.model_dir / "checkpoints").mkdir()
        configure_runtime(threads=cfg.threads, device_name=cfg.device_name)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)
        self.agent = DQNAgent(
            12, 2, hidden_dim=cfg.hidden_dim, lr=cfg.learning_rate,
            gamma=cfg.gamma, memory_size=cfg.memory_size, tau=cfg.tau,
            device_name=cfg.device_name, double_dqn=cfg.double_dqn,
        )
        self.env = make_env(render=False, state_dim=12, max_steps=cfg.max_steps)
        self.env.action_space.seed(cfg.seed)
        self.global_step = 0
        self.episode_index = 0
        self.epsilon = cfg.epsilon_start
        self.rows = []
        self.eval_rows = []
        self.best_greedy_mean = None
        self.discarded_partial_episodes = 0
        self.closed = False
        self.started = time.monotonic()
        self._reset_episode()
        metadata = {
            **asdict(cfg), "algorithm": self.algorithm, "state_dim": 12,
            "action_dim": 2, "normalize_obs": True, "use_lidar": False,
            "device": str(self.agent.device), "model_dir": str(self.model_dir.resolve()),
            "report_dir": str(self.report_dir.resolve()),
        }
        self._write_json(self.output / "config.json", metadata)

    @staticmethod
    def _write_json(path, data):
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _append_csv(path, row):
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    def _reset_episode(self):
        # Match train.py: seed once, then continue the environment's RNG stream.
        self.state, _ = self.env.reset(seed=self.config.seed if self.episode_index == 0 else None)
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.episode_loss = 0.0
        self.episode_updates = 0

    def _finish_episode(self, info, truncated):
        recent = self.rows[-99:]
        row = {
            "episode": self.episode_index + 1,
            "steps": self.episode_steps,
            "total_steps": self.global_step,
            "reward": self.episode_reward,
            "score": int(info.get("score", 0)),
            "avg_reward": float(np.mean([r["reward"] for r in recent] + [self.episode_reward])),
            "avg_score": float(np.mean([r["score"] for r in recent] + [info.get("score", 0)])),
            "epsilon": self.epsilon,
            "loss": self.episode_loss / self.episode_updates if self.episode_updates else 0.0,
            "updates": self.episode_updates,
            "truncated": bool(truncated),
        }
        self.rows.append(row)
        self._append_csv(self.output / "training_metrics.csv", row)
        self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)
        self.episode_index += 1
        self._reset_episode()

    def evaluate(self):
        """Evaluate the current weights on fixed validation seeds without training."""
        if self.closed:
            raise RuntimeError("Session is closed. Create a new session to train again.")
        cfg = self.config
        result = evaluate_greedy(
            self.agent, cfg.eval_episodes, cfg.eval_seed, cfg.max_steps,
        )
        row = {
            "training_steps": self.global_step,
            "episode": self.episode_index + 1,
            **{key: value for key, value in result.items() if key not in ("scores", "rewards")},
        }
        self.eval_rows.append(row)
        self._append_csv(self.output / "checkpoint_evaluation.csv", row)
        checkpoint = self.model_dir / "checkpoints" / f"checkpoint_{self.global_step}.pt"
        self.agent.save(checkpoint)
        self._write_json((self.output / "checkpoints" / f"evaluation_{self.global_step}.json"), {
            **result, "training_steps": self.global_step,
            "eval_seed": cfg.eval_seed, "eval_seed_end": cfg.eval_seed + cfg.eval_episodes - 1,
            "eval_episodes": cfg.eval_episodes, "training_seed": cfg.seed,
            "algorithm": self.algorithm,
        })
        if self.best_greedy_mean is None or result["mean_score"] > self.best_greedy_mean:
            self.best_greedy_mean = result["mean_score"]
            self.agent.save(self.model_dir / "best_flappy_bird_dqn.pt")
        print(f"Greedy @ {self.global_step:,} steps: {result['mean_score']:.2f} pipes")
        return result

    def train_segment(self, num_steps):
        """Append exactly num_steps, preserving even an unfinished episode.

        Prefer stopping at cell boundaries. A keyboard interrupt saves weights
        and resets the partial episode before a subsequent call can continue.
        """
        if self.closed:
            raise RuntimeError("Session is closed. Create a new session to train again.")
        if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps <= 0:
            raise ValueError("num_steps must be a positive integer.")
        cfg = self.config
        goal_step = self.global_step + num_steps
        try:
            while self.global_step < goal_step:
                action = self.agent.select_action(self.state, self.epsilon)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                # A time limit ends the episode but keeps bootstrapping enabled.
                self.agent.step(self.state, action, reward, next_state, terminated)
                self.state = next_state
                self.global_step += 1
                self.episode_steps += 1
                self.episode_reward += reward
                if self.global_step >= cfg.learning_starts and self.global_step % cfg.train_frequency == 0:
                    loss = self.agent.optimize(cfg.batch_size)
                    if loss is not None:
                        self.episode_loss += loss
                        self.episode_updates += 1
                if terminated or truncated:
                    self._finish_episode(info, truncated)
                if self.global_step % cfg.checkpoint_interval == 0:
                    self.evaluate()
        except KeyboardInterrupt:
            self.discarded_partial_episodes += 1
            self.episode_index += 1
            self._reset_episode()
            print("Interrupted: discarded the partial episode; completed metrics are preserved.")
            raise
        finally:
            self.save()
        status = self.status()
        print(f"{self.algorithm}: {self.global_step:,} total steps; {len(self.rows):,} completed episodes")
        return status

    def status(self):
        return {
            "algorithm": self.algorithm,
            "total_steps": self.global_step,
            "completed_episodes": len(self.rows),
            "partial_episode_steps": self.episode_steps,
            "epsilon": self.epsilon,
            "replay_size": len(self.agent.memory),
            "best_greedy_mean": self.best_greedy_mean,
            "discarded_partial_episodes": self.discarded_partial_episodes,
            "closed": self.closed,
            "output_dir": str(self.output.resolve()),
            "model_dir": str(self.model_dir.resolve()), "report_dir": str(self.report_dir.resolve()),
        }

    def save(self, plots=False):
        """Save inference weights and metrics without resetting or closing."""
        self.agent.save(self.model_dir / "flappy_bird_dqn_final.pt")
        self._write_json(self.output / "summary.json", {
            **self.status(), "elapsed_seconds": time.monotonic() - self.started,
            "resume_scope": "same Jupyter kernel only; .pt files contain weights only",
        })
        if plots:
            plot_training_metrics(self.rows, self.report_dir / "training_performance.png")
            plot_checkpoint_evaluation(self.eval_rows, self.report_dir / "greedy_evaluation.png")
        return self.output

    def close(self):
        if not self.closed:
            self.env.close()
            self.closed = True
            self.save()
