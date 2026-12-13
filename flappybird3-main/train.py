"""
Train Standard DQN or Double DQN on Flappy Bird.

Features:
- CUDA / CPU / MPS
- Standard DQN / Double DQN
- Replay Buffer
- Automatic checkpoint every N environment steps
- 100-episode greedy evaluation
- Fixed evaluation seeds
- Best model selected by greedy mean score
- CSV logging
- Training plots
- Greedy evaluation plots
"""

import argparse
import csv
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from agent import DQNAgent
from environment import make_env
from runtime import configure_runtime


# ============================================================
# Training Plot
# ============================================================

def plot_training_metrics(
    rows,
    path
):
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    if not rows:
        return

    episodes = [
        row["episode"]
        for row in rows
    ]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 8)
    )

    # --------------------------------------------------------
    # Reward
    # --------------------------------------------------------

    axes[0].plot(
        episodes,
        [
            row["reward"]
            for row in rows
        ],
        alpha=0.35,
        label="Episode reward"
    )

    axes[0].plot(
        episodes,
        [
            row["avg_reward"]
            for row in rows
        ],
        label="100-episode mean"
    )

    axes[0].set_xlabel(
        "Episode"
    )

    axes[0].set_ylabel(
        "Reward"
    )

    axes[0].legend()

    axes[0].grid(
        alpha=0.3
    )

    # --------------------------------------------------------
    # Score
    # --------------------------------------------------------

    axes[1].plot(
        episodes,
        [
            row["score"]
            for row in rows
        ],
        alpha=0.35,
        label="Pipes passed"
    )

    axes[1].plot(
        episodes,
        [
            row["avg_score"]
            for row in rows
        ],
        label="100-episode mean"
    )

    axes[1].set_xlabel(
        "Episode"
    )

    axes[1].set_ylabel(
        "Score"
    )

    axes[1].legend()

    axes[1].grid(
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=160
    )

    plt.close(fig)


# ============================================================
# Greedy Evaluation Plot
# ============================================================

def plot_checkpoint_evaluation(
    rows,
    path
):
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    if not rows:
        return

    steps = np.asarray(
        [
            row["training_steps"]
            for row in rows
        ],
        dtype=float
    )

    means = np.asarray(
        [
            row["mean_score"]
            for row in rows
        ],
        dtype=float
    )

    ci_low = np.asarray(
        [
            row["ci95_lower"]
            for row in rows
        ],
        dtype=float
    )

    ci_high = np.asarray(
        [
            row["ci95_upper"]
            for row in rows
        ],
        dtype=float
    )

    errors = np.vstack(
        (
            means - ci_low,
            ci_high - means
        )
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.errorbar(
        steps,
        means,
        yerr=errors,
        marker="o",
        capsize=4,
        label="Greedy mean score"
    )

    ax.set_xlabel(
        "Training Steps"
    )

    ax.set_ylabel(
        "Greedy Mean Score"
    )

    ax.set_title(
        "Checkpoint Greedy Evaluation"
    )

    ax.grid(
        alpha=0.3
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180
    )

    plt.close(fig)


# ============================================================
# Greedy Evaluation
# ============================================================

def evaluate_greedy(
    agent,
    num_episodes,
    seed,
    max_steps
):
    """
    Evaluate current policy with epsilon = 0.

    Evaluation seeds:
        seed
        seed + 1
        ...
    """

    # --------------------------------------------------------
    # Preserve RNG states
    #
    # select_action() calls random.random(), even epsilon=0.
    # Therefore evaluation should not change training RNG.
    # --------------------------------------------------------

    python_rng_state = random.getstate()

    numpy_rng_state = np.random.get_state()

    torch_rng_state = torch.get_rng_state()

    cuda_rng_state = None

    if torch.cuda.is_available():

        cuda_rng_state = (
            torch.cuda.get_rng_state_all()
        )

    was_training = (
        agent.policy_dqn.training
    )

    agent.policy_dqn.eval()

    eval_env = make_env(
        render=False,
        state_dim=agent.state_dim,
        max_steps=max_steps
    )

    scores = []
    rewards = []

    try:

        for episode in range(
            num_episodes
        ):

            current_seed = (
                seed + episode
            )

            state, info = eval_env.reset(
                seed=current_seed
            )

            reward_sum = 0.0

            while True:

                action = agent.select_action(
                    state,
                    epsilon=0.0
                )

                (
                    state,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = eval_env.step(
                    action
                )

                reward_sum += reward

                if terminated or truncated:
                    break

            score = int(
                info.get(
                    "score",
                    0
                )
            )

            scores.append(
                score
            )

            rewards.append(
                reward_sum
            )

    finally:

        eval_env.close()

        # ----------------------------------------------------
        # Restore model mode
        # ----------------------------------------------------

        if was_training:
            agent.policy_dqn.train()

        # ----------------------------------------------------
        # Restore RNG
        # ----------------------------------------------------

        random.setstate(
            python_rng_state
        )

        np.random.set_state(
            numpy_rng_state
        )

        torch.set_rng_state(
            torch_rng_state
        )

        if (
            cuda_rng_state is not None
        ):

            torch.cuda.set_rng_state_all(
                cuda_rng_state
            )

    # ========================================================
    # Statistics
    # ========================================================

    scores_np = np.asarray(
        scores,
        dtype=np.float64
    )

    rewards_np = np.asarray(
        rewards,
        dtype=np.float64
    )

    mean_score = float(
        np.mean(scores_np)
    )

    std_score = (
        float(
            np.std(
                scores_np,
                ddof=1
            )
        )
        if len(scores_np) > 1
        else 0.0
    )

    median_score = float(
        np.median(scores_np)
    )

    min_score = int(
        np.min(scores_np)
    )

    max_score = int(
        np.max(scores_np)
    )

    sem = (
        std_score
        / np.sqrt(
            len(scores_np)
        )
        if len(scores_np) > 1
        else 0.0
    )

    ci95_lower = (
        mean_score
        - 1.96 * sem
    )

    ci95_upper = (
        mean_score
        + 1.96 * sem
    )

    zero_score_rate = float(
        np.mean(
            scores_np == 0
        )
    )

    score_ge_1_rate = float(
        np.mean(
            scores_np >= 1
        )
    )

    score_ge_5_rate = float(
        np.mean(
            scores_np >= 5
        )
    )

    mean_reward = float(
        np.mean(rewards_np)
    )

    std_reward = (
        float(
            np.std(
                rewards_np,
                ddof=1
            )
        )
        if len(rewards_np) > 1
        else 0.0
    )

    return {
        "mean_score": mean_score,
        "std_score": std_score,
        "median_score": median_score,
        "min_score": min_score,
        "max_score": max_score,
        "ci95_lower": float(
            ci95_lower
        ),
        "ci95_upper": float(
            ci95_upper
        ),
        "zero_score_rate": (
            zero_score_rate
        ),
        "score_ge_1_rate": (
            score_ge_1_rate
        ),
        "score_ge_5_rate": (
            score_ge_5_rate
        ),
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "scores": scores,
        "rewards": rewards
    }


# ============================================================
# Training
# ============================================================

def train(
    render=False,
    num_episodes=10000,
    output_dir=None,
    seed=42,

    batch_size=128,
    hidden_dim=256,

    learning_rate=1e-4,
    gamma=0.99,

    memory_size=50000,
    tau=0.005,

    epsilon_start=0.1,
    epsilon_end=0.01,
    epsilon_decay=0.999,

    learning_starts=1000,
    train_frequency=4,

    max_steps=10000,

    log_interval=10,

    threads=1,
    cpu_max=False,
    device_name=None,

    checkpoint_interval=100000,

    eval_episodes=100,
    eval_seed=10000,

    double_dqn=False
):
    """
    Train DQN / Double DQN.
    """

    # ========================================================
    # Runtime Configuration
    # ========================================================

    threads, device_name = configure_runtime(
        threads,
        cpu_max,
        device_name
    )

    if num_episodes <= 0:
        raise ValueError(
            "num_episodes must be positive."
        )

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be positive."
        )

    if memory_size < batch_size:
        raise ValueError(
            "memory_size must be >= batch_size."
        )

    if checkpoint_interval <= 0:
        raise ValueError(
            "checkpoint_interval must be positive."
        )

    if eval_episodes <= 0:
        raise ValueError(
            "eval_episodes must be positive."
        )

    # ========================================================
    # Algorithm Name
    # ========================================================

    algorithm = (
        "Double DQN"
        if double_dqn
        else "DQN"
    )

    # ========================================================
    # Output Directory
    # ========================================================

    if output_dir:

        output = Path(
            output_dir
        )

    else:

        prefix = (
            "ddqn"
            if double_dqn
            else "dqn"
        )

        output = (
            Path("runs")
            / (
                prefix
                + "_"
                + datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )
            )
        )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prevent accidental overwrite
    if (
        (output / "training_metrics.csv").exists()
        or any(
            output.glob("*.pt")
        )
    ):
        raise FileExistsError(
            f"Output directory already contains "
            f"training data: {output}"
        )

    checkpoint_dir = (
        output / "checkpoints"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # Seeds
    # ========================================================

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )

    # ========================================================
    # Environment
    # ========================================================

    env = make_env(
        render=render,
        state_dim=12,
        max_steps=max_steps
    )

    env.action_space.seed(
        seed
    )

    # ========================================================
    # Agent
    # ========================================================

    agent = DQNAgent(
        state_dim=12,
        action_dim=2,

        hidden_dim=hidden_dim,

        lr=learning_rate,

        gamma=gamma,

        memory_size=memory_size,

        tau=tau,

        device_name=device_name,

        double_dqn=double_dqn
    )

    # ========================================================
    # Config
    # ========================================================

    config = {
        "algorithm": algorithm,

        "double_dqn": double_dqn,

        "num_episodes": num_episodes,

        "seed": seed,

        "batch_size": batch_size,

        "hidden_dim": hidden_dim,

        "learning_rate": learning_rate,

        "gamma": gamma,

        "memory_size": memory_size,

        "tau": tau,

        "epsilon_start": epsilon_start,

        "epsilon_end": epsilon_end,

        "epsilon_decay": epsilon_decay,

        "learning_starts": learning_starts,

        "train_frequency": train_frequency,

        "max_steps": max_steps,

        "threads": threads,

        "cpu_max": cpu_max,

        "logical_cpus": (
            os.cpu_count() or 1
        ),

        "state_dim": 12,

        "action_dim": 2,

        "use_lidar": False,

        "normalize_obs": True,

        "render": render,

        "checkpoint_interval": (
            checkpoint_interval
        ),

        "eval_episodes": (
            eval_episodes
        ),

        "eval_seed": (
            eval_seed
        ),

        "device": str(
            agent.device
        )
    }

    (
        output / "config.json"
    ).write_text(
        json.dumps(
            config,
            indent=2
        ),
        encoding="utf-8"
    )

    # ========================================================
    # Training Logs
    # ========================================================

    rows = []

    eval_rows = []

    rewards_window = deque(
        maxlen=100
    )

    scores_window = deque(
        maxlen=100
    )

    epsilon = epsilon_start

    global_step = 0

    next_checkpoint = (
        checkpoint_interval
    )

    best_greedy_mean = (
        -float("inf")
    )

    best_training_score = 0

    started = time.monotonic()

    interrupted = False

    # ========================================================
    # CSV Fields
    # ========================================================

    training_fields = [
        "episode",
        "steps",
        "total_steps",
        "reward",
        "score",
        "avg_reward",
        "avg_score",
        "epsilon",
        "loss",
        "updates",
        "truncated",
        "elapsed_seconds"
    ]

    evaluation_fields = [
        "training_steps",
        "episode",
        "mean_score",
        "std_score",
        "median_score",
        "min_score",
        "max_score",
        "ci95_lower",
        "ci95_upper",
        "zero_score_rate",
        "score_ge_1_rate",
        "score_ge_5_rate",
        "mean_reward",
        "std_reward"
    ]

    # ========================================================
    # Print Header
    # ========================================================

    print()

    print(
        "=" * 70
    )

    print(
        f"Algorithm        : {algorithm}"
    )

    print(
        f"Network          : "
        f"12 -> {hidden_dim} -> "
        f"{hidden_dim} -> 2"
    )

    print(
        f"Device           : "
        f"{agent.device}"
    )

    print(
        f"Learning Rate    : "
        f"{learning_rate}"
    )

    print(
        f"Replay Memory    : "
        f"{memory_size:,}"
    )

    print(
        f"Training Seed    : "
        f"{seed}"
    )

    print(
        f"Checkpoint       : "
        f"{checkpoint_interval:,} steps"
    )

    print(
        f"Greedy Evaluation: "
        f"{eval_episodes} episodes"
    )

    print(
        f"Evaluation Seeds : "
        f"{eval_seed} - "
        f"{eval_seed + eval_episodes - 1}"
    )

    print(
        f"Output           : "
        f"{output.resolve()}"
    )

    print(
        "=" * 70
    )

    print()

    # ========================================================
    # Training
    # ========================================================

    try:

        with (
            output / "training_metrics.csv"
        ).open(
            "w",
            newline="",
            encoding="utf-8"
        ) as training_file, (
            output
            / "checkpoint_evaluation.csv"
        ).open(
            "w",
            newline="",
            encoding="utf-8"
        ) as eval_file:

            training_writer = csv.DictWriter(
                training_file,
                fieldnames=training_fields
            )

            training_writer.writeheader()

            eval_writer = csv.DictWriter(
                eval_file,
                fieldnames=evaluation_fields
            )

            eval_writer.writeheader()

            # =================================================
            # Episode Loop
            # =================================================

            for episode in range(
                1,
                num_episodes + 1
            ):

                state, info = env.reset(
                    seed=(
                        seed
                        if episode == 1
                        else None
                    )
                )

                reward_sum = 0.0

                loss_sum = 0.0

                updates = 0

                steps = 0

                truncated = False

                # =============================================
                # Environment Step Loop
                # =============================================

                while True:

                    action = agent.select_action(
                        state,
                        epsilon
                    )

                    (
                        next_state,
                        reward,
                        terminated,
                        truncated,
                        info
                    ) = env.step(
                        action
                    )

                    # -----------------------------------------
                    # Store experience
                    # -----------------------------------------

                    agent.step(
                        state,
                        action,
                        reward,
                        next_state,
                        terminated
                    )

                    global_step += 1

                    steps += 1

                    reward_sum += reward

                    # -----------------------------------------
                    # Train
                    # -----------------------------------------

                    if (
                        global_step
                        >= learning_starts
                        and
                        global_step
                        % train_frequency
                        == 0
                    ):

                        loss = agent.optimize(
                            batch_size
                        )

                        if loss is not None:

                            loss_sum += loss

                            updates += 1

                    state = next_state

                    # =========================================
                    # CHECKPOINT
                    # =========================================

                    if (
                        global_step
                        >= next_checkpoint
                    ):

                        checkpoint_steps = (
                            next_checkpoint
                        )

                        checkpoint_path = (
                            checkpoint_dir
                            / (
                                f"checkpoint_"
                                f"{checkpoint_steps}.pt"
                            )
                        )

                        # Save current model
                        agent.save(
                            checkpoint_path
                        )

                        print()

                        print(
                            "=" * 65
                        )

                        print(
                            f"Checkpoint reached: "
                            f"{checkpoint_steps:,} "
                            f"steps"
                        )

                        print(
                            f"Running "
                            f"{eval_episodes} "
                            f"Greedy evaluation "
                            f"episodes..."
                        )

                        # -------------------------------------
                        # Greedy Evaluation
                        # -------------------------------------

                        evaluation = (
                            evaluate_greedy(
                                agent=agent,
                                num_episodes=(
                                    eval_episodes
                                ),
                                seed=eval_seed,
                                max_steps=max_steps
                            )
                        )

                        evaluation_row = {
                            "training_steps": (
                                checkpoint_steps
                            ),
                            "episode": episode,
                            "mean_score": (
                                evaluation[
                                    "mean_score"
                                ]
                            ),
                            "std_score": (
                                evaluation[
                                    "std_score"
                                ]
                            ),
                            "median_score": (
                                evaluation[
                                    "median_score"
                                ]
                            ),
                            "min_score": (
                                evaluation[
                                    "min_score"
                                ]
                            ),
                            "max_score": (
                                evaluation[
                                    "max_score"
                                ]
                            ),
                            "ci95_lower": (
                                evaluation[
                                    "ci95_lower"
                                ]
                            ),
                            "ci95_upper": (
                                evaluation[
                                    "ci95_upper"
                                ]
                            ),
                            "zero_score_rate": (
                                evaluation[
                                    "zero_score_rate"
                                ]
                            ),
                            "score_ge_1_rate": (
                                evaluation[
                                    "score_ge_1_rate"
                                ]
                            ),
                            "score_ge_5_rate": (
                                evaluation[
                                    "score_ge_5_rate"
                                ]
                            ),
                            "mean_reward": (
                                evaluation[
                                    "mean_reward"
                                ]
                            ),
                            "std_reward": (
                                evaluation[
                                    "std_reward"
                                ]
                            )
                        }

                        eval_rows.append(
                            evaluation_row
                        )

                        eval_writer.writerow(
                            evaluation_row
                        )

                        eval_file.flush()

                        # -------------------------------------
                        # Save detailed JSON
                        # -------------------------------------

                        detail_json = {
                            "algorithm": algorithm,
                            "training_steps": (
                                checkpoint_steps
                            ),
                            "training_seed": seed,
                            "eval_seed": eval_seed,
                            "eval_episodes": (
                                eval_episodes
                            ),
                            **evaluation
                        }

                        (
                            checkpoint_dir
                            / (
                                f"evaluation_"
                                f"{checkpoint_steps}.json"
                            )
                        ).write_text(
                            json.dumps(
                                detail_json,
                                indent=2
                            ),
                            encoding="utf-8"
                        )

                        # -------------------------------------
                        # Best Greedy Model
                        # -------------------------------------

                        is_new_best = (
                            evaluation[
                                "mean_score"
                            ]
                            > best_greedy_mean
                        )

                        if is_new_best:

                            best_greedy_mean = (
                                evaluation[
                                    "mean_score"
                                ]
                            )

                            agent.save(
                                output
                                / "best_flappy_bird_dqn.pt"
                            )

                            print(
                                "NEW BEST GREEDY MODEL"
                            )

                        # -------------------------------------
                        # Print Results
                        # -------------------------------------

                        print(
                            f"Mean score : "
                            f"{evaluation['mean_score']:.3f}"
                        )

                        print(
                            f"Std score  : "
                            f"{evaluation['std_score']:.3f}"
                        )

                        print(
                            f"Median     : "
                            f"{evaluation['median_score']:.3f}"
                        )

                        print(
                            f"Max score  : "
                            f"{evaluation['max_score']}"
                        )

                        print(
                            f"95% CI     : "
                            f"["
                            f"{evaluation['ci95_lower']:.3f}, "
                            f"{evaluation['ci95_upper']:.3f}"
                            f"]"
                        )

                        print(
                            f"Zero score : "
                            f"{evaluation['zero_score_rate'] * 100:.1f}%"
                        )

                        print(
                            f"Best greedy mean so far: "
                            f"{best_greedy_mean:.3f}"
                        )

                        print(
                            "=" * 65
                        )

                        # -------------------------------------
                        # Update Plot
                        # -------------------------------------

                        plot_checkpoint_evaluation(
                            eval_rows,
                            output
                            / "greedy_evaluation.png"
                        )

                        next_checkpoint += (
                            checkpoint_interval
                        )

                    # =========================================
                    # End Episode
                    # =========================================

                    if terminated or truncated:
                        break

                # =================================================
                # Episode Statistics
                # =================================================

                score = int(
                    info.get(
                        "score",
                        0
                    )
                )

                rewards_window.append(
                    reward_sum
                )

                scores_window.append(
                    score
                )

                avg_reward = float(
                    np.mean(
                        rewards_window
                    )
                )

                avg_score = float(
                    np.mean(
                        scores_window
                    )
                )

                mean_loss = (
                    loss_sum / updates
                    if updates
                    else 0.0
                )

                row = {
                    "episode": episode,

                    "steps": steps,

                    "total_steps": (
                        global_step
                    ),

                    "reward": (
                        reward_sum
                    ),

                    "score": score,

                    "avg_reward": (
                        avg_reward
                    ),

                    "avg_score": (
                        avg_score
                    ),

                    "epsilon": epsilon,

                    "loss": mean_loss,

                    "updates": updates,

                    "truncated": truncated,

                    "elapsed_seconds": (
                        time.monotonic()
                        - started
                    )
                }

                rows.append(
                    row
                )

                training_writer.writerow(
                    row
                )

                training_file.flush()

                best_training_score = max(
                    best_training_score,
                    score
                )

                # =================================================
                # Logging
                # =================================================

                if (
                    episode
                    % log_interval
                    == 0
                    or
                    episode
                    == num_episodes
                ):

                    print(
                        f"Episode "
                        f"{episode:5d} | "
                        f"Steps "
                        f"{global_step:9,d} | "
                        f"Reward "
                        f"{reward_sum:8.2f} | "
                        f"Score "
                        f"{score:4d} | "
                        f"Avg Score "
                        f"{avg_score:7.2f} | "
                        f"Epsilon "
                        f"{epsilon:.4f} | "
                        f"Loss "
                        f"{mean_loss:.5f}",
                        flush=True
                    )

                # =================================================
                # Epsilon Decay
                # =================================================

                epsilon = max(
                    epsilon_end,
                    epsilon
                    * epsilon_decay
                )

    except KeyboardInterrupt:

        interrupted = True

        print()

        print(
            "Training interrupted."
        )

        print(
            "Saving current model "
            "and completed results..."
        )

    # ========================================================
    # Final Save
    # ========================================================

    finally:

        env.close()

        agent.save(
            output
            / "flappy_bird_dqn_final.pt"
        )

        if rows:

            plot_training_metrics(
                rows,
                output
                / "training_performance.png"
            )

        if eval_rows:

            plot_checkpoint_evaluation(
                eval_rows,
                output
                / "greedy_evaluation.png"
            )

        summary = {
            "algorithm": algorithm,

            "double_dqn": (
                double_dqn
            ),

            "completed_episodes": (
                len(rows)
            ),

            "total_steps": (
                global_step
            ),

            "best_training_score": (
                best_training_score
            ),

            "best_greedy_mean": (
                None
                if best_greedy_mean
                == -float("inf")
                else best_greedy_mean
            ),

            "interrupted": (
                interrupted
            ),

            "elapsed_seconds": (
                time.monotonic()
                - started
            )
        }

        (
            output / "summary.json"
        ).write_text(
            json.dumps(
                summary,
                indent=2
            ),
            encoding="utf-8"
        )

    print()

    print(
        f"Saved results to:"
    )

    print(
        output.resolve()
    )

    return output


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=10000
    )

    parser.add_argument(
        "--output-dir"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--render",
        action="store_true"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=256
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99
    )

    parser.add_argument(
        "--memory-size",
        type=int,
        default=50000
    )

    parser.add_argument(
        "--tau",
        type=float,
        default=0.005
    )

    parser.add_argument(
        "--epsilon-start",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--epsilon-end",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--epsilon-decay",
        type=float,
        default=0.999
    )

    parser.add_argument(
        "--learning-starts",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--train-frequency",
        type=int,
        default=4
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=10000
    )

    parser.add_argument(
        "--log-interval",
        type=int,
        default=10
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100000
    )

    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=100
    )

    parser.add_argument(
        "--eval-seed",
        type=int,
        default=10000
    )

    parser.add_argument(
        "--double-dqn",
        action="store_true",
        help=(
            "Use Double DQN target calculation."
        )
    )

    cpu_options = (
        parser.add_mutually_exclusive_group()
    )

    cpu_options.add_argument(
        "--threads",
        type=int,
        default=1
    )

    cpu_options.add_argument(
        "--cpu-max",
        action="store_true"
    )

    parser.add_argument(
        "--device",
        dest="device_name",
        choices=(
            "auto",
            "cpu",
            "cuda",
            "mps"
        ),
        default="auto"
    )

    args = vars(
        parser.parse_args()
    )

    args["num_episodes"] = (
        args.pop(
            "episodes"
        )
    )

    if (
        args["device_name"]
        == "auto"
    ):

        args["device_name"] = None

    train(
        **args
    )


if __name__ == "__main__":
    main()