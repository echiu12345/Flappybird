"""Evaluate a saved DQN, with optional visible gameplay."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agent import DQNAgent
from environment import make_env


def play(
    model_path=None,
    render=True,
    num_episodes=20,
    seed=10000,
    max_steps=10000,
    output_json=None
):
    if num_episodes <= 0:
        raise ValueError("Episodes must be positive.")

    if max_steps <= 0:
        raise ValueError("max_steps must be positive.")

    # ---------------------------------------------------------
    # 1. Select model
    # ---------------------------------------------------------
    if model_path is None:
        # Search models inside runs/
        candidates = list(
            Path("runs").glob("*/best_flappy_bird_dqn.pt")
        )

        candidates += list(
            Path("runs").glob("*/flappy_bird_dqn_final.pt")
        )

        if candidates:
            # Find most recently modified run
            latest_run = max(
                candidates,
                key=lambda path: path.stat().st_mtime
            ).parent

            model = latest_run / "best_flappy_bird_dqn.pt"

            # If best model does not exist, use final model
            if not model.exists():
                model = latest_run / "flappy_bird_dqn_final.pt"

        else:
            # Legacy/root directory fallback
            model = Path("best_flappy_bird_dqn.pt")

            if not model.exists():
                model = Path("flappy_bird_dqn_final.pt")

    else:
        model = Path(model_path)

    if not model.is_file():
        raise FileNotFoundError(
            f"Model not found: {model}. "
            f"Train first or pass --model."
        )

    # ---------------------------------------------------------
    # 2. Load trained DQN
    # ---------------------------------------------------------
    torch.set_num_threads(1)

    agent = DQNAgent.from_checkpoint(model)

    env = make_env(
        render=render,
        state_dim=agent.state_dim,
        max_steps=max_steps
    )

    scores = []
    rewards = []
    lengths = []
    truncations = []

    print(
        f"Model: {model.resolve()} | "
        f"State dimensions: {agent.state_dim} | "
        f"Epsilon: 0"
    )

    # ---------------------------------------------------------
    # 3. Evaluation
    # ---------------------------------------------------------
    try:
        for episode in range(num_episodes):

            # Each episode uses a deterministic but different seed
            current_seed = seed + episode

            state, info = env.reset(seed=current_seed)

            reward_sum = 0.0
            steps = 0

            while True:

                # Greedy policy
                # epsilon = 0 → no random exploration
                action = agent.select_action(
                    state,
                    epsilon=0.0
                )

                state, reward, terminated, truncated, info = env.step(
                    action
                )

                reward_sum += reward
                steps += 1

                if terminated or truncated:
                    break

            score = int(
                info.get("score", 0)
            )

            scores.append(score)
            rewards.append(reward_sum)
            lengths.append(steps)
            truncations.append(bool(truncated))

            print(
                f"Episode {episode + 1:3d} | "
                f"Seed {current_seed:6d} | "
                f"Score {score:3d} | "
                f"Reward {reward_sum:7.2f} | "
                f"Steps {steps}"
                + (" | Time limit" if truncated else ""),
                flush=True
            )

    finally:
        env.close()

    # ---------------------------------------------------------
    # 4. Calculate evaluation statistics
    # ---------------------------------------------------------
    scores_np = np.asarray(scores, dtype=np.float64)
    rewards_np = np.asarray(rewards, dtype=np.float64)

    mean_score = float(
        np.mean(scores_np)
    )

    std_score = float(
        np.std(scores_np, ddof=1)
    ) if len(scores_np) > 1 else 0.0

    median_score = float(
        np.median(scores_np)
    )

    max_score = int(
        np.max(scores_np)
    )

    min_score = int(
        np.min(scores_np)
    )

    mean_reward = float(
        np.mean(rewards_np)
    )

    std_reward = float(
        np.std(rewards_np, ddof=1)
    ) if len(rewards_np) > 1 else 0.0

    # Standard error
    score_sem = (
        std_score / np.sqrt(len(scores_np))
        if len(scores_np) > 1
        else 0.0
    )

    # Approximate 95% confidence interval
    ci95_lower = mean_score - 1.96 * score_sem
    ci95_upper = mean_score + 1.96 * score_sem

    # Success statistics
    zero_score_count = int(
        np.sum(scores_np == 0)
    )

    zero_score_rate = float(
        zero_score_count / len(scores_np)
    )

    score_ge_1_rate = float(
        np.mean(scores_np >= 1)
    )

    score_ge_5_rate = float(
        np.mean(scores_np >= 5)
    )

    # ---------------------------------------------------------
    # 5. Create result dictionary
    # ---------------------------------------------------------
    result = {
        "model": str(model.resolve()),

        "seed": seed,

        "seed_range": [
            seed,
            seed + len(scores) - 1
        ],

        "episodes": len(scores),

        "mean_score": mean_score,
        "std_score": std_score,
        "median_score": median_score,
        "min_score": min_score,
        "max_score": max_score,

        "score_sem": float(score_sem),

        "score_ci95": [
            float(ci95_lower),
            float(ci95_upper)
        ],

        "zero_score_count": zero_score_count,
        "zero_score_rate": zero_score_rate,

        "score_ge_1_rate": score_ge_1_rate,
        "score_ge_5_rate": score_ge_5_rate,

        "mean_reward": mean_reward,
        "std_reward": std_reward,

        "scores": scores,
        "rewards": rewards,
        "steps": lengths,
        "truncated": truncations
    }

    # ---------------------------------------------------------
    # 6. Print summary
    # ---------------------------------------------------------
    print()
    print("=" * 50)
    print("Evaluation Summary")
    print("=" * 50)

    print(
        f"Model        : {model.resolve()}"
    )

    print(
        f"Episodes     : {len(scores)}"
    )

    print(
        f"Seed range   : "
        f"{seed} - {seed + len(scores) - 1}"
    )

    print(
        f"Mean score   : {mean_score:.3f}"
    )

    print(
        f"Std score    : {std_score:.3f}"
    )

    print(
        f"Median score : {median_score:.3f}"
    )

    print(
        f"Min score    : {min_score}"
    )

    print(
        f"Max score    : {max_score}"
    )

    print(
        f"95% CI       : "
        f"[{ci95_lower:.3f}, "
        f"{ci95_upper:.3f}]"
    )

    print(
        f"Zero score   : "
        f"{zero_score_count}/{len(scores)} "
        f"({zero_score_rate * 100:.1f}%)"
    )

    print(
        f"Score >= 1   : "
        f"{score_ge_1_rate * 100:.1f}%"
    )

    print(
        f"Score >= 5   : "
        f"{score_ge_5_rate * 100:.1f}%"
    )

    print(
        f"Mean reward  : {mean_reward:.3f}"
    )

    print(
        f"Std reward   : {std_reward:.3f}"
    )

    print("=" * 50)

    # ---------------------------------------------------------
    # 7. Save JSON
    # ---------------------------------------------------------
    if output_json:
        path = Path(output_json)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        path.write_text(
            json.dumps(
                result,
                indent=2
            ),
            encoding="utf-8"
        )

        print(
            f"Saved evaluation result to: "
            f"{path.resolve()}"
        )

    return result


# =============================================================
# Command Line Interface
# =============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--model",
        help=(
            "Path to model checkpoint. "
            "Default: best weights from the latest run, "
            "then final weights."
        )
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of evaluation episodes."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=10000,
        help="Starting environment seed."
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=10000,
        help="Maximum steps per episode."
    )

    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Disable visual rendering."
    )

    parser.add_argument(
        "--output-json",
        help="Save evaluation results to JSON."
    )

    args = parser.parse_args()

    play(
        model_path=args.model,
        render=not args.no_render,
        num_episodes=args.episodes,
        seed=args.seed,
        max_steps=args.max_steps,
        output_json=args.output_json
    )