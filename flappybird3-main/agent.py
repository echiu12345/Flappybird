import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dqn import DQN
from experience_replay import ReplayMemory


# ============================================================
# Device
# ============================================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


class DQNAgent:
    """
    DQN / Double DQN Agent for Flappy Bird.

    Supports:
    - Experience Replay
    - Target Network
    - Soft Target Update
    - Huber Loss
    - Gradient Clipping
    - Standard DQN
    - Double DQN
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=256,
        lr=1e-4,
        gamma=0.99,
        memory_size=50000,
        tau=0.005,
        device_name=None,
        double_dqn=False,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.gamma = gamma
        self.tau = tau
        self.double_dqn = double_dqn

        # ----------------------------------------------------
        # Device
        # ----------------------------------------------------

        self.device = (
            torch.device(device_name)
            if device_name is not None
            else device
        )

        # ----------------------------------------------------
        # Policy Network
        # ----------------------------------------------------

        self.policy_dqn = DQN(
            state_dim,
            action_dim,
            hidden_dim
        ).to(self.device)

        # ----------------------------------------------------
        # Target Network
        # ----------------------------------------------------

        self.target_dqn = DQN(
            state_dim,
            action_dim,
            hidden_dim
        ).to(self.device)

        self.target_dqn.load_state_dict(
            self.policy_dqn.state_dict()
        )

        self.target_dqn.eval()

        # ----------------------------------------------------
        # Optimizer / Loss
        # ----------------------------------------------------

        self.optimizer = optim.Adam(
            self.policy_dqn.parameters(),
            lr=lr
        )

        self.loss_fn = nn.SmoothL1Loss()

        # ----------------------------------------------------
        # Replay Memory
        # ----------------------------------------------------

        self.memory = ReplayMemory(
            maxlen=memory_size
        )

    # ========================================================
    # Action Selection
    # ========================================================

    def select_action(
        self,
        state,
        epsilon=0.0
    ):
        """
        Epsilon-greedy action selection.
        """

        # Exploration
        if random.random() < epsilon:
            return random.randint(
                0,
                self.action_dim - 1
            )

        # Exploitation
        state_t = torch.FloatTensor(
            state
        ).unsqueeze(0).to(
            self.device
        )

        with torch.no_grad():

            q_values = self.policy_dqn(
                state_t
            )

        return q_values.argmax(
            dim=1
        ).item()

    # ========================================================
    # Store Experience
    # ========================================================

    def step(
        self,
        state,
        action,
        reward,
        next_state,
        terminated
    ):
        """
        Store one transition in replay memory.
        """

        self.memory.append(
            (
                np.array(
                    state,
                    copy=True
                ),
                action,
                reward,
                np.array(
                    next_state,
                    copy=True
                ),
                terminated
            )
        )

    # ========================================================
    # Optimization
    # ========================================================

    def optimize(
        self,
        batch_size
    ):
        """
        Sample replay memory and perform one gradient update.
        """

        if len(self.memory) < batch_size:
            return None

        # ----------------------------------------------------
        # Sample Batch
        # ----------------------------------------------------

        batch = self.memory.sample(
            batch_size
        )

        (
            states,
            actions,
            rewards,
            next_states,
            terminateds
        ) = zip(*batch)

        # ----------------------------------------------------
        # Convert to tensors
        # ----------------------------------------------------

        states_t = torch.FloatTensor(
            np.array(states)
        ).to(
            self.device
        )

        actions_t = torch.LongTensor(
            actions
        ).unsqueeze(1).to(
            self.device
        )

        rewards_t = torch.FloatTensor(
            rewards
        ).to(
            self.device
        )

        next_states_t = torch.FloatTensor(
            np.array(next_states)
        ).to(
            self.device
        )

        terminateds_t = torch.FloatTensor(
            terminateds
        ).to(
            self.device
        )

        # ----------------------------------------------------
        # Current Q(s, a)
        # ----------------------------------------------------

        current_q = self.policy_dqn(
            states_t
        ).gather(
            1,
            actions_t
        )

        # ====================================================
        # Target Q
        # ====================================================

        with torch.no_grad():

            # ------------------------------------------------
            # Double DQN
            #
            # Policy Network:
            #   selects the best next action
            #
            # Target Network:
            #   evaluates that selected action
            # ------------------------------------------------

            if self.double_dqn:

                next_actions = self.policy_dqn(
                    next_states_t
                ).argmax(
                    dim=1,
                    keepdim=True
                )

                next_q = self.target_dqn(
                    next_states_t
                ).gather(
                    1,
                    next_actions
                ).squeeze(1)

            # ------------------------------------------------
            # Standard DQN
            #
            # Target Network:
            #   selects AND evaluates the max action
            # ------------------------------------------------

            else:

                next_q = self.target_dqn(
                    next_states_t
                ).max(
                    dim=1
                )[0]

            # ------------------------------------------------
            # Bellman Target
            # ------------------------------------------------

            target_q = (
                rewards_t
                + (
                    1.0
                    - terminateds_t
                )
                * self.gamma
                * next_q
            )

        # ====================================================
        # Loss
        # ====================================================

        loss = self.loss_fn(
            current_q,
            target_q.unsqueeze(1)
        )

        # ====================================================
        # Gradient Update
        # ====================================================

        self.optimizer.zero_grad()

        loss.backward()

        # Prevent exploding gradients
        nn.utils.clip_grad_norm_(
            self.policy_dqn.parameters(),
            max_norm=1.0
        )

        self.optimizer.step()

        # ====================================================
        # Target Network Update
        # ====================================================

        self.soft_update()

        return loss.item()

    # ========================================================
    # Soft Target Update
    # ========================================================

    def soft_update(self):
        """
        Soft update:

        target =
            tau * policy
            + (1 - tau) * target
        """

        with torch.no_grad():

            for target_param, policy_param in zip(
                self.target_dqn.parameters(),
                self.policy_dqn.parameters()
            ):

                target_param.data.mul_(
                    1.0 - self.tau
                )

                target_param.data.add_(
                    self.tau
                    * policy_param.data
                )

    # ========================================================
    # Save / Load
    # ========================================================

    def save(
        self,
        filepath
    ):
        """
        Save policy network weights.
        """

        torch.save(
            self.policy_dqn.state_dict(),
            filepath
        )

    def load(
        self,
        filepath
    ):
        """
        Load policy weights and sync target network.
        """

        weights = torch.load(
            filepath,
            map_location=self.device,
            weights_only=True
        )

        self.policy_dqn.load_state_dict(
            weights
        )

        self.target_dqn.load_state_dict(
            weights
        )

    # ========================================================
    # Load Agent From Checkpoint
    # ========================================================

    @classmethod
    def from_checkpoint(
        cls,
        filepath,
        device_name=None
    ):
        """
        Infer network architecture from saved weights.

        For evaluation, Standard DQN / Double DQN distinction
        is not needed because action selection uses only the
        trained policy network.
        """

        weights = torch.load(
            filepath,
            map_location="cpu",
            weights_only=True
        )

        hidden_dim, state_dim = (
            weights[
                "model.0.weight"
            ].shape
        )

        action_dim = (
            weights[
                "model.4.weight"
            ].shape[0]
        )

        agent = cls(
            state_dim,
            action_dim,
            hidden_dim=hidden_dim,
            device_name=device_name
        )

        agent.policy_dqn.load_state_dict(
            weights
        )

        agent.target_dqn.load_state_dict(
            weights
        )

        agent.policy_dqn.eval()

        return agent