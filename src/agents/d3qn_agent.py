import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.agents.networks import DuelingQNetwork, VanillaQNetwork
from src.agents.replay_buffer import PrioritizedReplayBuffer


class D3QNAgent:
    def __init__(
        self,
        state_dim: int = 33,
        num_actions: int = 4,
        hidden_dim: int = 128,
        lr: float = 5e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        batch_size: int = 64,
        buffer_capacity: int = 100_000,
        per_alpha: float = 0.6,
        per_beta_start: float = 0.4,
        per_beta_frames: int = 100_000,
        dueling: bool = True,
        double_dqn: bool = True,
        grad_clip_norm: float = 10.0,
        arch_version: str = "v1",
        device: str | None = None,
    ):
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.hidden_dim = int(hidden_dim)
        self.arch_version = str(arch_version).strip().lower()
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.dueling = bool(dueling)
        self.double_dqn = bool(double_dqn)
        self.grad_clip_norm = float(grad_clip_norm)

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        net_cls = DuelingQNetwork if self.dueling else VanillaQNetwork
        self.online_net = net_cls(
            self.state_dim,
            self.num_actions,
            self.hidden_dim,
            arch_version=self.arch_version,
        ).to(self.device)
        self.target_net = copy.deepcopy(self.online_net).to(self.device)
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss(reduction="none")

        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=buffer_capacity,
            state_dim=self.state_dim,
            num_actions=self.num_actions,
            alpha=per_alpha,
            beta_start=per_beta_start,
            beta_frames=per_beta_frames,
        )
        self.train_steps = 0
        self.non_finite_skips = 0
        self.oom_recoveries = 0

    @torch.no_grad()
    def act(
        self, state: np.ndarray, action_mask: np.ndarray, epsilon: float = 0.0
    ) -> int:
        valid_actions = np.where(action_mask > -1e8)[0]
        if len(valid_actions) == 0:
            valid_actions = np.arange(self.num_actions)

        if epsilon > 0.0 and np.random.rand() < epsilon:
            return int(np.random.choice(valid_actions))

        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(action_mask, dtype=torch.float32, device=self.device).unsqueeze(0)

        q_values = self.online_net(state_t)
        masked_q = q_values + mask_t
        return int(torch.argmax(masked_q, dim=-1).item())

    @torch.no_grad()
    def act_batch(
        self,
        states: np.ndarray | torch.Tensor,
        action_masks: np.ndarray | torch.Tensor,
        epsilon: float = 0.0,
    ) -> np.ndarray:
        """Select masked epsilon-greedy actions for a batch of states in one forward pass."""
        if isinstance(states, torch.Tensor):
            states_t = states.to(device=self.device, dtype=torch.float32)
        else:
            states_t = torch.as_tensor(np.asarray(states, dtype=np.float32), dtype=torch.float32, device=self.device)

        if isinstance(action_masks, torch.Tensor):
            masks_t = action_masks.to(device=self.device, dtype=torch.float32)
            masks_np = action_masks.detach().cpu().numpy()
        else:
            masks_np = np.asarray(action_masks, dtype=np.float32)
            masks_t = torch.as_tensor(masks_np, dtype=torch.float32, device=self.device)

        if states_t.ndim == 1:
            states_t = states_t.unsqueeze(0)
            masks_t = masks_t.unsqueeze(0)
            masks_np = masks_np[None, :]

        batch_size = int(states_t.shape[0])
        if batch_size == 0:
            return np.empty((0,), dtype=np.int64)

        eps = float(epsilon)
        if eps > 0.0:
            explore_flags = np.random.rand(batch_size) < eps
        else:
            explore_flags = None

        if explore_flags is not None and bool(np.all(explore_flags)):
            actions = np.empty((batch_size,), dtype=np.int64)
        else:
            try:
                q_values = self.online_net(states_t)
                masked_q = q_values + masks_t
                actions = torch.argmax(masked_q, dim=-1).detach().cpu().numpy().astype(np.int64, copy=True)
            except torch.cuda.OutOfMemoryError:
                self.oom_recoveries += 1
                torch.cuda.empty_cache()
                q_values = self.online_net(states_t)
                masked_q = q_values + masks_t
                actions = torch.argmax(masked_q, dim=-1).detach().cpu().numpy().astype(np.int64, copy=True)

        if explore_flags is not None:
            for idx in np.flatnonzero(explore_flags):
                valid_actions = np.where(masks_np[idx] > -1e8)[0]
                if len(valid_actions) == 0:
                    valid_actions = np.arange(self.num_actions)
                actions[idx] = int(np.random.choice(valid_actions))

        return actions

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        mask: np.ndarray,
        next_mask: np.ndarray,
    ) -> None:
        self.replay_buffer.add(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            mask=mask,
            next_mask=next_mask,
        )

    def compute_target_and_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
        next_masks: torch.Tensor,
        is_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.double_dqn:
                online_next_q = self.online_net(next_states)
                masked_online_next_q = online_next_q + next_masks
                best_next_actions = masked_online_next_q.argmax(dim=-1, keepdim=True)
                masked_target_next_q = self.target_net(next_states) + next_masks
                target_next_q = masked_target_next_q.gather(1, best_next_actions).squeeze(1)
            else:
                masked_target_next_q = self.target_net(next_states) + next_masks
                target_next_q = masked_target_next_q.max(dim=-1).values

            y_t = rewards + self.gamma * (1.0 - dones) * target_next_q

        td_errors = y_t - current_q
        elementwise_loss = self.loss_fn(current_q, y_t)
        weighted_loss = (elementwise_loss * is_weights).mean()
        return weighted_loss, td_errors.detach(), y_t.detach()

    def soft_update_target(self) -> None:
        for target_param, online_param in zip(
            self.target_net.parameters(), self.online_net.parameters()
        ):
            target_param.data.copy_(
                self.tau * online_param.data + (1.0 - self.tau) * target_param.data
            )

    def train_step(self) -> dict[str, float] | None:
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = self.replay_buffer.sample(self.batch_size)
        for attempt in range(2):
            try:
                states = torch.as_tensor(batch["states"], dtype=torch.float32, device=self.device)
                actions = torch.as_tensor(batch["actions"], dtype=torch.int64, device=self.device)
                rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
                next_states = torch.as_tensor(batch["next_states"], dtype=torch.float32, device=self.device)
                dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)
                next_masks = torch.as_tensor(batch["next_masks"], dtype=torch.float32, device=self.device)
                is_weights = torch.as_tensor(batch["is_weights"], dtype=torch.float32, device=self.device)

                loss, td_errors, y_t = self.compute_target_and_loss(
                    states, actions, rewards, next_states, dones, next_masks, is_weights
                )
                if not (bool(torch.isfinite(loss).item()) and bool(torch.isfinite(td_errors).all().item())):
                    self.optimizer.zero_grad(set_to_none=True)
                    self.non_finite_skips += 1
                    print(
                        f"[SAFETY][NaN-GUARD] Skipping D3QN update due to non-finite loss/TD-error "
                        f"(skips={self.non_finite_skips}).",
                        flush=True,
                    )
                    return None

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.online_net.parameters(), self.grad_clip_norm
                )
                if not bool(torch.isfinite(grad_norm).item()):
                    self.optimizer.zero_grad(set_to_none=True)
                    self.non_finite_skips += 1
                    print(
                        f"[SAFETY][NaN-GUARD] Skipping D3QN optimizer step due to non-finite grad_norm "
                        f"(skips={self.non_finite_skips}).",
                        flush=True,
                    )
                    return None
                self.optimizer.step()

                self.replay_buffer.update_priorities(
                    batch["tree_indices"], td_errors.cpu().numpy()
                )
                self.soft_update_target()
                self.train_steps += 1

                return {
                    "loss": float(loss.item()),
                    "mean_td_error": float(td_errors.abs().mean().item()),
                    "mean_target_q": float(y_t.mean().item()),
                    "grad_norm": float(grad_norm.item()),
                    "per_beta": float(self.replay_buffer.current_beta()),
                }
            except torch.cuda.OutOfMemoryError:
                self.optimizer.zero_grad(set_to_none=True)
                self.oom_recoveries += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if attempt == 0:
                    print(
                        f"[SAFETY][CUDA-OOM] Cleared CUDA cache and retrying D3QN train_step "
                        f"(recoveries={self.oom_recoveries}).",
                        flush=True,
                    )
                    continue
                raise
        return None

    def save(self, filepath: str) -> None:
        torch.save(
            {
                "online_net": self.online_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "train_steps": self.train_steps,
                "dueling": self.dueling,
                "double_dqn": self.double_dqn,
                "arch_version": self.arch_version,
                "state_dim": self.state_dim,
                "hidden_dim": self.hidden_dim,
                "num_actions": self.num_actions,
            },
            filepath,
        )

    def load(self, filepath: str) -> None:
        ckpt = torch.load(filepath, map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(ckpt["online_net"])
        if "target_net" in ckpt:
            self.target_net.load_state_dict(ckpt["target_net"])
        else:
            self.target_net.load_state_dict(ckpt["online_net"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.train_steps = int(ckpt.get("train_steps", 0))