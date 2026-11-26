import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, state_dim: int = 59, num_actions: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Preallocated NumPy ring buffer for O(1) uniform mini-batch sampling."""

    def __init__(self, capacity: int = 350_000, state_dim: int = 59, num_actions: int = 4):
        self.capacity = max(1, int(capacity))
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.next_action_masks = np.zeros((self.capacity, self.num_actions), dtype=np.float32)
        self.write_idx = 0
        self.size = 0

    def push(self, state, action, reward, next_state, done, next_action_mask=None):
        idx = self.write_idx
        self.states[idx] = state
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_states[idx] = next_state
        self.dones[idx] = float(done)
        if next_action_mask is None:
            self.next_action_masks[idx].fill(0.0)
        else:
            self.next_action_masks[idx] = np.asarray(next_action_mask, dtype=np.float32)
        self.write_idx = (idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            self.next_action_masks[indices],
        )

    def __len__(self) -> int:
        return self.size


class VanillaDQNAgent:
    """Single-stream DQN baseline optimizing halting queues with optional action-mask shielding."""

    def __init__(
        self,
        state_dim: int = 59,
        num_actions: int = 4,
        hidden_dim: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        batch_size: int = 256,
        buffer_capacity: int = 350_000,
        target_sync_steps: int = 1000,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 15_000,
        device: str | None = None,
    ):
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.hidden_dim = int(hidden_dim)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.target_sync_steps = max(1, int(target_sync_steps))
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_steps = max(1, int(eps_decay_steps))
        self.step_count = 0
        self.train_steps = 0
        self.non_finite_skips = 0
        self.oom_recoveries = 0

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.online_net = QNetwork(self.state_dim, self.num_actions, self.hidden_dim).to(self.device)
        self.target_net = QNetwork(self.state_dim, self.num_actions, self.hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(
            capacity=buffer_capacity, state_dim=self.state_dim, num_actions=self.num_actions
        )

    def current_epsilon(self) -> float:
        frac = min(1.0, self.step_count / max(1, self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray | None = None,
        deterministic: bool = False,
        epsilon: float | None = None,
    ) -> int:
        eps = 0.0 if deterministic else (self.current_epsilon() if epsilon is None else float(epsilon))
        if not deterministic:
            self.step_count += 1
        mask_arr = np.asarray(action_mask, dtype=np.float32) if action_mask is not None else None
        if random.random() < eps:
            if mask_arr is not None:
                valid = np.flatnonzero(mask_arr > -1e5)
                if len(valid) > 0:
                    return int(valid[random.randrange(len(valid))])
            return random.randrange(self.num_actions)
        with torch.no_grad():
            state_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.online_net(state_t)
            if mask_arr is not None:
                mask_t = torch.as_tensor(mask_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
                q_values = q_values + mask_t
            return int(torch.argmax(q_values, dim=1).item())

    @torch.no_grad()
    def act_batch(
        self,
        states: np.ndarray | torch.Tensor,
        action_masks: np.ndarray | torch.Tensor | None = None,
        epsilon: float | None = None,
        deterministic: bool = False,
    ) -> np.ndarray:
        """Select epsilon-greedy actions for a batch of states, honoring optional action masks."""
        if isinstance(states, torch.Tensor):
            states_t = states.to(device=self.device, dtype=torch.float32)
        else:
            states_t = torch.as_tensor(np.asarray(states, dtype=np.float32), dtype=torch.float32, device=self.device)
        if states_t.ndim == 1:
            states_t = states_t.unsqueeze(0)
        batch_size = int(states_t.shape[0])
        if batch_size == 0:
            return np.empty((0,), dtype=np.int64)

        masks_np: np.ndarray | None = None
        masks_t: torch.Tensor | None = None
        if action_masks is not None:
            if isinstance(action_masks, torch.Tensor):
                masks_t = action_masks.to(device=self.device, dtype=torch.float32)
                if masks_t.ndim == 1:
                    masks_t = masks_t.unsqueeze(0)
                masks_np = masks_t.detach().cpu().numpy()
            else:
                masks_np = np.asarray(action_masks, dtype=np.float32)
                if masks_np.ndim == 1:
                    masks_np = masks_np[None, :]
                masks_t = torch.as_tensor(masks_np, dtype=torch.float32, device=self.device)

        eps = 0.0 if deterministic else (self.current_epsilon() if epsilon is None else float(epsilon))
        if not deterministic:
            self.step_count += batch_size

        try:
            q_values = self.online_net(states_t)
            if masks_t is not None:
                q_values = q_values + masks_t
            actions = torch.argmax(q_values, dim=-1).detach().cpu().numpy().astype(np.int64, copy=True)
        except torch.cuda.OutOfMemoryError:
            self.oom_recoveries += 1
            torch.cuda.empty_cache()
            q_values = self.online_net(states_t)
            if masks_t is not None:
                q_values = q_values + masks_t
            actions = torch.argmax(q_values, dim=-1).detach().cpu().numpy().astype(np.int64, copy=True)
        if eps > 0.0:
            explore_flags = np.random.rand(batch_size) < eps
            if masks_np is None:
                n_exp = int(np.sum(explore_flags))
                if n_exp > 0:
                    actions[explore_flags] = np.random.randint(0, self.num_actions, size=n_exp, dtype=np.int64)
            else:
                for idx in np.flatnonzero(explore_flags):
                    valid = np.flatnonzero(masks_np[idx] > -1e5)
                    if len(valid) > 0:
                        actions[idx] = int(valid[np.random.randint(0, len(valid))])
                    else:
                        actions[idx] = int(np.random.randint(0, self.num_actions))
        return actions

    def store_transition(self, state, action, reward, next_state, done, next_action_mask=None) -> None:
        self.replay.push(state, action, reward, next_state, done, next_action_mask=next_action_mask)

    def train_step(self) -> float | None:
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, next_masks = self.replay.sample(self.batch_size)
        for attempt in range(2):
            try:
                states_t = torch.as_tensor(states, device=self.device)
                actions_t = torch.as_tensor(actions, device=self.device).unsqueeze(1)
                rewards_t = torch.as_tensor(rewards, device=self.device)
                next_states_t = torch.as_tensor(next_states, device=self.device)
                dones_t = torch.as_tensor(dones, device=self.device)
                next_masks_t = torch.as_tensor(next_masks, device=self.device)

                q_pred = self.online_net(states_t).gather(1, actions_t).squeeze(1)
                with torch.no_grad():
                    masked_next_q = self.target_net(next_states_t) + next_masks_t
                    max_next_q = masked_next_q.max(dim=1).values
                    q_target = rewards_t + self.gamma * (1.0 - dones_t) * max_next_q

                loss = F.smooth_l1_loss(q_pred, q_target)
                if not bool(torch.isfinite(loss).item()):
                    self.optimizer.zero_grad(set_to_none=True)
                    self.non_finite_skips += 1
                    print(
                        f"[SAFETY][NaN-GUARD] Skipping VanillaDQN update due to non-finite loss "
                        f"(skips={self.non_finite_skips}).",
                        flush=True,
                    )
                    return None

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
                if not bool(torch.isfinite(grad_norm).item()):
                    self.optimizer.zero_grad(set_to_none=True)
                    self.non_finite_skips += 1
                    print(
                        f"[SAFETY][NaN-GUARD] Skipping VanillaDQN optimizer step due to non-finite grad_norm "
                        f"(skips={self.non_finite_skips}).",
                        flush=True,
                    )
                    return None
                self.optimizer.step()

                self.train_steps += 1
                if self.train_steps % self.target_sync_steps == 0:
                    self.target_net.load_state_dict(self.online_net.state_dict())

                return float(loss.item())
            except torch.cuda.OutOfMemoryError:
                self.optimizer.zero_grad(set_to_none=True)
                self.oom_recoveries += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if attempt == 0:
                    print(
                        f"[SAFETY][CUDA-OOM] Cleared CUDA cache and retrying VanillaDQN train_step "
                        f"(recoveries={self.oom_recoveries}).",
                        flush=True,
                    )
                    continue
                raise
        return None

    def save(self, path: str) -> None:
        torch.save(
            {
                "online_net": self.online_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step_count": self.step_count,
                "train_steps": self.train_steps,
                "state_dim": self.state_dim,
                "hidden_dim": self.hidden_dim,
                "num_actions": self.num_actions,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.step_count = int(ckpt["step_count"])
        self.train_steps = int(ckpt.get("train_steps", 0))
