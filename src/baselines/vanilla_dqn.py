import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 128):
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
    def __init__(self, capacity: int = 50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class VanillaDQNAgent:
    """Single-stream DQN baseline optimizing queue-length difference without action masking."""

    def __init__(
        self,
        state_dim: int = 33,
        num_actions: int = 4,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        batch_size: int = 64,
        buffer_capacity: int = 50_000,
        target_sync_steps: int = 200,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 5_000,
        device: str | None = None,
    ):
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.hidden_dim = int(hidden_dim)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync_steps = target_sync_steps
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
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
        self.replay = ReplayBuffer(capacity=buffer_capacity)

    def current_epsilon(self) -> float:
        frac = min(1.0, self.step_count / max(1, self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> int:
        eps = 0.0 if deterministic else self.current_epsilon()
        self.step_count += 1
        if random.random() < eps:
            return random.randrange(self.num_actions)
        with torch.no_grad():
            state_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.online_net(state_t)
            return int(torch.argmax(q_values, dim=1).item())

    @torch.no_grad()
    def act_batch(
        self,
        states: np.ndarray | torch.Tensor,
        action_masks: np.ndarray | torch.Tensor | None = None,
        epsilon: float | None = None,
        deterministic: bool = False,
    ) -> np.ndarray:
        """Select unmasked epsilon-greedy actions for a batch of states in one forward pass."""
        if isinstance(states, torch.Tensor):
            states_t = states.to(device=self.device, dtype=torch.float32)
        else:
            states_t = torch.as_tensor(np.asarray(states, dtype=np.float32), dtype=torch.float32, device=self.device)
        if states_t.ndim == 1:
            states_t = states_t.unsqueeze(0)
        batch_size = int(states_t.shape[0])
        if batch_size == 0:
            return np.empty((0,), dtype=np.int64)

        eps = 0.0 if deterministic else (self.current_epsilon() if epsilon is None else float(epsilon))
        if not deterministic:
            self.step_count += batch_size

        try:
            q_values = self.online_net(states_t)
            actions = torch.argmax(q_values, dim=-1).detach().cpu().numpy().astype(np.int64, copy=True)
        except torch.cuda.OutOfMemoryError:
            self.oom_recoveries += 1
            torch.cuda.empty_cache()
            q_values = self.online_net(states_t)
            actions = torch.argmax(q_values, dim=-1).detach().cpu().numpy().astype(np.int64, copy=True)
        if eps > 0.0:
            explore_flags = np.random.rand(batch_size) < eps
            n_exp = int(np.sum(explore_flags))
            if n_exp > 0:
                actions[explore_flags] = np.random.randint(0, self.num_actions, size=n_exp, dtype=np.int64)
        return actions

    def store_transition(self, state, action, reward, next_state, done) -> None:
        self.replay.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)
        for attempt in range(2):
            try:
                states_t = torch.as_tensor(states, device=self.device)
                actions_t = torch.as_tensor(actions, device=self.device).unsqueeze(1)
                rewards_t = torch.as_tensor(rewards, device=self.device)
                next_states_t = torch.as_tensor(next_states, device=self.device)
                dones_t = torch.as_tensor(dones, device=self.device)

                q_pred = self.online_net(states_t).gather(1, actions_t).squeeze(1)
                with torch.no_grad():
                    max_next_q = self.target_net(next_states_t).max(dim=1).values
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