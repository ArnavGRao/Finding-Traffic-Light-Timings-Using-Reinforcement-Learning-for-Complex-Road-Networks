import torch
import torch.nn as nn


class VanillaQNetwork(nn.Module):
    def __init__(
        self,
        state_dim: int = 33,
        num_actions: int = 4,
        hidden_dim: int = 128,
        arch_version: str = "v1",
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.hidden_dim = int(hidden_dim)
        self.arch_version = str(arch_version)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.num_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class DuelingQNetwork(nn.Module):
    def __init__(
        self,
        state_dim: int = 33,
        num_actions: int = 4,
        hidden_dim: int = 128,
        arch_version: str = "v1",
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.hidden_dim = int(hidden_dim)
        self.arch_version = str(arch_version).strip().lower()

        if self.arch_version == "v2":
            self.feature_layer = nn.Sequential(
                nn.Linear(self.state_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.ReLU(),
            )
        elif self.arch_version == "v1":
            self.feature_layer = nn.Sequential(
                nn.Linear(self.state_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
            )
        else:
            raise ValueError(
                f"Unsupported arch_version '{arch_version}'. Expected 'v1' or 'v2'."
            )

        stream_dim = max(1, self.hidden_dim // 2)
        self.value_stream = nn.Sequential(
            nn.Linear(self.hidden_dim, stream_dim),
            nn.ReLU(),
            nn.Linear(stream_dim, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(self.hidden_dim, stream_dim),
            nn.ReLU(),
            nn.Linear(stream_dim, self.num_actions),
        )

    def forward_streams(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.feature_layer(state)
        value = self.value_stream(features)          # (batch, 1)
        advantage = self.advantage_stream(features)  # (batch, num_actions)
        return value, advantage

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        value, advantage = self.forward_streams(state)
        q_values = value + (advantage - advantage.mean(dim=-1, keepdim=True))
        return q_values