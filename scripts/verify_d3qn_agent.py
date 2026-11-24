"""Unit tests for DuelingQNetwork, PrioritizedReplayBuffer, and D3QNAgent (v1 & v2)."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agents import D3QNAgent, DuelingQNetwork, PrioritizedReplayBuffer
from src.utils.contracts import load_default_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify D3QN network, PER buffer, and agent logic.")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs/default.json"))
    return parser.parse_args()


def test_dueling_network(state_dim: int, num_actions: int, hidden_dim: int, arch_version: str) -> None:
    batch_size = 32
    net = DuelingQNetwork(
        state_dim=state_dim,
        num_actions=num_actions,
        hidden_dim=hidden_dim,
        arch_version=arch_version,
    )
    if arch_version == "v2":
        ln_layers = [m for m in net.feature_layer if isinstance(m, nn.LayerNorm)]
        assert len(ln_layers) == 2, f"Expected 2 LayerNorm layers in v2 trunk, got {len(ln_layers)}"

    states = torch.randn(batch_size, state_dim)
    value, advantage = net.forward_streams(states)
    q_values = net(states)

    assert value.shape == (batch_size, 1), f"Expected {(batch_size, 1)}, got {value.shape}"
    assert advantage.shape == (batch_size, num_actions), f"Expected {(batch_size, num_actions)}, got {advantage.shape}"
    assert q_values.shape == (batch_size, num_actions), f"Expected {(batch_size, num_actions)}, got {q_values.shape}"

    expected_q = value + (advantage - advantage.mean(dim=-1, keepdim=True))
    assert torch.allclose(q_values, expected_q, atol=1e-6), "Dueling aggregation mismatch"
    assert torch.allclose(q_values.mean(dim=-1, keepdim=True), value, atol=1e-6), "Mean Q != V(s)"

    loss = q_values.sum()
    loss.backward()
    for name, param in net.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
    print(
        f"[PASS] DuelingQNetwork ({arch_version}, {state_dim}->{hidden_dim}->{num_actions}) "
        "forward, stream centering, and backward gradients."
    )


def test_prioritized_replay_buffer(state_dim: int, num_actions: int) -> None:
    np.random.seed(42)
    buf = PrioritizedReplayBuffer(
        capacity=16,
        state_dim=state_dim,
        num_actions=num_actions,
        alpha=0.6,
        beta_start=0.4,
    )

    for i in range(16):
        s = np.full(state_dim, float(i), dtype=np.float32)
        ns = np.full(state_dim, float(i + 1), dtype=np.float32)
        mask = np.full(num_actions, -1e9, dtype=np.float32)
        mask[0] = 0.0
        buf.add(
            s,
            action=i % num_actions,
            reward=float(i),
            next_state=ns,
            done=(i == 15),
            mask=mask,
            next_mask=mask,
        )

    assert len(buf) == 16
    buf.update_priorities(np.array([15]), np.array([100.0]))
    batch = buf.sample(batch_size=16)

    assert batch["states"].shape == (16, state_dim)
    assert batch["next_masks"].shape == (16, num_actions)
    assert np.all(batch["is_weights"] > 0.0) and np.all(batch["is_weights"] <= 1.0 + 1e-6)
    zero_hits = int(np.sum(batch["states"][:, 0] == 0.0))
    assert zero_hits > 5, f"Expected high-priority item 0 to dominate sample, got {zero_hits}/16"
    print(
        f"[PASS] PrioritizedReplayBuffer (state_dim={state_dim}, actions={num_actions}) "
        f"sampling & IS weights (high-priority hits={zero_hits}/16)."
    )


def test_masked_double_dqn_target(
    state_dim: int, num_actions: int, hidden_dim: int, arch_version: str
) -> None:
    agent = D3QNAgent(
        state_dim=state_dim,
        num_actions=num_actions,
        hidden_dim=hidden_dim,
        arch_version=arch_version,
        gamma=0.9,
        dueling=True,
        double_dqn=True,
        device="cpu",
    )
    batch_size = 8
    valid_action = min(2, num_actions - 1)

    states = torch.randn(batch_size, state_dim)
    actions = torch.zeros(batch_size, dtype=torch.int64)
    rewards = torch.ones(batch_size, dtype=torch.float32) * 2.0
    next_states = torch.randn(batch_size, state_dim)
    dones = torch.zeros(batch_size, dtype=torch.float32)

    next_masks = torch.full((batch_size, num_actions), -1e9, dtype=torch.float32)
    next_masks[:, valid_action] = 0.0

    with torch.no_grad():
        for p in agent.online_net.parameters():
            p.zero_()
        online_bias = torch.linspace(999.0, 10.0, num_actions)
        online_bias[valid_action] = 1.0
        agent.online_net.advantage_stream[-1].bias.copy_(online_bias)

        for p in agent.target_net.parameters():
            p.zero_()
        target_bias = torch.arange(1, num_actions + 1, dtype=torch.float32) * 100.0
        target_bias[valid_action] = 5.0
        agent.target_net.advantage_stream[-1].bias.copy_(target_bias)
        expected_q_valid = agent.target_net(next_states)[:, valid_action]

    is_weights = torch.ones(batch_size, dtype=torch.float32)
    loss, td_errors, y_t = agent.compute_target_and_loss(
        states, actions, rewards, next_states, dones, next_masks, is_weights
    )

    expected_y_t = rewards + 0.9 * expected_q_valid
    assert torch.allclose(y_t, expected_y_t, atol=1e-5), f"Target mismatch: {y_t} vs {expected_y_t}"
    assert not torch.isnan(loss) and not torch.isinf(loss), "Loss became NaN/Inf under -1e9 mask"

    # Verify both act() and act_batch() strictly respect -1e9 masks.
    chosen = agent.act(np.zeros(state_dim, dtype=np.float32), next_masks[0].numpy(), epsilon=0.5)
    assert chosen == valid_action, f"Expected masked act() to select {valid_action}, got {chosen}"

    batch_chosen = agent.act_batch(
        np.zeros((16, state_dim), dtype=np.float32),
        next_masks[:1].repeat(16, 1).numpy(),
        epsilon=0.5,
    )
    assert batch_chosen.shape == (16,)
    assert np.all(batch_chosen == valid_action), f"Expected all batch actions == {valid_action}, got {batch_chosen}"
    print("[PASS] Masked Double-DQN target Y_t, act(), and act_batch() valid-action selection.")


def test_training_convergence_and_checkpoint(
    state_dim: int, num_actions: int, hidden_dim: int, arch_version: str
) -> None:
    np.random.seed(7)
    torch.manual_seed(7)
    agent = D3QNAgent(
        state_dim=state_dim,
        num_actions=num_actions,
        hidden_dim=hidden_dim,
        arch_version=arch_version,
        batch_size=32,
        buffer_capacity=512,
        lr=1e-3,
        dueling=True,
        double_dqn=True,
    )

    for _ in range(256):
        s = np.random.randn(state_dim).astype(np.float32)
        ns = np.random.randn(state_dim).astype(np.float32)
        mask = np.zeros(num_actions, dtype=np.float32)
        mask[2:] = -1e9  # Actions 0 and 1 valid
        a = agent.act(s, mask, epsilon=0.5)
        optimal_a = 1 if s[0] > 0 else 0
        r = 1.0 if a == optimal_a else -1.0
        agent.store_transition(s, a, r, ns, done=True, mask=mask, next_mask=mask)

    losses = []
    for _ in range(150):
        metrics = agent.train_step()
        assert metrics is not None
        losses.append(metrics["loss"])

    assert np.mean(losses[-20:]) < np.mean(losses[:20]), (
        f"Expected loss decrease, got start={np.mean(losses[:20]):.4f} end={np.mean(losses[-20:]):.4f}"
    )

    # Verify deterministic act_batch matches element-wise act().
    test_states = np.random.randn(16, state_dim).astype(np.float32)
    test_masks = np.zeros((16, num_actions), dtype=np.float32)
    test_masks[:, 2:] = -1e9
    batched = agent.act_batch(test_states, test_masks, epsilon=0.0)
    singles = np.array([agent.act(test_states[i], test_masks[i], epsilon=0.0) for i in range(16)])
    assert np.array_equal(batched, singles), f"act_batch mismatch: {batched} vs {singles}"

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "d3qn_test.pt")
        agent.save(ckpt_path)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert raw["arch_version"] == arch_version
        assert int(raw["state_dim"]) == state_dim
        assert int(raw["hidden_dim"]) == hidden_dim
        assert int(raw["num_actions"]) == num_actions

        reloaded = D3QNAgent(
            state_dim=state_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            arch_version=arch_version,
        )
        reloaded.load(ckpt_path)
        assert reloaded.train_steps == 150
        for p1, p2 in zip(agent.online_net.parameters(), reloaded.online_net.parameters()):
            assert torch.equal(p1, p2), "Checkpoint parameter mismatch"

    print(
        f"[PASS] Synthetic training convergence (loss {np.mean(losses[:20]):.4f} -> {np.mean(losses[-20:]):.4f}) "
        "& metadata-preserving checkpointing."
    )


def main() -> None:
    args = parse_args()
    cfg = load_default_config(args.config)
    state_dim = int(cfg["observation"]["state_dim"])
    agent_cfg = cfg.get("agent", {})
    hidden_dim = int(agent_cfg.get("hidden_dim", 128))
    arch_version = str(agent_cfg.get("arch_version", cfg.get("arch_version", "v1"))).lower()
    num_actions = 8 if arch_version == "v2" else 4

    print(
        f"Running D3QN unit tests | config={Path(args.config).name} | "
        f"arch={arch_version} | state_dim={state_dim} | hidden_dim={hidden_dim} | num_actions={num_actions}"
    )
    test_dueling_network(state_dim, num_actions, hidden_dim, arch_version)
    test_prioritized_replay_buffer(state_dim, num_actions)
    test_masked_double_dqn_target(state_dim, num_actions, hidden_dim, arch_version)
    test_training_convergence_and_checkpoint(state_dim, num_actions, hidden_dim, arch_version)
    print("\nAll D3QN agent unit tests passed.")


if __name__ == "__main__":
    main()
