"""Unit tests for CPU/GPU thermal, RAM, VRAM, disk, NaN, and worker crash safeguards."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agents.d3qn_agent import D3QNAgent
from src.baselines.vanilla_dqn import VanillaDQNAgent
from src.utils.experiment import MODEL_CONFIGS, save_agent_checkpoint
from src.utils.hardware import auto_configure_parallelism, get_physical_cpu_cores, get_usable_cpu_cores
from src.utils.safeguards import (
    HardwareSafetyConfig,
    HardwareSafetyError,
    HardwareSafetyMonitor,
    check_module_weights_finite,
    configure_cuda_safety,
    format_health_snapshot,
    read_system_health,
)


def test_live_telemetry_and_parallelism() -> None:
    snap = read_system_health(REPO_ROOT)
    print(f"[PASS] Live telemetry: {format_health_snapshot(snap)}")
    phys = get_physical_cpu_cores()
    logical = get_usable_cpu_cores()
    w_train, t_train = auto_configure_parallelism("train")
    w_val, _ = auto_configure_parallelism("val")
    w_eval, _ = auto_configure_parallelism("eval", max_tasks=50)
    assert 1 <= w_train <= 6
    assert 1 <= w_val <= 3
    assert 1 <= w_eval <= 6
    print(
        f"[PASS] Safe parallelism (phys={phys}, logical={logical}): "
        f"train={w_train} (torch_threads={t_train}), val={w_val}, eval={w_eval}"
    )


def test_cpu_gpu_cooldown_hysteresis() -> None:
    # Simulate CPU hitting warn (87C), staying warm (81C), then cooling below resume (72C).
    snapshots = iter(
        [
            {"cpu_temp_c": 87.0, "gpu_temp_c": 65.0, "ram_percent": 50.0, "free_ram_gb": 8.0, "disk_free_gb": 10.0, "hw_thermal_slowdown": False},
            {"cpu_temp_c": 81.0, "gpu_temp_c": 64.0, "ram_percent": 50.0, "free_ram_gb": 8.0, "disk_free_gb": 10.0, "hw_thermal_slowdown": False},
            {"cpu_temp_c": 72.0, "gpu_temp_c": 60.0, "ram_percent": 50.0, "free_ram_gb": 8.0, "disk_free_gb": 10.0, "hw_thermal_slowdown": False},
        ]
    )
    slept: list[float] = []
    cfg = HardwareSafetyConfig(cpu_warn_c=85.0, cpu_resume_c=75.0, cooldown_step_s=1.0, max_cooldown_s=10.0)
    mon = HardwareSafetyMonitor(
        cfg,
        health_reader=lambda _p: next(snapshots),
        sleep_fn=lambda s: slept.append(s),
        log_fn=lambda _m: None,
    )
    res = mon.check_and_guard(stage="test-cpu-cooldown", force=True)
    assert mon.cooldown_events == 1
    assert len(slept) == 2
    assert res["cpu_temp_c"] == 72.0
    print("[PASS] CPU thermal hysteresis cooldown (87C -> 81C -> 72C).")


def test_gpu_critical_emergency_save_and_abort() -> None:
    saved = {"called": 0}
    cfg = HardwareSafetyConfig(
        gpu_warn_c=80.0, gpu_resume_c=70.0, gpu_crit_c=88.0, cooldown_step_s=1.0, max_cooldown_s=3.0
    )
    hot_snap = {
        "cpu_temp_c": 65.0,
        "gpu_temp_c": 91.0,
        "ram_percent": 50.0,
        "free_ram_gb": 8.0,
        "disk_free_gb": 10.0,
        "hw_thermal_slowdown": True,
    }
    mon = HardwareSafetyMonitor(
        cfg,
        health_reader=lambda _p: dict(hot_snap),
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )
    raised = False
    try:
        mon.check_and_guard(
            stage="test-gpu-crit",
            on_emergency_save=lambda: saved.__setitem__("called", saved["called"] + 1),
            force=True,
        )
    except HardwareSafetyError:
        raised = True
    assert raised, "Expected HardwareSafetyError on sustained critical GPU temperature"
    assert saved["called"] == 1, "Expected emergency save callback before halt"
    print("[PASS] GPU critical temp triggers emergency save and clean abort.")


def test_low_disk_and_ram_critical() -> None:
    cfg = HardwareSafetyConfig(min_free_disk_gb=2.0, cooldown_step_s=1.0, max_cooldown_s=2.0)
    mon = HardwareSafetyMonitor(
        cfg,
        health_reader=lambda _p: {
            "cpu_temp_c": 50.0, "gpu_temp_c": 45.0, "ram_percent": 40.0, "free_ram_gb": 8.0, "disk_free_gb": 0.5
        },
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )
    raised = False
    try:
        mon.check_and_guard(stage="test-disk", force=True)
    except HardwareSafetyError:
        raised = True
    assert raised, "Expected HardwareSafetyError on low disk space"
    print("[PASS] Low disk space guard aborts cleanly before file corruption.")


def test_nan_weight_and_vanilla_dqn_sync_guards() -> None:
    configure_cuda_safety(0.80)
    agent = D3QNAgent(state_dim=59, num_actions=8, hidden_dim=256, arch_version="v2", batch_size=4, buffer_capacity=32, device="cpu")
    assert check_module_weights_finite(agent.online_net)

    # Inject NaN reward to verify NaN-guard skips optimizer step without poisoning weights.
    for i in range(8):
        s = np.zeros(59, dtype=np.float32)
        m = np.zeros(8, dtype=np.float32)
        agent.store_transition(s, 0, float("nan") if i == 0 else 1.0, s, False, m, m)
    for _ in range(10):
        agent.train_step()
    assert check_module_weights_finite(agent.online_net), "NaN-guard failed to protect D3QN weights!"

    # Verify save_agent_checkpoint refuses to overwrite disk with NaN weights.
    with torch.no_grad():
        next(agent.online_net.parameters()).fill_(float("nan"))
    with tempfile.TemporaryDirectory() as tmp:
        refused = False
        try:
            save_agent_checkpoint(Path(tmp) / "bad.pt", agent, MODEL_CONFIGS["d3qn_proposed"], "resco_4x4", "mixed", 0, 1, 0.0)
        except ValueError:
            refused = True
        assert refused and not (Path(tmp) / "bad.pt").exists()

    # Verify VanillaDQN target sync works under batched act_batch (non-divisible batch size 96).
    vdqn = VanillaDQNAgent(state_dim=59, num_actions=8, hidden_dim=256, batch_size=4, buffer_capacity=64, target_sync_steps=5, device="cpu")
    for _ in range(16):
        vdqn.store_transition(np.random.randn(59).astype(np.float32), 0, 1.0, np.random.randn(59).astype(np.float32), 0.0)
    _ = vdqn.act_batch(np.zeros((96, 59), dtype=np.float32), epsilon=0.1, deterministic=False)
    for _ in range(5):
        vdqn.train_step()
    assert vdqn.train_steps == 5
    for p1, p2 in zip(vdqn.online_net.parameters(), vdqn.target_net.parameters()):
        assert torch.equal(p1, p2), "VanillaDQN target_net failed to sync at train_steps == target_sync_steps"
    print("[PASS] NaN gradient/checkpoint guards and VanillaDQN batched target-sync fix verified.")


def main() -> None:
    test_live_telemetry_and_parallelism()
    test_cpu_gpu_cooldown_hysteresis()
    test_gpu_critical_emergency_save_and_abort()
    test_low_disk_and_ram_critical()
    test_nan_weight_and_vanilla_dqn_sync_guards()
    print("\nAll CPU/GPU/RAM/disk/stability safeguard checks passed.")


if __name__ == "__main__":
    main()
