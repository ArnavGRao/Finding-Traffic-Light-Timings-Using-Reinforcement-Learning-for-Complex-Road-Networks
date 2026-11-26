"""Shared CLI specifications, environment builders, checkpointing, and rollout runners.

Note: sumo_rl is imported lazily inside build_experiment_env() so callers can run
configure_sumo_backend() before sumo_rl reads LIBSUMO_AS_TRACI.
"""

from __future__ import annotations

import csv
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.agents import D3QNAgent
from src.baselines.fixed_time import FixedTimeController
from src.baselines.max_pressure import MaxPressureController
from src.baselines.vanilla_dqn import VanillaDQNAgent
from src.env.wrapper import SafetyShieldedTrafficEnv
from src.utils.contracts import EPISODE_SUMMARY_COLUMNS, OBS_DIM, load_default_config
from src.utils.controllers import inspect_checkpoint_architecture
from src.utils.metrics import METRIC_COLUMNS, TraCIMetricsLogger
from src.utils.safeguards import check_module_weights_finite
from src.utils.telemetry import TelemetryRecorder

REPO_ROOT = Path(__file__).resolve().parents[2]

SEVEN_CORE_METRICS: tuple[str, ...] = (
    "avg_vehicle_delay_s_per_veh",
    "max_lane_wait_s",
    "lane_wait_variance_s2",
    "max_queue_vehicles",
    "throughput_veh_per_hr",
    "total_co2_g_per_km",
    "oscillation_switches_per_hr",
)

MASTER_SUMMARY_COLUMNS: tuple[str, ...] = (
    "network",
    "model",
    "model_name",
    "demand_regime",
    "n_seeds",
    "is_complete_50_seeds",
    "avg_vehicle_delay_s_per_veh_mean",
    "avg_vehicle_delay_s_per_veh_std",
    "max_lane_wait_s_mean",
    "max_lane_wait_s_std",
    "lane_wait_variance_s2_mean",
    "lane_wait_variance_s2_std",
    "max_queue_vehicles_mean",
    "max_queue_vehicles_std",
    "throughput_veh_per_hr_mean",
    "throughput_veh_per_hr_std",
    "total_co2_g_per_km_mean",
    "total_co2_g_per_km_std",
    "oscillation_switches_per_hr_mean",
    "oscillation_switches_per_hr_std",
)

MASTER_PER_SEED_COLUMNS: tuple[str, ...] = (
    "network",
    "model",
    "model_name",
    "demand_regime",
    "seed",
    "avg_vehicle_delay_s_per_veh",
    "max_lane_wait_s",
    "lane_wait_variance_s2",
    "max_queue_vehicles",
    "throughput_veh_per_hr",
    "total_co2_g_per_km",
    "oscillation_switches_per_hr",
)


@dataclass(frozen=True)
class ModelConfig:
    key: str
    display_name: str
    kind: str  # "fixed_time" | "max_pressure" | "vanilla_dqn" | "d3qn"
    use_shield: bool
    reward_mode: str
    dueling: bool = False
    double_dqn: bool = False
    requires_checkpoint: bool = False


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "fixed_time": ModelConfig(
        key="fixed_time",
        display_name="Fixed-Time (30s)",
        kind="fixed_time",
        use_shield=False,
        reward_mode="starvation",
        requires_checkpoint=False,
    ),
    "max_pressure": ModelConfig(
        key="max_pressure",
        display_name="Max-Pressure",
        kind="max_pressure",
        use_shield=False,
        reward_mode="starvation",
        requires_checkpoint=False,
    ),
    "max_pressure_shield": ModelConfig(
        key="max_pressure_shield",
        display_name="Max-Pressure + Shield",
        kind="max_pressure",
        use_shield=True,
        reward_mode="starvation",
        requires_checkpoint=False,
    ),
    "vanilla_dqn": ModelConfig(
        key="vanilla_dqn",
        display_name="Vanilla DQN",
        kind="vanilla_dqn",
        use_shield=False,
        reward_mode="queue_diff",
        requires_checkpoint=True,
    ),
    "vanilla_dqn_shield": ModelConfig(
        key="vanilla_dqn_shield",
        display_name="Vanilla DQN + Shield",
        kind="vanilla_dqn",
        use_shield=True,
        reward_mode="queue_diff",
        requires_checkpoint=True,
    ),
    "d3qn_base": ModelConfig(
        key="d3qn_base",
        display_name="Model A (D3QN Base)",
        kind="d3qn",
        use_shield=False,
        reward_mode="delay_diff",
        dueling=True,
        double_dqn=True,
        requires_checkpoint=True,
    ),
    "d3qn_shield": ModelConfig(
        key="d3qn_shield",
        display_name="Model B (D3QN + Shield)",
        kind="d3qn",
        use_shield=True,
        reward_mode="delay_diff",
        dueling=True,
        double_dqn=True,
        requires_checkpoint=True,
    ),
    "d3qn_starvation": ModelConfig(
        key="d3qn_starvation",
        display_name="Model C (D3QN + Starvation)",
        kind="d3qn",
        use_shield=False,
        reward_mode="starvation",
        dueling=True,
        double_dqn=True,
        requires_checkpoint=True,
    ),
    "d3qn_proposed": ModelConfig(
        key="d3qn_proposed",
        display_name="Model D (D3QN Proposed)",
        kind="d3qn",
        use_shield=True,
        reward_mode="starvation",
        dueling=True,
        double_dqn=True,
        requires_checkpoint=True,
    ),
}

MODEL_CHOICES = tuple(MODEL_CONFIGS.keys())
NETWORK_CHOICES = ("single_intersection", "resco_4x4")
DEMAND_CHOICES = ("balanced", "asymmetric", "tidal")

NETWORK_SPECS: dict[str, dict[str, Any]] = {
    "single_intersection": {
        "net_file": "networks/single_intersection/single-intersection.net.xml",
        "single_agent": True,
        "routes": {
            "balanced": "networks/single_intersection/demand_balanced_symmetric.rou.xml",
            "asymmetric": "networks/single_intersection/demand_asymmetric_peak_arterial.rou.xml",
            "tidal": "networks/single_intersection/demand_stepwise_tidal.rou.xml",
        },
    },
    "resco_4x4": {
        "net_file": "networks/resco_4x4/grid4x4.net.xml",
        "single_agent": False,
        "routes": {
            "balanced": "networks/resco_4x4/demand_balanced_symmetric.rou.xml",
            "asymmetric": "networks/resco_4x4/demand_asymmetric_peak_arterial.rou.xml",
            "tidal": "networks/resco_4x4/demand_stepwise_tidal.rou.xml",
        },
    },
}


def resolve_network_paths(
    network: str,
    demand: str,
    route_file_override: str | None = None,
) -> tuple[Path, Path, bool]:
    """Resolve network XML, route XML, and single_agent flag."""
    if network not in NETWORK_SPECS:
        raise ValueError(f"Unsupported network '{network}'. Expected one of {NETWORK_CHOICES}.")
    if demand not in DEMAND_CHOICES:
        raise ValueError(f"Unsupported demand '{demand}'. Expected one of {DEMAND_CHOICES}.")

    spec = NETWORK_SPECS[network]
    net_path = REPO_ROOT / spec["net_file"]
    route_path = (
        Path(route_file_override)
        if route_file_override is not None
        else REPO_ROOT / spec["routes"][demand]
    )
    if not net_path.exists():
        raise FileNotFoundError(f"Network file not found: {net_path}")
    if not route_path.exists():
        raise FileNotFoundError(f"Route file not found: {route_path}")
    return net_path, route_path, bool(spec["single_agent"])


def build_experiment_env(
    cfg: dict[str, Any],
    model_cfg: ModelConfig,
    network: str,
    demand: str,
    num_seconds: int,
    route_file_override: str | None = None,
    use_gui: bool = False,
    validate_contracts: bool = False,
    label: str | None = None,
    startup_retries: int = 3,
) -> SafetyShieldedTrafficEnv:
    """Create a SafetyShieldedTrafficEnv configured for the requested model, network, and demand."""
    import sumo_rl

    net_path, route_path, single_agent = resolve_network_paths(
        network, demand, route_file_override=route_file_override
    )

    last_exc: Exception | None = None
    for attempt in range(max(1, int(startup_retries))):
        try:
            base_env = sumo_rl.SumoEnvironment(
                net_file=str(net_path),
                route_file=str(route_path),
                single_agent=single_agent,
                use_gui=use_gui,
                num_seconds=int(num_seconds),
                delta_time=int(cfg["shield"]["delta_time_s"]),
                yellow_time=0,
                min_green=0,
                sumo_warnings=False,
                additional_sumo_cmd="--no-step-log true --duration-log.disable true",
            )
            if label is not None:
                base_env.label = f"{label}_{attempt}" if attempt > 0 else label
            return SafetyShieldedTrafficEnv(
                base_env,
                cfg=cfg,
                use_shield=model_cfg.use_shield,
                reward_mode=model_cfg.reward_mode,
                validate_contracts=validate_contracts,
            )
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < startup_retries:
                time.sleep(0.2 * (attempt + 1) + random.uniform(0.05, 0.25))

    assert last_exc is not None
    raise last_exc


def reset_env_with_retry(
    env: SafetyShieldedTrafficEnv,
    *,
    seed: int,
    retries: int = 3,
) -> tuple[Any, Any]:
    """Reset a SUMO environment with bounded retries for transient TraCI port collisions."""
    last_exc: Exception | None = None
    for attempt in range(max(1, int(retries))):
        try:
            if attempt > 0 and hasattr(env.unwrapped, "label"):
                env.unwrapped.label = f"{env.unwrapped.label}_r{attempt}"
            return env.reset(seed=int(seed))
        except Exception as exc:
            last_exc = exc
            try:
                env.close()
            except Exception:
                pass
            if attempt + 1 < retries:
                time.sleep(0.2 * (attempt + 1) + random.uniform(0.05, 0.25))
    assert last_exc is not None
    raise last_exc


def build_controller_or_agent(
    model_cfg: ModelConfig,
    num_actions: int,
    cfg: dict[str, Any],
    *,
    lr: float | None = None,
    gamma: float | None = None,
    tau: float | None = None,
    batch_size: int | None = None,
    buffer_capacity: int | None = None,
    eps_start: float | None = None,
    eps_end: float | None = None,
    eps_decay_steps: int | None = None,
    hidden_dim: int | None = None,
    grad_clip_norm: float | None = None,
    green_duration_s: float | None = None,
    device: str | None = None,
) -> Any:
    """Instantiate a baseline controller or trainable RL agent using config defaults."""
    agent_cfg = cfg.get("agent", {})
    state_dim = int(cfg["observation"]["state_dim"])
    resolved_hidden = int(hidden_dim if hidden_dim is not None else agent_cfg.get("hidden_dim", 256))
    resolved_lr = float(lr if lr is not None else agent_cfg.get("lr", 3e-4))
    resolved_gamma = float(gamma if gamma is not None else agent_cfg.get("gamma", 0.99))
    resolved_tau = float(tau if tau is not None else agent_cfg.get("tau", 0.001))
    resolved_per_alpha = float(agent_cfg.get("per_alpha", 0.4))
    resolved_batch = int(batch_size if batch_size is not None else agent_cfg.get("batch_size", 256))
    resolved_cap = int(buffer_capacity if buffer_capacity is not None else agent_cfg.get("buffer_capacity", 350_000))
    resolved_eps_start = float(eps_start if eps_start is not None else agent_cfg.get("eps_start", 1.0))
    resolved_eps_end = float(eps_end if eps_end is not None else agent_cfg.get("eps_end", 0.05))
    resolved_eps_decay = int(
        eps_decay_steps if eps_decay_steps is not None else agent_cfg.get("eps_decay_steps", 15_000)
    )
    resolved_grad_clip = float(
        grad_clip_norm if grad_clip_norm is not None else agent_cfg.get("grad_clip_norm", 10.0)
    )

    if model_cfg.kind == "fixed_time":
        green_s = (
            float(green_duration_s)
            if green_duration_s is not None
            else float(cfg["evaluation"]["fixed_time_green_s"])
        )
        return FixedTimeController(num_actions=num_actions, green_duration_s=green_s)
    if model_cfg.kind == "max_pressure":
        return MaxPressureController(min_green_s=float(cfg["shield"]["min_green_s"]))
    if model_cfg.kind == "vanilla_dqn":
        return VanillaDQNAgent(
            state_dim=state_dim,
            num_actions=num_actions,
            hidden_dim=resolved_hidden,
            lr=resolved_lr,
            gamma=resolved_gamma,
            batch_size=resolved_batch,
            buffer_capacity=resolved_cap,
            eps_start=resolved_eps_start,
            eps_end=resolved_eps_end,
            eps_decay_steps=resolved_eps_decay,
            device=device,
        )
    if model_cfg.kind == "d3qn":
        return D3QNAgent(
            state_dim=state_dim,
            num_actions=num_actions,
            hidden_dim=resolved_hidden,
            lr=resolved_lr,
            gamma=resolved_gamma,
            tau=resolved_tau,
            per_alpha=resolved_per_alpha,
            batch_size=resolved_batch,
            buffer_capacity=resolved_cap,
            dueling=model_cfg.dueling,
            double_dqn=model_cfg.double_dqn,
            grad_clip_norm=resolved_grad_clip,
            device=device,
        )
    raise ValueError(f"Unsupported model kind: {model_cfg.kind}")


def build_agent_from_checkpoint(
    checkpoint_path: str | Path,
    model_cfg: ModelConfig,
    num_actions: int,
    cfg: dict[str, Any],
    *,
    device: str = "cpu",
) -> tuple[Any, dict[str, Any]]:
    """Instantiate an RL agent matching a checkpoint's exact architecture and load its weights."""
    ckpt_meta = inspect_checkpoint_architecture(
        checkpoint_path,
        default_state_dim=int(cfg["observation"]["state_dim"]),
        default_num_actions=int(num_actions),
        default_hidden_dim=int(cfg.get("agent", {}).get("hidden_dim", 256)),
    )
    if model_cfg.kind == "d3qn":
        agent = D3QNAgent(
            state_dim=ckpt_meta["state_dim"],
            num_actions=ckpt_meta["num_actions"],
            hidden_dim=ckpt_meta["hidden_dim"],
            dueling=ckpt_meta.get("dueling", model_cfg.dueling),
            double_dqn=ckpt_meta.get("double_dqn", model_cfg.double_dqn),
            buffer_capacity=64,  # minimal allocation for evaluation-only workers
            device=device,
        )
    elif model_cfg.kind == "vanilla_dqn":
        agent = VanillaDQNAgent(
            state_dim=ckpt_meta["state_dim"],
            num_actions=ckpt_meta["num_actions"],
            hidden_dim=ckpt_meta["hidden_dim"],
            buffer_capacity=64,
            device=device,
        )
    else:
        raise ValueError(f"build_agent_from_checkpoint called on non-RL model kind: {model_cfg.kind}")

    load_agent_checkpoint(checkpoint_path, agent, model_cfg)
    agent.online_net.eval()
    return agent, ckpt_meta


def save_agent_checkpoint(
    filepath: str | Path,
    agent: Any,
    model_cfg: ModelConfig,
    network: str,
    demand: str,
    episode: int,
    global_step: int,
    best_reward: float,
) -> None:
    """Save an RL checkpoint atomically with full architecture metadata and finiteness check."""
    if hasattr(agent, "online_net") and not check_module_weights_finite(agent.online_net):
        raise ValueError(f"Refusing to save checkpoint {filepath}: online_net contains NaN/Inf weights.")

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    payload: dict[str, Any] = {
        "online_net": agent.online_net.state_dict(),
        "target_net": agent.target_net.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
        "episode": int(episode),
        "global_step": int(global_step),
        "best_reward": float(best_reward),
        "model": model_cfg.key,
        "network": network,
        "demand": demand,
        "state_dim": int(getattr(agent, "state_dim", OBS_DIM)),
        "hidden_dim": int(getattr(agent, "hidden_dim", 256)),
        "num_actions": int(getattr(agent, "num_actions", 4)),
    }
    if model_cfg.kind == "d3qn":
        payload.update(
            {
                "train_steps": int(agent.train_steps),
                "dueling": bool(agent.dueling),
                "double_dqn": bool(agent.double_dqn),
            }
        )
    elif model_cfg.kind == "vanilla_dqn":
        payload["step_count"] = int(agent.step_count)
        payload["train_steps"] = int(getattr(agent, "train_steps", 0))

    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, path)


def load_agent_checkpoint(
    filepath: str | Path,
    agent: Any,
    model_cfg: ModelConfig,
) -> dict[str, Any]:
    """Load an RL checkpoint into agent and return metadata (episode, global_step, best_reward)."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    device = getattr(agent, "device", "cpu")
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    agent.online_net.load_state_dict(ckpt["online_net"])
    if "target_net" in ckpt:
        agent.target_net.load_state_dict(ckpt["target_net"])
    else:
        agent.target_net.load_state_dict(ckpt["online_net"])
    if "optimizer" in ckpt and hasattr(agent, "optimizer"):
        try:
            agent.optimizer.load_state_dict(ckpt["optimizer"])
        except Exception:
            pass

    if model_cfg.kind == "d3qn":
        agent.train_steps = int(ckpt.get("train_steps", 0))
    elif model_cfg.kind == "vanilla_dqn":
        agent.step_count = int(ckpt.get("step_count", ckpt.get("global_step", 0)))
        agent.train_steps = int(ckpt.get("train_steps", 0))

    return {
        "episode": int(ckpt.get("episode", -1)),
        "global_step": int(ckpt.get("global_step", 0)),
        "best_reward": float(ckpt.get("best_reward", -float("inf"))),
        "state_dim": int(ckpt.get("state_dim", getattr(agent, "state_dim", OBS_DIM))),
        "hidden_dim": int(ckpt.get("hidden_dim", getattr(agent, "hidden_dim", 256))),
        "num_actions": int(ckpt.get("num_actions", getattr(agent, "num_actions", 4))),
    }


def append_csv_row(filepath: str | Path, fieldnames: list[str] | tuple[str, ...], row: dict[str, Any]) -> None:
    """Append a single CSV row (writing header if file is empty/missing) and flush to disk."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames))
        if write_header:
            writer.writeheader()
        writer.writerow({col: row[col] for col in fieldnames})
        stream.flush()
        os.fsync(stream.fileno())


def build_eval_row(
    metrics_summary: dict[str, Any],
    model_name: str,
    network: str,
    demand_regime: str,
    seed: int,
) -> dict[str, Any]:
    """Format a TraCIMetricsLogger summary into a row matching EPISODE_SUMMARY_COLUMNS."""
    row = {
        "model_name": model_name,
        "network": network,
        "demand_regime": demand_regime,
        "seed": int(seed),
    }
    for col in EPISODE_SUMMARY_COLUMNS:
        if col not in row:
            row[col] = float(metrics_summary[col])
    return row


def run_episode(
    env: SafetyShieldedTrafficEnv,
    controller: Any,
    model_cfg: ModelConfig,
    *,
    seed: int,
    train: bool = False,
    global_step: int = 0,
    warmup_steps: int = 500,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_steps: int = 25_000,
    updates_per_step: int = 1,
    record_telemetry: bool = False,
    episode_idx: int = 1,
) -> dict[str, Any]:
    """Run one SUMO episode (single- or multi-agent) with TraCIMetricsLogger attached."""
    obs_out, info_out = reset_env_with_retry(env, seed=seed)
    logger = TraCIMetricsLogger(env.unwrapped.sumo)
    env.set_substep_callback(logger.record_step)

    if env.is_multi_agent:
        obs_map = obs_out
        info_map = info_out
    else:
        obs_map = {env.ts_id: obs_out}
        info_map = {env.ts_id: info_out}

    recorder: TelemetryRecorder | None = None
    if record_telemetry and not env.is_multi_agent:
        recorder = TelemetryRecorder(
            episode=episode_idx,
            delta_time_s=env.delta_time_s,
            num_lanes=env.num_lanes,
        )
        recorder.reset(episode=episode_idx, initial_info=info_map[env.ts_id])

    ep_reward = 0.0
    losses: list[float] = []
    blocked_switches = 0
    decision_steps = 0
    epsilon = 0.0
    done = False
    use_batched_act = (
        env.is_multi_agent
        and model_cfg.kind in ("d3qn", "vanilla_dqn")
        and hasattr(controller, "act_batch")
    )
    last_info_map = info_map

    while not done:
        if train:
            decay_ratio = min(1.0, global_step / max(1, eps_decay_steps))
            epsilon = eps_start - decay_ratio * (eps_start - eps_end)

        if use_batched_act:
            obs_batch = np.stack([obs_map[tid] for tid in env.ts_ids], axis=0)
            mask_batch = np.stack([info_map[tid]["action_mask"] for tid in env.ts_ids], axis=0)
            if model_cfg.kind == "d3qn":
                actions_arr = controller.act_batch(
                    obs_batch,
                    mask_batch,
                    epsilon=epsilon if train else 0.0,
                )
            else:
                actions_arr = controller.act_batch(
                    obs_batch,
                    mask_batch,
                    epsilon=epsilon if train else 0.0,
                    deterministic=not train,
                )
            action_map = {tid: int(actions_arr[i]) for i, tid in enumerate(env.ts_ids)}
        else:
            action_map = {}
            for tid in env.ts_ids:
                obs = obs_map[tid]
                info = info_map[tid]
                if model_cfg.kind == "fixed_time":
                    action = int(controller.select_action(info))
                elif model_cfg.kind == "max_pressure":
                    action = int(controller.select_action(info, env))
                elif model_cfg.kind == "vanilla_dqn":
                    action = int(
                        controller.select_action(
                            obs,
                            action_mask=info["action_mask"],
                            deterministic=not train,
                            epsilon=epsilon if train else None,
                        )
                    )
                elif model_cfg.kind == "d3qn":
                    action = int(controller.act(obs, info["action_mask"], epsilon=epsilon if train else 0.0))
                else:
                    raise ValueError(f"Unsupported model kind: {model_cfg.kind}")
                action_map[tid] = action

        if env.is_multi_agent:
            next_obs_map, reward_map, term_map, trunc_map, next_info_map = env.step(action_map)
            done = bool(term_map["__all__"] or trunc_map["__all__"])
        else:
            tid = env.ts_id
            n_obs, rew, term, trunc, n_info = env.step(action_map[tid])
            next_obs_map = {tid: n_obs}
            reward_map = {tid: rew}
            next_info_map = {tid: n_info}
            done = bool(term or trunc)

        step_reward_sum = float(sum(reward_map.values()))
        ep_reward += step_reward_sum / max(1, len(env.ts_ids))

        if recorder is not None:
            recorder.record_step(next_info_map[env.ts_id], reward_map[env.ts_id], episode=episode_idx)

        for tid in env.ts_ids:
            if not next_info_map[tid]["mask_approved"]:
                blocked_switches += 1

            if train:
                if model_cfg.kind == "vanilla_dqn":
                    controller.store_transition(
                        obs_map[tid],
                        action_map[tid],
                        reward_map[tid],
                        next_obs_map[tid],
                        float(done),
                        next_action_mask=next_info_map[tid]["action_mask"],
                    )
                elif model_cfg.kind == "d3qn":
                    controller.store_transition(
                        obs_map[tid],
                        action_map[tid],
                        reward_map[tid],
                        next_obs_map[tid],
                        done,
                        info_map[tid]["action_mask"],
                        next_info_map[tid]["action_mask"],
                    )

        if train:
            n_updates = max(1, int(updates_per_step))
            if model_cfg.kind == "vanilla_dqn":
                if len(controller.replay) >= max(controller.batch_size, warmup_steps):
                    for _ in range(n_updates):
                        loss = controller.train_step()
                        if loss is not None:
                            losses.append(float(loss))
            elif model_cfg.kind == "d3qn":
                if len(controller.replay_buffer) >= max(controller.batch_size, warmup_steps):
                    for _ in range(n_updates):
                        metrics = controller.train_step()
                        if metrics is not None:
                            losses.append(float(metrics["loss"]))

        obs_map = next_obs_map
        info_map = next_info_map
        last_info_map = next_info_map
        decision_steps += 1
        global_step += 1

    env.set_substep_callback(None)
    summary = logger.summary()
    min_green_blocks = sum(int(last_info_map[tid].get("min_green_blocks", 0)) for tid in env.ts_ids)
    starvation_overrides = sum(int(last_info_map[tid].get("starvation_overrides", 0)) for tid in env.ts_ids)
    return {
        "total_reward": float(ep_reward),
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
        "epsilon": float(controller.current_epsilon() if model_cfg.kind == "vanilla_dqn" and train else epsilon),
        "blocked_switches": int(blocked_switches),
        "min_green_blocks": int(min_green_blocks),
        "starvation_overrides": int(starvation_overrides),
        "decision_steps": int(decision_steps),
        "global_step": int(global_step),
        "metrics_summary": summary,
        "recorder": recorder,
    }


def write_summary_aggregates_csv(
    rows: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Compute and write mean/std aggregates across completed per-seed evaluation rows."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "mean", "std"))
        for col in METRIC_COLUMNS:
            vals = [float(r[col]) for r in rows if col in r]
            if vals:
                writer.writerow((col, float(np.mean(vals)), float(np.std(vals))))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp_path, path)
    return path


def upsert_master_csvs(
    *,
    log_dir: str | Path,
    network: str,
    model_key: str,
    model_display_name: str,
    demand_regime: str,
    per_seed_rows: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Atomically upsert evaluation results into results_summary.csv and all_eval_per_seed.csv.

    Preserves rows from other networks, models, and demand regimes so separate regime
    invocations merge cleanly without overwriting each other.
    """
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "results_summary.csv"
    per_seed_path = out_dir / "all_eval_per_seed.csv"

    # 1. Upsert all_eval_per_seed.csv by (network, model, demand_regime, seed)
    per_seed_map: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    if per_seed_path.exists() and per_seed_path.stat().st_size > 0:
        with per_seed_path.open("r", newline="", encoding="utf-8") as stream:
            for existing in csv.DictReader(stream):
                try:
                    k = (
                        str(existing["network"]),
                        str(existing["model"]),
                        str(existing["demand_regime"]),
                        int(existing["seed"]),
                    )
                    per_seed_map[k] = dict(existing)
                except (KeyError, ValueError):
                    continue

    for row in per_seed_rows:
        seed_val = int(row["seed"])
        regime_val = str(row.get("demand_regime", demand_regime))
        merged = {
            "network": network,
            "model": model_key,
            "model_name": model_display_name,
            "demand_regime": regime_val,
            "seed": seed_val,
        }
        for metric in SEVEN_CORE_METRICS:
            merged[metric] = round(float(row[metric]), 4)
        per_seed_map[(network, model_key, regime_val, seed_val)] = merged

    ordered_per_seed = [
        per_seed_map[k]
        for k in sorted(per_seed_map.keys(), key=lambda x: (x[0], x[1], x[2], x[3]))
    ]
    tmp_ps = per_seed_path.with_suffix(".csv.tmp")
    with tmp_ps.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(MASTER_PER_SEED_COLUMNS))
        writer.writeheader()
        for r in ordered_per_seed:
            writer.writerow({col: r.get(col, "") for col in MASTER_PER_SEED_COLUMNS})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp_ps, per_seed_path)

    # 2. Upsert results_summary.csv by (network, model, demand_regime)
    summary_rows_existing: list[dict[str, Any]] = []
    if summary_path.exists() and summary_path.stat().st_size > 0:
        with summary_path.open("r", newline="", encoding="utf-8") as stream:
            summary_rows_existing = list(csv.DictReader(stream))

    summary_key = (network, model_key, demand_regime)
    n_seeds = len(per_seed_rows)
    new_summary_row: dict[str, Any] = {
        "network": network,
        "model": model_key,
        "model_name": model_display_name,
        "demand_regime": demand_regime,
        "n_seeds": n_seeds,
        "is_complete_50_seeds": int(n_seeds >= 50),
    }
    for metric in SEVEN_CORE_METRICS:
        vals = [float(r[metric]) for r in per_seed_rows if metric in r]
        new_summary_row[f"{metric}_mean"] = round(float(np.mean(vals)), 4) if vals else 0.0
        new_summary_row[f"{metric}_std"] = round(float(np.std(vals)), 4) if vals else 0.0

    replaced = False
    updated_summary: list[dict[str, Any]] = []
    for existing in summary_rows_existing:
        ekey = (
            str(existing.get("network", "")),
            str(existing.get("model", "")),
            str(existing.get("demand_regime", "")),
        )
        if ekey == summary_key:
            updated_summary.append(new_summary_row)
            replaced = True
        else:
            updated_summary.append(existing)
    if not replaced:
        updated_summary.append(new_summary_row)

    tmp_sum = summary_path.with_suffix(".csv.tmp")
    with tmp_sum.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(MASTER_SUMMARY_COLUMNS))
        writer.writeheader()
        for r in updated_summary:
            writer.writerow({col: r.get(col, "") for col in MASTER_SUMMARY_COLUMNS})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp_sum, summary_path)

    return summary_path, per_seed_path
