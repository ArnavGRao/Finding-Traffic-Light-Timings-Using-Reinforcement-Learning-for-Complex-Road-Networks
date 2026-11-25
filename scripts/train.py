"""Unified training CLI for baseline and D3QN ablation traffic signal models.

Supports:
- Pre-import LIBSUMO_AS_TRACI bootstrap (--backend auto|libsumo|traci)
- Native Windows/Linux/macOS K-worker 'spawn' SUMO rollout pool (--workers auto|K)
- Single batched GPU forward pass per step across all 16*K junctions
- Parallel 3-regime deterministic validation via 'spawn' ProcessPoolExecutor
- Full v1 (configs/default.json) and v2 (configs/resco_4x4_v2.json) compatibility
"""

from __future__ import annotations

import argparse
import gc
import multiprocessing
import os
import shutil
import signal
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import only stdlib/psutil hardware utilities before backend & thread bootstrap.
from src.utils.hardware import (
    auto_configure_parallelism,
    cleanup_sumo_processes,
    configure_sumo_backend,
    configure_worker_threads,
    resolve_workers_arg,
)
from src.utils.safeguards import (
    HardwareSafetyMonitor,
    add_safety_cli_args,
    build_safety_config_from_args,
    configure_cuda_safety,
    format_health_snapshot,
    lower_worker_priority,
)

MODEL_CHOICES: tuple[str, ...] = (
    "fixed_time",
    "max_pressure",
    "vanilla_dqn",
    "d3qn_base",
    "d3qn_shield",
    "d3qn_starvation",
    "d3qn_proposed",
)
NETWORK_CHOICES: tuple[str, ...] = ("single_intersection", "resco_4x4")
DEMAND_CHOICES: tuple[str, ...] = ("balanced", "asymmetric", "tidal")

TRAINING_CURVE_COLUMNS = [
    "episode",
    "model",
    "network",
    "demand",
    "seed",
    "global_step",
    "epsilon",
    "total_reward",
    "mean_loss",
    "avg_vehicle_delay_s_per_veh",
    "max_lane_wait_s",
    "lane_wait_variance_s2",
    "max_queue_vehicles",
    "throughput_veh_per_hr",
    "total_co2_g_per_km",
    "oscillation_switches_per_hr",
    "blocked_switches",
    "min_green_blocks",
    "starvation_overrides",
    "wall_time_s",
]

VALIDATION_CURVE_COLUMNS = [
    "episode",
    "global_step",
    "val_seed",
    "val_score",
    "balanced_reward",
    "balanced_delay_s",
    "balanced_max_wait_s",
    "asymmetric_reward",
    "asymmetric_delay_s",
    "asymmetric_max_wait_s",
    "tidal_reward",
    "tidal_delay_s",
    "tidal_max_wait_s",
    "is_best",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train traffic signal control models and save per-episode artifacts."
    )
    parser.add_argument("--model", type=str, default="d3qn_proposed", choices=MODEL_CHOICES)
    parser.add_argument("--network", type=str, default="single_intersection", choices=NETWORK_CHOICES)
    parser.add_argument("--demand", type=str, default="balanced", choices=[*DEMAND_CHOICES, "mixed"])
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output root directory (defaults to outputs/checkpoints/v2 for v2 configs, else outputs/runs).",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional .pt checkpoint to resume training from.")
    parser.add_argument("--resume", action="store_true", help="Resume from <output-dir>/<run>/latest.pt if present.")
    parser.add_argument("--checkpoint-every", type=int, default=1, help="Save periodic ep_XXXX.pt every N episodes.")
    parser.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help="Episode interval for cross-regime validation to update best.pt during mixed training (default: config or 5).",
    )
    parser.add_argument(
        "--val-seed",
        type=int,
        default=None,
        help="Fixed validation seed kept separate from training seeds and held-out test seeds (default: config or 999).",
    )
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs/default.json"))
    parser.add_argument("--route-file", type=str, default=None, help="Optional custom SUMO .rou.xml override.")
    parser.add_argument("--num-seconds", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--buffer-capacity", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--eps-start", type=float, default=None)
    parser.add_argument("--eps-end", type=float, default=None)
    parser.add_argument("--eps-decay-steps", type=int, default=None)
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", "libsumo", "traci"),
        help="SUMO Python interface backend (auto prefers libsumo headless and falls back to traci).",
    )
    parser.add_argument(
        "--workers",
        type=str,
        default="auto",
        help="Parallel SUMO rollout workers ('auto' or integer K, capped at 8).",
    )
    parser.add_argument("--gui", action="store_true")
    add_safety_cli_args(parser)
    return parser.parse_args()


def _validate_regime_worker(task: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Top-level picklable worker for parallel cross-regime validation under Windows 'spawn'."""
    stagger_s = float(task.get("stagger_s", 0.0))
    lower_worker_priority()
    configure_worker_threads(1, apply_torch=False)
    configure_sumo_backend(str(task.get("backend", "auto")), use_gui=False)

    if stagger_s > 0.0:
        time.sleep(stagger_s)

    import numpy as np
    import torch

    torch.set_num_threads(1)

    from src.utils.experiment import (
        MODEL_CONFIGS,
        build_controller_or_agent,
        build_experiment_env,
        run_episode,
    )

    cfg = task["cfg"]
    model_cfg = MODEL_CONFIGS[str(task["model_key"])]
    regime = str(task["regime"])
    network = str(task["network"])
    num_seconds = int(task["num_seconds"])
    val_seed = int(task["val_seed"])
    agent_meta = task["agent_meta"]

    np.random.seed(val_seed)
    torch.manual_seed(val_seed)

    val_env = build_experiment_env(
        cfg=cfg,
        model_cfg=model_cfg,
        network=network,
        demand=regime,
        num_seconds=num_seconds,
        use_gui=False,
        validate_contracts=False,
        label=f"val_{regime}_{os.getpid()}_{val_seed}",
    )
    try:
        controller = build_controller_or_agent(
            model_cfg,
            num_actions=int(agent_meta["num_actions"]),
            cfg=cfg,
            hidden_dim=int(agent_meta["hidden_dim"]),
            arch_version=str(agent_meta["arch_version"]),
            buffer_capacity=64,
            device="cpu",
        )
        if task.get("state_dict") is not None and hasattr(controller, "online_net"):
            controller.online_net.load_state_dict(task["state_dict"])
            controller.target_net.load_state_dict(task["state_dict"])
            controller.online_net.eval()

        res = run_episode(
            env=val_env,
            controller=controller,
            model_cfg=model_cfg,
            seed=val_seed,
            train=False,
            episode_idx=1,
        )
        summary = res["metrics_summary"]
        return regime, {
            "reward": float(res["total_reward"]),
            "delay_s": float(summary["avg_vehicle_delay_s_per_veh"]),
            "max_wait_s": float(summary["max_lane_wait_s"]),
        }
    finally:
        val_env.close()


def _run_cross_regime_validation(
    *,
    cfg: dict[str, Any],
    model_cfg: Any,
    controller: Any,
    network: str,
    num_seconds: int,
    val_seed: int,
    val_workers: int = 1,
    backend: str = "auto",
) -> tuple[float, dict[str, dict[str, float]]]:
    """Run deterministic validation across balanced, asymmetric, and tidal regimes."""
    import numpy as np

    from src.utils.experiment import build_experiment_env, run_episode

    was_training = bool(getattr(controller, "online_net", None) and controller.online_net.training)
    saved_step_count = getattr(controller, "step_count", None)
    if hasattr(controller, "online_net"):
        controller.online_net.eval()

    regime_stats: dict[str, dict[str, float]] = {}
    try:
        use_parallel = int(val_workers) > 1 and hasattr(controller, "online_net")
        if use_parallel:
            cpu_state_dict = {
                k: v.detach().cpu() for k, v in controller.online_net.state_dict().items()
            }
            agent_meta = {
                "num_actions": int(getattr(controller, "num_actions", 4)),
                "hidden_dim": int(getattr(controller, "hidden_dim", 128)),
                "arch_version": str(getattr(controller, "arch_version", "v1")),
            }
            mp_ctx = multiprocessing.get_context("spawn")
            pool_size = min(int(val_workers), len(DEMAND_CHOICES))
            tasks = [
                {
                    "cfg": cfg,
                    "model_key": model_cfg.key,
                    "regime": regime,
                    "network": network,
                    "num_seconds": num_seconds,
                    "val_seed": val_seed,
                    "backend": backend,
                    "stagger_s": 0.15 * idx,
                    "agent_meta": agent_meta,
                    "state_dict": cpu_state_dict,
                }
                for idx, regime in enumerate(DEMAND_CHOICES)
            ]
            with ProcessPoolExecutor(max_workers=pool_size, mp_context=mp_ctx) as pool:
                futures = [pool.submit(_validate_regime_worker, t) for t in tasks]
                for fut in as_completed(futures):
                    regime, stats = fut.result()
                    regime_stats[regime] = stats
        else:
            for regime in DEMAND_CHOICES:
                val_env = build_experiment_env(
                    cfg=cfg,
                    model_cfg=model_cfg,
                    network=network,
                    demand=regime,
                    num_seconds=num_seconds,
                    use_gui=False,
                    validate_contracts=False,
                    label=f"val_{regime}_{os.getpid()}_{val_seed}",
                )
                try:
                    res = run_episode(
                        env=val_env,
                        controller=controller,
                        model_cfg=model_cfg,
                        seed=val_seed,
                        train=False,
                        episode_idx=1,
                    )
                finally:
                    val_env.close()

                summary = res["metrics_summary"]
                regime_stats[regime] = {
                    "reward": float(res["total_reward"]),
                    "delay_s": float(summary["avg_vehicle_delay_s_per_veh"]),
                    "max_wait_s": float(summary["max_lane_wait_s"]),
                }
    finally:
        if saved_step_count is not None:
            controller.step_count = saved_step_count
        if hasattr(controller, "online_net") and was_training:
            controller.online_net.train()

    val_score = float(np.mean([regime_stats[r]["reward"] for r in DEMAND_CHOICES]))
    return val_score, regime_stats


def _record_completed_episode(
    *,
    ep: int,
    total_episodes: int,
    args: argparse.Namespace,
    model_cfg: Any,
    ep_demand_tag: str,
    ep_seed: int,
    global_step: int,
    epsilon: float,
    ep_reward: float,
    mean_loss: float,
    summary: dict[str, Any],
    blocked_switches: int,
    min_green_blocks: int,
    starvation_overrides: int,
    wall_s: float,
    curve_csv: Path,
    eval_rows_csv: Path,
) -> None:
    from src.utils.contracts import EPISODE_SUMMARY_COLUMNS
    from src.utils.experiment import append_csv_row, build_eval_row

    curve_row = {
        "episode": ep + 1,
        "model": args.model,
        "network": args.network,
        "demand": ep_demand_tag,
        "seed": ep_seed,
        "global_step": global_step,
        "epsilon": round(float(epsilon), 5),
        "total_reward": round(float(ep_reward), 5),
        "mean_loss": round(float(mean_loss), 6),
        "avg_vehicle_delay_s_per_veh": round(float(summary["avg_vehicle_delay_s_per_veh"]), 4),
        "max_lane_wait_s": round(float(summary["max_lane_wait_s"]), 4),
        "lane_wait_variance_s2": round(float(summary["lane_wait_variance_s2"]), 4),
        "max_queue_vehicles": round(float(summary["max_queue_vehicles"]), 4),
        "throughput_veh_per_hr": round(float(summary["throughput_veh_per_hr"]), 4),
        "total_co2_g_per_km": round(float(summary["total_co2_g_per_km"]), 4),
        "oscillation_switches_per_hr": round(float(summary["oscillation_switches_per_hr"]), 4),
        "blocked_switches": int(blocked_switches),
        "min_green_blocks": int(min_green_blocks),
        "starvation_overrides": int(starvation_overrides),
        "wall_time_s": round(float(wall_s), 2),
    }
    append_csv_row(curve_csv, TRAINING_CURVE_COLUMNS, curve_row)

    eval_row = build_eval_row(
        summary,
        model_name=model_cfg.display_name,
        network=args.network,
        demand_regime=ep_demand_tag,
        seed=ep_seed,
    )
    append_csv_row(eval_rows_csv, EPISODE_SUMMARY_COLUMNS, eval_row)

    print(
        f"[Ep {ep + 1:03d}/{total_episodes:03d}] {args.model} ({args.network}/{ep_demand_tag}) | "
        f"R={ep_reward:8.2f} | Loss={mean_loss:.4f} | "
        f"Delay={summary['avg_vehicle_delay_s_per_veh']:.2f}s | "
        f"MaxWait={summary['max_lane_wait_s']:.1f}s | "
        f"Thru={summary['throughput_veh_per_hr']:.1f}/hr | "
        f"Overrides={starvation_overrides} | ({wall_s:.1f}s)",
        flush=True,
    )


def _save_checkpoints_and_validate(
    *,
    completed_ep_num: int,
    last_ep_idx: int,
    total_episodes: int,
    is_mixed: bool,
    eval_every: int,
    val_seed: int,
    val_workers: int,
    backend: str,
    cfg: dict[str, Any],
    model_cfg: Any,
    controller: Any,
    args: argparse.Namespace,
    global_step: int,
    ep_reward: float,
    best_reward: float,
    latest_ckpt: Path,
    best_ckpt: Path,
    ckpt_dir: Path,
    val_curve_csv: Path,
    should_validate: bool,
    save_periodic: bool,
) -> float:
    from src.utils.experiment import append_csv_row, save_agent_checkpoint

    save_best = False
    if is_mixed:
        if should_validate:
            val_score, val_stats = _run_cross_regime_validation(
                cfg=cfg,
                model_cfg=model_cfg,
                controller=controller,
                network=args.network,
                num_seconds=args.num_seconds,
                val_seed=val_seed,
                val_workers=val_workers,
                backend=backend,
            )
            is_best = val_score >= best_reward
            if is_best:
                best_reward = val_score
                save_best = True
            val_row = {
                "episode": completed_ep_num,
                "global_step": global_step,
                "val_seed": val_seed,
                "val_score": round(val_score, 5),
                "balanced_reward": round(val_stats["balanced"]["reward"], 5),
                "balanced_delay_s": round(val_stats["balanced"]["delay_s"], 4),
                "balanced_max_wait_s": round(val_stats["balanced"]["max_wait_s"], 4),
                "asymmetric_reward": round(val_stats["asymmetric"]["reward"], 5),
                "asymmetric_delay_s": round(val_stats["asymmetric"]["delay_s"], 4),
                "asymmetric_max_wait_s": round(val_stats["asymmetric"]["max_wait_s"], 4),
                "tidal_reward": round(val_stats["tidal"]["reward"], 5),
                "tidal_delay_s": round(val_stats["tidal"]["delay_s"], 4),
                "tidal_max_wait_s": round(val_stats["tidal"]["max_wait_s"], 4),
                "is_best": int(is_best),
            }
            append_csv_row(val_curve_csv, VALIDATION_CURVE_COLUMNS, val_row)
            print(
                f"[Val Ep {completed_ep_num:03d}] {args.model} ({args.network}) | "
                f"val_score={val_score:8.2f} | "
                f"bal={val_stats['balanced']['delay_s']:.1f}s | "
                f"asym={val_stats['asymmetric']['delay_s']:.1f}s | "
                f"tidal={val_stats['tidal']['delay_s']:.1f}s | best={is_best}",
                flush=True,
            )
    elif ep_reward >= best_reward:
        best_reward = ep_reward
        save_best = True

    save_targets = [latest_ckpt]
    if save_best:
        save_targets.append(best_ckpt)
    if save_periodic:
        save_targets.append(ckpt_dir / f"ep_{completed_ep_num:04d}.pt")

    for ckpt_target in save_targets:
        save_agent_checkpoint(
            ckpt_target,
            controller,
            model_cfg,
            args.network,
            args.demand,
            last_ep_idx,
            global_step,
            best_reward,
        )
    return best_reward


def main() -> None:
    args = parse_args()
    safety_cfg = build_safety_config_from_args(args)

    # 1. Bootstrap SUMO backend and CPU threads BEFORE importing numpy, torch, or sumo_rl.
    resolved_backend = configure_sumo_backend(args.backend, use_gui=args.gui)
    req_workers, main_torch_threads = resolve_workers_arg(args.workers, mode="train")
    req_workers = min(req_workers, 8)
    val_workers, _ = auto_configure_parallelism(mode="val")
    if args.gui:
        req_workers = 1
        val_workers = 1
    configure_worker_threads(main_torch_threads, apply_torch=True)
    configure_cuda_safety(safety_cfg.cuda_memory_fraction)

    # 2. Heavy imports strictly after backend/thread bootstrap.
    import numpy as np
    import torch

    from src.env.vec_env import VecSumoEnv
    from src.utils.contracts import load_default_config
    from src.utils.demand_generator import generate_random_demand_route
    from src.utils.experiment import (
        MODEL_CONFIGS,
        build_controller_or_agent,
        build_experiment_env,
        is_v2_config,
        load_agent_checkpoint,
        run_episode,
        save_agent_checkpoint,
    )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_default_config(args.config)
    v2_mode = is_v2_config(cfg)
    agent_cfg = cfg.get("agent", {})
    eval_cfg = cfg.get("evaluation", {})
    model_cfg = MODEL_CONFIGS[args.model]
    is_rl = model_cfg.kind in ("vanilla_dqn", "d3qn")
    is_mixed = args.demand == "mixed"

    if not is_rl:
        req_workers = 1
        val_workers = 1

    eval_every = int(args.eval_every if args.eval_every is not None else eval_cfg.get("eval_every", 5))
    val_seed = int(args.val_seed if args.val_seed is not None else eval_cfg.get("val_seed", 999))
    output_root = Path(
        args.output_dir
        if args.output_dir is not None
        else ("outputs/checkpoints/v2" if v2_mode else "outputs/runs")
    )

    run_dir = output_root / f"{args.model}_{args.network}_{args.demand}"
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    if is_rl:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    latest_ckpt = run_dir / "latest.pt"
    best_ckpt = run_dir / "best.pt"
    curve_csv = run_dir / "training_curve.csv"
    eval_rows_csv = run_dir / "per_seed_eval.csv"
    val_curve_csv = run_dir / "validation_curve.csv"

    resume_path: Path | None = None
    if args.checkpoint is not None:
        resume_path = Path(args.checkpoint)
        if is_rl and not resume_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
    elif args.resume and latest_ckpt.exists():
        resume_path = latest_ckpt

    start_ep = 0
    global_step = 0
    best_reward = -float("inf")
    if resume_path is not None and is_rl and resume_path.exists():
        ckpt_preview = torch.load(str(resume_path), map_location="cpu", weights_only=True)
        start_ep = max(0, int(ckpt_preview.get("episode", -1)) + 1)
        global_step = int(ckpt_preview.get("global_step", 0))
        best_reward = float(ckpt_preview.get("best_reward", -float("inf")))

    remaining_episodes = max(0, int(args.episodes) - start_ep)
    if remaining_episodes == 0:
        print(
            f"Run already at episode {start_ep}/{args.episodes} ({resume_path}); nothing to train.",
            flush=True,
        )
        return

    use_vec_env = is_rl and (not args.gui) and (req_workers > 1)
    active_pool_size = min(req_workers, max(1, remaining_episodes)) if use_vec_env else 1

    # Resolve hyperparameters from CLI overrides -> config["agent"] -> v1 defaults.
    lr = float(args.lr if args.lr is not None else agent_cfg.get("lr", 5e-4))
    gamma = float(args.gamma if args.gamma is not None else agent_cfg.get("gamma", 0.99))
    if args.batch_size is not None:
        batch_size = int(args.batch_size)
    elif v2_mode:
        batch_size = int(
            agent_cfg.get("batch_size", 256)
            if active_pool_size >= 4
            else agent_cfg.get("batch_size_small_workers", 128)
        )
    else:
        batch_size = int(agent_cfg.get("batch_size", 64))
    buffer_capacity = int(
        args.buffer_capacity if args.buffer_capacity is not None else agent_cfg.get("buffer_capacity", 100_000)
    )
    warmup_steps = int(
        args.warmup_steps if args.warmup_steps is not None else agent_cfg.get("warmup_steps", 500)
    )
    eps_start = float(args.eps_start if args.eps_start is not None else agent_cfg.get("eps_start", 1.0))
    eps_end = float(args.eps_end if args.eps_end is not None else agent_cfg.get("eps_end", 0.05))
    eps_decay_steps = int(
        args.eps_decay_steps if args.eps_decay_steps is not None else agent_cfg.get("eps_decay_steps", 25_000)
    )
    updates_per_step = min(16, 4 * active_pool_size) if (v2_mode or use_vec_env) else 1

    device_label = f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"
    safety_monitor = HardwareSafetyMonitor(safety_cfg, check_path=run_dir)
    init_health = safety_monitor.check_and_guard(stage="train-startup", force=True)
    print(
        f"Training {args.model} on {args.network}/{args.demand} | "
        f"arch={'v2' if v2_mode else 'v1'} | backend={resolved_backend} | "
        f"workers={active_pool_size} (val_workers={min(val_workers, 3)}) | "
        f"batch={batch_size} | updates/step={updates_per_step} | "
        f"buffer={buffer_capacity} | lr={lr} | device={device_label}",
        flush=True,
    )
    print(
        f"[SAFETY] Monitor={'ON' if safety_cfg.enabled else 'OFF'} "
        f"(CPU {safety_cfg.cpu_warn_c:.0f}/{safety_cfg.cpu_crit_c:.0f}C, "
        f"GPU {safety_cfg.gpu_warn_c:.0f}/{safety_cfg.gpu_crit_c:.0f}C, "
        f"RAM {safety_cfg.max_ram_percent:.0f}%, VRAM cap {safety_cfg.cuda_memory_fraction*100:.0f}%) | "
        f"{format_health_snapshot(init_health)}",
        flush=True,
    )

    stop_state = {"requested": False, "signal": None}

    def _handle_stop_signal(signum: int, _frame: Any) -> None:
        if not stop_state["requested"]:
            stop_state["requested"] = True
            stop_state["signal"] = signum
            print(
                f"\n[SAFETY] Received signal {signum}; finishing current step, saving latest checkpoint, "
                "and shutting down cleanly...",
                flush=True,
            )

    signal.signal(signal.SIGINT, _handle_stop_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop_signal)

    if use_vec_env:
        vec_env = VecSumoEnv(
            num_workers=active_pool_size,
            cfg=cfg,
            use_shield=model_cfg.use_shield,
            reward_mode=model_cfg.reward_mode,
            network=args.network,
            demand=args.demand,
            num_seconds=args.num_seconds,
            route_file_override=args.route_file,
            backend=resolved_backend,
        )
        try:
            next_ep_to_launch = start_ep
            initial_jobs: dict[int, tuple[int, int]] = {}
            worker_start_times: dict[int, float] = {}
            worker_losses: dict[int, list[float]] = {}
            for wid in range(active_pool_size):
                if next_ep_to_launch < args.episodes:
                    ep_seed = args.seed + next_ep_to_launch * 100 + wid
                    initial_jobs[wid] = (next_ep_to_launch, ep_seed)
                    worker_start_times[wid] = time.time()
                    worker_losses[wid] = []
                    next_ep_to_launch += 1

            reset_out = vec_env.reset_workers(initial_jobs)
            num_actions = int(vec_env.num_actions)
            n_ts = len(vec_env.ts_ids)

            controller = build_controller_or_agent(
                model_cfg,
                num_actions=num_actions,
                cfg=cfg,
                lr=lr,
                gamma=gamma,
                batch_size=batch_size,
                buffer_capacity=buffer_capacity,
                eps_start=eps_start,
                eps_end=eps_end,
                eps_decay_steps=eps_decay_steps,
            )

            if resume_path is not None and is_rl:
                meta = load_agent_checkpoint(resume_path, controller, model_cfg)
                start_ep = max(0, meta["episode"] + 1)
                global_step = meta["global_step"]
                best_reward = meta["best_reward"]
                print(
                    f"Resumed {args.model} ({args.network}/{args.demand}) from {resume_path} "
                    f"at episode={start_ep}, global_step={global_step}",
                    flush=True,
                )

            active_wids = sorted(reset_out.keys())
            worker_obs: dict[int, np.ndarray] = {wid: reset_out[wid]["obs"] for wid in active_wids}
            worker_masks: dict[int, np.ndarray] = {wid: reset_out[wid]["masks"] for wid in active_wids}
            completed_episodes = start_ep
            next_val_ep = (
                ((start_ep // eval_every) + 1) * eval_every if eval_every > 0 else args.episodes
            )
            next_ckpt_ep = (
                ((start_ep // args.checkpoint_every) + 1) * args.checkpoint_every
                if args.checkpoint_every > 0
                else args.episodes + 1
            )

            def _emergency_save_vec() -> None:
                if is_rl:
                    save_agent_checkpoint(
                        latest_ckpt,
                        controller,
                        model_cfg,
                        args.network,
                        args.demand,
                        completed_episodes - 1,
                        global_step,
                        best_reward,
                    )

            while active_wids:
                if stop_state["requested"]:
                    _emergency_save_vec()
                    sys.exit(130)

                safety_monitor.check_and_guard(
                    stage=f"train ep={completed_episodes}/{args.episodes} step={global_step}",
                    on_emergency_save=_emergency_save_vec,
                )

                decay_ratio = min(1.0, global_step / max(1, eps_decay_steps))
                epsilon = eps_start - decay_ratio * (eps_start - eps_end)

                obs_batch = np.concatenate([worker_obs[wid] for wid in active_wids], axis=0)
                mask_batch = np.concatenate([worker_masks[wid] for wid in active_wids], axis=0)

                if model_cfg.kind == "d3qn":
                    actions_flat = controller.act_batch(obs_batch, mask_batch, epsilon=epsilon)
                else:
                    actions_flat = controller.act_batch(obs_batch, epsilon=epsilon, deterministic=False)

                worker_actions: dict[int, np.ndarray] = {}
                for i, wid in enumerate(active_wids):
                    worker_actions[wid] = actions_flat[i * n_ts : (i + 1) * n_ts]

                step_out = vec_env.step_workers(worker_actions)

                for wid in active_wids:
                    res = step_out[wid]
                    done = bool(res["done"])
                    w_obs = worker_obs[wid]
                    w_masks = worker_masks[wid]
                    w_acts = worker_actions[wid]
                    w_next_obs = res["next_obs"]
                    w_next_masks = res["next_masks"]
                    w_rews = res["rewards"]
                    for j in range(n_ts):
                        if model_cfg.kind == "d3qn":
                            controller.store_transition(
                                w_obs[j],
                                int(w_acts[j]),
                                float(w_rews[j]),
                                w_next_obs[j],
                                done,
                                w_masks[j],
                                w_next_masks[j],
                            )
                        else:
                            controller.store_transition(
                                w_obs[j],
                                int(w_acts[j]),
                                float(w_rews[j]),
                                w_next_obs[j],
                                float(done),
                            )

                step_losses: list[float] = []
                if model_cfg.kind == "d3qn":
                    if len(controller.replay_buffer) >= max(controller.batch_size, warmup_steps):
                        for _ in range(updates_per_step):
                            metrics = controller.train_step()
                            if metrics is not None:
                                step_losses.append(float(metrics["loss"]))
                elif model_cfg.kind == "vanilla_dqn":
                    if len(controller.replay) >= max(controller.batch_size, warmup_steps):
                        for _ in range(updates_per_step):
                            loss = controller.train_step()
                            if loss is not None:
                                step_losses.append(float(loss))

                if step_losses:
                    mean_tick_loss = float(np.mean(step_losses))
                    for wid in active_wids:
                        worker_losses[wid].append(mean_tick_loss)

                global_step += len(active_wids)

                finished_summaries: list[tuple[int, dict[str, Any], float, float]] = []
                next_active_wids: list[int] = []
                reset_jobs: dict[int, tuple[int, int]] = {}

                for wid in active_wids:
                    res = step_out[wid]
                    if res["done"]:
                        ep_summary = res["episode_summary"]
                        assert ep_summary is not None
                        wall_s = time.time() - worker_start_times[wid]
                        mean_ep_loss = float(np.mean(worker_losses[wid])) if worker_losses[wid] else 0.0
                        finished_summaries.append((wid, ep_summary, wall_s, mean_ep_loss))
                        if next_ep_to_launch < args.episodes:
                            ep_seed = args.seed + next_ep_to_launch * 100 + wid
                            reset_jobs[wid] = (next_ep_to_launch, ep_seed)
                            next_ep_to_launch += 1
                    else:
                        worker_obs[wid] = res["next_obs"]
                        worker_masks[wid] = res["next_masks"]
                        next_active_wids.append(wid)

                if finished_summaries:
                    finished_summaries.sort(key=lambda item: int(item[1]["ep_idx"]))
                    last_ep_idx = start_ep
                    last_ep_reward = -float("inf")
                    ep_eps = float(epsilon)
                    for _wid, ep_summary, wall_s, mean_ep_loss in finished_summaries:
                        ep_idx = int(ep_summary["ep_idx"])
                        completed_episodes += 1
                        last_ep_idx = max(last_ep_idx, ep_idx)
                        last_ep_reward = float(ep_summary["total_reward"])
                        _record_completed_episode(
                            ep=ep_idx,
                            total_episodes=args.episodes,
                            args=args,
                            model_cfg=model_cfg,
                            ep_demand_tag=str(ep_summary["demand_tag"]),
                            ep_seed=int(ep_summary["seed"]),
                            global_step=global_step,
                            epsilon=ep_eps,
                            ep_reward=last_ep_reward,
                            mean_loss=mean_ep_loss,
                            summary=ep_summary["metrics_summary"],
                            blocked_switches=int(ep_summary["blocked_switches"]),
                            min_green_blocks=int(ep_summary["min_green_blocks"]),
                            starvation_overrides=int(ep_summary["starvation_overrides"]),
                            wall_s=wall_s,
                            curve_csv=curve_csv,
                            eval_rows_csv=eval_rows_csv,
                        )

                    should_validate = is_mixed and (
                        completed_episodes >= next_val_ep or completed_episodes >= args.episodes
                    )
                    if should_validate:
                        while next_val_ep <= completed_episodes and eval_every > 0:
                            next_val_ep += eval_every

                    save_periodic = args.checkpoint_every > 0 and (
                        completed_episodes >= next_ckpt_ep or completed_episodes >= args.episodes
                    )
                    if save_periodic:
                        while next_ckpt_ep <= completed_episodes and args.checkpoint_every > 0:
                            next_ckpt_ep += args.checkpoint_every

                    snap = safety_monitor.check_and_guard(
                        stage=f"post-batch ep={completed_episodes}/{args.episodes}",
                        on_emergency_save=_emergency_save_vec,
                        force=True,
                        allow_breather=True,
                    )
                    if should_validate:
                        print(f"[HW Ep {completed_episodes:03d}] {format_health_snapshot(snap)}", flush=True)

                    best_reward = _save_checkpoints_and_validate(
                        completed_ep_num=completed_episodes,
                        last_ep_idx=max(0, completed_episodes - 1),
                        total_episodes=args.episodes,
                        is_mixed=is_mixed,
                        eval_every=eval_every,
                        val_seed=val_seed,
                        val_workers=val_workers,
                        backend=resolved_backend,
                        cfg=cfg,
                        model_cfg=model_cfg,
                        controller=controller,
                        args=args,
                        global_step=global_step,
                        ep_reward=last_ep_reward,
                        best_reward=best_reward,
                        latest_ckpt=latest_ckpt,
                        best_ckpt=best_ckpt,
                        ckpt_dir=ckpt_dir,
                        val_curve_csv=val_curve_csv,
                        should_validate=should_validate,
                        save_periodic=save_periodic,
                    )
                    if should_validate:
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        safety_monitor.check_and_guard(
                            stage=f"post-val ep={completed_episodes}/{args.episodes}",
                            on_emergency_save=_emergency_save_vec,
                            force=True,
                            allow_breather=True,
                        )

                if reset_jobs:
                    new_resets = vec_env.reset_workers(reset_jobs)
                    for wid, payload in new_resets.items():
                        worker_obs[wid] = payload["obs"]
                        worker_masks[wid] = payload["masks"]
                        worker_start_times[wid] = time.time()
                        worker_losses[wid] = []
                        next_active_wids.append(wid)

                active_wids = sorted(next_active_wids)
        finally:
            vec_env.close()
        return

    # Single-process training fallback (GUI, baselines, or --workers 1).
    tmp_dir: Path | None = Path(tempfile.mkdtemp(prefix="sumo_mixed_")) if is_mixed else None
    env = build_experiment_env(
        cfg=cfg,
        model_cfg=model_cfg,
        network=args.network,
        demand="balanced" if is_mixed else args.demand,
        num_seconds=args.num_seconds,
        route_file_override=None if is_mixed else args.route_file,
        use_gui=args.gui,
        validate_contracts=False,
        label=f"train_{os.getpid()}_init",
    )

    try:
        num_actions = env.num_actions_map[env.ts_id]
        if is_mixed:
            env.close()
            env = None

        controller = build_controller_or_agent(
            model_cfg,
            num_actions=num_actions,
            cfg=cfg,
            lr=lr,
            gamma=gamma,
            batch_size=batch_size,
            buffer_capacity=buffer_capacity,
            eps_start=eps_start,
            eps_end=eps_end,
            eps_decay_steps=eps_decay_steps,
        )

        if resume_path is not None and is_rl:
            meta = load_agent_checkpoint(resume_path, controller, model_cfg)
            start_ep = max(0, meta["episode"] + 1)
            global_step = meta["global_step"]
            best_reward = meta["best_reward"]
            print(
                f"Resumed {args.model} ({args.network}/{args.demand}) from {resume_path} "
                f"at episode={start_ep}, global_step={global_step}",
                flush=True,
            )

        for ep in range(start_ep, args.episodes):
            if stop_state["requested"]:
                if is_rl:
                    save_agent_checkpoint(
                        latest_ckpt,
                        controller,
                        model_cfg,
                        args.network,
                        args.demand,
                        ep - 1,
                        global_step,
                        best_reward,
                    )
                sys.exit(130)

            def _emergency_save_single(cur_ep: int = ep) -> None:
                if is_rl:
                    save_agent_checkpoint(
                        latest_ckpt,
                        controller,
                        model_cfg,
                        args.network,
                        args.demand,
                        cur_ep - 1,
                        global_step,
                        best_reward,
                    )

            safety_monitor.check_and_guard(
                stage=f"single-train ep={ep + 1}/{args.episodes}",
                on_emergency_save=_emergency_save_single,
                force=True,
                allow_breather=(ep > start_ep),
            )
            t0 = time.time()
            ep_seed = args.seed + ep
            tmp_route_path: Path | None = None
            ep_demand_tag = args.demand

            if is_mixed:
                assert tmp_dir is not None
                tmp_route_path = tmp_dir / f"ep_{ep + 1:04d}_seed{ep_seed}_{os.getpid()}.rou.xml"
                gen_meta = generate_random_demand_route(
                    network=args.network,
                    output_path=tmp_route_path,
                    seed=ep_seed,
                    num_seconds=args.num_seconds,
                )
                ep_demand_tag = f"mixed:{gen_meta['archetype']}"
                if env is not None:
                    env.close()
                env = build_experiment_env(
                    cfg=cfg,
                    model_cfg=model_cfg,
                    network=args.network,
                    demand="balanced",
                    num_seconds=args.num_seconds,
                    route_file_override=str(tmp_route_path),
                    use_gui=args.gui,
                    validate_contracts=False,
                    label=f"train_{os.getpid()}_ep{ep}",
                )

            assert env is not None
            result = run_episode(
                env=env,
                controller=controller,
                model_cfg=model_cfg,
                seed=ep_seed,
                train=is_rl,
                global_step=global_step,
                warmup_steps=warmup_steps,
                eps_start=eps_start,
                eps_end=eps_end,
                eps_decay_steps=eps_decay_steps,
                updates_per_step=updates_per_step,
                episode_idx=ep + 1,
            )

            if is_mixed:
                env.close()
                env = None
                if tmp_route_path is not None:
                    tmp_route_path.unlink(missing_ok=True)

            wall_s = time.time() - t0
            global_step = result["global_step"]
            ep_reward = result["total_reward"]
            summary = result["metrics_summary"]

            if is_rl:
                should_validate = is_mixed and (
                    (eval_every > 0 and (ep + 1) % eval_every == 0) or ((ep + 1) == args.episodes)
                )
                save_periodic = args.checkpoint_every > 0 and (
                    (ep + 1) % args.checkpoint_every == 0 or (ep + 1) == args.episodes
                )
                best_reward = _save_checkpoints_and_validate(
                    completed_ep_num=ep + 1,
                    last_ep_idx=ep,
                    total_episodes=args.episodes,
                    is_mixed=is_mixed,
                    eval_every=eval_every,
                    val_seed=val_seed,
                    val_workers=val_workers,
                    backend=resolved_backend,
                    cfg=cfg,
                    model_cfg=model_cfg,
                    controller=controller,
                    args=args,
                    global_step=global_step,
                    ep_reward=ep_reward,
                    best_reward=best_reward,
                    latest_ckpt=latest_ckpt,
                    best_ckpt=best_ckpt,
                    ckpt_dir=ckpt_dir,
                    val_curve_csv=val_curve_csv,
                    should_validate=should_validate,
                    save_periodic=save_periodic,
                )

            _record_completed_episode(
                ep=ep,
                total_episodes=args.episodes,
                args=args,
                model_cfg=model_cfg,
                ep_demand_tag=ep_demand_tag,
                ep_seed=ep_seed,
                global_step=global_step,
                epsilon=result["epsilon"],
                ep_reward=ep_reward,
                mean_loss=result["mean_loss"],
                summary=summary,
                blocked_switches=result["blocked_switches"],
                min_green_blocks=result["min_green_blocks"],
                starvation_overrides=result["starvation_overrides"],
                wall_s=wall_s,
                curve_csv=curve_csv,
                eval_rows_csv=eval_rows_csv,
            )
    finally:
        if env is not None:
            env.close()
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        cleanup_sumo_processes(only_children=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
