"""Unified deterministic evaluation CLI for baseline and D3QN traffic signal models.

Supports:
- Pre-import LIBSUMO_AS_TRACI bootstrap (--backend auto|libsumo|traci)
- Native Windows/Linux/macOS seed-parallel evaluation via 'spawn' ProcessPoolExecutor (--workers auto|N)
- CPU checkpoint loading with automatic v1/v2 architecture detection & batched inference (act_batch)
- Atomic upsert-safe v2_results_summary.csv & v2_all_eval_per_seed.csv logging across regimes
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import shutil
import signal
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import only stdlib/psutil hardware utilities before backend & thread bootstrap.
from src.utils.hardware import (
    cleanup_sumo_processes,
    configure_sumo_backend,
    configure_worker_threads,
    resolve_workers_arg,
)
from src.utils.safeguards import (
    HardwareSafetyMonitor,
    add_safety_cli_args,
    build_safety_config_from_args,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline and RL traffic models across seeds.")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_CHOICES)
    parser.add_argument("--network", type=str, default="single_intersection", choices=NETWORK_CHOICES)
    parser.add_argument("--demand", type=str, default="balanced", choices=[*DEMAND_CHOICES, "random_stress"])
    parser.add_argument("--episodes", type=int, default=50, help="Number of evaluation seed episodes.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (defaults to outputs/logs/v2 for v2 runs, else outputs/eval).",
    )
    parser.add_argument(
        "--v2-log-dir",
        type=str,
        default=None,
        help="Optional directory for upsert-safe v2_results_summary.csv & v2_all_eval_per_seed.csv.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained .pt checkpoint (required for RL models).",
    )
    parser.add_argument("--resume", action="store_true", help="Skip seeds already recorded in per_seed CSV.")
    parser.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help="Starting evaluation seed (defaults to config evaluation.seed_start).",
    )
    parser.add_argument("--num-seconds", type=int, default=3600)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON config (auto-selects configs/resco_4x4_v2.json for v2 checkpoints, else configs/default.json).",
    )
    parser.add_argument("--route-file", type=str, default=None, help="Optional custom SUMO .rou.xml override.")
    parser.add_argument(
        "--green-duration",
        type=float,
        default=None,
        help="Fixed-Time green phase duration in seconds (overrides config evaluation.fixed_time_green_s).",
    )
    parser.add_argument(
        "--save-telemetry",
        action="store_true",
        help="Export single-intersection telemetry for the first evaluated seed.",
    )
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
        help="Parallel seed evaluation workers ('auto' or integer N).",
    )
    parser.add_argument("--gui", action="store_true")
    add_safety_cli_args(parser)
    return parser.parse_args()


def _load_existing_rows(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _evaluate_seed_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker for seed-parallel evaluation under Windows 'spawn'."""
    stagger_s = float(task.get("stagger_s", 0.0))

    # Bootstrap threads and SUMO backend BEFORE importing numpy, torch, sumo_rl, or traci.
    lower_worker_priority()
    configure_worker_threads(1, apply_torch=False)
    configure_sumo_backend(str(task.get("backend", "auto")), use_gui=False)

    if stagger_s > 0.0:
        time.sleep(stagger_s)

    import numpy as np
    import torch

    torch.set_num_threads(1)

    from src.utils.demand_generator import generate_random_demand_route
    from src.utils.experiment import (
        MODEL_CONFIGS,
        build_agent_from_checkpoint,
        build_controller_or_agent,
        build_experiment_env,
        run_episode,
    )

    cfg = task["cfg"]
    model_cfg = MODEL_CONFIGS[str(task["model_key"])]
    network = str(task["network"])
    demand = str(task["demand"])
    is_random_stress = demand == "random_stress"
    seed = int(task["seed"])
    idx = int(task["idx"])
    num_seconds = int(task["num_seconds"])
    route_file_override = task.get("route_file_override")
    checkpoint = task.get("checkpoint")
    green_duration_s = task.get("green_duration_s")
    save_telemetry = bool(task.get("save_telemetry", False))
    out_dir = Path(task["out_dir"])
    run_stem = str(task["run_stem"])
    model_display_name = str(task["model_display_name"])

    np.random.seed(seed)
    torch.manual_seed(seed)

    tmp_dir: Path | None = (
        Path(tempfile.mkdtemp(prefix=f"sumo_eval_w{os.getpid()}_s{seed}_"))
        if is_random_stress
        else None
    )
    env = None
    try:
        demand_label = demand
        effective_route = route_file_override
        if is_random_stress:
            assert tmp_dir is not None
            tmp_route = tmp_dir / f"stress_w{os.getpid()}_seed{seed}.rou.xml"
            gen_meta = generate_random_demand_route(
                network=network,
                output_path=tmp_route,
                seed=seed,
                num_seconds=num_seconds,
            )
            demand_label = f"random_stress:{gen_meta['archetype']}"
            effective_route = str(tmp_route)

        env = build_experiment_env(
            cfg=cfg,
            model_cfg=model_cfg,
            network=network,
            demand="balanced" if is_random_stress else demand,
            num_seconds=num_seconds,
            route_file_override=effective_route,
            use_gui=False,
            validate_contracts=False,
            label=f"eval_{os.getpid()}_{seed}",
        )
        num_actions = int(env.num_actions_map[env.ts_id])

        if model_cfg.kind in ("vanilla_dqn", "d3qn") and checkpoint:
            controller, _ = build_agent_from_checkpoint(
                checkpoint,
                model_cfg,
                num_actions=num_actions,
                cfg=cfg,
                device="cpu",
            )
        else:
            controller = build_controller_or_agent(
                model_cfg,
                num_actions=num_actions,
                cfg=cfg,
                green_duration_s=green_duration_s,
                device="cpu",
            )

        t0 = time.time()
        result = run_episode(
            env=env,
            controller=controller,
            model_cfg=model_cfg,
            seed=seed,
            train=False,
            record_telemetry=bool(save_telemetry and idx == 0 and not env.is_multi_agent),
            episode_idx=idx + 1,
        )
        wall_s = time.time() - t0

        recorder = result["recorder"]
        if recorder is not None:
            recorder.export(
                output_dir=out_dir,
                run_name=f"{run_stem}_seed{seed}",
                model_name=model_display_name,
                network=network,
                demand_regime=demand_label,
                seed=seed,
            )

        return {
            "idx": idx,
            "seed": seed,
            "demand_label": demand_label,
            "metrics_summary": dict(result["metrics_summary"]),
            "wall_s": float(wall_s),
            "min_green_blocks": int(result["min_green_blocks"]),
            "starvation_overrides": int(result["starvation_overrides"]),
        }
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    args = parse_args()
    safety_cfg = build_safety_config_from_args(args)

    # 1. Bootstrap SUMO backend BEFORE importing numpy, torch, or sumo_rl.
    resolved_backend = configure_sumo_backend(args.backend, use_gui=args.gui)

    # 2. Heavy imports after backend bootstrap.
    import numpy as np
    import torch

    from src.utils.contracts import EPISODE_SUMMARY_COLUMNS, load_default_config
    from src.utils.controllers import inspect_checkpoint_architecture
    from src.utils.demand_generator import generate_random_demand_route
    from src.utils.experiment import (
        MODEL_CONFIGS,
        append_csv_row,
        build_agent_from_checkpoint,
        build_controller_or_agent,
        build_eval_row,
        build_experiment_env,
        is_v2_config,
        run_episode,
        upsert_v2_master_csvs,
        write_summary_aggregates_csv,
    )

    model_cfg = MODEL_CONFIGS[args.model]
    is_rl = model_cfg.kind in ("vanilla_dqn", "d3qn")
    is_random_stress = args.demand == "random_stress"

    if model_cfg.requires_checkpoint and not args.checkpoint:
        raise ValueError(f"Model '{args.model}' requires --checkpoint <path/to/model.pt>.")

    # Auto-detect v2 config when evaluating a v2 checkpoint without explicit --config.
    config_path = args.config
    ckpt_arch_version = "v1"
    if args.checkpoint and Path(args.checkpoint).exists():
        ckpt_meta = inspect_checkpoint_architecture(args.checkpoint)
        ckpt_arch_version = str(ckpt_meta.get("arch_version", "v1")).lower()
    if config_path is None:
        v2_cfg_candidate = REPO_ROOT / "configs" / "resco_4x4_v2.json"
        if ckpt_arch_version == "v2" and v2_cfg_candidate.exists():
            config_path = str(v2_cfg_candidate)
            print(f"Auto-selected v2 config for checkpoint: {config_path}", flush=True)
        else:
            config_path = str(REPO_ROOT / "configs" / "default.json")

    cfg = load_default_config(config_path)
    v2_mode = is_v2_config(cfg) or ckpt_arch_version == "v2"

    seed_start = int(args.seed_start if args.seed_start is not None else cfg["evaluation"]["seed_start"])
    out_dir = Path(
        args.output_dir
        if args.output_dir is not None
        else ("outputs/logs/v2" if v2_mode else "outputs/eval")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    model_tag = args.model
    model_display_name = model_cfg.display_name
    if model_cfg.kind == "fixed_time" and args.green_duration is not None:
        g_int = int(round(args.green_duration))
        model_tag = f"fixed_time_{g_int}s"
        model_display_name = f"Fixed-Time ({g_int}s)"

    run_stem = f"{model_tag}_{args.network}_{args.demand}"
    per_seed_csv = out_dir / f"{run_stem}_per_seed.csv"
    summary_csv = out_dir / f"{run_stem}_summary.csv"

    existing_rows = _load_existing_rows(per_seed_csv) if args.resume else []
    completed_seeds = {int(row["seed"]) for row in existing_rows if "seed" in row}
    if not args.resume and per_seed_csv.exists():
        per_seed_csv.unlink()

    pending_jobs: list[tuple[int, int]] = [
        (idx, seed_start + idx)
        for idx in range(args.episodes)
        if (seed_start + idx) not in completed_seeds
    ]

    eval_workers, torch_threads = resolve_workers_arg(
        args.workers,
        mode="eval",
        max_tasks=max(1, len(pending_jobs)),
    )
    if args.gui or len(pending_jobs) <= 1:
        eval_workers = 1
    configure_worker_threads(torch_threads, apply_torch=True)

    safety_monitor = HardwareSafetyMonitor(safety_cfg, check_path=out_dir)
    init_health = safety_monitor.check_and_guard(stage="eval-startup", force=True)

    print(
        f"Evaluating {model_tag} ({args.network}/{args.demand}) | "
        f"arch={'v2' if v2_mode else 'v1'} | backend={resolved_backend} | "
        f"workers={eval_workers} | pending_seeds={len(pending_jobs)}/{args.episodes}",
        flush=True,
    )
    print(
        f"[SAFETY] Monitor={'ON' if safety_cfg.enabled else 'OFF'} | {format_health_snapshot(init_health)}",
        flush=True,
    )

    stop_state = {"requested": False}

    def _handle_stop_signal(signum: int, _frame: Any) -> None:
        if not stop_state["requested"]:
            stop_state["requested"] = True
            print(
                f"\n[SAFETY] Eval received signal {signum}; draining active seeds and exiting cleanly...",
                flush=True,
            )

    signal.signal(signal.SIGINT, _handle_stop_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop_signal)

    all_rows = list(existing_rows)
    completed_count = len(existing_rows)

    try:
        if eval_workers > 1 and pending_jobs:
            mp_ctx = multiprocessing.get_context("spawn")
            tasks = [
                {
                    "cfg": cfg,
                    "model_key": model_cfg.key,
                    "network": args.network,
                    "demand": args.demand,
                    "seed": seed,
                    "idx": idx,
                    "num_seconds": args.num_seconds,
                    "route_file_override": args.route_file,
                    "checkpoint": args.checkpoint,
                    "green_duration_s": args.green_duration,
                    "save_telemetry": args.save_telemetry,
                    "out_dir": str(out_dir),
                    "run_stem": run_stem,
                    "model_display_name": model_display_name,
                    "backend": resolved_backend,
                    "stagger_s": 0.15 * (pos % eval_workers) if pos < eval_workers else 0.0,
                }
                for pos, (idx, seed) in enumerate(pending_jobs)
            ]

            # Use bounded sliding-window submission so thermal/RAM cooldown pauses genuinely idle workers.
            with ProcessPoolExecutor(max_workers=eval_workers, mp_context=mp_ctx) as pool:
                task_iter = iter(tasks)
                in_flight: dict[Any, int] = {}

                def _refill_window() -> None:
                    while len(in_flight) < eval_workers and not stop_state["requested"]:
                        try:
                            nxt = next(task_iter)
                        except StopIteration:
                            break
                        fut = pool.submit(_evaluate_seed_worker, nxt)
                        in_flight[fut] = int(nxt["seed"])

                _refill_window()
                while in_flight:
                    done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        in_flight.pop(fut, None)
                        res = fut.result()
                        seed = int(res["seed"])
                        demand_label = str(res["demand_label"])
                        summary = res["metrics_summary"]
                        wall_s = float(res["wall_s"])

                        row = build_eval_row(
                            summary,
                            model_name=model_display_name,
                            network=args.network,
                            demand_regime=demand_label,
                            seed=seed,
                        )
                        append_csv_row(per_seed_csv, EPISODE_SUMMARY_COLUMNS, row)
                        all_rows.append(row)
                        write_summary_aggregates_csv(all_rows, summary_csv)

                        completed_count += 1
                        print(
                            f"[{model_tag} | {args.network}/{demand_label}] Done {completed_count:02d}/{args.episodes:02d} "
                            f"(seed={seed}) | Delay={summary['avg_vehicle_delay_s_per_veh']:.2f}s | "
                            f"MaxWait={summary['max_lane_wait_s']:.1f}s | "
                            f"Thru={summary['throughput_veh_per_hr']:.1f}/hr | "
                            f"CO2={summary['total_co2_g_per_km']:.1f}g/km | "
                            f"Overrides={res['starvation_overrides']} ({wall_s:.1f}s)",
                            flush=True,
                        )

                    # Check thermals/RAM before dispatching new seeds; if hot, wait for in-flight to drain then cool.
                    if not stop_state["requested"]:
                        snap = safety_monitor.snapshot() if safety_cfg.enabled else {}
                        crit_r, warn_r, _ = (
                            safety_monitor._evaluate_reasons(snap) if safety_cfg.enabled else ([], [], False)
                        )
                        if crit_r or warn_r:
                            # Drain active workers first so CPU genuinely cools down during guard pause.
                            if in_flight:
                                for dfut in wait(in_flight.keys())[0]:
                                    in_flight.pop(dfut, None)
                                    res = dfut.result()
                                    seed = int(res["seed"])
                                    demand_label = str(res["demand_label"])
                                    summary = res["metrics_summary"]
                                    wall_s = float(res["wall_s"])
                                    row = build_eval_row(
                                        summary,
                                        model_name=model_display_name,
                                        network=args.network,
                                        demand_regime=demand_label,
                                        seed=seed,
                                    )
                                    append_csv_row(per_seed_csv, EPISODE_SUMMARY_COLUMNS, row)
                                    all_rows.append(row)
                                    write_summary_aggregates_csv(all_rows, summary_csv)
                                    completed_count += 1
                                    print(
                                        f"[{model_tag} | {args.network}/{demand_label}] Done {completed_count:02d}/{args.episodes:02d} "
                                        f"(seed={seed}) | Delay={summary['avg_vehicle_delay_s_per_veh']:.2f}s | "
                                        f"MaxWait={summary['max_lane_wait_s']:.1f}s | "
                                        f"Thru={summary['throughput_veh_per_hr']:.1f}/hr | "
                                        f"CO2={summary['total_co2_g_per_km']:.1f}g/km | "
                                        f"Overrides={res['starvation_overrides']} ({wall_s:.1f}s)",
                                        flush=True,
                                    )
                            safety_monitor.check_and_guard(
                                stage=f"eval {completed_count}/{args.episodes}",
                                force=True,
                            )
                        else:
                            safety_monitor.check_and_guard(stage=f"eval {completed_count}/{args.episodes}")
                        _refill_window()

                if stop_state["requested"]:
                    sys.exit(130)
        elif pending_jobs:
            tmp_dir: Path | None = (
                Path(tempfile.mkdtemp(prefix=f"sumo_eval_stress_{os.getpid()}_"))
                if is_random_stress
                else None
            )
            env = build_experiment_env(
                cfg=cfg,
                model_cfg=model_cfg,
                network=args.network,
                demand="balanced" if is_random_stress else args.demand,
                num_seconds=args.num_seconds,
                route_file_override=None if is_random_stress else args.route_file,
                use_gui=args.gui,
                validate_contracts=False,
                label=f"eval_{os.getpid()}_init",
            )
            try:
                num_actions = env.num_actions_map[env.ts_id]
                if is_random_stress:
                    env.close()
                    env = None

                if is_rl and args.checkpoint:
                    controller, _ = build_agent_from_checkpoint(
                        args.checkpoint,
                        model_cfg,
                        num_actions=num_actions,
                        cfg=cfg,
                        device="cpu",
                    )
                else:
                    controller = build_controller_or_agent(
                        model_cfg,
                        num_actions=num_actions,
                        cfg=cfg,
                        green_duration_s=args.green_duration,
                        device="cpu",
                    )

                for idx, seed in pending_jobs:
                    if stop_state["requested"]:
                        sys.exit(130)
                    safety_monitor.check_and_guard(
                        stage=f"eval-seq {completed_count}/{args.episodes}",
                        allow_breather=(completed_count > 0),
                    )
                    np.random.seed(seed)
                    torch.manual_seed(seed)

                    tmp_route_path: Path | None = None
                    demand_label = args.demand
                    if is_random_stress:
                        assert tmp_dir is not None
                        tmp_route_path = tmp_dir / f"stress_seed{seed}_{os.getpid()}.rou.xml"
                        gen_meta = generate_random_demand_route(
                            network=args.network,
                            output_path=tmp_route_path,
                            seed=seed,
                            num_seconds=args.num_seconds,
                        )
                        demand_label = f"random_stress:{gen_meta['archetype']}"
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
                            label=f"eval_{os.getpid()}_{seed}",
                        )

                    assert env is not None
                    t0 = time.time()
                    result = run_episode(
                        env=env,
                        controller=controller,
                        model_cfg=model_cfg,
                        seed=seed,
                        train=False,
                        record_telemetry=bool(args.save_telemetry and idx == 0 and not env.is_multi_agent),
                        episode_idx=idx + 1,
                    )
                    wall_s = time.time() - t0
                    summary = result["metrics_summary"]

                    if is_random_stress:
                        env.close()
                        env = None
                        if tmp_route_path is not None:
                            tmp_route_path.unlink(missing_ok=True)

                    row = build_eval_row(
                        summary,
                        model_name=model_display_name,
                        network=args.network,
                        demand_regime=demand_label,
                        seed=seed,
                    )
                    append_csv_row(per_seed_csv, EPISODE_SUMMARY_COLUMNS, row)
                    all_rows.append(row)
                    write_summary_aggregates_csv(all_rows, summary_csv)

                    recorder = result["recorder"]
                    if recorder is not None:
                        recorder.export(
                            output_dir=out_dir,
                            run_name=f"{run_stem}_seed{seed}",
                            model_name=model_display_name,
                            network=args.network,
                            demand_regime=demand_label,
                            seed=seed,
                        )

                    completed_count += 1
                    print(
                        f"[{model_tag} | {args.network}/{demand_label}] Seed {completed_count:02d}/{args.episodes:02d} "
                        f"(seed={seed}) | Delay={summary['avg_vehicle_delay_s_per_veh']:.2f}s | "
                        f"MaxWait={summary['max_lane_wait_s']:.1f}s | "
                        f"Thru={summary['throughput_veh_per_hr']:.1f}/hr | "
                        f"CO2={summary['total_co2_g_per_km']:.1f}g/km | "
                        f"Overrides={result['starvation_overrides']} ({wall_s:.1f}s)",
                        flush=True,
                    )
            finally:
                if env is not None:
                    env.close()
                if tmp_dir is not None:
                    shutil.rmtree(tmp_dir, ignore_errors=True)

        # Ensure deterministic ordering in summary_csv and upsert v2 master logs if applicable.
        all_rows_sorted = sorted(all_rows, key=lambda r: int(r["seed"]))
        if all_rows_sorted:
            write_summary_aggregates_csv(all_rows_sorted, summary_csv)

        print(f"\nSaved per-seed evaluation rows to: {per_seed_csv}", flush=True)
        print(f"Saved aggregate summary to: {summary_csv}", flush=True)

        if all_rows_sorted and (v2_mode or args.v2_log_dir is not None):
            v2_master_dir = Path(args.v2_log_dir) if args.v2_log_dir is not None else out_dir
            v2_sum, v2_ps = upsert_v2_master_csvs(
                v2_log_dir=v2_master_dir,
                network=args.network,
                model_key=model_tag,
                model_display_name=model_display_name,
                demand_regime=args.demand,
                per_seed_rows=all_rows_sorted,
            )
            print(f"Upserted v2 summary CSV:  {v2_sum}", flush=True)
            print(f"Upserted v2 per-seed CSV: {v2_ps}", flush=True)
    finally:
        cleanup_sumo_processes(only_children=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
