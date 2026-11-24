"""Resumable parallel 50-seed evaluation runner for common Fixed-Time traffic light timings."""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.contracts import EPISODE_SUMMARY_COLUMNS
from src.utils.hardware import cleanup_sumo_processes

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:
    psutil = None  # type: ignore[assignment]

DEFAULT_TIMINGS_S: tuple[int, ...] = (20, 30, 45)
DEFAULT_NETWORKS: tuple[str, ...] = ("single_intersection", "resco_4x4")
EVAL_REGIMES: tuple[str, ...] = ("balanced", "asymmetric", "tidal")

SEVEN_METRICS: tuple[str, ...] = (
    "avg_vehicle_delay_s_per_veh",
    "max_lane_wait_s",
    "lane_wait_variance_s2",
    "max_queue_vehicles",
    "throughput_veh_per_hr",
    "total_co2_g_per_km",
    "oscillation_switches_per_hr",
)

_PRINT_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def _atomic_write_csv(path: Path, fieldnames: list[str] | tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.{threading.get_ident()}.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp_path, path)


def _has_all_seeds(csv_path: Path, seed_start: int, num_seeds: int) -> bool:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return False
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    except Exception:
        return False
    expected = set(range(seed_start, seed_start + num_seeds))
    seen = {int(r["seed"]) for r in rows if "seed" in r and str(r["seed"]).strip() != ""}
    return expected.issubset(seen) and len(rows) >= num_seeds


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if psutil is not None:
        try:
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.terminate()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            try:
                parent.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            _, alive = psutil.wait_procs([*children, parent], timeout=5)
            for p in alive:
                try:
                    p.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            return
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return
        except Exception:
            pass
    if sys.platform != "win32" and hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
            return
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                return
            except Exception:
                pass
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_chunk(
    *,
    network: str,
    regime: str,
    green_s: int,
    seed_start: int,
    episodes: int,
    num_seconds: int,
    slice_dir: Path,
    save_telemetry: bool,
    stagger_s: float,
    backend: str = "auto",
    max_retries: int = 2,
) -> Path:
    if stagger_s > 0.0:
        time.sleep(stagger_s)
    slice_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.evaluate",
        "--model", "fixed_time",
        "--green-duration", str(green_s),
        "--network", network,
        "--demand", regime,
        "--episodes", str(episodes),
        "--seed-start", str(seed_start),
        "--num-seconds", str(num_seconds),
        "--output-dir", str(slice_dir),
        "--workers", "1",
        "--backend", backend,
        "--resume",
    ]
    if save_telemetry:
        cmd.append("--save-telemetry")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    popen_kwargs: dict[str, Any] = {
        "cwd": str(REPO_ROOT),
        "env": env,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if sys.platform != "win32":
        popen_kwargs["start_new_session"] = True

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 2):
        proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            _, stderr_text = proc.communicate()
            if proc.returncode == 0:
                return slice_dir / f"fixed_time_{green_s}s_{network}_{regime}_per_seed.csv"
            last_exc = RuntimeError(
                f"Chunk fixed_time_{green_s}s {network}/{regime} seeds {seed_start}..{seed_start + episodes - 1} "
                f"exited {proc.returncode}: {stderr_text.strip()[-400:]}"
            )
        except BaseException:
            _terminate_process_group(proc)
            raise
        finally:
            _terminate_process_group(proc)

        if attempt <= max_retries:
            time.sleep(3.0)

    assert last_exc is not None
    raise last_exc


def _evaluate_combo(
    *,
    outputs_root: Path,
    network: str,
    regime: str,
    green_s: int,
    seed_start: int,
    num_seeds: int,
    num_seconds: int,
    workers: int,
    backend: str = "auto",
) -> dict[str, tuple[float, float]]:
    model_dir_name = f"fixed_time_{green_s}s"
    regime_dir = outputs_root / "logs" / "eval_50_seeds" / network / regime / model_dir_name
    combined_csv = regime_dir / "combined_50_seeds.csv"
    summary_csv = regime_dir / "summary_mu_sigma.csv"

    if _has_all_seeds(combined_csv, seed_start, num_seeds) and summary_csv.exists():
        _log(f"[SKIP] {model_dir_name} | {network}/{regime} already has {num_seeds} seeds.")
        stats: dict[str, tuple[float, float]] = {}
        with summary_csv.open("r", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                stats[row["metric"]] = (float(row["mean"]), float(row["std"]))
        return stats

    t0 = time.time()
    n_chunks = min(max(1, workers), num_seeds)
    base_size, rem = divmod(num_seeds, n_chunks)
    chunks: list[tuple[int, int, Path, bool]] = []
    cursor = seed_start
    for idx in range(n_chunks):
        count = base_size + (1 if idx < rem else 0)
        end_seed = cursor + count - 1
        slice_dir = regime_dir / f"slice_{cursor}_{end_seed}"
        chunks.append((cursor, count, slice_dir, idx == 0 and network == "single_intersection"))
        cursor += count

    chunk_csvs: list[Path] = []
    with ThreadPoolExecutor(max_workers=n_chunks) as pool:
        futs = [
            pool.submit(
                _run_chunk,
                network=network,
                regime=regime,
                green_s=green_s,
                seed_start=c_start,
                episodes=c_count,
                num_seconds=num_seconds,
                slice_dir=s_dir,
                save_telemetry=save_tel,
                stagger_s=idx * 0.6,
                backend=backend,
            )
            for idx, (c_start, c_count, s_dir, save_tel) in enumerate(chunks)
        ]
        for fut in as_completed(futs):
            chunk_csvs.append(fut.result())

    rows_by_seed: dict[int, dict[str, Any]] = {}
    for csv_path in chunk_csvs:
        with csv_path.open("r", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                rows_by_seed[int(row["seed"])] = row

    expected = list(range(seed_start, seed_start + num_seeds))
    missing = [s for s in expected if s not in rows_by_seed]
    if missing:
        raise RuntimeError(f"Missing seeds for {model_dir_name} {network}/{regime}: {missing[:10]}")

    ordered_rows = [rows_by_seed[s] for s in expected]
    _atomic_write_csv(combined_csv, EPISODE_SUMMARY_COLUMNS, ordered_rows)

    summary_rows: list[dict[str, Any]] = []
    stats = {}
    for metric in SEVEN_METRICS:
        vals = np.array([float(r[metric]) for r in ordered_rows], dtype=np.float64)
        m_val = float(np.mean(vals))
        s_val = float(np.std(vals))
        stats[metric] = (m_val, s_val)
        summary_rows.append({"metric": metric, "mean": m_val, "std": s_val})
    _atomic_write_csv(summary_csv, ("metric", "mean", "std"), summary_rows)

    wall_s = time.time() - t0
    _log(
        f"[DONE] {model_dir_name:<14} | {network:<19} | {regime:<10} | "
        f"Delay={stats['avg_vehicle_delay_s_per_veh'][0]:6.2f}+/-{stats['avg_vehicle_delay_s_per_veh'][1]:4.2f}s | "
        f"MaxWait={stats['max_lane_wait_s'][0]:5.1f}s | "
        f"Thru={stats['throughput_veh_per_hr'][0]:6.1f}/hr | "
        f"CO2={stats['total_co2_g_per_km'][0]:6.1f}g/km ({wall_s:.1f}s)"
    )
    return stats


def _write_network_leaderboard(
    outputs_root: Path,
    network: str,
    timings_s: list[int],
    num_seeds: int,
) -> Path:
    leaderboard_csv = outputs_root / "logs" / f"{network}_fixed_time_leaderboard.csv"
    fieldnames = ["network", "model", "green_duration_s", "regime", "n_seeds"]
    for metric in SEVEN_METRICS:
        fieldnames.extend([f"{metric}_mean", f"{metric}_std"])

    rows: list[dict[str, Any]] = []
    for green_s in timings_s:
        model_dir_name = f"fixed_time_{green_s}s"
        for regime in EVAL_REGIMES:
            summary_csv = (
                outputs_root / "logs" / "eval_50_seeds" / network / regime / model_dir_name / "summary_mu_sigma.csv"
            )
            if not summary_csv.exists():
                continue
            stats: dict[str, tuple[float, float]] = {}
            with summary_csv.open("r", newline="", encoding="utf-8") as stream:
                for srow in csv.DictReader(stream):
                    stats[srow["metric"]] = (float(srow["mean"]), float(srow["std"]))
            lrow: dict[str, Any] = {
                "network": network,
                "model": model_dir_name,
                "green_duration_s": green_s,
                "regime": regime,
                "n_seeds": num_seeds,
            }
            for metric in SEVEN_METRICS:
                mv, sv = stats.get(metric, (float("nan"), float("nan")))
                lrow[f"{metric}_mean"] = round(mv, 4)
                lrow[f"{metric}_std"] = round(sv, 4)
            rows.append(lrow)

    _atomic_write_csv(leaderboard_csv, fieldnames, rows)

    _log("\n" + "=" * 112)
    _log(f"{network.upper().replace('_', '-')} FIXED-TIME 50-SEED LEADERBOARD (mean +/- std)")
    _log("=" * 112)
    _log(
        f"{'Model':<16} {'Regime':<11} {'Delay(s)':>14} {'MaxWait(s)':>14} "
        f"{'WaitVar(s2)':>14} {'MaxQ':>10} {'Thru(/hr)':>14} {'CO2(g/km)':>13} {'Osc(/hr)':>11}"
    )
    _log("-" * 112)
    for r in rows:
        _log(
            f"{r['model']:<16} {r['regime']:<11} "
            f"{r['avg_vehicle_delay_s_per_veh_mean']:6.2f}+/-{r['avg_vehicle_delay_s_per_veh_std']:5.2f} "
            f"{r['max_lane_wait_s_mean']:6.1f}+/-{r['max_lane_wait_s_std']:5.1f} "
            f"{r['lane_wait_variance_s2_mean']:7.1f}+/-{r['lane_wait_variance_s2_std']:5.1f} "
            f"{r['max_queue_vehicles_mean']:4.1f}+/-{r['max_queue_vehicles_std']:3.1f} "
            f"{r['throughput_veh_per_hr_mean']:6.1f}+/-{r['throughput_veh_per_hr_std']:5.1f} "
            f"{r['total_co2_g_per_km_mean']:6.1f}+/-{r['total_co2_g_per_km_std']:4.1f} "
            f"{r['oscillation_switches_per_hr_mean']:5.1f}+/-{r['oscillation_switches_per_hr_std']:4.1f}"
        )
    _log("=" * 112)
    _log(f"Saved leaderboard CSV: {leaderboard_csv}")
    return leaderboard_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate common Fixed-Time green timings across 50 held-out seeds.")
    parser.add_argument("--networks", nargs="+", default=list(DEFAULT_NETWORKS), choices=DEFAULT_NETWORKS)
    parser.add_argument("--timings", nargs="+", type=int, default=list(DEFAULT_TIMINGS_S))
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--num-seconds", type=int, default=3600)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--backend", type=str, default="auto", choices=("auto", "libsumo", "traci"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs_root = REPO_ROOT / "outputs"
    _log(
        f"Starting Fixed-Time 50-seed evaluation: networks={args.networks}, "
        f"timings={args.timings}s, regimes={list(EVAL_REGIMES)}, workers={args.workers}, backend={args.backend}"
    )

    try:
        for network in args.networks:
            for green_s in args.timings:
                for regime in EVAL_REGIMES:
                    _evaluate_combo(
                        outputs_root=outputs_root,
                        network=network,
                        regime=regime,
                        green_s=green_s,
                        seed_start=args.seed_start,
                        num_seeds=args.episodes,
                        num_seconds=args.num_seconds,
                        workers=args.workers,
                        backend=args.backend,
                    )
            _write_network_leaderboard(outputs_root, network, args.timings, args.episodes)
    finally:
        cleanup_sumo_processes(only_children=False)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
