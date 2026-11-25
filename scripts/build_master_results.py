"""Concatenate all per-seed evaluation results across networks, regimes, and models into master CSVs."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SEVEN_METRICS: tuple[str, ...] = (
    "avg_vehicle_delay_s_per_veh",
    "max_lane_wait_s",
    "lane_wait_variance_s2",
    "max_queue_vehicles",
    "throughput_veh_per_hr",
    "total_co2_g_per_km",
    "oscillation_switches_per_hr",
)

NETWORK_ORDER = ("single_intersection", "resco_4x4")
REGIME_ORDER = ("balanced", "asymmetric", "tidal")
MODEL_ORDER = (
    "fixed_time_20s",
    "fixed_time_30s",
    "fixed_time_45s",
    "max_pressure",
    "vanilla_dqn",
    "d3qn_base",
    "d3qn_shield",
    "d3qn_starvation",
    "d3qn_proposed",
)

PER_SEED_MASTER_COLUMNS: tuple[str, ...] = (
    "network",
    "model",
    "model_name",
    "demand_regime",
    "seed",
    *SEVEN_METRICS,
    "n_seeds_in_group",
    "is_complete_50_seeds",
)


def _atomic_write_csv(path: Path, fieldnames: list[str] | tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp_path, path)


def _collect_group_rows(model_dir: Path) -> list[dict[str, Any]]:
    """Read combined_50_seeds.csv if present, otherwise merge slice_*/*_per_seed.csv."""
    combined = model_dir / "combined_50_seeds.csv"
    source_files = [combined] if combined.exists() else sorted(model_dir.glob("slice_*/*_per_seed.csv"))
    rows_by_seed: dict[int, dict[str, Any]] = {}
    for csv_path in source_files:
        with csv_path.open("r", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                seed_str = str(row.get("seed", "")).strip()
                if not seed_str:
                    continue
                rows_by_seed[int(seed_str)] = dict(row)
    return [rows_by_seed[s] for s in sorted(rows_by_seed)]


def _sort_key_group(network: str, model: str, regime: str) -> tuple[int, int, int, str, str, str]:
    net_i = NETWORK_ORDER.index(network) if network in NETWORK_ORDER else 99
    reg_i = REGIME_ORDER.index(regime) if regime in REGIME_ORDER else 99
    mod_i = MODEL_ORDER.index(model) if model in MODEL_ORDER else 99
    return (net_i, reg_i, mod_i, network, regime, model)


def build_master_csvs(
    eval_root: Path,
    master_per_seed_csv: Path,
    master_summary_csv: Path,
    v2_eval_root: Path | None = None,
) -> tuple[int, int]:
    if not eval_root.exists():
        raise FileNotFoundError(f"Evaluation directory not found: {eval_root}")

    group_map: dict[tuple[str, str, str], Path] = {}
    for root_dir in (eval_root, v2_eval_root):
        if root_dir is None or not root_dir.exists():
            continue
        for net_dir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
            for regime_dir in sorted(p for p in net_dir.iterdir() if p.is_dir()):
                for model_dir in sorted(p for p in regime_dir.iterdir() if p.is_dir()):
                    # Later root (v2_eval_root) overrides earlier root (v1 eval_root) for the same (network, model, regime).
                    group_map[(net_dir.name, model_dir.name, regime_dir.name)] = model_dir

    groups: list[tuple[str, str, str, Path]] = [
        (net, model, regime, path) for (net, model, regime), path in group_map.items()
    ]
    groups.sort(key=lambda item: _sort_key_group(item[0], item[1], item[2]))

    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    summary_columns = ["network", "model", "model_name", "demand_regime", "n_seeds", "is_complete_50_seeds"]
    for metric in SEVEN_METRICS:
        summary_columns.extend([f"{metric}_mean", f"{metric}_std"])

    for network, model, regime, model_dir in groups:
        rows = _collect_group_rows(model_dir)
        if not rows:
            continue
        n_seeds = len(rows)
        is_complete = int(n_seeds >= 50)
        model_name = str(rows[0].get("model_name", model))

        for r in rows:
            out_row: dict[str, Any] = {
                "network": network,
                "model": model,
                "model_name": str(r.get("model_name", model_name)),
                "demand_regime": regime,
                "seed": int(r["seed"]),
                "n_seeds_in_group": n_seeds,
                "is_complete_50_seeds": is_complete,
            }
            for metric in SEVEN_METRICS:
                out_row[metric] = float(r[metric])
            per_seed_rows.append(out_row)

        srow: dict[str, Any] = {
            "network": network,
            "model": model,
            "model_name": model_name,
            "demand_regime": regime,
            "n_seeds": n_seeds,
            "is_complete_50_seeds": is_complete,
        }
        for metric in SEVEN_METRICS:
            vals = np.array([float(r[metric]) for r in rows], dtype=np.float64)
            srow[f"{metric}_mean"] = round(float(np.mean(vals)), 4)
            srow[f"{metric}_std"] = round(float(np.std(vals)), 4)
        summary_rows.append(srow)

    _atomic_write_csv(master_per_seed_csv, PER_SEED_MASTER_COLUMNS, per_seed_rows)
    _atomic_write_csv(master_summary_csv, summary_columns, summary_rows)

    print(
        f"Wrote {len(per_seed_rows)} per-seed rows -> {master_per_seed_csv}\n"
        f"Wrote {len(summary_rows)} summary rows  -> {master_summary_csv}",
        flush=True,
    )
    print("\n" + "=" * 120, flush=True)
    print("MASTER SUMMARY ACROSS ALL NETWORKS, REGIMES, AND MODELS", flush=True)
    print("=" * 120, flush=True)
    print(
        f"{'Network':<19} {'Regime':<10} {'Model':<16} {'N':>3} "
        f"{'Delay(s)':>14} {'MaxWait(s)':>13} {'WaitVar(s2)':>14} "
        f"{'MaxQ':>10} {'Thru(/hr)':>13} {'CO2(g/km)':>12} {'Osc(/hr)':>11}",
        flush=True,
    )
    print("-" * 120, flush=True)
    for r in summary_rows:
        print(
            f"{r['network']:<19} {r['demand_regime']:<10} {r['model']:<16} {r['n_seeds']:>3} "
            f"{r['avg_vehicle_delay_s_per_veh_mean']:6.2f}+/-{r['avg_vehicle_delay_s_per_veh_std']:5.2f} "
            f"{r['max_lane_wait_s_mean']:6.1f}+/-{r['max_lane_wait_s_std']:4.1f} "
            f"{r['lane_wait_variance_s2_mean']:7.1f}+/-{r['lane_wait_variance_s2_std']:5.1f} "
            f"{r['max_queue_vehicles_mean']:4.1f}+/-{r['max_queue_vehicles_std']:3.1f} "
            f"{r['throughput_veh_per_hr_mean']:6.1f}+/-{r['throughput_veh_per_hr_std']:4.1f} "
            f"{r['total_co2_g_per_km_mean']:6.1f}+/-{r['total_co2_g_per_km_std']:4.1f} "
            f"{r['oscillation_switches_per_hr_mean']:5.1f}+/-{r['oscillation_switches_per_hr_std']:4.1f}",
            flush=True,
        )
    print("=" * 120, flush=True)
    return len(per_seed_rows), len(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Concatenate all evaluation CSVs into master CSV files.")
    parser.add_argument("--eval-root", type=Path, default=REPO_ROOT / "outputs/logs/eval_50_seeds")
    parser.add_argument(
        "--v2-eval-root",
        type=Path,
        default=REPO_ROOT / "outputs/logs/v2/eval_50_seeds",
        help="Optional v2 evaluation root whose (network, model, regime) groups override v1 groups when present.",
    )
    parser.add_argument("--master-per-seed", type=Path, default=REPO_ROOT / "outputs/logs/master_all_eval_per_seed.csv")
    parser.add_argument("--master-summary", type=Path, default=REPO_ROOT / "outputs/logs/master_results_summary.csv")
    args = parser.parse_args()
    build_master_csvs(args.eval_root, args.master_per_seed, args.master_summary, v2_eval_root=args.v2_eval_root)


if __name__ == "__main__":
    main()
