"""Verify step-contract invariants for both v1 (33-dim / 8-lane) and v2 (59-dim / 12-lane) configs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.contracts import (
    EPISODE_SUMMARY_COLUMNS,
    MASK_ALLOW,
    MASK_BLOCK,
    TELEMETRY_COLUMNS,
    get_config_num_lanes,
    load_default_config,
    validate_step_contract,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify step-contract schema against a config JSON.")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs/default.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_default_config(args.config)
    obs_dim = int(cfg["observation"]["state_dim"])
    num_lanes = get_config_num_lanes(cfg)
    arch_version = str(cfg.get("arch_version", "v1")).lower()
    num_green_phases = 8 if arch_version == "v2" else 4

    dummy_obs = np.zeros((obs_dim,), dtype=np.float32)
    dummy_mask = np.full((num_green_phases,), MASK_BLOCK, dtype=np.float32)
    dummy_mask[0] = MASK_ALLOW
    dummy_info = {
        "sim_time": 5.0,
        "ts_id": "A0" if arch_version == "v2" else "t",
        "active_phase": 0,
        "elapsed_green_s": 5.0,
        "proposed_action": 1,
        "executed_action": 0,
        "mask_approved": False,
        "phase_switched": False,
        "lane_ids": [f"lane_{i}" for i in range(num_lanes)],
        "lane_vehicle_counts": [0.0] * num_lanes,
        "lane_queues": [0.0] * num_lanes,
        "lane_delays": [0.0] * num_lanes,
        "lane_max_waits": [0.0] * num_lanes,
        "step_throughput": 0,
        "step_co2_mg": 0.0,
        "step_distance_m": 0.0,
    }

    validate_step_contract(
        dummy_obs,
        dummy_mask,
        dummy_info,
        num_green_phases=num_green_phases,
        obs_dim=obs_dim,
        num_lanes=num_lanes,
    )
    # Also verify passing cfg directly works identically.
    validate_step_contract(
        dummy_obs,
        dummy_mask,
        dummy_info,
        num_green_phases=num_green_phases,
        cfg=cfg,
    )
    print(
        f"Contracts verified ({Path(args.config).name}, arch={arch_version}): "
        f"obs={dummy_obs.shape}, lanes={num_lanes}, mask={dummy_mask.shape}, "
        f"telemetry_cols={len(TELEMETRY_COLUMNS)}, summary_cols={len(EPISODE_SUMMARY_COLUMNS)}"
    )


if __name__ == "__main__":
    main()
