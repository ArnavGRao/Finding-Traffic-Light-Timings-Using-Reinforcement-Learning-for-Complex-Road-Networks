"""Verify SafetyShieldedTrafficEnv across all 4 ablation configs for v1 and v2 configs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.hardware import configure_sumo_backend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify SafetyShieldedTrafficEnv wrapper contracts.")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs/default.json"))
    parser.add_argument(
        "--network",
        type=str,
        default="auto",
        choices=("auto", "single_intersection", "resco_4x4"),
        help="Target network ('auto' uses resco_4x4 for v2 configs and single_intersection for v1).",
    )
    parser.add_argument("--backend", type=str, default="auto", choices=("auto", "libsumo", "traci"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend = configure_sumo_backend(args.backend, use_gui=False)

    import sumo_rl
    from src.env.wrapper import SafetyShieldedTrafficEnv
    from src.utils.contracts import get_config_num_lanes

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    obs_dim = int(cfg["observation"]["state_dim"])
    num_lanes = get_config_num_lanes(cfg)
    arch_version = str(cfg.get("arch_version", "v1")).lower()
    network = ("resco_4x4" if arch_version == "v2" else "single_intersection") if args.network == "auto" else args.network

    if network == "resco_4x4":
        net_file = str(REPO_ROOT / "networks/resco_4x4/grid4x4.net.xml")
        route_file = str(REPO_ROOT / "networks/resco_4x4/demand_balanced_symmetric.rou.xml")
        single_agent = False
    else:
        net_file = str(REPO_ROOT / "networks/single_intersection/single-intersection.net.xml")
        route_file = str(REPO_ROOT / "networks/single_intersection/single-intersection-vhvh.rou.xml")
        single_agent = True

    ablation_configs = [
        ("Model A (Baseline D3QN)", False, False),
        ("Model B (D3QN + Shield)", True, False),
        ("Model C (D3QN + Starvation)", False, True),
        ("Model D (Complete Proposed)", True, True),
    ]

    print(
        f"Verifying SafetyShieldedTrafficEnv | config={Path(args.config).name} | "
        f"network={network} | obs_dim={obs_dim} | num_lanes={num_lanes} | backend={backend}"
    )

    for name, use_shield, use_starvation in ablation_configs:
        base_env = sumo_rl.SumoEnvironment(
            net_file=net_file,
            route_file=route_file,
            single_agent=single_agent,
            use_gui=False,
            num_seconds=200,
            delta_time=int(cfg["shield"]["delta_time_s"]),
            yellow_time=0,
            min_green=0,
            sumo_warnings=False,
            additional_sumo_cmd="--no-step-log true --duration-log.disable true",
        )
        env = SafetyShieldedTrafficEnv(
            base_env,
            cfg=cfg,
            use_shield=use_shield,
            use_starvation_reward=use_starvation,
            validate_contracts=True,
        )
        try:
            obs, info = env.reset(seed=42)
            blocked_count = 0
            last_reward = 0.0
            for _ in range(20):
                if env.is_multi_agent:
                    proposed = {
                        tid: (info[tid]["active_phase"] + 1) % env.num_actions_map[tid]
                        for tid in env.ts_ids
                    }
                    obs, reward, terminated, truncated, info = env.step(proposed)
                    for tid in env.ts_ids:
                        assert obs[tid].shape == (obs_dim,), f"Expected ({obs_dim},), got {obs[tid].shape}"
                        assert len(info[tid]["lane_ids"]) == num_lanes
                        assert len(info[tid]["out_lane_queues"]) == num_lanes
                        if not info[tid]["mask_approved"]:
                            blocked_count += 1
                    last_reward = float(sum(reward.values()) / len(env.ts_ids))
                else:
                    proposed = (info["active_phase"] + 1) % env.action_space.n
                    obs, reward, terminated, truncated, info = env.step(proposed)
                    assert obs.shape == (obs_dim,), f"Expected ({obs_dim},), got {obs.shape}"
                    assert len(info["lane_ids"]) == num_lanes
                    assert len(info["out_lane_queues"]) == num_lanes
                    if not info["mask_approved"]:
                        blocked_count += 1
                    last_reward = float(reward)
            print(
                f"{name}: passed contract validation | obs_dim={obs_dim} | "
                f"blocked_switches={blocked_count} | last_reward={last_reward:.4f}"
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()
