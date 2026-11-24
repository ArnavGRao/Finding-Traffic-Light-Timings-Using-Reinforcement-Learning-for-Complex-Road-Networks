"""Legacy deterministic RL evaluation script aligned with v1/v2 contracts & TraCIMetricsLogger."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import sumo_rl
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agents import D3QNAgent
from src.env.wrapper import SafetyShieldedTrafficEnv
from src.utils.contracts import EPISODE_SUMMARY_COLUMNS, TELEMETRY_COLUMNS
from src.utils.controllers import infer_network_and_demand, inspect_checkpoint_architecture
from src.utils.metrics import TraCIMetricsLogger
from src.utils.telemetry import TelemetryRecorder

MODEL_VARIANTS = {
    "vanilla_dqn": {"dueling": False, "double_dqn": False, "shield": False, "starvation": False},
    "model_a":     {"dueling": True,  "double_dqn": True,  "shield": False, "starvation": False},
    "model_b":     {"dueling": True,  "double_dqn": True,  "shield": True,  "starvation": False},
    "model_c":     {"dueling": True,  "double_dqn": True,  "shield": False, "starvation": True},
    "model_d":     {"dueling": True,  "double_dqn": True,  "shield": True,  "starvation": True},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="50-Seed Deterministic Evaluation for RL Traffic Agents")
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_VARIANTS.keys()))
    parser.add_argument("--regime", type=str, default="balanced")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pt checkpoint")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--net-file", type=str, default="networks/single_intersection/single-intersection.net.xml")
    parser.add_argument("--route-file", type=str, default="networks/single_intersection/single-intersection-vhvh.rou.xml")
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--num-seeds", type=int, default=50)
    parser.add_argument("--num-seconds", type=int, default=3600)
    parser.add_argument("--output-dir", type=str, default="outputs/eval")
    args = parser.parse_args()

    ckpt_meta = inspect_checkpoint_architecture(args.checkpoint)
    cfg_path = args.config
    if cfg_path is None:
        v2_cfg = REPO_ROOT / "configs/resco_4x4_v2.json"
        cfg_path = str(v2_cfg) if ckpt_meta.get("arch_version") == "v2" and v2_cfg.exists() else "configs/default.json"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    variant = MODEL_VARIANTS[args.model]
    os.makedirs(args.output_dir, exist_ok=True)
    network_name, _ = infer_network_and_demand(args.net_file, args.route_file)
    single_agent = "grid4x4" not in Path(args.net_file).name.lower()

    base_env = sumo_rl.SumoEnvironment(
        net_file=args.net_file,
        route_file=args.route_file,
        single_agent=single_agent,
        use_gui=False,
        num_seconds=args.num_seconds,
        delta_time=int(cfg["shield"]["delta_time_s"]),
        yellow_time=0,
        min_green=0,
        sumo_warnings=False,
        additional_sumo_cmd="--no-step-log true --duration-log.disable true",
    )
    env = SafetyShieldedTrafficEnv(
        base_env,
        cfg=cfg,
        use_shield=variant["shield"],
        use_starvation_reward=variant["starvation"],
        validate_contracts=False,
    )

    try:
        num_actions = env.num_actions_map[env.ts_id]
        agent = D3QNAgent(
            state_dim=int(ckpt_meta["state_dim"]),
            num_actions=int(ckpt_meta.get("num_actions", num_actions)),
            hidden_dim=int(ckpt_meta["hidden_dim"]),
            arch_version=str(ckpt_meta["arch_version"]),
            dueling=bool(ckpt_meta.get("dueling", variant["dueling"])),
            double_dqn=bool(ckpt_meta.get("double_dqn", variant["double_dqn"])),
            buffer_capacity=64,
        )
        ckpt = torch.load(args.checkpoint, map_location=agent.device, weights_only=True)
        agent.online_net.load_state_dict(ckpt["online_net"])
        agent.online_net.eval()

        summary_csv = os.path.join(args.output_dir, f"eval_{args.model}_{args.regime}.csv")
        telemetry_csv = os.path.join(args.output_dir, f"telemetry_{args.model}_{args.regime}_seed{args.start_seed}.csv")

        summary_rows: list[dict] = []
        first_seed_recorder: TelemetryRecorder | None = None

        for i in range(args.num_seeds):
            seed = args.start_seed + i
            obs_out, info_out = env.reset(seed=seed)
            logger = TraCIMetricsLogger(env.unwrapped.sumo)
            env.set_substep_callback(logger.record_step)

            if env.is_multi_agent:
                obs_map = obs_out
                info_map = info_out
            else:
                obs_map = {env.ts_id: obs_out}
                info_map = {env.ts_id: info_out}

            recorder: TelemetryRecorder | None = None
            if i == 0:
                recorder = TelemetryRecorder(episode=1, delta_time_s=env.delta_time_s, cfg=cfg)
                recorder.reset(episode=1, initial_info=info_map[env.ts_id])

            done = False
            while not done:
                if env.is_multi_agent:
                    obs_batch = np.stack([obs_map[tid] for tid in env.ts_ids], axis=0)
                    mask_batch = np.stack([info_map[tid]["action_mask"] for tid in env.ts_ids], axis=0)
                    acts = agent.act_batch(obs_batch, mask_batch, epsilon=0.0)
                    action_map = {tid: int(acts[idx]) for idx, tid in enumerate(env.ts_ids)}
                    obs_map, reward_map, term_map, trunc_map, info_map = env.step(action_map)
                    done = bool(term_map["__all__"] or trunc_map["__all__"])
                else:
                    tid = env.ts_id
                    action = agent.act(obs_map[tid], info_map[tid]["action_mask"], epsilon=0.0)
                    n_obs, rew, term, trunc, n_info = env.step(action)
                    obs_map = {tid: n_obs}
                    reward_map = {tid: rew}
                    info_map = {tid: n_info}
                    done = bool(term or trunc)

                if recorder is not None:
                    recorder.record_step(info_map[env.ts_id], float(reward_map[env.ts_id]), episode=1)

            env.set_substep_callback(None)
            metrics_summary = logger.summary()
            row = {
                "model_name": args.model,
                "network": network_name,
                "demand_regime": args.regime,
                "seed": int(seed),
            }
            for col in EPISODE_SUMMARY_COLUMNS:
                if col not in row:
                    row[col] = float(metrics_summary[col])
            summary_rows.append(row)

            if i == 0:
                first_seed_recorder = recorder

            if (i + 1) % 10 == 0 or (i + 1) == args.num_seeds:
                print(
                    f"[{args.model} | {args.regime}] Seed {i+1:02d}/{args.num_seeds:02d} -> "
                    f"Delay={row['avg_vehicle_delay_s_per_veh']:.2f}s | "
                    f"MaxWait={row['max_lane_wait_s']:.1f}s | "
                    f"Thru={row['throughput_veh_per_hr']:.1f}/hr | "
                    f"CO2={row['total_co2_g_per_km']:.1f}g/km"
                )

        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(EPISODE_SUMMARY_COLUMNS))
            writer.writeheader()
            writer.writerows(summary_rows)

        if first_seed_recorder is not None:
            t_df = first_seed_recorder.telemetry_dataframe()
            t_df[list(TELEMETRY_COLUMNS)].to_csv(telemetry_csv, index=False)

        print(f"\nSaved evaluation summary to: {summary_csv}")
        print(f"Saved sample telemetry to: {telemetry_csv}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
