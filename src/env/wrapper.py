from __future__ import annotations

from collections.abc import Callable, Mapping
import gymnasium as gym
import numpy as np
from src.env.reward import TrafficRewardCalculator
from src.env.shield import SafetyShield
from src.utils.contracts import get_config_num_lanes, validate_step_contract


def _parse_grid_spatial_coords(ts_id: str, grid_size: int = 4) -> np.ndarray:
    """Map RESCO grid junction IDs ('A0'..'D3') to normalized (row/3, col/3); fallback (0.5, 0.5)."""
    tid = ts_id.strip()
    if len(tid) >= 2 and tid[0].isalpha() and tid[1:].isdigit():
        col_idx = ord(tid[0].upper()) - ord("A")
        row_idx = int(tid[1:])
        denom = max(1, grid_size - 1)
        if 0 <= col_idx < grid_size and 0 <= row_idx < grid_size:
            return np.array(
                [np.clip(row_idx / denom, 0.0, 1.0), np.clip(col_idx / denom, 0.0, 1.0)],
                dtype=np.float32,
            )
    return np.array([0.5, 0.5], dtype=np.float32)


class SafetyShieldedTrafficEnv(gym.Wrapper):
    def __init__(
        self,
        env,
        cfg: dict,
        use_shield: bool = True,
        use_starvation_reward: bool = True,
        reward_mode: str | None = None,
        validate_contracts: bool = True,
        multi_agent: bool | None = None,
        substep_callback: Callable[[], None] | None = None,
    ):
        super().__init__(env)
        self.cfg = cfg
        self.validate_contracts = validate_contracts
        self.substep_callback = substep_callback
        self.delta_time_s = float(cfg["shield"]["delta_time_s"])  # 5.0
        self.norm_cfg = cfg["observation"]
        self.state_dim = int(self.norm_cfg["state_dim"])          # 59
        self.num_lanes = get_config_num_lanes(cfg)                # 12
        self.max_phases = int(self.norm_cfg["max_phases"])        # 8
        self.include_downstream = bool(self.norm_cfg.get("include_downstream", True))
        self.include_spatial_coords = bool(self.norm_cfg.get("include_spatial_coords", True))

        self.ts_ids = list(self.unwrapped.ts_ids)
        if multi_agent is None:
            self.is_multi_agent = (
                not bool(getattr(self.unwrapped, "single_agent", True))
            ) or len(self.ts_ids) > 1
        else:
            self.is_multi_agent = bool(multi_agent)

        self.traffic_signals = {
            tid: self.unwrapped.traffic_signals[tid] for tid in self.ts_ids
        }
        self.num_actions_map = {
            tid: int(self.traffic_signals[tid].num_green_phases)
            for tid in self.ts_ids
        }
        self.shields = {
            tid: SafetyShield(self.num_actions_map[tid], cfg, enabled=use_shield)
            for tid in self.ts_ids
        }
        self.reward_calcs = {
            tid: TrafficRewardCalculator(
                cfg,
                use_starvation_reward=use_starvation_reward,
                reward_mode=reward_mode,
            )
            for tid in self.ts_ids
        }
        self.spatial_coords: dict[str, np.ndarray] = {
            tid: _parse_grid_spatial_coords(tid) for tid in self.ts_ids
        }

        # Single-agent compatibility attributes
        self.ts_id = self.ts_ids[0]
        self.ts = self.traffic_signals[self.ts_id]
        self.num_actions = self.num_actions_map[self.ts_id]
        self.shield = self.shields[self.ts_id]
        self.reward_calc = self.reward_calcs[self.ts_id]

        self.current_phases: dict[str, int] = {tid: 0 for tid in self.ts_ids}
        self.elapsed_greens: dict[str, float] = {tid: 0.0 for tid in self.ts_ids}
        self._prev_lane_vehicles: dict[str, dict[str, set[str]]] = {}
        self._lane_vehicle_waits: dict[str, dict[str, dict[str, float]]] = {}
        self._last_max_waits: dict[str, np.ndarray] = {
            tid: np.zeros(self.num_lanes, dtype=np.float32) for tid in self.ts_ids
        }
        self.phase_to_lanes: dict[str, dict[int, set[int]]] = {tid: {} for tid in self.ts_ids}
        self.out_lanes_map: dict[str, list[str]] = {tid: [] for tid in self.ts_ids}
        self.min_green_blocks: dict[str, int] = {tid: 0 for tid in self.ts_ids}
        self.starvation_overrides: dict[str, int] = {tid: 0 for tid in self.ts_ids}

    def set_substep_callback(self, callback: Callable[[], None] | None) -> None:
        """Register or clear a callback invoked after every SUMO simulationStep."""
        self.substep_callback = callback

    def _get_traci(self):
        return self.unwrapped.sumo

    def _get_padded_lanes(self, tid: str) -> list[str]:
        raw_lanes = list(self.traffic_signals[tid].lanes[: self.num_lanes])
        if len(raw_lanes) < self.num_lanes:
            raw_lanes.extend([""] * (self.num_lanes - len(raw_lanes)))
        return raw_lanes

    def _get_padded_out_lanes(self, tid: str) -> list[str]:
        cached = self.out_lanes_map.get(tid)
        if cached:
            raw_out = list(cached[: self.num_lanes])
        else:
            raw_out = sorted(set(getattr(self.traffic_signals[tid], "out_lanes", [])))[: self.num_lanes]
        if len(raw_out) < self.num_lanes:
            raw_out.extend([""] * (self.num_lanes - len(raw_out)))
        return raw_out

    def _cache_phase_to_lanes(self, tid: str) -> dict[int, set[int]]:
        """Map green phase -> incoming lane indices and cache deterministic compass-aligned out_lanes."""
        traci = self._get_traci()
        lanes = self._get_padded_lanes(tid)
        lane_to_idx = {lane_id: idx for idx, lane_id in enumerate(lanes) if lane_id}
        controlled_links = traci.trafficlight.getControlledLinks(tid)

        # Derive deterministic, junction-symmetric outgoing lane order from XML controlled links
        # (sumo_rl builds ts.out_lanes via set(), which scrambles indices across PYTHONHASHSEEDs).
        ordered_out_lanes: list[str] = []
        seen_out: set[str] = set()
        for link_group in controlled_links:
            if not link_group:
                continue
            for link in link_group:
                if len(link) >= 2 and link[1] and not link[1].startswith(":"):
                    out_lane = link[1]
                    if out_lane not in seen_out:
                        seen_out.add(out_lane)
                        ordered_out_lanes.append(out_lane)
        for fallback_lane in sorted(set(getattr(self.traffic_signals[tid], "out_lanes", []))):
            if fallback_lane and not fallback_lane.startswith(":") and fallback_lane not in seen_out:
                seen_out.add(fallback_lane)
                ordered_out_lanes.append(fallback_lane)
        self.out_lanes_map[tid] = ordered_out_lanes

        mapping: dict[int, set[int]] = {}
        for phase_idx, green_phase in enumerate(self.traffic_signals[tid].green_phases):
            served: set[int] = set()
            for sig_char, link_group in zip(green_phase.state, controlled_links):
                if sig_char in ("G", "g") and link_group:
                    for link in link_group:
                        in_lane = link[0]
                        if in_lane in lane_to_idx:
                            served.add(lane_to_idx[in_lane])
            mapping[phase_idx] = served
        self.phase_to_lanes[tid] = mapping
        return mapping

    def _collect_lane_metrics(self, ts_id: str | None = None):
        tid = self.ts_id if ts_id is None else ts_id
        traci = self._get_traci()
        lanes = self._get_padded_lanes(tid)
        counts = np.zeros(self.num_lanes, dtype=np.float32)
        queues = np.zeros(self.num_lanes, dtype=np.float32)
        delays = np.zeros(self.num_lanes, dtype=np.float32)
        max_waits = np.zeros(self.num_lanes, dtype=np.float32)

        tid_waits = self._lane_vehicle_waits.get(tid, {})
        for idx, lane_id in enumerate(lanes):
            if not lane_id:
                continue
            veh_ids = traci.lane.getLastStepVehicleIDs(lane_id)
            counts[idx] = float(len(veh_ids))
            queues[idx] = float(traci.lane.getLastStepHaltingNumber(lane_id))
            if veh_ids:
                lane_wait_map = tid_waits.get(lane_id, {})
                waits = [
                    lane_wait_map.get(v, float(traci.vehicle.getWaitingTime(v)))
                    for v in veh_ids
                ]
                max_waits[idx] = float(max(waits))
                delays[idx] = float(np.mean(waits))

        out_lanes = self._get_padded_out_lanes(tid)
        out_queues = np.zeros(self.num_lanes, dtype=np.float32)
        if self.include_downstream or float(self.cfg["reward"].get("w5_spillback", 0.0)) > 0.0:
            for idx, lane_id in enumerate(out_lanes):
                if lane_id:
                    out_queues[idx] = float(traci.lane.getLastStepHaltingNumber(lane_id))

        return lanes, counts, queues, delays, max_waits, out_queues

    def _build_observation(
        self,
        counts: np.ndarray,
        queues: np.ndarray,
        max_waits: np.ndarray,
        ts_id: str | None = None,
        out_queues: np.ndarray | None = None,
    ) -> np.ndarray:
        tid = self.ts_id if ts_id is None else ts_id
        max_cap = float(self.norm_cfg["max_lane_capacity_veh"])
        max_wait_norm = float(self.norm_cfg["max_wait_norm_s"])
        max_green_norm = float(self.norm_cfg["max_green_norm_s"])

        norm_counts = np.clip(counts / max_cap, 0.0, 1.0)
        norm_queues = np.clip(queues / max_cap, 0.0, 1.0)
        norm_waits = np.clip(max_waits / max_wait_norm, 0.0, 1.0)

        phase_one_hot = np.zeros(self.max_phases, dtype=np.float32)
        phase_one_hot[self.current_phases[tid]] = 1.0

        norm_elapsed = np.array(
            [np.clip(self.elapsed_greens[tid] / max_green_norm, 0.0, 1.0)],
            dtype=np.float32,
        )

        # Unified layout: [counts(12), queues(12), waits(12), out_queues(12), phase(8), elapsed(1), coords(2)] = 59
        oq = out_queues if out_queues is not None else np.zeros(self.num_lanes, dtype=np.float32)
        norm_out_queues = np.clip(oq / max_cap, 0.0, 1.0)
        return np.concatenate(
            [
                norm_counts,
                norm_queues,
                norm_waits,
                norm_out_queues,
                phase_one_hot,
                norm_elapsed,
                self.spatial_coords[tid],
            ]
        ).astype(np.float32)

    def _snapshot_lane_vehicles(self, ts_id: str | None = None) -> dict[str, set[str]]:
        tid = self.ts_id if ts_id is None else ts_id
        traci = self._get_traci()
        return {
            lane_id: set(traci.lane.getLastStepVehicleIDs(lane_id))
            for lane_id in self._get_padded_lanes(tid)
            if lane_id
        }

    def _step_simulation_substeps(
        self, phase_plans: dict[str, dict]
    ) -> tuple[dict[str, float], dict[str, float]]:
        traci = self._get_traci()
        step_len = float(traci.simulation.getDeltaT())
        num_substeps = max(1, int(round(self.delta_time_s / step_len)))
        co2_by_ts = {tid: 0.0 for tid in self.ts_ids}
        dist_by_ts = {tid: 0.0 for tid in self.ts_ids}

        for sub_idx in range(num_substeps):
            elapsed_in_step = sub_idx * step_len
            for tid, plan in phase_plans.items():
                if not plan["switched"]:
                    state_str = plan["curr_state"]
                elif elapsed_in_step < plan["yellow_s"]:
                    state_str = plan["yellow_state"]
                elif elapsed_in_step < plan["yellow_s"] + plan["all_red_s"]:
                    state_str = plan["all_red_state"]
                else:
                    state_str = plan["next_state"]
                traci.trafficlight.setRedYellowGreenState(tid, state_str)

            traci.simulationStep()
            if self.substep_callback is not None:
                self.substep_callback()

            for tid in self.ts_ids:
                tid_waits = self._lane_vehicle_waits.setdefault(tid, {})
                for lane_id in self._get_padded_lanes(tid):
                    if not lane_id:
                        continue
                    co2_by_ts[tid] += traci.lane.getCO2Emission(lane_id) * step_len
                    veh_ids = traci.lane.getLastStepVehicleIDs(lane_id)
                    lane_wait_map = tid_waits.setdefault(lane_id, {})
                    curr_set = set(veh_ids)
                    for gone_v in list(lane_wait_map.keys()):
                        if gone_v not in curr_set:
                            del lane_wait_map[gone_v]
                    for v in veh_ids:
                        speed = float(traci.vehicle.getSpeed(v))
                        dist_by_ts[tid] += speed * step_len
                        prev_w = lane_wait_map.get(v, 0.0)
                        if speed < 0.1:
                            lane_wait_map[v] = prev_w + step_len
                        elif v not in lane_wait_map:
                            lane_wait_map[v] = 0.0

        return co2_by_ts, dist_by_ts

    def reset(self, *, seed=None, options=None):
        reset_out = self.env.reset(seed=seed, options=options)
        if isinstance(reset_out, tuple) and len(reset_out) == 2:
            _, raw_info = reset_out
        else:
            raw_info = {}
        traci = self._get_traci()
        sim_time = float(traci.simulation.getTime())

        obs_dict: dict[str, np.ndarray] = {}
        info_dict: dict[str, dict] = {}
        base_info = dict(raw_info) if isinstance(raw_info, Mapping) else {}

        for tid in self.ts_ids:
            self.reward_calcs[tid].reset()
            self.current_phases[tid] = 0
            self.elapsed_greens[tid] = 0.0
            self.min_green_blocks[tid] = 0
            self.starvation_overrides[tid] = 0

            green_state = self.traffic_signals[tid].green_phases[0].state
            traci.trafficlight.setRedYellowGreenState(tid, green_state)
            self._cache_phase_to_lanes(tid)

            self._prev_lane_vehicles[tid] = self._snapshot_lane_vehicles(tid)
            self._lane_vehicle_waits[tid] = {
                lane_id: {
                    v: float(traci.vehicle.getWaitingTime(v))
                    for v in traci.lane.getLastStepVehicleIDs(lane_id)
                }
                for lane_id in self._get_padded_lanes(tid)
                if lane_id
            }
            lanes, counts, queues, delays, max_waits, out_queues = self._collect_lane_metrics(tid)
            self._last_max_waits[tid] = max_waits
            obs = self._build_observation(counts, queues, max_waits, ts_id=tid, out_queues=out_queues)
            mask = self.shields[tid].get_action_mask(
                0, 0.0, lane_max_waits_s=max_waits, phase_to_lanes=self.phase_to_lanes[tid]
            )

            info = dict(base_info) if not self.is_multi_agent else {}
            info.update(
                {
                    "sim_time": sim_time,
                    "ts_id": tid,
                    "active_phase": 0,
                    "elapsed_green_s": 0.0,
                    "proposed_action": 0,
                    "executed_action": 0,
                    "mask_approved": True,
                    "phase_switched": False,
                    "action_mask": mask,
                    "lane_ids": lanes,
                    "lane_vehicle_counts": counts,
                    "lane_queues": queues,
                    "lane_delays": delays,
                    "lane_max_waits": max_waits,
                    "out_lane_queues": out_queues,
                    "step_throughput": 0,
                    "step_co2_mg": 0.0,
                    "step_distance_m": 0.0,
                    "min_green_blocks": 0,
                    "starvation_overrides": 0,
                    "starvation_override_active": False,
                    "shield_reason": "approved",
                }
            )

            if self.validate_contracts:
                validate_step_contract(
                    obs,
                    mask,
                    info,
                    self.num_actions_map[tid],
                    obs_dim=self.state_dim,
                    num_lanes=self.num_lanes,
                )

            obs_dict[tid] = obs
            info_dict[tid] = info

        self.current_phase = self.current_phases[self.ts_id]
        self.elapsed_green_s = self.elapsed_greens[self.ts_id]

        if self.is_multi_agent:
            return obs_dict, info_dict
        return obs_dict[self.ts_id], info_dict[self.ts_id]

    def step(self, action: int | Mapping[str, int]):
        if self.is_multi_agent:
            if not isinstance(action, Mapping):
                raise TypeError("Multi-agent SafetyShieldedTrafficEnv.step expects a mapping of {ts_id: action}.")
            action_map = {tid: int(action[tid]) for tid in self.ts_ids}
        else:
            action_map = {self.ts_id: int(action)}

        traci = self._get_traci()
        phase_plans: dict[str, dict] = {}
        step_decisions: dict[str, dict] = {}

        for tid in self.ts_ids:
            curr_phase = self.current_phases[tid]
            elapsed_green = self.elapsed_greens[tid]
            proposed_action = action_map[tid]
            shield = self.shields[tid]
            executed_action, mask_approved, shield_reason, starv_active = shield.validate_action_detailed(
                proposed_action=proposed_action,
                current_phase=curr_phase,
                elapsed_green_s=elapsed_green,
                lane_max_waits_s=self._last_max_waits[tid],
                phase_to_lanes=self.phase_to_lanes[tid],
            )
            if shield_reason == "min_green_block":
                self.min_green_blocks[tid] += 1
            if starv_active:
                self.starvation_overrides[tid] += 1

            phase_switched = executed_action != curr_phase
            green_phases = self.traffic_signals[tid].green_phases
            curr_state = green_phases[curr_phase].state
            next_state = green_phases[executed_action].state

            phase_plans[tid] = {
                "switched": phase_switched,
                "curr_state": curr_state,
                "next_state": next_state,
                "yellow_state": shield.build_yellow_state(curr_state, next_state) if phase_switched else curr_state,
                "all_red_state": shield.build_all_red_state(curr_state, next_state) if phase_switched else curr_state,
                "yellow_s": shield.yellow_s,
                "all_red_s": shield.all_red_s,
            }
            step_decisions[tid] = {
                "proposed_action": proposed_action,
                "executed_action": int(executed_action),
                "mask_approved": bool(mask_approved),
                "phase_switched": bool(phase_switched),
                "next_state": next_state,
                "shield_reason": shield_reason,
                "starvation_override_active": bool(starv_active),
            }

        co2_by_ts, dist_by_ts = self._step_simulation_substeps(phase_plans)
        sim_time = float(traci.simulation.getTime())
        terminated = sim_time >= float(self.unwrapped.sim_max_time)
        truncated = False
        max_cap = float(self.norm_cfg["max_lane_capacity_veh"])

        obs_dict: dict[str, np.ndarray] = {}
        reward_dict: dict[str, float] = {}
        info_dict: dict[str, dict] = {}

        for tid in self.ts_ids:
            dec = step_decisions[tid]
            if dec["phase_switched"]:
                self.current_phases[tid] = dec["executed_action"]
                clearance_s = self.shields[tid].yellow_s + self.shields[tid].all_red_s
                self.elapsed_greens[tid] = max(0.0, self.delta_time_s - clearance_s)
                traci.trafficlight.setRedYellowGreenState(tid, dec["next_state"])
            else:
                self.elapsed_greens[tid] += self.delta_time_s

            curr_lane_vehicles = self._snapshot_lane_vehicles(tid)
            throughput = sum(
                len(self._prev_lane_vehicles[tid][lane_id] - curr_lane_vehicles[lane_id])
                for lane_id in self._prev_lane_vehicles[tid]
            )
            self._prev_lane_vehicles[tid] = curr_lane_vehicles

            lanes, counts, queues, delays, max_waits, out_queues = self._collect_lane_metrics(tid)
            self._last_max_waits[tid] = max_waits
            obs = self._build_observation(counts, queues, max_waits, ts_id=tid, out_queues=out_queues)
            mask = self.shields[tid].get_action_mask(
                self.current_phases[tid],
                self.elapsed_greens[tid],
                lane_max_waits_s=max_waits,
                phase_to_lanes=self.phase_to_lanes[tid],
            )

            norm_counts = np.clip(counts / max_cap, 0.0, 1.0)
            norm_queues = np.clip(queues / max_cap, 0.0, 1.0)
            norm_out_queues = np.clip(out_queues / max_cap, 0.0, 1.0)
            active_lane_mask = np.array([bool(lid) for lid in lanes], dtype=bool)
            active_out_lane_mask = np.array(
                [bool(lid) for lid in self._get_padded_out_lanes(tid)], dtype=bool
            )
            reward = float(
                self.reward_calcs[tid].compute(
                    norm_queues,
                    delays,
                    max_waits,
                    throughput,
                    norm_out_queues=norm_out_queues,
                    norm_counts=norm_counts,
                    active_lane_mask=active_lane_mask,
                    active_out_lane_mask=active_out_lane_mask,
                )
            )

            info = {
                "sim_time": sim_time,
                "ts_id": tid,
                "active_phase": int(self.current_phases[tid]),
                "elapsed_green_s": float(self.elapsed_greens[tid]),
                "proposed_action": dec["proposed_action"],
                "executed_action": dec["executed_action"],
                "mask_approved": dec["mask_approved"],
                "phase_switched": dec["phase_switched"],
                "action_mask": mask,
                "lane_ids": lanes,
                "lane_vehicle_counts": counts,
                "lane_queues": queues,
                "lane_delays": delays,
                "lane_max_waits": max_waits,
                "out_lane_queues": out_queues,
                "step_throughput": int(throughput),
                "step_co2_mg": float(co2_by_ts[tid]),
                "step_distance_m": float(dist_by_ts[tid]),
                "min_green_blocks": int(self.min_green_blocks[tid]),
                "starvation_overrides": int(self.starvation_overrides[tid]),
                "starvation_override_active": dec["starvation_override_active"],
                "shield_reason": dec["shield_reason"],
            }

            if self.validate_contracts:
                validate_step_contract(
                    obs,
                    mask,
                    info,
                    self.num_actions_map[tid],
                    obs_dim=self.state_dim,
                    num_lanes=self.num_lanes,
                )

            obs_dict[tid] = obs
            reward_dict[tid] = reward
            info_dict[tid] = info

        self.current_phase = self.current_phases[self.ts_id]
        self.elapsed_green_s = self.elapsed_greens[self.ts_id]

        if self.is_multi_agent:
            terminated_dict = {tid: terminated for tid in self.ts_ids}
            terminated_dict["__all__"] = terminated
            truncated_dict = {tid: truncated for tid in self.ts_ids}
            truncated_dict["__all__"] = truncated
            return obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict

        return (
            obs_dict[self.ts_id],
            reward_dict[self.ts_id],
            terminated,
            truncated,
            info_dict[self.ts_id],
        )
