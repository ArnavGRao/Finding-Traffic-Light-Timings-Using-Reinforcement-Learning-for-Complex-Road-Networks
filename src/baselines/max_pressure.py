import numpy as np


class MaxPressureController:
    """Adaptive controller selecting the green phase with maximum upstream-minus-downstream pressure.

    Each unique incoming lane served by a phase is counted exactly once, with downstream load
    averaged across its connected outgoing lanes (avoiding multi-link fanout double/triple counting).
    """

    def __init__(self, min_green_s: float = 15.0, use_halting: bool = True):
        self.min_green_s = float(min_green_s)
        self.use_halting = use_halting
        self._phase_links_by_ts: dict[str, dict[int, list[tuple[str, tuple[str, ...]]]]] = {}

    def _init_phase_links(self, env, ts_id: str) -> dict[int, list[tuple[str, tuple[str, ...]]]]:
        unwrapped = env.unwrapped
        ts = unwrapped.traffic_signals[ts_id]
        traci = unwrapped.sumo
        controlled_links = traci.trafficlight.getControlledLinks(ts_id)

        phase_links: dict[int, list[tuple[str, tuple[str, ...]]]] = {}
        for phase_idx, green_phase in enumerate(ts.green_phases):
            outs_by_in: dict[str, list[str]] = {}
            for sig_char, link_group in zip(green_phase.state, controlled_links):
                if sig_char in ("G", "g") and link_group:
                    for in_lane, out_lane, _ in link_group:
                        if not in_lane:
                            continue
                        outs = outs_by_in.setdefault(in_lane, [])
                        if out_lane and out_lane not in outs:
                            outs.append(out_lane)
            phase_links[phase_idx] = [
                (in_lane, tuple(out_lanes)) for in_lane, out_lanes in outs_by_in.items()
            ]
        self._phase_links_by_ts[ts_id] = phase_links
        return phase_links

    def _lane_load(self, traci, lane_id: str) -> float:
        if not lane_id:
            return 0.0
        if self.use_halting:
            return float(traci.lane.getLastStepHaltingNumber(lane_id))
        return float(traci.lane.getLastStepVehicleNumber(lane_id))

    def _phase_pressure(
        self, traci, grouped_links: list[tuple[str, tuple[str, ...]]]
    ) -> float:
        pressure = 0.0
        for in_lane, out_lanes in grouped_links:
            in_load = self._lane_load(traci, in_lane)
            if out_lanes:
                out_load = sum(self._lane_load(traci, ol) for ol in out_lanes) / len(out_lanes)
            else:
                out_load = 0.0
            pressure += in_load - out_load
        return pressure

    def select_action(self, info: dict, env) -> int:
        ts_id = str(info.get("ts_id", env.unwrapped.ts_ids[0]))
        phase_links = self._phase_links_by_ts.get(ts_id)
        if phase_links is None:
            phase_links = self._init_phase_links(env, ts_id)

        current_phase = int(info["active_phase"])
        elapsed_green_s = float(info["elapsed_green_s"])
        if elapsed_green_s < self.min_green_s:
            return current_phase

        candidate_phases = list(phase_links.keys())
        action_mask = info.get("action_mask")
        if action_mask is not None:
            mask_arr = np.asarray(action_mask, dtype=np.float32)
            allowed = [p for p in candidate_phases if p < len(mask_arr) and mask_arr[p] > -1e5]
            if allowed:
                candidate_phases = allowed

        traci = env.unwrapped.sumo
        # Prefer keeping current_phase on exact ties to avoid gratuitous switching.
        if current_phase in candidate_phases:
            best_phase = current_phase
            best_pressure = self._phase_pressure(traci, phase_links[current_phase])
        else:
            best_phase = candidate_phases[0]
            best_pressure = -float("inf")

        for phase_idx in candidate_phases:
            if phase_idx == best_phase and best_pressure > -float("inf"):
                continue
            pressure = self._phase_pressure(traci, phase_links[phase_idx])
            if pressure > best_pressure:
                best_pressure = pressure
                best_phase = phase_idx

        return best_phase