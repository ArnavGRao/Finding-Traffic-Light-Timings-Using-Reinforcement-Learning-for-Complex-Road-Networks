from __future__ import annotations

import numpy as np


class TrafficRewardCalculator:
    VALID_MODES = {"starvation", "delay_diff", "queue_diff"}

    def __init__(
        self,
        cfg: dict,
        use_starvation_reward: bool = True,
        reward_mode: str | None = None,
    ):
        r_cfg = cfg["reward"]
        if reward_mode is None:
            self.reward_mode = "starvation" if use_starvation_reward else "delay_diff"
        else:
            if reward_mode not in self.VALID_MODES:
                raise ValueError(
                    f"Invalid reward_mode '{reward_mode}'. Expected one of {self.VALID_MODES}."
                )
            self.reward_mode = reward_mode

        self.w1 = float(r_cfg["w1_queue"])          # 0.50
        self.w2 = float(r_cfg["w2_delay"])          # 0.30
        self.w3 = float(r_cfg["w3_starvation"])     # 0.30
        self.w4 = float(r_cfg["w4_throughput"])     # 0.15
        self.w5 = float(r_cfg.get("w5_spillback", 0.15))
        self.w_thresh = float(r_cfg["w_thresh_s"])  # 60.0
        self.alpha = float(r_cfg["alpha"])          # 2.0
        self.starvation_deadzone_ratio = max(
            0.0, float(r_cfg.get("starvation_deadzone_ratio", 0.5))
        )
        cap_val = r_cfg.get("starvation_ratio_cap", 3.0)
        self.starvation_ratio_cap: float | None = (
            float(cap_val) if cap_val is not None else None
        )
        self.mean_scale_lanes = bool(r_cfg.get("mean_scale_lanes", True))
        self.t_max = float(r_cfg["t_max_per_step"]) # 10.0

    def reset(self):
        return None

    def _aggregate(self, values: np.ndarray, mask: np.ndarray | None = None) -> float:
        arr = np.asarray(values, dtype=np.float64)
        if mask is not None and len(mask) == len(arr) and bool(np.any(mask)):
            arr = arr[mask]
        if len(arr) == 0:
            return 0.0
        return float(np.mean(arr)) if self.mean_scale_lanes else float(np.sum(arr))

    def compute(
        self,
        norm_queues: np.ndarray,
        lane_delays_s: np.ndarray,
        lane_max_waits_s: np.ndarray,
        step_throughput: float,
        norm_out_queues: np.ndarray | None = None,
        norm_counts: np.ndarray | None = None,
        active_lane_mask: np.ndarray | None = None,
        active_out_lane_mask: np.ndarray | None = None,
    ) -> float:
        # Capacity-normalized total lane wait load = sum(vehicle_waits) / (max_cap * w_thresh).
        # Monotonic in both queue count and cumulative wait (immune to tail-arrival mean dilution).
        if norm_counts is not None:
            delay_load = (np.asarray(lane_delays_s, dtype=np.float64) / self.w_thresh) * np.asarray(
                norm_counts, dtype=np.float64
            )
        else:
            delay_load = np.asarray(lane_delays_s, dtype=np.float64) / self.w_thresh

        if self.reward_mode == "delay_diff":
            delay_ratio = delay_load
            if self.starvation_ratio_cap is not None:
                delay_ratio = np.minimum(delay_ratio, self.starvation_ratio_cap)
            return float(-self._aggregate(delay_ratio, active_lane_mask))

        if self.reward_mode == "queue_diff":
            return float(-self._aggregate(norm_queues, active_lane_mask))

        queue_term = self.w1 * self._aggregate(norm_queues, active_lane_mask)
        delay_ratio = delay_load
        if self.starvation_ratio_cap is not None:
            delay_ratio = np.minimum(delay_ratio, self.starvation_ratio_cap)
        delay_term = self.w2 * self._aggregate(delay_ratio, active_lane_mask)

        # Hinged quadratic starvation penalty: zero below normal green-cycle deadzone,
        # rising smoothly as lanes approach/exceed w_thresh_s.
        wait_ratio = np.maximum(
            0.0,
            (np.asarray(lane_max_waits_s, dtype=np.float64) / self.w_thresh)
            - self.starvation_deadzone_ratio,
        )
        if self.starvation_ratio_cap is not None:
            wait_ratio = np.minimum(wait_ratio, self.starvation_ratio_cap)
        starvation_term = self.w3 * self._aggregate(wait_ratio ** self.alpha, active_lane_mask)

        spillback_term = 0.0
        if self.w5 > 0.0 and norm_out_queues is not None and len(norm_out_queues) > 0:
            spillback_term = self.w5 * self._aggregate(norm_out_queues, active_out_lane_mask)

        throughput_term = self.w4 * (float(step_throughput) / self.t_max)
        return -(queue_term + delay_term + starvation_term + spillback_term) + throughput_term
