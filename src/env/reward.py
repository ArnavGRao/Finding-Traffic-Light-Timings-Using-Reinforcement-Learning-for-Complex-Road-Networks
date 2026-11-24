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

        self.w1 = float(r_cfg["w1_queue"])          # 0.25
        self.w2 = float(r_cfg["w2_delay"])          # 0.25
        self.w3 = float(r_cfg["w3_starvation"])     # 0.35
        self.w4 = float(r_cfg["w4_throughput"])     # 0.15
        self.w5 = float(r_cfg.get("w5_spillback", 0.0))  # 0.0 (v1) or 0.15 (v2)
        self.w_thresh = float(r_cfg["w_thresh_s"])  # 60.0
        self.alpha = float(r_cfg["alpha"])          # 2.0
        cap_val = r_cfg.get("starvation_ratio_cap")
        self.starvation_ratio_cap: float | None = (
            float(cap_val) if cap_val is not None else None
        )
        self.mean_scale_lanes = bool(r_cfg.get("mean_scale_lanes", False))
        self.t_max = float(r_cfg["t_max_per_step"]) # 10.0
        self._prev_total_delay = None
        self._prev_total_queue = None

    def reset(self):
        self._prev_total_delay = None
        self._prev_total_queue = None

    def compute(
        self,
        norm_queues: np.ndarray,
        lane_delays_s: np.ndarray,
        lane_max_waits_s: np.ndarray,
        step_throughput: float,
        norm_out_queues: np.ndarray | None = None,
    ) -> float:
        agg = np.mean if self.mean_scale_lanes else np.sum

        if self.reward_mode == "delay_diff":
            total_delay = float(agg(lane_delays_s))
            if self._prev_total_delay is None:
                self._prev_total_delay = total_delay
                return 0.0
            reward = (self._prev_total_delay - total_delay) / self.w_thresh
            self._prev_total_delay = total_delay
            return float(reward)

        if self.reward_mode == "queue_diff":
            total_queue = float(agg(norm_queues))
            if self._prev_total_queue is None:
                self._prev_total_queue = total_queue
                return 0.0
            reward = self._prev_total_queue - total_queue
            self._prev_total_queue = total_queue
            return float(reward)

        queue_term = self.w1 * float(agg(norm_queues))
        delay_term = self.w2 * float(agg(lane_delays_s / self.w_thresh))

        wait_ratio = lane_max_waits_s / self.w_thresh
        if self.starvation_ratio_cap is not None:
            wait_ratio = np.minimum(wait_ratio, self.starvation_ratio_cap)
        starvation_term = self.w3 * float(agg(wait_ratio ** self.alpha))

        spillback_term = 0.0
        if self.w5 > 0.0 and norm_out_queues is not None and len(norm_out_queues) > 0:
            spillback_term = self.w5 * float(np.mean(norm_out_queues))

        throughput_term = self.w4 * (float(step_throughput) / self.t_max)
        return -(queue_term + delay_term + starvation_term + spillback_term) + throughput_term
