from __future__ import annotations

from collections.abc import Mapping, Sequence
import numpy as np


class SafetyShield:
    def __init__(self, num_actions: int, cfg: dict, enabled: bool = True):
        s_cfg = cfg["shield"]
        self.num_actions = int(num_actions)
        self.enabled = bool(enabled)
        self.min_green_s = float(s_cfg["min_green_s"])  # 10.0 (v1) or 15.0 (v2)
        self.yellow_s = float(s_cfg["yellow_s"])        # 3.0
        self.all_red_s = float(s_cfg["all_red_s"])      # 2.0
        self.mask_allow = float(s_cfg["mask_allow"])    # 0.0
        self.mask_block = float(s_cfg["mask_block"])    # -1e9
        override_val = s_cfg.get("max_wait_override_s")
        self.max_wait_override_s: float | None = (
            float(override_val) if override_val is not None else None
        )

    def _serving_phases_for_starvation(
        self,
        lane_max_waits_s: np.ndarray | Sequence[float] | None,
        phase_to_lanes: Mapping[int, set[int] | Sequence[int]] | None,
    ) -> list[int]:
        if (
            self.max_wait_override_s is None
            or lane_max_waits_s is None
            or phase_to_lanes is None
            or len(lane_max_waits_s) == 0
        ):
            return []
        waits = np.asarray(lane_max_waits_s, dtype=np.float32)
        if float(np.max(waits)) < self.max_wait_override_s:
            return []
        starved_lane = int(np.argmax(waits))
        return [
            p
            for p in range(self.num_actions)
            if starved_lane in phase_to_lanes.get(p, ())
        ]

    def get_action_mask(
        self,
        current_phase: int,
        elapsed_green_s: float,
        lane_max_waits_s: np.ndarray | Sequence[float] | None = None,
        phase_to_lanes: Mapping[int, set[int] | Sequence[int]] | None = None,
    ) -> np.ndarray:
        mask = np.full(self.num_actions, self.mask_allow, dtype=np.float32)
        if not self.enabled:
            return mask

        # Rule 1: Minimum green safety
        if elapsed_green_s < self.min_green_s:
            mask[:] = self.mask_block
            mask[current_phase] = self.mask_allow
            return mask

        # Rule 2: Bounded fairness / deterministic starvation override
        serving_phases = self._serving_phases_for_starvation(lane_max_waits_s, phase_to_lanes)
        if serving_phases:
            mask[:] = self.mask_block
            # If the active phase already serves the starved lane, hold it continuously
            # to avoid wasting 5s clearance cycles bouncing between dual serving phases.
            if int(current_phase) in serving_phases:
                mask[int(current_phase)] = self.mask_allow
            else:
                for p in serving_phases:
                    mask[p] = self.mask_allow
        return mask

    def validate_action_detailed(
        self,
        proposed_action: int,
        current_phase: int,
        elapsed_green_s: float,
        lane_max_waits_s: np.ndarray | Sequence[float] | None = None,
        phase_to_lanes: Mapping[int, set[int] | Sequence[int]] | None = None,
    ) -> tuple[int, bool, str, bool]:
        """Return (executed_action, mask_approved, reason, starvation_override_active)."""
        if not self.enabled:
            return int(proposed_action), True, "approved", False

        if elapsed_green_s < self.min_green_s:
            if proposed_action != current_phase:
                return int(current_phase), False, "min_green_block", False
            return int(proposed_action), True, "approved", False

        serving_phases = self._serving_phases_for_starvation(lane_max_waits_s, phase_to_lanes)
        if serving_phases:
            allowed_phases = (
                [int(current_phase)]
                if int(current_phase) in serving_phases
                else serving_phases
            )
            if int(proposed_action) not in allowed_phases:
                return int(allowed_phases[0]), False, "starvation_override", True
            return int(proposed_action), True, "starvation_guided", True

        return int(proposed_action), True, "approved", False

    def validate_action(
        self,
        proposed_action: int,
        current_phase: int,
        elapsed_green_s: float,
        lane_max_waits_s: np.ndarray | Sequence[float] | None = None,
        phase_to_lanes: Mapping[int, set[int] | Sequence[int]] | None = None,
    ) -> tuple[int, bool]:
        executed, approved, _, _ = self.validate_action_detailed(
            proposed_action=proposed_action,
            current_phase=current_phase,
            elapsed_green_s=elapsed_green_s,
            lane_max_waits_s=lane_max_waits_s,
            phase_to_lanes=phase_to_lanes,
        )
        return executed, approved

    @staticmethod
    def build_all_red_state(
        current_green_state: str,
        next_green_state: str | None = None,
    ) -> str:
        """Turn terminating green/yellow movements red while preserving movements continuing green."""
        if next_green_state is None:
            return "".join("r" if c in ("G", "g", "y", "Y") else c for c in current_green_state)
        chars = []
        for curr_c, next_c in zip(current_green_state, next_green_state):
            if curr_c in ("G", "g", "y", "Y") and next_c not in ("G", "g"):
                chars.append("r")
            else:
                chars.append(curr_c)
        return "".join(chars)

    @staticmethod
    def build_yellow_state(current_green_state: str, next_green_state: str) -> str:
        chars = []
        for curr_c, next_c in zip(current_green_state, next_green_state):
            if curr_c in ("G", "g") and next_c not in ("G", "g"):
                chars.append("y")
            else:
                chars.append(curr_c)
        return "".join(chars)
