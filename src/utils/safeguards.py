"""Cross-platform CPU/GPU thermal, memory, VRAM, disk, and stability safeguards.

Designed to prevent laptop/desktop overheating, OOM crashes, CUDA memory exhaustion,
disk-full corruption, and NaN weight divergence during long RL training & evaluation runs.

IMPORTANT: Avoids top-level imports of torch, numpy, sumo_rl, and traci so it can be
imported safely before backend/thread bootstrap.
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:
    psutil = None  # type: ignore[assignment]


class HardwareSafetyError(RuntimeError):
    """Raised when a critical thermal, RAM, VRAM, or disk threshold cannot recover safely."""


@dataclass
class HardwareSafetyConfig:
    """Thresholds and timing knobs for runtime hardware protection."""

    enabled: bool = True
    # CPU temperature thresholds (Celsius)
    cpu_warn_c: float = 85.0
    cpu_resume_c: float = 75.0
    cpu_crit_c: float = 94.0
    # GPU temperature thresholds (Celsius)
    gpu_warn_c: float = 80.0
    gpu_resume_c: float = 70.0
    gpu_crit_c: float = 88.0
    # System RAM thresholds
    max_ram_percent: float = 88.0
    ram_resume_percent: float = 82.0
    min_free_ram_gb: float = 1.5
    crit_ram_percent: float = 94.0
    crit_free_ram_gb: float = 0.75
    # GPU VRAM thresholds
    max_vram_percent: float = 85.0
    cuda_memory_fraction: float = 0.80
    # Disk space threshold (GiB)
    min_free_disk_gb: float = 1.5
    # Polling & cooldown timing (seconds)
    poll_interval_s: float = 4.0
    cooldown_step_s: float = 5.0
    max_cooldown_s: float = 300.0
    inter_episode_breather_s: float = 0.5

    @classmethod
    def from_env(cls, **overrides: Any) -> HardwareSafetyConfig:
        """Build a config applying optional env-var overrides and explicit keyword overrides."""
        cfg = cls()
        env_map: dict[str, tuple[str, Any]] = {
            "TRAFFIC_SAFETY_ENABLED": ("enabled", lambda v: v.strip().lower() not in ("0", "false", "no", "off")),
            "TRAFFIC_CPU_WARN_C": ("cpu_warn_c", float),
            "TRAFFIC_CPU_RESUME_C": ("cpu_resume_c", float),
            "TRAFFIC_CPU_CRIT_C": ("cpu_crit_c", float),
            "TRAFFIC_GPU_WARN_C": ("gpu_warn_c", float),
            "TRAFFIC_GPU_RESUME_C": ("gpu_resume_c", float),
            "TRAFFIC_GPU_CRIT_C": ("gpu_crit_c", float),
            "TRAFFIC_MAX_RAM_PCT": ("max_ram_percent", float),
            "TRAFFIC_MIN_FREE_RAM_GB": ("min_free_ram_gb", float),
            "TRAFFIC_MAX_VRAM_PCT": ("max_vram_percent", float),
            "TRAFFIC_CUDA_MEM_FRACTION": ("cuda_memory_fraction", float),
            "TRAFFIC_MIN_FREE_DISK_GB": ("min_free_disk_gb", float),
            "TRAFFIC_MAX_COOLDOWN_S": ("max_cooldown_s", float),
        }
        for env_key, (attr, caster) in env_map.items():
            raw = os.environ.get(env_key)
            if raw is not None and raw.strip() != "":
                try:
                    setattr(cfg, attr, caster(raw))
                except ValueError:
                    pass
        for key, val in overrides.items():
            if val is not None and hasattr(cfg, key):
                setattr(cfg, key, val)
        # Ensure resume thresholds stay strictly below warn thresholds.
        if cfg.cpu_resume_c >= cfg.cpu_warn_c:
            cfg.cpu_resume_c = max(40.0, cfg.cpu_warn_c - 8.0)
        if cfg.gpu_resume_c >= cfg.gpu_warn_c:
            cfg.gpu_resume_c = max(40.0, cfg.gpu_warn_c - 8.0)
        if cfg.cpu_crit_c <= cfg.cpu_warn_c:
            cfg.cpu_crit_c = cfg.cpu_warn_c + 6.0
        if cfg.gpu_crit_c <= cfg.gpu_warn_c:
            cfg.gpu_crit_c = cfg.gpu_warn_c + 6.0
        return cfg


_CPU_SENSOR_TOKENS: tuple[str, ...] = (
    "coretemp",
    "k10temp",
    "zenpower",
    "cpu_thermal",
    "soc_thermal",
    "x86_pkg_temp",
    "tcpu",
    "acpitz",
    "package",
)


def _is_valid_temp(temp_c: float | None) -> bool:
    return temp_c is not None and math.isfinite(temp_c) and 5.0 <= temp_c <= 130.0


def read_cpu_temp_c() -> float | None:
    """Read peak CPU package/core temperature in Celsius across Linux/macOS/Windows."""
    temps: list[float] = []

    if psutil is not None and hasattr(psutil, "sensors_temperatures"):
        try:
            all_sensors = psutil.sensors_temperatures(fahrenheit=False) or {}
            # Prefer explicit CPU package/core sensors first.
            for sensor_name, entries in all_sensors.items():
                lname = sensor_name.lower()
                if any(tok in lname for tok in _CPU_SENSOR_TOKENS):
                    for entry in entries:
                        cur = getattr(entry, "current", None)
                        if _is_valid_temp(cur):
                            temps.append(float(cur))
        except Exception:
            pass

    if not temps:
        thermal_root = Path("/sys/class/thermal")
        if thermal_root.is_dir():
            for zone in sorted(thermal_root.glob("thermal_zone*")):
                try:
                    ztype = (zone / "type").read_text(encoding="utf-8").strip().lower()
                    if not any(tok in ztype for tok in _CPU_SENSOR_TOKENS):
                        continue
                    raw = float((zone / "temp").read_text(encoding="utf-8").strip())
                    temp_c = raw / 1000.0 if raw > 200.0 else raw
                    if _is_valid_temp(temp_c):
                        temps.append(temp_c)
                except (OSError, ValueError):
                    continue

    return max(temps) if temps else None


def read_gpu_telemetry() -> dict[str, Any]:
    """Query NVIDIA GPU temp, VRAM usage, utilization, and thermal slowdown via nvidia-smi."""
    out: dict[str, Any] = {
        "gpu_available": False,
        "gpu_temp_c": None,
        "vram_used_mb": None,
        "vram_total_mb": None,
        "vram_percent": None,
        "gpu_util_percent": None,
        "hw_thermal_slowdown": False,
    }
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return out

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu,clocks_event_reasons.hw_thermal_slowdown",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return out
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 4:
            return out
        out["gpu_available"] = True

        def _parse_float(tok: str) -> float | None:
            try:
                val = float(tok)
                return val if math.isfinite(val) else None
            except ValueError:
                return None

        temp_c = _parse_float(parts[0])
        if _is_valid_temp(temp_c):
            out["gpu_temp_c"] = temp_c
        vram_used = _parse_float(parts[1])
        vram_total = _parse_float(parts[2])
        gpu_util = _parse_float(parts[3])
        out["vram_used_mb"] = vram_used
        out["vram_total_mb"] = vram_total
        if vram_used is not None and vram_total is not None and vram_total > 0:
            out["vram_percent"] = 100.0 * vram_used / vram_total
        out["gpu_util_percent"] = gpu_util
        if len(parts) >= 5:
            out["hw_thermal_slowdown"] = parts[4].strip().lower() == "active"
    except Exception:
        pass
    return out


def read_system_health(check_path: str | Path | None = None) -> dict[str, Any]:
    """Collect a single cross-platform snapshot of CPU, GPU, RAM, and disk health."""
    cpu_temp_c = read_cpu_temp_c()
    cpu_percent: float | None = None
    ram_percent: float | None = None
    free_ram_gb: float | None = None
    if psutil is not None:
        try:
            cpu_percent = float(psutil.cpu_percent(interval=None))
            vm = psutil.virtual_memory()
            ram_percent = float(vm.percent)
            free_ram_gb = float(vm.available) / (1024.0 ** 3)
        except Exception:
            pass

    disk_free_gb: float | None = None
    try:
        target = Path(check_path) if check_path is not None else Path.cwd()
        while not target.exists() and target.parent != target:
            target = target.parent
        usage = shutil.disk_usage(target)
        disk_free_gb = float(usage.free) / (1024.0 ** 3)
    except Exception:
        pass

    gpu = read_gpu_telemetry()
    return {
        "timestamp": time.time(),
        "cpu_temp_c": cpu_temp_c,
        "cpu_percent": cpu_percent,
        "ram_percent": ram_percent,
        "free_ram_gb": free_ram_gb,
        "disk_free_gb": disk_free_gb,
        **gpu,
    }


def _release_caches() -> None:
    gc.collect()
    if "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass


def configure_cuda_safety(vram_fraction: float = 0.80) -> None:
    """Apply safe CUDA allocator settings & cap per-process VRAM fraction (keeps laptop UI safe)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        import torch

        if torch.cuda.is_available():
            frac = min(0.95, max(0.30, float(vram_fraction)))
            if hasattr(torch.cuda, "set_per_process_memory_fraction"):
                torch.cuda.set_per_process_memory_fraction(frac, 0)
    except Exception:
        pass


def lower_worker_priority() -> None:
    """Slightly lower worker process priority so OS, display, and thermal daemons stay responsive."""
    if sys.platform == "win32":
        if psutil is not None:
            try:
                psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            except Exception:
                pass
    else:
        try:
            os.nice(5)
        except Exception:
            pass


def check_module_weights_finite(module: Any) -> bool:
    """Return True iff every parameter tensor in a PyTorch module contains only finite values."""
    import torch

    for param in module.parameters():
        if not bool(torch.isfinite(param).all().item()):
            return False
    return True


def format_health_snapshot(snapshot: dict[str, Any]) -> str:
    """Render a compact one-line hardware status summary."""
    parts: list[str] = []
    if snapshot.get("cpu_temp_c") is not None:
        parts.append(f"CPU={snapshot['cpu_temp_c']:.1f}C")
    if snapshot.get("gpu_temp_c") is not None:
        gpu_str = f"GPU={snapshot['gpu_temp_c']:.1f}C"
        if snapshot.get("vram_used_mb") is not None and snapshot.get("vram_total_mb") is not None:
            gpu_str += f" (VRAM {snapshot['vram_used_mb']:.0f}/{snapshot['vram_total_mb']:.0f}MiB)"
        if snapshot.get("hw_thermal_slowdown"):
            gpu_str += " [THERMAL-THROTTLE]"
        parts.append(gpu_str)
    if snapshot.get("ram_percent") is not None and snapshot.get("free_ram_gb") is not None:
        parts.append(f"RAM={snapshot['ram_percent']:.1f}% ({snapshot['free_ram_gb']:.2f}GiB free)")
    if snapshot.get("disk_free_gb") is not None:
        parts.append(f"Disk={snapshot['disk_free_gb']:.2f}GiB free")
    return " | ".join(parts) if parts else "telemetry unavailable"


class HardwareSafetyMonitor:
    """Rate-limited runtime guard for CPU/GPU thermals, RAM, VRAM, and disk space."""

    def __init__(
        self,
        config: HardwareSafetyConfig | None = None,
        *,
        check_path: str | Path | None = None,
        log_fn: Callable[[str], None] | None = None,
        health_reader: Callable[[str | Path | None], dict[str, Any]] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ):
        self.config = config if config is not None else HardwareSafetyConfig.from_env()
        self.check_path = Path(check_path) if check_path is not None else Path.cwd()
        self._log = log_fn if log_fn is not None else (lambda msg: print(msg, flush=True))
        self._read_health = health_reader if health_reader is not None else read_system_health
        self._sleep = sleep_fn if sleep_fn is not None else time.sleep
        self._last_poll_t = 0.0
        self.last_snapshot: dict[str, Any] = {}
        self.cooldown_events = 0
        self.total_cooldown_s = 0.0

    def snapshot(self) -> dict[str, Any]:
        snap = self._read_health(self.check_path)
        self.last_snapshot = snap
        self._last_poll_t = time.time()
        return snap

    def _evaluate_reasons(self, snap: dict[str, Any]) -> tuple[list[str], list[str], bool]:
        """Return (critical_reasons, warn_reasons, high_vram)."""
        cfg = self.config
        crit: list[str] = []
        warn: list[str] = []

        cpu_t = snap.get("cpu_temp_c")
        if cpu_t is not None:
            if cpu_t >= cfg.cpu_crit_c:
                crit.append(f"CPU temp {cpu_t:.1f}C >= crit {cfg.cpu_crit_c:.1f}C")
            elif cpu_t >= cfg.cpu_warn_c:
                warn.append(f"CPU temp {cpu_t:.1f}C >= warn {cfg.cpu_warn_c:.1f}C")

        gpu_t = snap.get("gpu_temp_c")
        if gpu_t is not None:
            if gpu_t >= cfg.gpu_crit_c:
                crit.append(f"GPU temp {gpu_t:.1f}C >= crit {cfg.gpu_crit_c:.1f}C")
            elif gpu_t >= cfg.gpu_warn_c:
                warn.append(f"GPU temp {gpu_t:.1f}C >= warn {cfg.gpu_warn_c:.1f}C")

        if snap.get("hw_thermal_slowdown"):
            warn.append("GPU hardware thermal slowdown active")

        ram_pct = snap.get("ram_percent")
        free_ram = snap.get("free_ram_gb")
        if (ram_pct is not None and ram_pct >= cfg.crit_ram_percent) or (
            free_ram is not None and free_ram < cfg.crit_free_ram_gb
        ):
            crit.append(f"RAM critical ({ram_pct:.1f}%, {free_ram:.2f}GiB free)")
        elif (ram_pct is not None and ram_pct >= cfg.max_ram_percent) or (
            free_ram is not None and free_ram < cfg.min_free_ram_gb
        ):
            warn.append(f"RAM high ({ram_pct:.1f}%, {free_ram:.2f}GiB free)")

        vram_pct = snap.get("vram_percent")
        high_vram = vram_pct is not None and vram_pct >= cfg.max_vram_percent
        return crit, warn, high_vram

    def _is_recovered(self, snap: dict[str, Any]) -> bool:
        cfg = self.config
        cpu_t = snap.get("cpu_temp_c")
        if cpu_t is not None and cpu_t > cfg.cpu_resume_c:
            return False
        gpu_t = snap.get("gpu_temp_c")
        if gpu_t is not None and gpu_t > cfg.gpu_resume_c:
            return False
        if snap.get("hw_thermal_slowdown"):
            return False
        ram_pct = snap.get("ram_percent")
        free_ram = snap.get("free_ram_gb")
        if ram_pct is not None and ram_pct > cfg.ram_resume_percent:
            return False
        if free_ram is not None and free_ram < cfg.min_free_ram_gb:
            return False
        return True

    def check_and_guard(
        self,
        *,
        stage: str = "",
        on_emergency_save: Callable[[], None] | None = None,
        force: bool = False,
        allow_breather: bool = False,
    ) -> dict[str, Any]:
        """Check hardware health, pausing to cool down or triggering emergency save if needed."""
        if not self.config.enabled:
            return self.last_snapshot

        now = time.time()
        if not force and self.last_snapshot and (now - self._last_poll_t) < self.config.poll_interval_s:
            return self.last_snapshot

        snap = self.snapshot()
        disk_free = snap.get("disk_free_gb")
        if disk_free is not None and disk_free < self.config.min_free_disk_gb:
            msg = (
                f"[SAFETY][CRITICAL] Low disk space at {self.check_path}: "
                f"{disk_free:.2f}GiB free < {self.config.min_free_disk_gb:.2f}GiB minimum ({stage})."
            )
            self._log(msg)
            raise HardwareSafetyError(msg)

        crit, warn, high_vram = self._evaluate_reasons(snap)
        if high_vram:
            _release_caches()

        if not crit and not warn:
            # Optional micro-breather between episodes when approaching thermal warning zone.
            if allow_breather and self.config.inter_episode_breather_s > 0.0:
                cpu_t = snap.get("cpu_temp_c")
                gpu_t = snap.get("gpu_temp_c")
                warm_cpu = cpu_t is not None and cpu_t >= (self.config.cpu_warn_c - 6.0)
                warm_gpu = gpu_t is not None and gpu_t >= (self.config.gpu_warn_c - 6.0)
                if warm_cpu or warm_gpu:
                    self._sleep(self.config.inter_episode_breather_s)
            return snap

        # Critical or warning condition triggered!
        tag = f" ({stage})" if stage else ""
        if crit:
            self._log(
                f"[SAFETY][CRITICAL]{tag} {', '.join(crit)} | {format_health_snapshot(snap)}"
            )
            if on_emergency_save is not None:
                try:
                    on_emergency_save()
                    self._log("[SAFETY] Emergency checkpoint saved before thermal/memory cooldown.")
                except Exception as exc:
                    self._log(f"[SAFETY] Warning: emergency save failed: {exc}")
        else:
            self._log(
                f"[SAFETY][COOLDOWN]{tag} {', '.join(warn)} | {format_health_snapshot(snap)}"
            )

        _release_caches()
        self.cooldown_events += 1
        waited = 0.0
        step_s = max(0.05, float(self.config.cooldown_step_s))
        max_wait = max(step_s, float(self.config.max_cooldown_s))

        while waited < max_wait:
            self._sleep(step_s)
            waited += step_s
            self.total_cooldown_s += step_s
            snap = self.snapshot()
            if self._is_recovered(snap):
                self._log(
                    f"[SAFETY][RESUMED]{tag} Recovered after {waited:.1f}s cooldown | {format_health_snapshot(snap)}"
                )
                return snap
            if int(waited) % max(1, int(step_s * 3)) == 0:
                self._log(
                    f"[SAFETY][COOLDOWN]{tag} Waiting ({waited:.0f}s/{max_wait:.0f}s) | {format_health_snapshot(snap)}"
                )

        # Timed out waiting for full recovery: check if still in critical zone.
        post_crit, _, _ = self._evaluate_reasons(snap)
        if post_crit:
            msg = (
                f"[SAFETY][ABORT]{tag} Critical hardware state persisted after {waited:.0f}s cooldown: "
                f"{', '.join(post_crit)} | {format_health_snapshot(snap)}"
            )
            self._log(msg)
            raise HardwareSafetyError(msg)

        self._log(
            f"[SAFETY][RESUMED]{tag} Cooldown cap reached ({waited:.0f}s), below critical | {format_health_snapshot(snap)}"
        )
        return snap


def add_safety_cli_args(parser: Any) -> None:
    """Attach standard CPU/GPU/RAM safety CLI flags to an argparse.ArgumentParser."""
    group = parser.add_argument_group("hardware safety safeguards")
    group.add_argument(
        "--cpu-warn-c",
        type=float,
        default=None,
        help="CPU temperature (C) to pause and cool down (default: 85.0).",
    )
    group.add_argument(
        "--cpu-crit-c",
        type=float,
        default=None,
        help="Critical CPU temperature (C) triggering emergency checkpoint + cooldown/halt (default: 94.0).",
    )
    group.add_argument(
        "--gpu-warn-c",
        type=float,
        default=None,
        help="GPU temperature (C) to pause and cool down (default: 80.0).",
    )
    group.add_argument(
        "--gpu-crit-c",
        type=float,
        default=None,
        help="Critical GPU temperature (C) triggering emergency checkpoint + cooldown/halt (default: 88.0).",
    )
    group.add_argument(
        "--max-ram-pct",
        type=float,
        default=None,
        help="System RAM utilization %% threshold to trigger GC/cooldown (default: 88.0).",
    )
    group.add_argument(
        "--cuda-mem-fraction",
        type=float,
        default=None,
        help="Max fraction of GPU VRAM PyTorch may allocate (default: 0.80).",
    )
    group.add_argument(
        "--disable-safety-monitor",
        action="store_true",
        help="Disable runtime thermal/RAM/disk guard checks (not recommended on laptops).",
    )


def build_safety_config_from_args(args: Any) -> HardwareSafetyConfig:
    """Build HardwareSafetyConfig from parsed argparse namespace + env defaults."""
    return HardwareSafetyConfig.from_env(
        enabled=not bool(getattr(args, "disable_safety_monitor", False)),
        cpu_warn_c=getattr(args, "cpu_warn_c", None),
        cpu_crit_c=getattr(args, "cpu_crit_c", None),
        gpu_warn_c=getattr(args, "gpu_warn_c", None),
        gpu_crit_c=getattr(args, "gpu_crit_c", None),
        max_ram_percent=getattr(args, "max_ram_pct", None),
        cuda_memory_fraction=getattr(args, "cuda_mem_fraction", None),
    )
