"""Cross-platform (Windows/Linux/macOS) hardware detection, thread control, and SUMO backend bootstrap.

IMPORTANT: This module intentionally avoids importing torch, numpy, sumo_rl, or traci at
module level so callers can invoke configure_worker_threads() and configure_sumo_backend()
before those heavy libraries read environment variables.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:
    psutil = None  # type: ignore[assignment]

_WIN_DLL_HANDLES: list[Any] = []


def get_usable_cpu_cores() -> int:
    """Return usable logical CPU cores across Windows, Linux, macOS, and cgroup containers."""
    cores = (
        psutil.cpu_count(logical=True)
        if psutil is not None
        else None
    ) or os.cpu_count() or 2
    cores = max(1, int(cores))

    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = len(os.sched_getaffinity(0))
            if affinity > 0:
                cores = min(cores, affinity)
        except OSError:
            pass

    cgroup_cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_cpu_max.exists():
        try:
            parts = cgroup_cpu_max.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota = int(parts[0])
                period = int(parts[1])
                if quota > 0 and period > 0:
                    cgroup_cores = max(1, int(math.floor(quota / period)))
                    cores = min(cores, cgroup_cores)
        except (OSError, ValueError):
            pass

    return max(1, int(cores))


def get_available_ram_gb() -> float:
    """Return available system memory in GiB across Windows, Linux, and macOS."""
    if psutil is not None:
        try:
            return float(psutil.virtual_memory().available) / (1024.0 ** 3)
        except Exception:
            pass

    proc_meminfo = Path("/proc/meminfo")
    if proc_meminfo.exists():
        try:
            for line in proc_meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    return kb / (1024.0 ** 2)
        except (OSError, ValueError, IndexError):
            pass

    return 4.0


def auto_configure_parallelism(
    mode: str,
    max_tasks: int | None = None,
    ram_per_worker_gb: float = 0.65,
) -> tuple[int, int]:
    """Select safe (workers, torch_threads) based on usable CPU cores, free RAM, and mode."""
    cores = get_usable_cpu_cores()
    free_ram_gb = get_available_ram_gb()

    reserve = 2 if cores > 2 else 1
    by_cpu = max(1, cores - reserve)
    by_ram = max(1, int(free_ram_gb // max(0.1, float(ram_per_worker_gb))))
    workers = min(by_cpu, by_ram)

    mode_norm = mode.strip().lower()
    if mode_norm == "train":
        workers = min(workers, 8)
    elif mode_norm == "val":
        workers = min(workers, 3)
    elif mode_norm == "eval":
        if max_tasks is not None and max_tasks > 0:
            workers = min(workers, int(max_tasks))
    else:
        raise ValueError(f"Unsupported parallelism mode '{mode}'. Expected 'train', 'val', or 'eval'.")

    workers = max(1, int(workers))
    torch_threads = 1 if workers > 1 else max(1, cores // 2)
    return workers, torch_threads


def resolve_workers_arg(
    workers_arg: str | int,
    mode: str,
    max_tasks: int | None = None,
    ram_per_worker_gb: float = 0.65,
) -> tuple[int, int]:
    """Resolve '--workers auto' or explicit integer worker counts into (workers, torch_threads)."""
    if isinstance(workers_arg, str) and workers_arg.strip().lower() == "auto":
        return auto_configure_parallelism(
            mode=mode,
            max_tasks=max_tasks,
            ram_per_worker_gb=ram_per_worker_gb,
        )
    workers = max(1, int(workers_arg))
    if max_tasks is not None and max_tasks > 0:
        workers = min(workers, int(max_tasks))
    cores = get_usable_cpu_cores()
    torch_threads = 1 if workers > 1 else max(1, cores // 2)
    return workers, torch_threads


def configure_worker_threads(torch_threads: int = 1, apply_torch: bool = True) -> None:
    """Pin BLAS/OpenMP and PyTorch CPU threads inside a worker process."""
    t_str = str(max(1, int(torch_threads)))
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["NUMEXPR_NUM_THREADS"] = t_str
    if apply_torch:
        import torch

        torch.set_num_threads(max(1, int(torch_threads)))


def discover_sumo_binary(gui: bool = False) -> str | None:
    """Locate native sumo / sumo-gui binary across Windows, Linux, and macOS."""
    names = ("sumo-gui.exe", "sumo-gui") if gui else ("sumo.exe", "sumo")
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        bin_dir = Path(sumo_home) / "bin"
        for name in names:
            cand = bin_dir / name
            if cand.exists():
                return str(cand)
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def _register_windows_sumo_dlls() -> None:
    if sys.platform != "win32":
        return
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        return
    bin_dir = Path(sumo_home) / "bin"
    if bin_dir.is_dir() and hasattr(os, "add_dll_directory"):
        try:
            handle = os.add_dll_directory(str(bin_dir))
            _WIN_DLL_HANDLES.append(handle)
        except OSError:
            pass


def configure_sumo_backend(backend: str = "auto", use_gui: bool = False) -> str:
    """Select libsumo or traci BEFORE importing sumo_rl or traci.

    Returns the resolved backend name: 'libsumo' or 'traci'.
    """
    mode = backend.strip().lower()
    if mode not in ("auto", "libsumo", "traci"):
        raise ValueError(f"Unsupported backend '{backend}'. Expected 'auto', 'libsumo', or 'traci'.")

    _register_windows_sumo_dlls()

    if use_gui or mode == "traci":
        os.environ.pop("LIBSUMO_AS_TRACI", None)
        return "traci"

    try:
        import libsumo  # noqa: F401
    except (ImportError, OSError) as exc:
        os.environ.pop("LIBSUMO_AS_TRACI", None)
        if mode == "libsumo":
            raise RuntimeError(
                f"Requested --backend libsumo, but importing libsumo failed: {exc}"
            ) from exc
        warnings.warn(
            f"libsumo unavailable ({exc}); falling back automatically to traci.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "traci"

    os.environ["LIBSUMO_AS_TRACI"] = "1"
    return "libsumo"


def cleanup_sumo_processes(only_children: bool = False) -> int:
    """Terminate lingering sumo / sumo.exe processes cleanly across Windows and Linux."""
    if psutil is None:
        return 0

    targets = {"sumo", "sumo.exe"}
    killed = 0
    try:
        if only_children:
            proc_iter = psutil.Process(os.getpid()).children(recursive=True)
        else:
            proc_iter = psutil.process_iter(["name"])
        for proc in proc_iter:
            try:
                name = (proc.info.get("name") if hasattr(proc, "info") else proc.name()) or ""
                if name.lower() in targets:
                    proc.terminate()
                    killed += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except Exception:
        pass
    return killed
