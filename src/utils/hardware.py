"""Cross-platform (Windows/Linux/macOS) hardware detection, thread control, and SUMO backend bootstrap.

IMPORTANT: This module intentionally avoids importing torch, numpy, sumo_rl, or traci at
module level so callers can invoke configure_worker_threads() and configure_sumo_backend()
before those heavy libraries read environment variables.
"""

from __future__ import annotations

import importlib.util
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


def get_physical_cpu_cores() -> int:
    """Return physical CPU cores when detectable, falling back to logical cores."""
    logical = get_usable_cpu_cores()
    if psutil is not None:
        try:
            phys = psutil.cpu_count(logical=False)
            if phys is not None and phys > 0:
                return max(1, min(int(phys), logical))
        except Exception:
            pass
    return logical


def auto_configure_parallelism(
    mode: str,
    max_tasks: int | None = None,
    ram_per_worker_gb: float = 0.75,
    ram_reserve_gb: float = 2.5,
) -> tuple[int, int]:
    """Select thermally & memory-safe (workers, torch_threads) based on physical/logical cores & free RAM."""
    logical_cores = get_usable_cpu_cores()
    phys_cores = get_physical_cpu_cores()
    free_ram_gb = get_available_ram_gb()

    # Keep >=2 cores free for OS, GPU learner, and thermal headroom; avoid oversubscribing hyperthreads.
    logical_cap = max(1, logical_cores - (2 if logical_cores > 2 else 1))
    phys_cap = max(1, phys_cores - 2) if phys_cores >= 4 else max(1, phys_cores - 1) if phys_cores > 1 else 1
    by_cpu = min(logical_cap, phys_cap)

    usable_ram_gb = max(0.0, free_ram_gb - max(0.5, float(ram_reserve_gb)))
    by_ram = max(1, int(usable_ram_gb // max(0.1, float(ram_per_worker_gb))))
    workers = min(by_cpu, by_ram)

    mode_norm = mode.strip().lower()
    if mode_norm == "train":
        workers = min(workers, 6)
    elif mode_norm == "val":
        workers = min(workers, 3)
    elif mode_norm == "eval":
        workers = min(workers, 6)
        if max_tasks is not None and max_tasks > 0:
            workers = min(workers, int(max_tasks))
    else:
        raise ValueError(f"Unsupported parallelism mode '{mode}'. Expected 'train', 'val', or 'eval'.")

    workers = max(1, int(workers))
    torch_threads = 1 if workers > 1 else max(1, min(4, logical_cores // 2))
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


def _register_sumo_tools_path() -> None:
    """Append $SUMO_HOME/tools to sys.path so libsumo is discoverable without shadowing site-packages."""
    candidates: list[Path] = []
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        candidates.append(Path(sumo_home) / "tools")
    if sys.platform != "win32":
        candidates.append(Path("/usr/share/sumo/tools"))
    for tools_dir in candidates:
        if tools_dir.is_dir():
            tools_str = str(tools_dir)
            if tools_str not in sys.path:
                sys.path.append(tools_str)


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

    Note: Setting LIBSUMO_AS_TRACI before importing traci (rather than importing libsumo
    directly first) avoids libsumo->traci->libsumo circular imports in spawned workers
    and guarantees traci binds to C++ libsumo instead of pure-Python TCP sockets.

    Returns the resolved backend name: 'libsumo' or 'traci'.
    """
    mode = backend.strip().lower()
    if mode not in ("auto", "libsumo", "traci"):
        raise ValueError(f"Unsupported backend '{backend}'. Expected 'auto', 'libsumo', or 'traci'.")

    _register_windows_sumo_dlls()
    _register_sumo_tools_path()

    if use_gui or mode == "traci":
        os.environ.pop("LIBSUMO_AS_TRACI", None)
        return "traci"

    if importlib.util.find_spec("libsumo") is None:
        os.environ.pop("LIBSUMO_AS_TRACI", None)
        if mode == "libsumo":
            raise RuntimeError("Requested --backend libsumo, but 'libsumo' package was not found on sys.path.")
        warnings.warn(
            "libsumo unavailable (module not found); falling back automatically to traci.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "traci"

    os.environ["LIBSUMO_AS_TRACI"] = "quiet"
    try:
        import traci

        is_libsumo = bool(getattr(traci, "isLibsumo", lambda: False)())
    except (ImportError, OSError) as exc:
        os.environ.pop("LIBSUMO_AS_TRACI", None)
        for mod_name in list(sys.modules):
            if mod_name == "traci" or mod_name.startswith("traci.") or mod_name == "libsumo" or mod_name.startswith("libsumo."):
                sys.modules.pop(mod_name, None)
        if mode == "libsumo":
            raise RuntimeError(
                f"Requested --backend libsumo, but loading libsumo via traci failed: {exc}"
            ) from exc
        warnings.warn(
            f"libsumo unavailable ({exc}); falling back automatically to traci.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "traci"

    if not is_libsumo:
        os.environ.pop("LIBSUMO_AS_TRACI", None)
        if mode == "libsumo":
            raise RuntimeError(
                "Requested --backend libsumo, but traci fell back to pure-Python mode (traci.isLibsumo() is False)."
            )
        warnings.warn(
            "libsumo could not be activated via traci; falling back automatically to traci.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "traci"

    return "libsumo"


def cleanup_sumo_processes(only_children: bool = False) -> int:
    """Terminate lingering sumo / sumo.exe processes cleanly across Windows and Linux."""
    if psutil is None:
        return 0

    targets = {"sumo", "sumo.exe"}
    matched: list[Any] = []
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
                    matched.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if matched:
            _, alive = psutil.wait_procs(matched, timeout=3.0)
            for proc in alive:
                try:
                    proc.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
    except Exception:
        pass
    return len(matched)
