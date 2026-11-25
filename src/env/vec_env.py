"""Windows-safe (spawn) vectorized SUMO worker pool with in-worker TraCIMetricsLogger.

IMPORTANT: This module avoids top-level imports of numpy, torch, sumo_rl, and traci
so that spawned workers can configure OpenMP/BLAS threads and LIBSUMO_AS_TRACI
before those libraries load.
"""

from __future__ import annotations

import multiprocessing
import os
import random
import shutil
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

from src.utils.hardware import (
    cleanup_sumo_processes,
    configure_sumo_backend,
    configure_worker_threads,
)
from src.utils.safeguards import lower_worker_priority


def _close_env_quietly(env: Any) -> None:
    if env is None:
        return
    try:
        env.set_substep_callback(None)
    except Exception:
        pass
    try:
        env.close()
    except Exception:
        pass


def _create_and_reset_worker_env(
    *,
    cfg: dict[str, Any],
    use_shield: bool,
    reward_mode: str,
    net_path: Path,
    route_path: Path,
    single_agent: bool,
    num_seconds: int,
    worker_id: int,
    ep_idx: int,
    ep_seed: int,
    existing_env: Any = None,
    rebuild: bool = True,
    max_retries: int = 3,
) -> tuple[Any, Any, Any]:
    """Create (or reuse) and reset a SafetyShieldedTrafficEnv with TraCI port-race retries."""
    import sumo_rl
    from src.env.wrapper import SafetyShieldedTrafficEnv

    last_exc: Exception | None = None
    env = existing_env

    for attempt in range(max(1, int(max_retries))):
        try:
            if rebuild or env is None:
                _close_env_quietly(env)
                base_env = sumo_rl.SumoEnvironment(
                    net_file=str(net_path),
                    route_file=str(route_path),
                    single_agent=single_agent,
                    use_gui=False,
                    num_seconds=int(num_seconds),
                    delta_time=int(cfg["shield"]["delta_time_s"]),
                    yellow_time=0,
                    min_green=0,
                    sumo_warnings=False,
                    additional_sumo_cmd="--no-step-log true --duration-log.disable true",
                )
                base_env.label = f"w{worker_id}_{os.getpid()}_{ep_idx}_{attempt}"
                env = SafetyShieldedTrafficEnv(
                    base_env,
                    cfg=cfg,
                    use_shield=use_shield,
                    reward_mode=reward_mode,
                    validate_contracts=False,
                )
            else:
                _close_env_quietly(env)
                env.unwrapped.label = f"w{worker_id}_{os.getpid()}_{ep_idx}_{attempt}"

            obs_out, info_out = env.reset(seed=int(ep_seed))
            return env, obs_out, info_out
        except Exception as exc:
            last_exc = exc
            _close_env_quietly(env)
            env = None
            rebuild = True
            if attempt + 1 < max_retries:
                time.sleep(0.2 * (attempt + 1) + random.uniform(0.05, 0.30))

    assert last_exc is not None
    raise last_exc


def _sumo_worker(conn: Any, worker_cfg: dict[str, Any]) -> None:
    """Module top-level worker target (picklable under Windows 'spawn')."""
    worker_id = int(worker_cfg["worker_id"])
    stagger_s = float(worker_cfg.get("stagger_s", 0.0))

    # Bootstrap threads and SUMO backend BEFORE importing numpy, sumo_rl, or traci.
    lower_worker_priority()
    configure_worker_threads(1, apply_torch=False)
    resolved_backend = configure_sumo_backend(
        str(worker_cfg.get("backend", "auto")),
        use_gui=False,
    )

    if stagger_s > 0.0:
        time.sleep(stagger_s)

    import numpy as np
    from src.utils.demand_generator import generate_random_demand_route
    from src.utils.experiment import resolve_network_paths
    from src.utils.metrics import TraCIMetricsLogger

    cfg: dict[str, Any] = worker_cfg["cfg"]
    use_shield = bool(worker_cfg["use_shield"])
    reward_mode = str(worker_cfg["reward_mode"])
    network = str(worker_cfg["network"])
    demand = str(worker_cfg["demand"])
    is_mixed = demand == "mixed"
    num_seconds = int(worker_cfg["num_seconds"])
    route_file_override: str | None = worker_cfg.get("route_file_override")

    base_net_path, base_route_path, single_agent = resolve_network_paths(
        network,
        "balanced" if is_mixed else demand,
        route_file_override=None if is_mixed else route_file_override,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"sumo_w{worker_id}_{os.getpid()}_"))
    env: Any = None
    logger: TraCIMetricsLogger | None = None
    active_route_path: Path | None = None
    ts_ids: list[str] = []
    num_actions = 0

    ep_reward = 0.0
    blocked_switches = 0
    decision_steps = 0
    current_ep_idx = -1
    current_seed = -1
    current_demand_tag = demand

    try:
        conn.send(
            (
                "ready",
                {
                    "worker_id": worker_id,
                    "backend": resolved_backend,
                    "pid": os.getpid(),
                },
            )
        )

        while True:
            try:
                cmd, payload = conn.recv()
            except EOFError:
                break

            if cmd == "close":
                break

            if cmd == "reset":
                current_ep_idx = int(payload["ep_idx"])
                current_seed = int(payload["seed"])

                if is_mixed:
                    _close_env_quietly(env)
                    env = None
                    if active_route_path is not None:
                        active_route_path.unlink(missing_ok=True)
                        active_route_path = None
                    active_route_path = tmp_dir / f"route_w{worker_id}_ep{current_ep_idx}_{os.getpid()}.rou.xml"
                    gen_meta = generate_random_demand_route(
                        network=network,
                        output_path=active_route_path,
                        seed=current_seed,
                        num_seconds=num_seconds,
                    )
                    current_demand_tag = f"mixed:{gen_meta['archetype']}"
                    route_to_use = active_route_path
                    rebuild_env = True
                else:
                    current_demand_tag = demand
                    route_to_use = base_route_path
                    rebuild_env = env is None

                env, obs_out, info_out = _create_and_reset_worker_env(
                    cfg=cfg,
                    use_shield=use_shield,
                    reward_mode=reward_mode,
                    net_path=base_net_path,
                    route_path=route_to_use,
                    single_agent=single_agent,
                    num_seconds=num_seconds,
                    worker_id=worker_id,
                    ep_idx=current_ep_idx,
                    ep_seed=current_seed,
                    existing_env=env,
                    rebuild=rebuild_env,
                )

                # Attach TraCIMetricsLogger via substep callback so every 1s SUMO substep is logged.
                logger = TraCIMetricsLogger(env.unwrapped.sumo)
                env.set_substep_callback(logger.record_step)

                ts_ids = list(env.ts_ids)
                num_actions = int(env.num_actions_map[env.ts_id])
                if env.is_multi_agent:
                    obs_map = obs_out
                    info_map = info_out
                else:
                    obs_map = {env.ts_id: obs_out}
                    info_map = {env.ts_id: info_out}

                ep_reward = 0.0
                blocked_switches = 0
                decision_steps = 0

                obs_arr = np.stack([obs_map[tid] for tid in ts_ids], axis=0).astype(np.float32)
                mask_arr = np.stack([info_map[tid]["action_mask"] for tid in ts_ids], axis=0).astype(np.float32)

                conn.send(
                    (
                        "obs",
                        {
                            "worker_id": worker_id,
                            "obs": obs_arr,
                            "masks": mask_arr,
                            "ts_ids": ts_ids,
                            "num_actions": num_actions,
                            "state_dim": int(obs_arr.shape[-1]),
                            "demand_tag": current_demand_tag,
                            "ep_idx": current_ep_idx,
                            "seed": current_seed,
                        },
                    )
                )

            elif cmd == "step":
                assert env is not None
                actions_arr = payload
                if env.is_multi_agent:
                    action_map = {tid: int(actions_arr[i]) for i, tid in enumerate(ts_ids)}
                    next_obs_map, reward_map, term_map, trunc_map, next_info_map = env.step(action_map)
                    done = bool(term_map["__all__"] or trunc_map["__all__"])
                else:
                    tid = env.ts_id
                    n_obs, rew, term, trunc, n_info = env.step(int(actions_arr[0]))
                    next_obs_map = {tid: n_obs}
                    reward_map = {tid: rew}
                    next_info_map = {tid: n_info}
                    done = bool(term or trunc)

                rewards_arr = np.array([float(reward_map[tid]) for tid in ts_ids], dtype=np.float32)
                ep_reward += float(rewards_arr.mean())
                decision_steps += 1

                for tid in ts_ids:
                    if not next_info_map[tid]["mask_approved"]:
                        blocked_switches += 1

                next_obs_arr = np.stack([next_obs_map[tid] for tid in ts_ids], axis=0).astype(np.float32)
                next_mask_arr = np.stack([next_info_map[tid]["action_mask"] for tid in ts_ids], axis=0).astype(
                    np.float32
                )

                episode_summary: dict[str, Any] | None = None
                if done:
                    env.set_substep_callback(None)
                    metrics_summary = logger.summary() if logger is not None else {}
                    min_green_blocks = sum(
                        int(next_info_map[tid].get("min_green_blocks", 0)) for tid in ts_ids
                    )
                    starvation_overrides = sum(
                        int(next_info_map[tid].get("starvation_overrides", 0)) for tid in ts_ids
                    )
                    episode_summary = {
                        "worker_id": worker_id,
                        "ep_idx": current_ep_idx,
                        "seed": current_seed,
                        "demand_tag": current_demand_tag,
                        "total_reward": float(ep_reward),
                        "blocked_switches": int(blocked_switches),
                        "min_green_blocks": int(min_green_blocks),
                        "starvation_overrides": int(starvation_overrides),
                        "decision_steps": int(decision_steps),
                        "metrics_summary": dict(metrics_summary),
                    }
                    logger = None
                    if is_mixed:
                        _close_env_quietly(env)
                        env = None
                        if active_route_path is not None:
                            active_route_path.unlink(missing_ok=True)
                            active_route_path = None

                conn.send(
                    (
                        "step_result",
                        {
                            "worker_id": worker_id,
                            "next_obs": next_obs_arr,
                            "next_masks": next_mask_arr,
                            "rewards": rewards_arr,
                            "done": done,
                            "episode_summary": episode_summary,
                        },
                    )
                )
            else:
                raise ValueError(f"Unknown worker command: {cmd!r}")
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        _close_env_quietly(env)
        if active_route_path is not None:
            try:
                active_route_path.unlink(missing_ok=True)
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            conn.close()
        except Exception:
            pass


class VecSumoEnv:
    """K-worker spawn-safe synchronous SUMO rollout pool communicating over Pipes."""

    def __init__(
        self,
        *,
        num_workers: int,
        cfg: dict[str, Any],
        use_shield: bool,
        reward_mode: str,
        network: str,
        demand: str,
        num_seconds: int,
        route_file_override: str | None = None,
        backend: str = "auto",
        stagger_step_s: float = 0.15,
        startup_timeout_s: float = 120.0,
        reset_timeout_s: float = 120.0,
        step_timeout_s: float = 60.0,
    ):
        self.num_workers = max(1, int(num_workers))
        self.backend = str(backend)
        self.startup_timeout_s = float(startup_timeout_s)
        self.reset_timeout_s = float(reset_timeout_s)
        self.step_timeout_s = float(step_timeout_s)
        self._closed = False
        self.ts_ids: list[str] = []
        self.num_actions: int = 0
        self.state_dim: int = int(cfg["observation"]["state_dim"])
        self.worker_backends: dict[int, str] = {}

        mp_ctx = multiprocessing.get_context("spawn")
        self._conns: list[Any] = []
        self._procs: list[Any] = []

        try:
            for wid in range(self.num_workers):
                parent_conn, child_conn = mp_ctx.Pipe(duplex=True)
                worker_cfg = {
                    "worker_id": wid,
                    "cfg": cfg,
                    "use_shield": bool(use_shield),
                    "reward_mode": str(reward_mode),
                    "network": str(network),
                    "demand": str(demand),
                    "num_seconds": int(num_seconds),
                    "route_file_override": route_file_override,
                    "backend": self.backend,
                    "stagger_s": float(stagger_step_s) * wid,
                }
                proc = mp_ctx.Process(
                    target=_sumo_worker,
                    args=(child_conn, worker_cfg),
                    name=f"sumo-worker-{wid}",
                    daemon=False,
                )
                proc.start()
                child_conn.close()
                self._conns.append(parent_conn)
                self._procs.append(proc)

            for wid in range(self.num_workers):
                tag, payload = self._recv_with_timeout(wid, self.startup_timeout_s, "startup")
                if tag == "error":
                    raise RuntimeError(f"SUMO worker {wid} failed during startup:\n{payload}")
                if tag != "ready":
                    raise RuntimeError(f"Unexpected startup response from worker {wid}: {tag!r}")
                self.worker_backends[wid] = str(payload["backend"])
        except BaseException:
            self.close()
            raise

    def _recv_with_timeout(self, wid: int, timeout_s: float, phase: str) -> tuple[str, Any]:
        """Receive from worker pipe with liveness + deadline watchdog to prevent hangs."""
        conn = self._conns[wid]
        proc = self._procs[wid]
        deadline = time.monotonic() + max(1.0, float(timeout_s))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"SUMO worker {wid} timed out after {timeout_s:.1f}s during {phase} "
                    f"(alive={proc.is_alive()}, exitcode={proc.exitcode})."
                )
            if conn.poll(min(1.0, remaining)):
                try:
                    return conn.recv()
                except EOFError as exc:
                    raise RuntimeError(
                        f"SUMO worker {wid} pipe closed unexpectedly during {phase} "
                        f"(exitcode={proc.exitcode})."
                    ) from exc
            if not proc.is_alive():
                if conn.poll(0.1):
                    return conn.recv()
                raise RuntimeError(
                    f"SUMO worker {wid} exited unexpectedly during {phase} "
                    f"(exitcode={proc.exitcode})."
                )

    def __enter__(self) -> VecSumoEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset_workers(self, worker_jobs: dict[int, tuple[int, int]]) -> dict[int, dict[str, Any]]:
        """Reset selected workers in parallel with {worker_id: (ep_idx, seed)}."""
        if not worker_jobs:
            return {}
        for wid, (ep_idx, seed) in worker_jobs.items():
            self._conns[wid].send(("reset", {"ep_idx": int(ep_idx), "seed": int(seed)}))

        results: dict[int, dict[str, Any]] = {}
        for wid in worker_jobs:
            tag, payload = self._recv_with_timeout(wid, self.reset_timeout_s, "reset")
            if tag == "error":
                raise RuntimeError(f"SUMO worker {wid} failed during reset:\n{payload}")
            if tag != "obs":
                raise RuntimeError(f"Unexpected reset response from worker {wid}: {tag!r}")
            if not self.ts_ids:
                self.ts_ids = list(payload["ts_ids"])
                self.num_actions = int(payload["num_actions"])
                self.state_dim = int(payload["state_dim"])
            results[wid] = payload
        return results

    def step_workers(self, worker_actions: dict[int, Any]) -> dict[int, dict[str, Any]]:
        """Step selected workers concurrently with {worker_id: actions_array}."""
        if not worker_actions:
            return {}
        for wid, actions in worker_actions.items():
            self._conns[wid].send(("step", actions))

        results: dict[int, dict[str, Any]] = {}
        for wid in worker_actions:
            tag, payload = self._recv_with_timeout(wid, self.step_timeout_s, "step")
            if tag == "error":
                raise RuntimeError(f"SUMO worker {wid} failed during step:\n{payload}")
            if tag != "step_result":
                raise RuntimeError(f"Unexpected step response from worker {wid}: {tag!r}")
            results[wid] = payload
        return results

    def close(self) -> None:
        """Cleanly terminate all spawned workers, pipes, and any lingering SUMO children."""
        if self._closed:
            return
        self._closed = True

        for conn in self._conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass

        for proc in self._procs:
            try:
                proc.join(timeout=5.0)
            except Exception:
                pass
            if proc.is_alive():
                try:
                    proc.terminate()
                    proc.join(timeout=3.0)
                except Exception:
                    pass
            if proc.is_alive() and hasattr(proc, "kill"):
                try:
                    proc.kill()
                    proc.join(timeout=2.0)
                except Exception:
                    pass

        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass

        self._conns.clear()
        self._procs.clear()
        cleanup_sumo_processes(only_children=True)
