"""Shared execution loop for the single-episode and batch commands."""

from __future__ import annotations

import time
from contextlib import ExitStack
from pathlib import Path

from .client import BasePolicy, LocalMockPolicy, RemoteDualSystemPolicy
from .hud import DualViewRecorder
from .libero_env import LiberoEnv, SyntheticEnv


def run_episode(env: LiberoEnv | SyntheticEnv, policy: BasePolicy, *, max_steps: int,
                video_out: Path | str | None = None, live: bool = False) -> dict:
    """Consume and close both resources, including on failed resets or video errors."""
    started = time.perf_counter()
    synthetic = isinstance(env, SyntheticEnv)
    mock = isinstance(policy, LocalMockPolicy)
    label = "SYNTHETIC  /  UNSCORED" if synthetic else "LIBERO"
    if mock:
        label += "  /  MOCK"
    metadata = {"seed": env.seed, "init_idx": env.init_idx, "synthetic": synthetic}
    recorder = None
    latencies = []
    with ExitStack() as stack:
        stack.callback(env.close)
        stack.enter_context(policy)
        if max_steps < 1 or (live and not video_out):
            raise ValueError("Use a positive step budget and supply a video path for live display")
        obs = env.reset()
        if video_out:
            recorder = stack.enter_context(DualViewRecorder(
                video_out, env.instruction, max_steps, live=live, label=label,
            ))
        policy.reset(env.instruction, max_steps, metadata.copy())
        success = False
        while obs.step < max_steps and not success:
            before = time.perf_counter()
            chunk = policy.act(obs)
            latency = (time.perf_counter() - before) * 1000
            if isinstance(policy, RemoteDualSystemPolicy):
                latency = policy.latencies_ms[-1]
            latencies.append(latency)
            for action in chunk.actions:
                obs, success = env.step(action)
                if recorder:
                    recorder.record(obs, chunk.hud, time.perf_counter() - started, latency, success)
                if success or obs.step >= max_steps:
                    break
    return {
        **metadata,
        "policy": type(policy).__name__,
        "instruction": env.instruction,
        "max_steps": max_steps,
        "steps": obs.step,
        "success": None if synthetic else success,
        "s2_calls": chunk.hud.s2_calls,
        "policy_calls": len(latencies),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
        "wall_time_s": round(time.perf_counter() - started, 3),
        "video": recorder.path.name if recorder else None,
    }
