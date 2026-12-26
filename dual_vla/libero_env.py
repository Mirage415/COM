"""Local simulator adapters. Importing the SDK never imports MuJoCo."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .protocol import RobotObservation


def _load_state(path: Path, seed: int, index: int | None) -> tuple[np.ndarray, int]:
    """Only load trusted benchmark assets. Legacy state archives use pickle."""
    import torch

    try:
        states = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError as exc:
        if "weights_only" not in str(exc):
            raise
        states = torch.load(str(path), map_location="cpu")
    count = len(states)
    if not count:
        raise ValueError("Empty initial-state archive")
    selected = seed % count if index is None else index
    if not 0 <= selected < count:
        raise ValueError(f"Initial-state index must be in [0, {count})")
    return np.asarray(states[selected]), selected


class LiberoEnv:
    def __init__(self, *, suite: str | None = None, task_id: int | None = None,
                 bddl: Path | str | None = None, init_file: Path | str | None = None,
                 init_idx: int | None = None, seed: int = 0):
        if (suite is None) == (bddl is None) or (suite is None) != (task_id is None):
            raise ValueError("Choose --suite with --task-id or an explicit --bddl")
        if init_idx is not None and not (init_file or suite):
            raise ValueError("--init-idx requires --init-file or a benchmark suite")
        try:
            from libero.libero.envs import OffScreenRenderEnv
            from robosuite.utils import camera_utils
        except ImportError as exc:
            raise RuntimeError("Install LIBERO or LIBERO-PRO with robosuite for real rollouts") from exc

        if suite is not None:
            from libero.libero import benchmark, get_libero_path

            suites = benchmark.get_benchmark_dict()
            if suite not in suites:
                raise ValueError(f"Unknown suite. Available suites include {', '.join(sorted(suites))}")
            tasks = suites[suite]()
            if not 0 <= task_id < tasks.n_tasks:
                raise ValueError(f"Task ID must be in [0, {tasks.n_tasks})")
            task = tasks.get_task(task_id)
            bddl = tasks.get_task_bddl_file_path(task_id)
            if init_file is None:
                init_file = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file

        self.seed = seed
        self.init_idx = None
        self._state = None
        if init_file is not None:
            self._state, self.init_idx = _load_state(Path(init_file), seed, init_idx)
        self._camera = camera_utils
        self._env = OffScreenRenderEnv(
            bddl_file_name=str(Path(bddl).resolve(strict=True)),
            camera_heights=256, camera_widths=256, camera_depths=True, ignore_done=True,
        )
        self.instruction = self._env.language_instruction
        self._step = 0

    def _observe(self, raw: dict) -> RobotObservation:
        sim = self._env.sim
        depth = self._camera.get_real_depth_map(sim, raw["agentview_depth"].reshape(256, 256))
        return RobotObservation(
            step=self._step,
            agentview_rgb=raw["agentview_image"][::-1, ::-1].copy(),
            wrist_rgb=raw["robot0_eye_in_hand_image"][::-1, ::-1].copy(),
            agentview_depth_m=depth[::-1, ::-1].copy(),
            camera_matrix=self._camera.get_camera_transform_matrix(sim, "agentview", 256, 256),
            eef_pos=raw["robot0_eef_pos"].copy(),
            eef_quat=raw["robot0_eef_quat"].copy(),
            gripper_qpos=raw["robot0_gripper_qpos"].copy(),
        )

    def reset(self) -> RobotObservation:
        self._env.seed(self.seed)
        self._env.reset()
        if self._state is not None:
            self._env.set_init_state(self._state)
        for _ in range(10):
            raw, _, _, _ = self._env.step([0.0] * 6 + [-1.0])
        self._step = 0
        return self._observe(raw)

    def step(self, action: np.ndarray) -> tuple[RobotObservation, bool]:
        raw, _, _, _ = self._env.step(action)
        self._step += 1
        return self._observe(raw), bool(self._env.check_success())

    def close(self) -> None:
        self._env.close()


class SyntheticEnv:
    """Moving calibration scene for connection and display checks only."""

    instruction = "Move the orange block into the marked area"
    init_idx = None

    def __init__(self, seed: int = 0):
        self.seed = seed

    def reset(self) -> RobotObservation:
        self._step = 0
        return self._observe()

    def step(self, action: np.ndarray) -> tuple[RobotObservation, bool]:
        self._step += 1
        return self._observe(), False

    def _observe(self) -> RobotObservation:
        def view(wrist: bool) -> np.ndarray:
            image = Image.new("RGB", (256, 256), "#1d3040")
            draw = ImageDraw.Draw(image)
            grid = 48 if wrist else 32
            for i in range(0, 256, grid):
                draw.line((0, i, 256, i), "#293e50")
                draw.line((i, 0, i, 256), "#293e50")
            shift = round(22 * math.sin(self._step / 8 + self.seed))
            x, y, r = (128 - shift, 138, 38) if wrist else (80, 156, 20)
            if not wrist:
                draw.rounded_rectangle((161, 117, 227, 183), 10, outline="#65d4be", width=2)
            draw.rounded_rectangle((x-r+4, y-r+6, x+r+4, y+r+6), 5, fill="#121f29")
            draw.rounded_rectangle((x-r, y-r, x+r, y+r), 5, fill="#e38247", outline="#ffbf83", width=2)
            center = 128 if wrist else 92 + shift
            span = 88 if wrist else 34
            for side in (-1, 1):
                finger = center + span * side
                draw.rounded_rectangle((finger-8, y-56, finger+8, y+12), 4, fill="#c5d3db")
                draw.rectangle((finger-8, y-4, finger+8, y+10), fill="#536577")
            if not wrist:
                draw.rectangle((center-15, 0, center+15, y-64), fill="#849aae")
                draw.rounded_rectangle((center-span-12, y-78, center+span+12, y-48), 6, fill="#ecf1f3")
            return np.asarray(image)

        return RobotObservation(
            step=self._step, agentview_rgb=view(False), wrist_rgb=view(True),
            agentview_depth_m=np.full((256, 256), 0.75), camera_matrix=np.eye(4),
            eef_pos=np.array([0, 0, 0.3]), eef_quat=np.array([0, 0, 0, 1]),
            gripper_qpos=np.array([0.02, -0.02]),
        )

    def close(self) -> None:
        pass
