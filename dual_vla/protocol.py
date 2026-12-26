"""Sensor and action types for evaluation protocol 1.0."""

from __future__ import annotations

import base64
import io
import zlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image


def encode_rgb_jpeg(rgb_uint8: np.ndarray, quality: int = 92) -> str:
    rgb = np.asarray(rgb_uint8)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB must be an H × W × 3 uint8 array")
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def encode_depth_f16_zlib(depth_m: np.ndarray) -> tuple[str, list[int]]:
    with np.errstate(over="ignore"):
        depth = np.asarray(depth_m, dtype="<f2")
    if depth.ndim != 2 or not depth.size or not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError("Depth must be a finite nonnegative H × W array in metres")
    data = zlib.compress(depth.tobytes())
    return base64.b64encode(data).decode("ascii"), list(depth.shape)


def _values(data: np.ndarray, shape: tuple[int, ...], name: str) -> list:
    array = np.asarray(data, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must have shape {shape} and finite values")
    return array.tolist()


@dataclass(frozen=True)
class RobotObservation:
    """Upright camera images, metric positions and an xyzw quaternion."""

    step: int
    agentview_rgb: np.ndarray
    wrist_rgb: np.ndarray
    camera_matrix: np.ndarray
    eef_pos: np.ndarray
    eef_quat: np.ndarray
    gripper_qpos: np.ndarray
    agentview_depth_m: np.ndarray | None = None

    def to_payload(self, session_id: str) -> dict:
        if not isinstance(self.step, (int, np.integer)) or self.step < 0:
            raise ValueError("Expected a nonnegative step index")
        payload = {
            "session_id": session_id,
            "step": int(self.step),
            "agentview_rgb": encode_rgb_jpeg(self.agentview_rgb),
            "wrist_rgb": encode_rgb_jpeg(self.wrist_rgb),
            "camera_matrix": _values(self.camera_matrix, (4, 4), "camera_matrix"),
            "eef_pos": _values(self.eef_pos, (3,), "eef_pos"),
            "eef_quat": _values(self.eef_quat, (4,), "eef_quat"),
            "gripper_qpos": _values(self.gripper_qpos, (2,), "gripper_qpos"),
        }
        if self.agentview_depth_m is not None:
            encoded, shape = encode_depth_f16_zlib(self.agentview_depth_m)
            if shape != list(self.agentview_rgb.shape[:2]):
                raise ValueError("Depth and agentview dimensions must match")
            payload.update(agentview_depth_f16_zlib=encoded, depth_shape=shape)
        return payload


@dataclass(frozen=True)
class HudStatus:
    mode: Literal["S1_AUTO", "S2_PLAN"]
    s2_calls: int
    phase: str
    server_ms: float

    def __post_init__(self) -> None:
        if self.mode not in ("S1_AUTO", "S2_PLAN"):
            raise ValueError("Unknown HUD mode")
        if type(self.s2_calls) is not int or self.s2_calls < 0 or not isinstance(self.phase, str):
            raise ValueError("Invalid HUD call count or phase")
        if type(self.server_ms) not in (float, int) or not 0 <= self.server_ms < float("inf"):
            raise ValueError("Invalid server latency")


@dataclass(frozen=True)
class ActionChunk:
    """Ordered simulator controls with one HUD update per response."""

    actions: np.ndarray
    hud: HudStatus

    def __post_init__(self) -> None:
        array = np.asarray(self.actions)
        if array.ndim != 2 or array.shape[1] != 7 or not len(array):
            raise ValueError("Expected a nonempty N × 7 action chunk")
        if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError("Actions must be finite numbers")
        object.__setattr__(self, "actions", array.astype(float, copy=False))
