"""Session lifecycle and policies for the public evaluation interface."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from urllib.parse import urlsplit

import numpy as np
import requests

from .protocol import ActionChunk, HudStatus, RobotObservation


class EvaluationError(RuntimeError):
    """A transport, session or protocol error safe to display in a report."""


class BasePolicy(ABC):
    @abstractmethod
    def reset(self, instruction: str, max_steps: int, metadata: dict) -> None:
        """Start an episode."""

    @abstractmethod
    def act(self, obs: RobotObservation) -> ActionChunk:
        """Return the next group of controls."""

    @abstractmethod
    def close(self) -> None:
        """Release resources. Repeated calls must be safe."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise


class RemoteDualSystemPolicy(BasePolicy):
    def __init__(self, api_url: str, token: str = "", timeout: float = 90.0, max_retries: int = 2):
        parsed = urlsplit(api_url)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname
                or parsed.username is not None or parsed.query or parsed.fragment):
            raise ValueError("Provide an HTTP(S) API base URL without credentials or query")
        if not math.isfinite(timeout) or timeout <= 0 or type(max_retries) is not int or max_retries < 0:
            raise ValueError("Invalid timeout or retry count")
        self._url = api_url.rstrip("/")
        self._token = token.strip()
        self._http = requests.Session()
        self._http.trust_env = False
        self._checked = False
        self.timeout = timeout
        self.max_retries = max_retries
        self.session_id: str | None = None
        self.action_horizon = 0
        self.expires_in_s = 0
        self.latencies_ms: list[float] = []
        self.s2_calls = 0

    @property
    def avg_latency_ms(self) -> float:
        return sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0

    def _request(self, endpoint: str, body: dict | None = None) -> dict:
        headers = {}
        if body is not None:
            if not self._token:
                raise EvaluationError("A token is required for evaluation sessions")
            headers["Authorization"] = f"Bearer {self._token}"
        for attempt in range(self.max_retries + 1):
            try:
                response = self._http.request(
                    "GET" if body is None else "POST",
                    self._url + "/v1/" + endpoint,
                    headers=headers, json=body, timeout=self.timeout, allow_redirects=False,
                )
            except requests.RequestException as exc:
                # A lost POST response can leave the session advanced on the server.
                safe = body is None or isinstance(exc, requests.ConnectTimeout)
                if not safe or attempt == self.max_retries:
                    raise EvaluationError(f"{endpoint} failed ({type(exc).__name__})") from None
            else:
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        raise EvaluationError(f"{endpoint} returned invalid JSON") from None
                    if not isinstance(data, dict):
                        raise EvaluationError(f"{endpoint} returned an invalid body")
                    return data
                transient = response.status_code in (429, 502, 503, 504)
                if not transient or attempt == self.max_retries:
                    raise EvaluationError(f"{endpoint} returned HTTP {response.status_code}")
            time.sleep(0.25 * 2**attempt)
        raise AssertionError("Unreachable retry state")

    def check_health(self) -> dict:
        data = self._request("health")
        if (data.get("status") != "ok" or data.get("service") != "dual-system-vla-eval-api"
                or data.get("protocol_version") != "1.0"):
            raise EvaluationError("Expected a healthy protocol 1.0 evaluation service")
        self._checked = True
        return {k: data[k] for k in ("status", "service", "protocol_version")}

    def reset(self, instruction: str, max_steps: int, metadata: dict) -> None:
        if self.session_id is not None:
            self._end_session()
        if not self._checked:
            self.check_health()
        data = self._request("session/reset", {
            "instruction": instruction, "max_steps": max_steps, "metadata": metadata,
        })
        sid = data.get("session_id")
        if not isinstance(sid, str) or not sid:
            raise EvaluationError("Missing session identifier")
        self.session_id = sid
        for key in ("action_horizon", "expires_in_s"):
            if type(data.get(key)) is not int or data[key] <= 0:
                raise EvaluationError(f"Invalid {key} in reset response")
        self.action_horizon = data["action_horizon"]
        self.expires_in_s = data["expires_in_s"]
        self.latencies_ms.clear()
        self.s2_calls = 0

    def act(self, obs: RobotObservation) -> ActionChunk:
        if self.session_id is None:
            raise EvaluationError("Call reset before act")
        body = obs.to_payload(self.session_id)
        start = time.perf_counter()
        data = self._request("session/act", body)
        elapsed = (time.perf_counter() - start) * 1000
        if data.get("session_id") != self.session_id:
            raise EvaluationError("Mismatched session identifier")
        try:
            hud = data["hud"]
            chunk = ActionChunk(data["actions"], HudStatus(
                hud["mode"], hud["s2_calls"], hud["phase"], hud["server_ms"]
            ))
        except (KeyError, ValueError, TypeError, OverflowError):
            raise EvaluationError("Invalid action or HUD response") from None
        if len(chunk.actions) > self.action_horizon:
            raise EvaluationError("Response exceeds negotiated action horizon")
        self.latencies_ms.append(elapsed)
        self.s2_calls = chunk.hud.s2_calls
        return chunk

    def _end_session(self) -> None:
        if self.session_id is not None:
            sid, self.session_id = self.session_id, None
            if self._request("session/close", {"session_id": sid}).get("status") != "closed":
                raise EvaluationError("Session closure was not confirmed")

    def close(self) -> None:
        try:
            self._end_session()
        finally:
            self._http.close()


class LocalMockPolicy(BasePolicy):
    """Offline display test with deterministic, low-amplitude motion."""

    def __init__(self):
        self._active = False
        self.s2_calls = 0

    def reset(self, instruction: str, max_steps: int, metadata: dict) -> None:
        self._active = True
        self.s2_calls = 0

    def act(self, obs: RobotObservation) -> ActionChunk:
        if not self._active:
            raise EvaluationError("Call reset before act")
        planning = obs.step % 20 == 0
        self.s2_calls += int(planning)
        controls = np.zeros((5, 7))
        controls[:, 0] = 0.025 * np.sin((obs.step + np.arange(5)) / 6)
        status = HudStatus(
            "S2_PLAN" if planning else "S1_AUTO",
            self.s2_calls,
            "Mock · Inspecting scene" if planning else "Mock · Following test motion",
            42.5 if planning else 8.0,
        )
        return ActionChunk(controls, status)

    def close(self) -> None:
        self._active = False
