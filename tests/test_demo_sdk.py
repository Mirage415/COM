"""Offline contract tests. The HTTP server needs no network listener."""

from __future__ import annotations

import base64
import io
import json
import secrets
import subprocess
import sys
import zlib
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests
import urllib3.util.connection
from PIL import Image

from dual_vla import (
    ActionChunk, DualViewRecorder, EvaluationError, HudStatus,
    LocalMockPolicy, RemoteDualSystemPolicy, RobotObservation,
)
from dual_vla.libero_env import LiberoEnv, SyntheticEnv
from dual_vla.protocol import encode_depth_f16_zlib, encode_rgb_jpeg
from dual_vla.rollout import run_episode

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def obs():
    return RobotObservation(
        step=0, agentview_rgb=np.full((16, 24, 3), [200, 90, 35], dtype=np.uint8),
        wrist_rgb=np.full((16, 24, 3), [7, 83, 180], dtype=np.uint8),
        agentview_depth_m=np.linspace(0.05, 2, 16 * 24).reshape(16, 24),
        camera_matrix=np.arange(16).reshape(4, 4), eef_pos=np.array([1., 2., 3.]),
        eef_quat=np.array([0, 0, 0, 1]), gripper_qpos=np.array([0.01, -0.01]),
    )


def test_observation_wire_format(obs):
    data = json.loads(json.dumps(obs.to_payload("example")))
    assert set(data) == {
        "session_id", "step", "agentview_rgb", "wrist_rgb", "agentview_depth_f16_zlib",
        "depth_shape", "camera_matrix", "eef_pos", "eef_quat", "gripper_qpos",
    }
    assert data["step"] == 0 and data["session_id"] == "example"
    for key in ("agentview_rgb", "wrist_rgb"):
        with Image.open(io.BytesIO(base64.b64decode(data[key], validate=True))) as im:
            assert im.format == "JPEG" and im.mode == "RGB"
            np.testing.assert_allclose(np.asarray(im), getattr(obs, key), atol=3)
    assert data["depth_shape"] == [16, 24]
    raw = zlib.decompress(base64.b64decode(data["agentview_depth_f16_zlib"], validate=True))
    np.testing.assert_array_equal(np.frombuffer(raw, "<f2").reshape(16, 24),
                                  obs.agentview_depth_m.astype(np.float16))
    for key in ("camera_matrix", "eef_pos", "eef_quat", "gripper_qpos"):
        assert data[key] == getattr(obs, key).tolist()
    no_depth = replace(obs, agentview_depth_m=None).to_payload("example")
    assert not any("depth" in key for key in no_depth)


def test_invalid_sensors(obs):
    with pytest.raises(ValueError):
        encode_rgb_jpeg(np.zeros((3, 3, 3)))
    with pytest.raises(ValueError):
        encode_depth_f16_zlib(np.array([[np.inf]]))
    for change in (dict(camera_matrix=np.eye(3)), dict(eef_pos=[1, 2, np.nan]),
                   dict(agentview_depth_m=np.zeros((2, 2))), dict(step=-1)):
        with pytest.raises(ValueError):
            replace(obs, **change).to_payload("example")


@pytest.fixture
def api(monkeypatch):
    """Serve real HTTP over in-memory byte streams, including on hosts with TCP disabled."""
    stub = SimpleNamespace(
        url="http://evaluation.invalid", token=secrets.token_hex(16), calls=[], failures=[],
        health={"status": "ok", "service": "dual-system-vla-eval-api", "protocol_version": "1.0"},
        reset={"session_id": "example", "action_horizon": 5, "expires_in_s": 900},
        act={"session_id": "example", "actions": [[0.1] * 7] * 5,
             "hud": {"mode": "S2_PLAN", "phase": "Approach", "s2_calls": 1, "server_ms": 42.5}},
        close={"status": "closed"},
    )

    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            stub.calls.append((self.command, self.path, self.headers, json.loads(body) if body else None))
            key = self.path.split("/")[-1]
            status, data = 200, getattr(stub, key)
            if key != "health" and self.headers.get("Authorization") != "Bearer " + stub.token:
                status, data = 401, {"error": "denied"}
            elif stub.failures and stub.failures[0][0] == key:
                _, status, data = stub.failures.pop(0)
            output = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(output)))
            self.end_headers()
            self.wfile.write(output)

        do_GET = do_POST = respond

        def log_message(self, *args):
            pass

    class MemoryConnection:
        """Socket interface shared by the HTTP client and the server handler."""

        def __init__(self):
            self.request = io.BytesIO()
            self.response = io.BytesIO()
            self.serving = False

        def sendall(self, data):
            (self.response if self.serving else self.request).write(data)

        def makefile(self, mode, *args):
            assert mode == "rb"
            if self.serving:
                self.request.seek(0)
                return self.request
            self.serving = True
            Handler(self, ("local", 0), None)
            self.response.seek(0)
            return self.response

        def settimeout(self, value):
            pass

        def close(self):
            pass

    def connect(address, *args, **kwargs):
        assert address[0] == "evaluation.invalid"
        return MemoryConnection()

    monkeypatch.setattr(urllib3.util.connection, "create_connection", connect)
    return stub


def test_remote_lifecycle(api, obs):
    with RemoteDualSystemPolicy(api.url + "/", api.token) as policy:
        with pytest.raises(EvaluationError, match="reset"):
            policy.act(obs)
        assert policy.check_health() == api.health
        policy.reset("Move", 17, {"seed": 4})
        assert policy.action_horizon == 5 and policy.expires_in_s == 900
        chunk = policy.act(obs)
        assert chunk.hud == HudStatus("S2_PLAN", 1, "Approach", 42.5)
        assert chunk.actions.shape == (5, 7)
        assert policy.avg_latency_ms > 0 and policy.s2_calls == 1
    policy.close()
    assert policy.session_id is None
    assert [c[1] for c in api.calls] == [
        "/v1/health", "/v1/session/reset", "/v1/session/act", "/v1/session/close"
    ]
    assert api.calls[0][0] == "GET" and "Authorization" not in api.calls[0][2]
    for method, _, headers, _ in api.calls[1:]:
        assert method == "POST"
        assert headers["Authorization"] == "Bearer " + api.token
        assert headers["Content-Type"] == "application/json"
    assert api.calls[1][-1] == {"instruction": "Move", "max_steps": 17, "metadata": {"seed": 4}}
    assert api.calls[2][-1] == obs.to_payload("example")
    assert api.calls[3][-1] == {"session_id": "example"}


def test_auth_and_transient_error(api, obs):
    with RemoteDualSystemPolicy(api.url, "denied") as policy:
        with pytest.raises(EvaluationError, match="401"):
            policy.reset("Move", 1, {})
    assert len(api.calls) == 2
    api.failures.append(("act", 503, {}))
    with RemoteDualSystemPolicy(api.url, api.token, max_retries=1) as policy:
        policy.reset("Move", 5, {})
        policy.act(obs)
        assert api.calls[-1][-1] == api.calls[-2][-1]
        assert len(policy.latencies_ms) == 1
        policy.reset("Again", 2, {})
        assert not policy.latencies_ms and policy.s2_calls == 0
        assert api.calls[-2][1].endswith("/close")


@pytest.mark.parametrize("bad", [
    {"session_id": "other"}, {"actions": []}, {"actions": [[0] * 6]},
    {"actions": [[0] * 7] * 6}, {"hud": {}}, {"actions": [[float("inf")] * 7]},
])
def test_reject_bad_responses_and_close(api, obs, bad):
    api.act.update(bad)
    with pytest.raises(EvaluationError):
        with RemoteDualSystemPolicy(api.url, api.token) as policy:
            policy.reset("Move", 10, {})
            policy.act(obs)
    assert api.calls[-1][1] == "/v1/session/close"


def test_transport_failures(api, obs, monkeypatch):
    api.failures.append(("health", 200, b"not json"))
    with RemoteDualSystemPolicy(api.url, api.token) as policy:
        with pytest.raises(EvaluationError, match="JSON"):
            policy.check_health()
        policy.reset("Move", 9, {})
        attempts = []

        def timeout(*args, **kwargs):
            attempts.append(1)
            raise requests.ReadTimeout(api.token)

        with monkeypatch.context() as patch:
            patch.setattr(requests.Session, "request", timeout)
            with pytest.raises(EvaluationError) as failure:
                policy.act(obs)
            assert api.token not in str(failure.value)
            assert len(attempts) == 1


def test_health_protocol(api):
    api.health["protocol_version"] = "unknown"
    with RemoteDualSystemPolicy(api.url) as policy:
        with pytest.raises(EvaluationError, match="protocol"):
            policy.check_health()


def test_hud_mock_gif(tmp_path, obs):
    path = tmp_path / "replay.gif"
    with LocalMockPolicy() as mock, DualViewRecorder(path, "Long task " * 30, 10) as recorder:
        mock.reset("Move", 10, {})
        for step in (0, 5):
            current = replace(obs, step=step)
            chunk = mock.act(current)
            assert chunk.hud.mode == ("S1_AUTO" if step else "S2_PLAN")
            assert chunk.hud.s2_calls == 1 and chunk.actions.shape == (5, 7)
            hud = replace(chunk.hud, phase="  Pick\x00\n   up\t" + "object " * 80)
            frame = recorder.render_frame(current, hud, 1.2, 13.1, success=bool(step))
            assert frame.size == (800, 608)
            assert frame.getpixel((100, 200)) == (200, 90, 35)
            assert frame.getpixel((600, 200)) == (7, 83, 180)
            if step:
                assert frame.getpixel((332, 471)) == (85, 230, 177)
            recorder.record(current, hud, 1.2, 13.1, success=bool(step))
    with Image.open(path) as gif:
        assert gif.format == "GIF" and gif.n_frames == 2
    with pytest.raises(EvaluationError):
        mock.act(obs)


def test_fallback_and_budget(tmp_path, api, monkeypatch):
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    result = run_episode(SyntheticEnv(), RemoteDualSystemPolicy(api.url, api.token),
                         max_steps=7, video_out=tmp_path / "synthetic.mp4")
    assert result["success"] is None and result["steps"] == 7
    assert [call[-1]["step"] for call in api.calls if call[1].endswith("/act")] == [0, 5]
    assert result["video"] == "synthetic.gif"
    with Image.open(tmp_path / result["video"]) as gif:
        assert gif.n_frames == 7


@pytest.fixture
def simulator(tmp_path, monkeypatch):
    """Small stand-ins for the public simulator, camera and archive APIs."""
    bddl = tmp_path / "task.bddl"
    bddl.touch()
    task = SimpleNamespace(problem_folder="group", init_states_file="task.pruned_init")
    suite = SimpleNamespace(n_tasks=1, get_task=lambda i: task,
                            get_task_bddl_file_path=lambda i: str(bddl))
    benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"objects": lambda: suite})
    states = np.arange(20).reshape(4, 5)
    calls = SimpleNamespace(actions=[], closed=False, bddl=bddl, states=states)

    def load(path, map_location, weights_only):
        assert map_location == "cpu" and weights_only is False
        calls.archive = Path(path)
        return states

    class Simulator:
        language_instruction = "Lift the block"
        sim = object()

        def __init__(self, **options):
            calls.options = options

        def seed(self, seed):
            calls.seed = seed

        def reset(self):
            calls.actions.clear()

        def set_init_state(self, state):
            calls.state = state

        def step(self, action):
            calls.actions.append(action)
            rgb = np.zeros((256, 256, 3), dtype=np.uint8)
            rgb[-1, -1] = [13, 12, 11]
            depth = np.zeros((256, 256, 1))
            depth[-1, -1] = 0.25
            return {
                "agentview_image": rgb, "robot0_eye_in_hand_image": rgb + 1,
                "agentview_depth": depth, "robot0_eef_pos": np.zeros(3),
                "robot0_eef_quat": np.array([0, 0, 0, 1]), "robot0_gripper_qpos": np.zeros(2),
            }, 0.0, False, {}

        def check_success(self):
            return len(calls.actions) == 13

        def close(self):
            calls.closed = True

    def projection(sim, name, height, width):
        assert sim is Simulator.sim and (name, height, width) == ("agentview", 256, 256)
        return 3 * np.eye(4)

    cameras = SimpleNamespace(get_camera_transform_matrix=projection,
                              get_real_depth_map=lambda sim, depth: depth * 2)
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(
        benchmark=benchmark, get_libero_path=lambda key: str(tmp_path / key)))
    monkeypatch.setitem(sys.modules, "libero.libero.envs", SimpleNamespace(OffScreenRenderEnv=Simulator))
    monkeypatch.setitem(sys.modules, "robosuite.utils", SimpleNamespace(camera_utils=cameras))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=load))
    return calls


def test_suite_settle_and_conversion(simulator, tmp_path):
    env = LiberoEnv(suite="objects", task_id=0, seed=6)
    obs = env.reset()
    assert simulator.seed == 6 and env.init_idx == 2
    assert simulator.archive == tmp_path / "init_states/group/task.pruned_init"
    np.testing.assert_array_equal(simulator.state, simulator.states[2])
    assert env.instruction == "Lift the block"
    assert simulator.options["camera_depths"]
    assert simulator.options["camera_heights"] == simulator.options["camera_widths"] == 256
    assert len(simulator.actions) == 10 and obs.step == 0
    assert obs.agentview_rgb[0, 0].tolist() == [13, 12, 11]
    assert obs.wrist_rgb[0, 0].tolist() == [14, 13, 12]
    assert obs.agentview_depth_m[0, 0] == 0.5
    np.testing.assert_array_equal(obs.camera_matrix, 3 * np.eye(4))
    env.close()


def test_bddl_success_mid_chunk(simulator, api):
    env = LiberoEnv(bddl=simulator.bddl, init_file="task.pruned_init", init_idx=1, seed=5)
    result = run_episode(env, RemoteDualSystemPolicy(api.url, api.token), max_steps=8)
    assert result["success"] is True and result["steps"] == 3
    assert result["policy_calls"] == 1 and simulator.closed
    assert result["init_idx"] == 1 and result["seed"] == 5
    np.testing.assert_allclose(simulator.actions[10:], np.full((3, 7), 0.1))
    with pytest.raises(ValueError, match="index"):
        LiberoEnv(bddl=simulator.bddl, init_file="task.pruned_init", init_idx=4)


def cli(tmp_path, script, *options):
    return subprocess.run(
        [sys.executable, str(ROOT / "examples" / script), "--mock", "--dry-run-sim", *options],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )


def test_cli(tmp_path):
    result = cli(tmp_path, "run_demo.py", "--video-out", "run.gif", "--json-out", "run.json")
    assert result.returncode == 0, result.stderr
    row = json.loads((tmp_path / "run.json").read_text())
    assert row["steps"] == 20 and row["policy_calls"] == 4
    assert row["synthetic"] and row["success"] is None
    with Image.open(tmp_path / row["video"]) as im:
        assert im.n_frames == 20


def test_batch_reports_and_resume(tmp_path):
    options = ("run_eval_subset.py", "--seeds", "0", "9", "--max-steps", "7",
               "--no-video", "--out-dir", "subset")
    first = cli(tmp_path, *options)
    assert first.returncode == 0, first.stderr
    path = tmp_path / "subset" / "report.json"
    data = json.loads(path.read_text())
    assert [r["seed"] for r in data["episodes"]] == [0, 9]
    assert data["summary"]["success_rate_pct"] is None and data["summary"]["avg_steps"] == 7
    assert "Unscored" in path.with_suffix(".md").read_text()
    data["episodes"].pop()
    path.write_text(json.dumps(data))
    second = cli(tmp_path, *options, "--resume")
    assert second.returncode == 0 and "[2/2]" in second.stdout and "[1/2]" not in second.stdout
    resumed = json.loads(path.read_text())
    assert len(resumed["episodes"]) == 2 and resumed["episodes"][0] == data["episodes"][0]
    changed = cli(tmp_path, *options, "--resume", "--run-id", "different")
    assert changed.returncode != 0 and "configuration" in changed.stderr


def test_streaming_video_writer(tmp_path, monkeypatch):
    frames = []
    state = SimpleNamespace(closed=False)

    def writer(path, **kwargs):
        assert path.endswith("demo.mp4")
        assert kwargs["fps"] == 20 and kwargs["codec"] == "libx264"
        return SimpleNamespace(
            append_data=lambda frame: frames.append(frame.shape),
            close=lambda: setattr(state, "closed", True),
        )

    v2 = SimpleNamespace(get_writer=writer)
    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace(v2=v2))
    monkeypatch.setitem(sys.modules, "imageio.v2", v2)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", SimpleNamespace(get_ffmpeg_exe=lambda: sys.executable))
    result = run_episode(SyntheticEnv(), LocalMockPolicy(), max_steps=3, video_out=tmp_path / "demo.mp4")
    assert result["video"] == "demo.mp4" and state.closed
    assert frames == [(608, 800, 3)] * 3


def test_scored_batch(tmp_path, simulator, monkeypatch):
    import runpy

    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    other = tmp_path / "other.bddl"
    other.touch()
    monkeypatch.setattr(sys, "argv", [
        "run_eval_subset.py", "--mock", "--no-video", "--max-steps", "6",
        "--bddl", str(simulator.bddl), str(other), "--seeds", "0", "1",
        "--out-dir", str(tmp_path),
    ])
    runpy.run_path(str(ROOT / "examples/run_eval_subset.py"), run_name="__main__")
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["summary"]["success_rate_pct"] == 100
    assert report["summary"]["successes"] == report["summary"]["scored"] == 4
    assert report["summary"]["avg_steps"] == 3 and report["summary"]["avg_s2_calls"] == 1
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert markdown.startswith("# COM (Count on Me) · Evaluation subset")
    assert "100.00%" in markdown
    assert str(tmp_path) not in json.dumps(report)
