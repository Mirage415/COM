<p align="center">
  <img src="assets/hero_banner.svg" width="100%" alt="COM (Count on Me) — Dual-System VLA · Deliberative Visual Reasoning × Lightweight 3D Visuomotor Control">
</p>
<p align="center">
  <a href="#philosophy"><img alt="COM · Count on Me" src="https://img.shields.io/badge/COM-Count%20on%20Me-54e3c5?labelColor=18243b"></a>
  <a href="http://10.209.90.26:18090/"><img alt="Watch Overview Video" src="https://img.shields.io/badge/Overview%20Video-Watch%20(Intranet)-10b981?logo=youtube&logoColor=white&labelColor=18243b"></a>
  <a href="http://10.209.90.26:18090/Proposal.pdf"><img alt="Read Proposal PDF" src="https://img.shields.io/badge/Proposal-PDF%20(Intranet)-3b82f6?labelColor=18243b"></a>
  <a href="#verified-benchmark-highlights"><img alt="LIBERO-PRO 61.33% #2" src="https://img.shields.io/badge/LIBERO--PRO-61.33%25%20%232-10b981?labelColor=18243b"></a>
  <a href="#philosophy"><img alt="System 1 15.4M" src="https://img.shields.io/badge/System%201-15.4M-0891b2?labelColor=18243b"></a>
  <a href="#system-1--compact-6-dof-control"><img alt="6-DoF SO(3)" src="https://img.shields.io/badge/6--DoF-SO%283%29-8b5cf6?labelColor=18243b"></a>
  <a href="#quickstart"><img alt="Python 3.8+" src="https://img.shields.io/badge/Python-3.8%2B-3574c4?labelColor=18243b"></a>
  <a href="#tests"><img alt="just test" src="https://img.shields.io/badge/just-test-0d9488?labelColor=18243b"></a>
  <a href="#connect-to-the-service"><img alt="Intranet API v1.0" src="https://img.shields.io/badge/Intranet%20API-v1.0-f59e0b?labelColor=18243b"></a>
</p>
<p align="center">
  <strong>Evaluate COM in local MuJoCo. Watch both cameras and score each episode on your machine.</strong>
</p>
<p align="center">
  <a href="#overview-video--proposal">Video &amp; Proposal</a> ·
  <a href="#live-libero-pro-ood-rollouts">Live Demos</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#verified-benchmark-highlights">Results</a> ·
  <a href="#real-mujoco-rollouts">Rollouts</a> ·
  <a href="#batch-evaluation">Batch evaluation</a> ·
  <a href="#custom-policies">Custom policies</a>
</p>

## Overview Video & Proposal

<p align="center">
  <a href="http://10.209.90.26:18090/">
    <img src="assets/video_poster.jpg" width="760" alt="COM (Count on Me) — Watch the 3:00 Overview &amp; System Demo Video on the Intranet Page">
  </a>
  <br>
  <strong><a href="http://10.209.90.26:18090/">▶ Watch Full Overview &amp; System Demo Video (03:00 · Intranet Page)</a></strong>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <strong><a href="http://10.209.90.26:18090/Proposal.pdf">📄 Read Project Proposal PDF (9 Pages · Intranet)</a></strong>
  <br>
  <sub>Intranet showcase page: <code>http://10.209.90.26:18090/</code> · Direct PDF: <code>http://10.209.90.26:18090/Proposal.pdf</code></sub>
</p>

## Live LIBERO-PRO OOD Rollouts

Both rollouts below were executed live in **MuJoCo** through this public SDK connected to the protected **COM** evaluation API. **Emerald** marks fast System 1 control; **amber** marks System 2 deliberative visual replanning.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_spatial_swap.gif" width="100%" alt="COM live MuJoCo rollout on LIBERO-Spatial Swap: pick the black bowl from table center and place it on the plate — SUCCESS in 109 steps with 4 System 2 calls">
      <br>
      <strong>LIBERO-Spatial · Swap</strong><br>
      <sub><em>"pick the akita black bowl from table center and place it on the plate"</em><br><strong>SUCCESS</strong> · 109 steps · 4 System 2 calls</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_goal_task.gif" width="100%" alt="COM live MuJoCo rollout on LIBERO-Goal Task: put the wine bottle on the plate — SUCCESS in 142 steps with 5 System 2 calls">
      <br>
      <strong>LIBERO-Goal · Task</strong><br>
      <sub><em>"put the wine bottle on the plate"</em><br><strong>SUCCESS</strong> · 142 steps · 5 System 2 calls</sub>
    </td>
  </tr>
</table>

## Quickstart

From the repository root, run these commands with [Just](https://github.com/casey/just) and [uv](https://github.com/astral-sh/uv). The self-contained offline demo runs directly on CPU right out of the box.

```bash
just test   # Run the offline SDK and protocol tests
just demo   # Record artifacts/demo.gif and artifacts/demo.json
```

> [!TIP]
> Run `just` to list the recipes. The first run may download Python packages. For a fully offline run, install the dependencies first in an active virtual environment. The SDK uses Python 3.8+, NumPy, Pillow and Requests.

<details>
<summary><strong>Plain Python setup and commands</strong></summary>

In a virtual environment, install the SDK with pytest and run the same checks.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python examples/run_demo.py --mock --dry-run-sim \
  --video-out artifacts/demo.gif --json-out artifacts/demo.json
```

For MP4 support, run `just install` or `python -m pip install -e '.[video]'`. The Python CLI defaults to `artifacts/demo.mp4` and falls back to GIF if the video dependencies are unavailable. The `just demo` recipe always requests a GIF.

</details>

## Philosophy

General-purpose robotic manipulation demands both **open-world semantic reasoning** and **fast, dependable 3D physical control**. Monolithic policies couple both into a single slow loop and struggle when objects, spatial layouts, or task goals shift out of distribution.

**COM (Count on Me)** resolves this tension by decoupling intelligence across two complementary timescales—so the robot thinks at the pace of semantics and acts at the pace of physics:

- **System 2 · Deliberative Reasoning** interprets open-ended instructions and unfamiliar scenes through general-purpose visual reasoning, reassessing the plan whenever the environment evolves.
- **System 1 · Dependable 3D Control** is a compact **15.4M-parameter** visual-geometric policy that translates high-level intent into smooth, real-time, full **6-DoF SO(3)** execution you can count on.
- **Asynchronous Closed-Loop Monitoring** continuously coordinates System 2 and System 1 on live observations, enabling rapid adaptation and strong out-of-distribution generalization across novel objects, layouts, and goals.

## Architecture

![COM architecture linking local MuJoCo, the SDK, HUD and scorer through the authenticated API to System 2, the asynchronous monitor and System 1](assets/architecture.svg)

*The protected service supplies actions. Your simulator executes them, evaluates success and records the replay locally.*

The SDK opens one session per episode. Each request carries the current step, upright agent and wrist RGB, optional metric agent depth, a camera matrix, tool pose and gripper positions. Each control has six motion components plus a gripper command. The client executes controls in order, stops at task success or the step limit, then closes the session.

<details>
<summary>Mermaid architecture</summary>

```mermaid
flowchart LR
    subgraph Local["Judge's machine"]
        E["LIBERO / LIBERO-PRO<br/>MuJoCo"] -->|Sensors| C["Python SDK"]
        C -->|Controls| E
        C --> V["Dual-view HUD"]
        E -->|Task success| R["JSON + Markdown"]
        C -->|Timing and calls| R
    end
    subgraph Protected["Protected intranet"]
        A["Evaluation API"]
        M["Asynchronous monitor"]
        S2["System 2<br/>Visual reasoning"]
        S1["System 1<br/>3D control"]
        A --> M
        M <--> S2
        M <--> S1
        S1 --> A
    end
    C -->|Instruction and observations| A
    A -->|Actions and HUD status| C
```

</details>

<details>
<summary>Plain-text architecture</summary>

```text
LOCAL                                              PROTECTED INTRANET
                                                   |
MuJoCo -- sensors --> SDK -- instruction + obs ---> | Evaluation API
       <-- controls --    <-- actions + status --- |       |
   |                   |                           | Asynchronous monitor
   |                   +--> Dual-view HUD          |    |             |
   +--> Task result    +--> Timing and calls       | System 2      System 1
            |                    |                 | Reasoning     Control
            +--- JSON + Markdown-+                 |
```
</details>

## Verified benchmark highlights

### LIBERO-PRO · out-of-distribution manipulation

**COM (Count on Me)** achieved **368 successes in 600 episodes (61.33%)**, placing **#2** in the team's recorded public leaderboard comparison, **17.5 percentage points** above RATs.

![COM on LIBERO-PRO, with selected leaderboard results and success rates by suite on a 0–100% scale](assets/benchmark_liberopro.svg)

*Each suite covers Swap and Task perturbations. The interval on the π0.5 bar shows the reported approximate range.*

<details>
<summary>Benchmark tables and evaluation scope</summary>

The team's official run covers **3 suites × 2 perturbations (Swap and Task) × 10 tasks × 10 official seeds**. Each suite contributes 200 episodes.

| Suite | Successes | Success rate |
| :--- | ---: | ---: |
| Object | 153 / 200 | 76.5% |
| Spatial | 122 / 200 | 61.0% |
| Goal | 93 / 200 | 46.5% |
| **Overall** | **368 / 600** | **61.33%** |

| Reported comparison | Success rate |
| :--- | ---: |
| **COM (Count on Me)** | **61.33%** |
| RATs | 43.8% |
| π0.5 | ~15–20% |
| OpenVLA / π0 | ~0% |

The [LIBERO-PRO project](https://github.com/Zxy-MLlab/LIBERO-PRO) describes the benchmark. Local subset results depend on the tasks, initial states, seeds and step budget you select.

</details>

### System 1 · Compact 6-DoF Control

![COM System 1 v3.1 compact 15.4M 6-DoF visuomotor control and 30-step closed-loop tracking accuracy](assets/s1_precision.svg)

*System 1 v3.1 pairs a compact 15.4M visuomotor backbone with centimeter-scale 6-DoF precision in a 30-step closed-loop physical tracking evaluation.*

<details>
<summary>Control metrics in numbers</summary>

| Measure | Result |
| :--- | ---: |
| System 1 parameter footprint | **~15.4M** |
| Median 3D position error | **12.8 mm** |
| Median 3D rotation error | **2.01°** |

</details>

## Connect to the service

| Policy | Environment | What the run checks |
| :--- | :--- | :--- |
| `--mock` | `--dry-run-sim` | Offline installation, telemetry and rendering |
| Remote | `--dry-run-sim` | Service connection and observation exchange |
| `--mock` | Local MuJoCo | Simulator setup and recording with dummy actions |
| Remote | Local MuJoCo | Actual task execution and local success checks |

Request the endpoint and session token from the organizers. On the authorized network, replace the placeholder below, check service readiness with the open health probe, and load your session token cleanly:

```bash
export DUAL_VLA_API_URL='http://<intranet-api-host>:18888'
just health
read -rsp 'Evaluation token: ' DUAL_VLA_TOKEN
echo
export DUAL_VLA_TOKEN
just eval-dry   # 15 synthetic steps against the remote service
```

To override the endpoint or budget, run `just health "$DUAL_VLA_API_URL"` or `just eval-dry "$DUAL_VLA_API_URL" 5`. Both recipes default to the local loopback service on port 18888 when the URL is unset.

<details>
<summary>Plain Python connection checks</summary>

```bash
python examples/run_demo.py --check-health
python examples/run_demo.py --dry-run-sim --max-steps 5
```

</details>

> [!IMPORTANT]
> The CLI accepts `--api-url` and `--token`. Prefer the environment for credentials. Use the organizer-provided secure connection. Plain HTTP does not encrypt the bearer token or images.

| Protocol 1.0 endpoint | Purpose |
| :--- | :--- |
| `GET /v1/health` | Verify service identity and protocol version |
| `POST /v1/session/reset` | Send instruction, step budget and metadata, receive session ID, horizon and lifetime |
| `POST /v1/session/act` | Send one observation, receive an action chunk and cumulative HUD status |
| `POST /v1/session/close` | Release the session |

Session requests use bearer authentication and JSON. The default timeout is 90 seconds with up to two retries for transient responses. A timed-out read after a session POST surfaces an error because the server may already have acted.

## Real MuJoCo rollouts

Use a dedicated simulator environment with either [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) or [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO). Both provide the `libero` import. Follow the selected project's installation and asset instructions, including its compatible MuJoCo, robosuite and PyTorch versions. For PRO, download the official [BDDL and initial-state assets](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro). Install this SDK into that same environment with `just install` or `python -m pip install -e '.[video]'`.

On a headless EGL-capable machine, set `MUJOCO_GL=egl` before launch. First try a short run with `--mock` to verify rendering without a service session.

### Standard suite

```bash
just eval-libero libero_spatial 0 3 300
```

The arguments are suite, task ID, seed and maximum steps. Run `just eval-libero` to use the values above. For custom output paths, use the Python CLI.

```bash
python examples/run_demo.py \
  --suite libero_spatial --task-id 0 --seed 3 --max-steps 300 \
  --video-out artifacts/spatial.mp4 --json-out artifacts/spatial.json
```

### Explicit LIBERO-PRO task

Replace the example paths with a matching task and initial-state archive. The last two arguments are seed and maximum steps.

```bash
just eval-pro assets/swap/task.bddl assets/swap/task.pruned_init 3 300
```

> [!IMPORTANT]
> Use only trusted archives. Loading legacy `.pruned_init` files can execute serialized Python code.

For an exact initial-state index and custom paths, use the Python CLI.

```bash
python examples/run_demo.py \
  --bddl assets/swap/task.bddl --init-file assets/swap/task.pruned_init \
  --init-idx 3 --seed 3 --max-steps 300 \
  --video-out artifacts/swap.mp4 --json-out artifacts/swap.json
```

- The instruction comes from the environment's BDDL task. The [upstream wrapper](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/envs/env_wrapper.py) exposes this instruction and the success check.
- `--seed` seeds the simulator. A suite uses its bundled initial states. An explicit BDDL without `--init-file` uses seeded simulator reset. With an archive, the default index is the seed modulo the number of states. Use `--init-idx` for an exact zero-based state. Record both numbers when comparing runs.
- Ten settling actions precede step zero. The default budget is 300 controls for MuJoCo or 20 for the synthetic scene. The HUD updates after each executed action. Latency and mode describe the latest policy call. The S2 count is cumulative.
- Add `--live` for a preview on a desktop with Tk. Headless runs save the same dual-view frames. MP4 streams to disk at 20 fps. Pillow buffers GIF frames in memory, so MP4 is preferable for longer runs.
- The CLI prints the actual replay path, including any fallback to GIF. The JSON records its filename, outcome, executed steps, call counts, mean latency and elapsed wall time. Use `--help` on either script for all options.

## Batch evaluation

Pass BDDL files and optional matching initial-state files in the same order. Each task runs once for each seed.

```bash
python examples/run_eval_subset.py \
  --bddl assets/swap/task.bddl assets/task/task.bddl \
  --init-file assets/swap/task.pruned_init assets/task/task.pruned_init \
  --seeds 0 1 2 3 4 5 6 7 8 9 --max-steps 300 \
  --run-id round-1 --out-dir artifacts/round-1 --resume
```

Open `report.md` for success rate, average steps, average S2 calls, cumulative episode wall time and replay links. `report.json` contains the configuration, input file digests, summary and individual outcomes. Both update after every completed episode. Use `--no-video` for metrics only.

An interrupted run stops at the failing episode. Repeat the command with `--resume` to skip completed episodes. Keep inputs and their order fixed. Use a new directory and `--run-id` when changing service revisions. The report omits the endpoint and token.

## Custom policies

Implement [BasePolicy](dual_vla/client.py) to use the same sensors, scoring and recorder with your own controller. This minimal example returns a stationary control. Replace its `act` method with your policy.

```python
import numpy as np

from dual_vla import ActionChunk, BasePolicy, HudStatus, RobotObservation
from dual_vla.libero_env import LiberoEnv
from dual_vla.rollout import run_episode


class StationaryPolicy(BasePolicy):
    def reset(self, instruction: str, max_steps: int, metadata: dict) -> None:
        self.instruction = instruction

    def act(self, obs: RobotObservation) -> ActionChunk:
        hud = HudStatus("S1_AUTO", 0, "Stationary baseline", 0.0)
        return ActionChunk(np.zeros((1, 7)), hud)

    def close(self) -> None:
        pass


result = run_episode(
    LiberoEnv(suite="libero_object", task_id=0, seed=3),
    StationaryPolicy(),
    max_steps=50,
    video_out="artifacts/baseline.mp4",
)
print(result)
```

Each action row contains three translation controls, three rotation controls and one gripper control in simulator order. The runner forwards them unchanged. It closes the policy and environment even on errors. See [protocol.py](dual_vla/protocol.py) for the SDK types.

## Tests

Run `just test` or invoke uv directly.

```bash
uv run --with numpy --with pillow --with requests --with pytest pytest -q
```

The suite runs offline with an in-process HTTP server and simulator fixtures. No credentials, display or MuJoCo installation are needed.

Run `just clean` to remove generated replays and reports under `artifacts/` and clear local Python caches. Save any results you want to keep first.

## Access and license

This public COM demo contains the client, local evaluation harness and documentation. Service access is limited to authorized participants. Use only observations and instructions approved for transmission. Keep credentials and private recordings out of version control.

No open-source license is granted by this repository. Contact the authors for reuse and redistribution permissions. Third-party software and benchmark assets retain their respective licenses.
