# Dual-System VLA

**368 / 600 successful episodes · 61.33% on LIBERO-PRO · #2 at the reported leaderboard snapshot**

Run a manipulation task in local MuJoCo, watch both cameras and inspect the score after each episode. The protected intranet service supplies actions. The local simulator determines success.

[Quickstart](#quickstart) · [Architecture](#architecture) · [Benchmark](#verified-benchmark-highlights) · [Rollouts](#real-mujoco-rollouts) · [Batch evaluation](#batch-evaluation) · [Custom policies](#custom-policies)

## Philosophy

A robot needs time to reason about an unfamiliar scene and fast feedback to move through it. We separate these responsibilities so the pace of visual reasoning does not dictate the pace of physical control.

- **System 2** uses general-purpose visual reasoning to interpret the instruction and the scene. It can reassess the task as the scene changes.
- **System 1** is a lightweight, task-agnostic 3D visuomotor controller with approximately **15.4M parameters**. It provides full 6-DoF control, including SO(3) rotation, with zero task-text conditioning and zero hardcoded gripper overrides.
- **An asynchronous closed-loop monitor** coordinates the two systems. Fresh observations let the system revisit a decision during execution, especially when objects, spatial relations or goals differ from familiar arrangements.

## Architecture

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

The SDK opens one session per episode. Each request carries the current step, upright agent and wrist RGB, optional metric agent depth, a camera matrix, tool pose and gripper positions. The client executes returned controls in order, stopping immediately at task success or the step limit. It then closes the session. Video encoding and scoring stay local.

## Verified benchmark highlights

### LIBERO-PRO · out-of-distribution manipulation

The team's official run covers **3 suites × 2 perturbations (Swap and Task) × 10 tasks × 10 official seeds**. Each suite contributes 200 episodes.

| Suite | Successes | Success rate |
| :--- | ---: | ---: |
| Object | 153 / 200 | 76.5% |
| Spatial | 122 / 200 | 61.0% |
| Goal | 93 / 200 | 46.5% |
| **Overall** | **368 / 600** | **61.33%** |

| Reported comparison | Success rate |
| :--- | ---: |
| **Dual-System VLA** | **61.33%** |
| RATs | 43.8% |
| π0.5 | ~15–20% |
| OpenVLA / π0 | ~0% |

The margin over RATs is **+17.5 percentage points**. The rank and baseline figures reflect the team's recorded public leaderboard comparison. The [LIBERO-PRO project](https://github.com/Zxy-MLlab/LIBERO-PRO) describes the benchmark. A local subset only measures the tasks, initial states, seeds and step budget selected for that run.

### System 1 v3.1 · physical tracking

A separate **30-step closed-loop** tracking evaluation measured the next-generation controller.

| Measure | Result |
| :--- | ---: |
| Gripper compliance with zero hardcoded overrides | **100%** |
| Median 3D position error | **12.8 mm** |
| Median 3D rotation error | **2.01°** |

## Quickstart

From the repository root, use Python 3.8+ in a virtual environment. The offline check needs only NumPy, Pillow and Requests.

```bash
python -m pip install -e .
python examples/run_demo.py --mock --dry-run-sim
```

Open `artifacts/demo.gif` and `artifacts/demo.json`. With the optional video dependencies installed, the default replay is `artifacts/demo.mp4`. Request a GIF explicitly with `--video-out artifacts/demo.gif`.

```bash
python -m pip install -e '.[video]'
```

| Policy | Environment | What the run checks |
| :--- | :--- | :--- |
| `--mock` | `--dry-run-sim` | Offline installation, telemetry and rendering |
| Remote | `--dry-run-sim` | Service connection and observation exchange |
| `--mock` | Local MuJoCo | Simulator setup and recording with dummy actions |
| Remote | Local MuJoCo | Actual task execution and local success checks |

Synthetic runs use a moving test scene, ignore actions and record `success: null`. They never count toward success rate. Mock runs are labeled in the HUD and reports.

### Connect to the service

Request the endpoint and session token from the organizers. On the authorized network, replace the placeholder below. The health probe needs no token. This Bash example reads the token without echoing it or putting it in shell history.

```bash
export DUAL_VLA_API_URL='http://<intranet-api-host>:18888'
python examples/run_demo.py --check-health
read -rsp 'Evaluation token: ' DUAL_VLA_TOKEN
echo
export DUAL_VLA_TOKEN
python examples/run_demo.py --dry-run-sim --max-steps 5
```

The CLI also accepts `--api-url` and `--token`. Prefer the environment for credentials. Use the organizer-provided secure connection. Plain HTTP does not encrypt the bearer token or images.

| Protocol 1.0 endpoint | Purpose |
| :--- | :--- |
| `GET /v1/health` | Verify service identity and protocol version |
| `POST /v1/session/reset` | Send instruction, step budget and metadata, receive session ID, horizon and lifetime |
| `POST /v1/session/act` | Send one observation, receive an action chunk and cumulative HUD status |
| `POST /v1/session/close` | Release the session |

Session requests use bearer authentication and JSON. The default timeout is 90 seconds with up to two retries for transient responses. A timed-out read after a session POST surfaces an error because the server may already have acted.

## Real MuJoCo rollouts

Use a dedicated simulator environment with either [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) or [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO). Both provide the `libero` import. Follow the selected project's installation and asset instructions, including its compatible MuJoCo, robosuite and PyTorch versions. For PRO, download the official [BDDL and initial-state assets](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro). Install this SDK into that same environment with `python -m pip install -e '.[video]'`.

On a headless EGL-capable machine, set `MUJOCO_GL=egl` before launch. First try a short run with `--mock` to verify rendering without a service session.

### Standard suite

```bash
python examples/run_demo.py \
  --suite libero_spatial --task-id 0 --seed 3 --max-steps 300 \
  --video-out artifacts/spatial.mp4 --json-out artifacts/spatial.json
```

### Explicit LIBERO-PRO task

Replace the example paths with a matching task and initial-state archive. **Use only trusted archives.** Loading legacy `.pruned_init` files can execute serialized Python code.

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

```bash
uv run --with numpy --with pillow --with requests --with pytest pytest -q
```

The suite runs offline with an in-process HTTP server and simulator fixtures. No credentials, display or MuJoCo installation are needed.

## Access and license

This public demo contains the client, local evaluation harness and documentation. Service access is limited to authorized participants. Use only observations and instructions approved for transmission. Keep credentials and private recordings out of version control.

No open-source license is granted by this repository. Contact the authors for reuse and redistribution permissions. Third-party software and benchmark assets retain their respective licenses.
