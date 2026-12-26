set lazy

api_url_env := env("DUAL_VLA_API_URL", "")
endpoint := if api_url_env == "" { "http://127.0.0.1:18888" } else { api_url_env }
uv := "uv run --with numpy --with pillow --with requests"
active := env("VIRTUAL_ENV", env("CONDA_PREFIX", ""))
has_uv := `command -v uv || true`
ready := if active == "" { "" } else { `python3 -c 'import numpy, PIL, requests; print("yes")' 2>/dev/null || true` }
python := if ready == "yes" { "python3" } else if has_uv != "" { uv + " python" } else { "python3" }

# Show available commands.
default:
    @just --list

# Run the offline SDK and protocol tests.
test:
    @if [ -n {{ quote(active) }} ] && python3 -c 'import pytest' 2>/dev/null; then \
        python3 -m pytest -q; \
    elif command -v uv >/dev/null; then \
        {{ uv }} --with pytest pytest -q; \
    else \
        python3 -m pytest -q; \
    fi

# Record an offline dual-view GIF and episode JSON.
demo:
    @{{ python }} examples/run_demo.py --mock --dry-run-sim \
        --video-out artifacts/demo.gif --json-out artifacts/demo.json

# Check API availability without opening a session.
health api_url=endpoint:
    @{{ python }} examples/run_demo.py --api-url {{ quote(api_url) }} --check-health

# Exercise a remote session with synthetic observations.
eval-dry api_url=endpoint max_steps="15":
    @{{ python }} examples/run_demo.py --api-url {{ quote(api_url) }} \
        --dry-run-sim --max-steps {{ quote(max_steps) }}

# Run a suite task in the active LIBERO environment.
eval-libero suite="libero_spatial" task_id="0" seed="3" max_steps="300":
    @python3 examples/run_demo.py --suite {{ quote(suite) }} --task-id {{ quote(task_id) }} \
        --seed {{ quote(seed) }} --max-steps {{ quote(max_steps) }}

# Run a LIBERO-PRO task with its matching initial states.
eval-pro bddl init_file seed="0" max_steps="300":
    @python3 examples/run_demo.py --bddl {{ quote(bddl) }} --init-file {{ quote(init_file) }} \
        --seed {{ quote(seed) }} --max-steps {{ quote(max_steps) }}

# Install the editable SDK with MP4 support.
install:
    python3 -m pip install -e '.[video]'

# Delete local replays, reports and Python caches.
clean:
    @rm -rf artifacts .pytest_cache
    @find . -type d \( -name .git -o -name '.venv*' \) -prune -o \
        -type d -name __pycache__ -prune -exec rm -rf {} +
