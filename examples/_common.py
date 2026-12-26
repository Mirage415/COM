"""CLI utilities shared by the two checkout scripts."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

# Support direct execution from an unpacked source archive.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dual_vla import LocalMockPolicy, RemoteDualSystemPolicy
from dual_vla.libero_env import LiberoEnv, SyntheticEnv


def parser(description: str) -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=description, allow_abbrev=False)
    cli.add_argument("--api-url", default=os.getenv("DUAL_VLA_API_URL"))
    cli.add_argument("--token", default=os.getenv("DUAL_VLA_TOKEN"))
    cli.add_argument("--mock", action="store_true", help="Use the offline test policy")
    cli.add_argument("--dry-run-sim", action="store_true", help="Use synthetic frames, unscored")
    cli.add_argument("--live", action="store_true", help="Show a Tk window while recording")
    cli.add_argument("--max-steps", type=int, help="Default 300, or 20 for synthetic runs")
    cli.add_argument("--init-idx", type=int, help="Override the seed-based initial-state index")
    return cli


def validate(cli, args, seeds) -> None:
    if args.max_steps is None:
        args.max_steps = 20 if args.dry_run_sim else 300
    if args.max_steps < 1 or any(not 0 <= seed < 2**32 for seed in seeds):
        cli.error("Use positive --max-steps and unsigned 32-bit seeds")
    if not args.mock and (not args.api_url or not args.token):
        cli.error("Set DUAL_VLA_API_URL and DUAL_VLA_TOKEN or pass --mock")
    if args.dry_run_sim and (args.bddl or args.init_file or args.init_idx is not None):
        cli.error("Synthetic runs cannot use task or initial-state files")
    if args.init_idx is not None and args.init_idx < 0:
        cli.error("--init-idx must be nonnegative")


def make_policy(args):
    return LocalMockPolicy() if args.mock else RemoteDualSystemPolicy(args.api_url, args.token)


def make_env(args, seed, bddl=None, init_file=None):
    if args.dry_run_sim:
        return SyntheticEnv(seed)
    return LiberoEnv(
        seed=seed, bddl=bddl, init_file=init_file, init_idx=args.init_idx,
        suite=getattr(args, "suite", None), task_id=getattr(args, "task_id", None),
    )


def save(path: Path, data: dict | str) -> None:
    """Replace completed reports atomically so interrupted runs remain resumable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = data if isinstance(data, str) else json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)
