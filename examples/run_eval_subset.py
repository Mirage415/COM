"""Evaluate the Cartesian product of local BDDL tasks and seeds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean

from _common import make_env, make_policy, parser, save, validate
from dual_vla.rollout import run_episode


def asset(path: Path | None) -> dict | None:
    if path is None:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"name": path.name, "sha256": digest.hexdigest()}


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["success"] is not None]
    wins = sum(r["success"] for r in scored)
    return {
        "completed": len(rows),
        "scored": len(scored),
        "successes": wins,
        "success_rate_pct": round(100 * wins / len(scored), 2) if scored else None,
        "avg_steps": round(mean(r["steps"] for r in rows), 2),
        "avg_s2_calls": round(mean(r["s2_calls"] for r in rows), 2),
        "wall_time_s": round(sum(r["wall_time_s"] for r in rows), 3),
    }


def report(directory: Path, config: dict, rows: list[dict]) -> None:
    stats = summarize(rows)
    save(directory / "report.json", {"config": config, "summary": stats, "episodes": rows})
    rate = f"{stats['success_rate_pct']:.2f}%" if stats["scored"] else "Unscored"
    lines = [
        "# COM (Count on Me) · Evaluation subset", "",
        f"**{config['policy']}** · {stats['completed']} / {len(config['tasks']) * len(config['seeds'])} episodes",
        "",
        "| Success Rate | Avg Steps | Avg S2 Calls | Wall Time |",
        "| ---: | ---: | ---: | ---: |",
        f"| {rate} | {stats['avg_steps']:.2f} | {stats['avg_s2_calls']:.2f} | {stats['wall_time_s']:.2f} s |",
        "",
        "| Task | Seed | Initial state | Result | Steps | S2 calls | Wall time | Replay |",
        "| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        outcome = {None: "Unscored", True: "Success", False: "Miss"}[r["success"]]
        video = f"[Watch]({r['video']})" if r["video"] else "—"
        task = r["task"].replace("|", "&#124;").replace("\n", " ").replace("`", "")
        index = "—" if r["init_idx"] is None else r["init_idx"]
        lines.append(
            f"| `{task}` | {r['seed']} | {index} | {outcome} | {r['steps']} | "
            f"{r['s2_calls']} | {r['wall_time_s']:.2f} s | {video} |"
        )
    save(directory / "report.md", "\n".join(lines) + "\n")
    print(f"Success Rate {rate}   Avg Steps {stats['avg_steps']}   "
          f"Avg S2 Calls {stats['avg_s2_calls']}   Wall Time {stats['wall_time_s']} s", flush=True)


def main() -> None:
    cli = parser(__doc__)
    cli.add_argument("--bddl", type=Path, nargs="+", action="extend", default=[])
    cli.add_argument("--init-file", type=Path, nargs="+", action="extend", default=[])
    cli.add_argument("--seeds", nargs="+", type=int, default=[0])
    cli.add_argument("--out-dir", type=Path, default=Path("artifacts/subset"))
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--no-video", action="store_true")
    cli.add_argument("--run-id", default="default", help="Label for the service revision or experiment")
    args = cli.parse_args()
    validate(cli, args, args.seeds)
    if not args.dry_run_sim and not args.bddl:
        cli.error("Supply one or more --bddl files")
    if args.init_file and len(args.init_file) != len(args.bddl):
        cli.error("Pass one --init-file per BDDL in the same order")
    if args.init_idx is not None and not args.init_file:
        cli.error("--init-idx requires initial states")
    if args.no_video and args.live:
        cli.error("--live requires video recording")
    if len(set(args.seeds)) != len(args.seeds):
        cli.error("Duplicate seeds would distort the score")
    tasks = list(zip(args.bddl, args.init_file or [None] * len(args.bddl))) or [(None, None)]
    config = {
        "run_id": args.run_id, "policy": "Mock" if args.mock else "Remote",
        "synthetic": args.dry_run_sim, "max_steps": args.max_steps, "seeds": args.seeds,
        "init_idx": args.init_idx, "video": not args.no_video,
        "tasks": [{"bddl": asset(bddl), "init_file": asset(init)} for bddl, init in tasks],
    }
    output = args.out_dir / "report.json"
    rows = []
    if output.exists():
        if not args.resume:
            cli.error("Report exists. Choose a fresh directory or use --resume")
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous["config"] != config:
            cli.error("Resume configuration or task contents changed. Choose a fresh directory")
        rows = previous["episodes"]
    done = {row["id"] for row in rows}
    total = len(tasks) * len(args.seeds)
    for i, (bddl, init) in enumerate(tasks):
        name = bddl.name if bddl else "Synthetic"
        for seed in args.seeds:
            key = f"task-{i:03d}-seed-{seed}"
            if key in done:
                continue
            print(f"[{len(rows) + 1}/{total}] {name} · seed {seed}", flush=True)
            policy = make_policy(args)
            env = make_env(args, seed, bddl, init)
            row = run_episode(
                env, policy, max_steps=args.max_steps, live=args.live,
                video_out=None if args.no_video else args.out_dir / f"{key}.mp4",
            )
            rows.append({"id": key, "task": name, **row})
            report(args.out_dir, config, rows)
    if len(done) == total:
        print("All episodes already completed.")
        report(args.out_dir, config, rows)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        raise SystemExit(f"Evaluation failed — {exc}") from None
