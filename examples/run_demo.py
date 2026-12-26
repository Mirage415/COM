"""Run one episode or check evaluation service availability."""

from __future__ import annotations

import json
from pathlib import Path

from _common import make_env, make_policy, parser, save, validate
from dual_vla import RemoteDualSystemPolicy
from dual_vla.rollout import run_episode


def main() -> None:
    cli = parser(__doc__)
    cli.add_argument("--check-health", action="store_true", help="Probe the service and exit")
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--bddl", type=Path)
    source.add_argument("--suite")
    cli.add_argument("--task-id", type=int)
    cli.add_argument("--init-file", type=Path)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--video-out", type=Path, default=Path("artifacts/demo.mp4"))
    cli.add_argument("--json-out", type=Path, default=Path("artifacts/demo.json"))
    args = cli.parse_args()
    if args.check_health:
        if not args.api_url or args.mock:
            cli.error("--check-health requires an API URL and a real service")
        with RemoteDualSystemPolicy(args.api_url) as policy:
            print(json.dumps(policy.check_health(), indent=2))
        return
    validate(cli, args, [args.seed])
    if bool(args.suite) != (args.task_id is not None):
        cli.error("--suite and --task-id must be used together")
    if sum(map(bool, (args.suite, args.bddl, args.dry_run_sim))) != 1:
        cli.error("Choose --suite with --task-id, --bddl, or --dry-run-sim")
    if args.json_out.suffix.lower() != ".json":
        cli.error("--json-out must be a .json file")
    policy = make_policy(args)
    env = make_env(args, args.seed, args.bddl, args.init_file)
    result = run_episode(env, policy, max_steps=args.max_steps, video_out=args.video_out, live=args.live)
    result.update(
        suite=args.suite, task_id=args.task_id,
        bddl=args.bddl.name if args.bddl else None,
        init_file=args.init_file.name if args.init_file else None,
    )
    save(args.json_out, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved {args.video_out.with_name(result['video'])} and {args.json_out}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        raise SystemExit(f"Evaluation failed — {exc}") from None
