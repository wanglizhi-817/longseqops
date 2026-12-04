from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import analyze_replays
from .io import read_csv, write_json
from .optimizer import optimize_policy
from .report import write_html
from .schema import validate_replays
from .tmall import import_tmall_replays


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="longseqops", description="Long-sequence marginal value and cost control")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="validate a frozen replay export")
    validate.add_argument("replays")
    validate.add_argument("--reference", default="full")
    validate.add_argument("--noop", default="noop")
    analyze = sub.add_parser("analyze", help="build value, cost, confidence and cohort frontiers")
    analyze.add_argument("replays")
    analyze.add_argument("--out-dir", required=True)
    analyze.add_argument("--reference", default="full")
    analyze.add_argument("--noop", default="noop")
    analyze.add_argument("--bootstrap", type=int, default=1000)
    optimize = sub.add_parser("optimize", help="choose one policy per cohort under a GPU budget")
    optimize.add_argument("analysis")
    optimize.add_argument("--gpu-ms-budget", type=float, required=True)
    optimize.add_argument("--max-cohort-loss-increase", type=float, default=0.01)
    optimize.add_argument("--out", required=True)
    tmall = sub.add_parser("tmall-import", help="join official Tmall labels with profiled history-policy predictions")
    tmall.add_argument("train", help="official train_format1.csv")
    tmall.add_argument("predictions", help="model-platform frozen-policy predictions and measured profiles")
    tmall.add_argument("--registry", help="declared history-policy registry JSON")
    tmall.add_argument("--reference", default="full")
    tmall.add_argument("--noop", default="noop")
    tmall.add_argument("--out", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        rows, columns = read_csv(args.replays)
        result = validate_replays(rows, columns, args.reference, args.noop)
    elif args.command == "analyze":
        rows, columns = read_csv(args.replays)
        result = analyze_replays(rows, columns, reference=args.reference, noop=args.noop, bootstrap_iterations=args.bootstrap)
        root = Path(args.out_dir)
        write_json(root / "analysis.json", result)
        write_html(root / "report.html", result)
    elif args.command == "optimize":
        analysis = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
        result = optimize_policy(analysis, args.gpu_ms_budget, max_cohort_loss_increase=args.max_cohort_loss_increase)
        write_json(args.out, result)
    else:
        result = import_tmall_replays(
            args.train, args.predictions, args.out, registry_path=args.registry,
            reference=args.reference, noop=args.noop,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("valid", True) and result.get("feasible", True) else 2
