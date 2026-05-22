#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qwen_benchmark.evaluation import evaluate_coco_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate prediction JSON files against COCO annotations.")
    parser.add_argument("--predictions-dir", default="outputs/predictions")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", default="outputs/evaluation/evaluation_summary.json")
    parser.add_argument(
        "--iou-thresholds",
        default="0.5,0.75",
        help="Comma-separated IoU thresholds, e.g. 0.5,0.75",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    thresholds = [float(x.strip()) for x in args.iou_thresholds.split(",") if x.strip()]

    summary = evaluate_coco_predictions(
        predictions_dir=args.predictions_dir,
        annotations_path=args.annotations,
        output_path=args.output,
        iou_thresholds=thresholds,
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Saved:", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
