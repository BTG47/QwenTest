#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qwen_benchmark.model_loader import DEFAULT_MODEL_ID, load_qwen_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test Qwen model loading.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output", default="outputs/timings/model_load_test.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print("Loading model:", args.model_id)
    loaded = load_qwen_model(
        model_id=args.model_id,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
        cache_dir=args.cache_dir,
    )

    payload = {
        "model_id": loaded.model_id,
        "processor_load_sec": loaded.processor_load_sec,
        "model_load_sec": loaded.model_load_sec,
        "device": loaded.device_summary,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print("Saved:", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
