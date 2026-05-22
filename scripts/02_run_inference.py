#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qwen_benchmark.inference import DEFAULT_PROMPT, list_images, run_image_benchmark
from qwen_benchmark.model_loader import DEFAULT_MODEL_ID, load_qwen_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen VLM inference benchmark on image(s).")

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image", help="Path to a single image.")
    input_group.add_argument("--images-dir", help="Directory containing images.")

    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--save-visualizations", action="store_true")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--device-map", default="auto")

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.image:
        image_paths = [Path(args.image)]
    else:
        image_paths = list_images(args.images_dir)

    if not image_paths:
        print("No images found.")
        return 1

    print(f"Images to process: {len(image_paths)}")
    print("Loading model once...")
    loaded = load_qwen_model(
        model_id=args.model_id,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
        cache_dir=args.cache_dir,
    )

    print("Model loaded.")
    print(json.dumps({
        "processor_load_sec": loaded.processor_load_sec,
        "model_load_sec": loaded.model_load_sec,
        "device": loaded.device_summary,
    }, indent=2, ensure_ascii=False))

    all_results = []

    for image_path in tqdm(image_paths, desc="Running inference"):
        result = run_image_benchmark(
            model=loaded.model,
            processor=loaded.processor,
            image_path=image_path,
            model_id=loaded.model_id,
            output_dir=args.output_dir,
            prompt=args.prompt,
            runs=args.runs,
            warmup_runs=args.warmup_runs,
            max_new_tokens=args.max_new_tokens,
            save_visualization=args.save_visualizations,
            device_summary=loaded.device_summary,
        )
        all_results.append(result)

    summary_path = Path(args.output_dir) / "timings" / "run_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "model_id": loaded.model_id,
        "num_images": len(all_results),
        "runs_per_image": args.runs,
        "warmup_runs": args.warmup_runs,
        "max_new_tokens": args.max_new_tokens,
        "device": loaded.device_summary,
        "prediction_files": [
            str(Path(args.output_dir) / "predictions" / f"{Path(item['image_name']).stem}.json")
            for item in all_results
        ],
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Saved summary:", summary_path)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
