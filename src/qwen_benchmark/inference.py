from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info

from qwen_benchmark.parsing import parse_qwen_bboxes
from qwen_benchmark.visualization import draw_boxes_on_image


DEFAULT_PROMPT = "Detect all visible cars in the image and return their bounding boxes."


def build_detection_prompt(user_prompt: str) -> str:
    """Build a strict JSON-only prompt for bbox extraction."""

    return f"""The user has given you the following prompt to perform object detection on the provided image:

{user_prompt}

Return bounding boxes in absolute pixel coordinates relative to the provided image.

Use this exact JSON format:
[
  {{"bbox_2d": [x1, y1, x2, y2], "label": "object"}}
]

Rules:
- x1, y1 is the top-left corner.
- x2, y2 is the bottom-right corner.
- Coordinates must be integers.
- Reply ONLY with valid JSON.
- Do not include markdown fences.
- Do not include explanations.
"""


def _sync_cuda_if_available() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "min": None, "max": None, "stdev": None}

    return {
        "mean": statistics.mean(values),
        "min": min(values),
        "max": max(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def run_single_inference(
    model: Any,
    processor: Any,
    image_path: str | Path,
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Run one measured inference pass on one image."""

    total_start = time.perf_counter()

    preprocess_start = time.perf_counter()
    image = Image.open(image_path).convert("RGB")
    query = build_detection_prompt(prompt)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": query},
            ],
        }
    ]

    text_prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text_prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    preprocess_sec = time.perf_counter() - preprocess_start

    _sync_cuda_if_available()
    generation_start = time.perf_counter()
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
        )
    _sync_cuda_if_available()
    generation_sec = time.perf_counter() - generation_start

    decode_start = time.perf_counter()
    generated_only = generated_ids[:, inputs.input_ids.shape[-1]:]
    raw_output = processor.batch_decode(
        generated_only,
        skip_special_tokens=True,
    )[0]
    decode_sec = time.perf_counter() - decode_start

    parse_start = time.perf_counter()
    boxes = parse_qwen_bboxes(raw_output)
    parse_sec = time.perf_counter() - parse_start

    total_sec = time.perf_counter() - total_start

    return {
        "raw_output": raw_output,
        "boxes": boxes,
        "timing": {
            "preprocess_sec": preprocess_sec,
            "generation_sec": generation_sec,
            "decode_sec": decode_sec,
            "parse_sec": parse_sec,
            "total_sec": total_sec,
        },
    }


def run_image_benchmark(
    model: Any,
    processor: Any,
    image_path: str | Path,
    model_id: str,
    output_dir: str | Path = "outputs",
    prompt: str = DEFAULT_PROMPT,
    runs: int = 5,
    warmup_runs: int = 1,
    max_new_tokens: int = 128,
    save_visualization: bool = False,
    device_summary: dict | None = None,
) -> dict[str, Any]:
    """Run warmups + measured runs for one image and save prediction JSON."""

    image_path = Path(image_path)
    output_dir = Path(output_dir)

    predictions_dir = output_dir / "predictions"
    visualizations_dir = output_dir / "visualizations"
    timings_dir = output_dir / "timings"

    predictions_dir.mkdir(parents=True, exist_ok=True)
    visualizations_dir.mkdir(parents=True, exist_ok=True)
    timings_dir.mkdir(parents=True, exist_ok=True)

    for _ in range(max(0, warmup_runs)):
        _ = run_single_inference(
            model=model,
            processor=processor,
            image_path=image_path,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )

    raw_outputs: list[str] = []
    timings: list[dict[str, float]] = []
    last_boxes: list[dict[str, Any]] = []

    for _ in range(runs):
        result = run_single_inference(
            model=model,
            processor=processor,
            image_path=image_path,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
        raw_outputs.append(result["raw_output"])
        timings.append(result["timing"])
        last_boxes = result["boxes"]

    timing_summary = {
        key: _summary([row[key] for row in timings])
        for key in ["preprocess_sec", "generation_sec", "decode_sec", "parse_sec", "total_sec"]
    }

    visualization_path = None
    if save_visualization:
        visualization_path = str(visualizations_dir / f"{image_path.stem}_boxes.jpg")
        draw_boxes_on_image(image_path=image_path, boxes=last_boxes, output_path=visualization_path)

    output_payload = {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "model_id": model_id,
        "prompt": prompt,
        "runs": runs,
        "warmup_runs": warmup_runs,
        "max_new_tokens": max_new_tokens,
        "raw_outputs": raw_outputs,
        "boxes": last_boxes,
        "timings": timings,
        "summary": timing_summary,
        "device": device_summary or {},
        "visualization_path": visualization_path,
    }

    prediction_path = predictions_dir / f"{image_path.stem}.json"
    prediction_path.write_text(
        json.dumps(output_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    jsonl_path = timings_dir / "benchmark_results.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(output_payload, ensure_ascii=False) + "\n")

    return output_payload


def list_images(images_dir: str | Path) -> list[Path]:
    images_dir = Path(images_dir)
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([p for p in images_dir.iterdir() if p.suffix.lower() in supported])
