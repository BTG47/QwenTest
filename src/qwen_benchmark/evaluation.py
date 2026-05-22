from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = box
    return [x, y, x + w, y + h]


def iou(a: list[float], b: list[float]) -> float:
    x_a, y_a = max(a[0], b[0]), max(a[1], b[1])
    x_b, y_b = min(a[2], b[2]), min(a[3], b[3])

    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def match_predictions(
    pred_xyxy: list[list[float]],
    gt_xyxy: list[list[float]],
    thr: float = 0.5,
) -> dict[str, Any]:
    n_p, n_g = len(pred_xyxy), len(gt_xyxy)
    ious = np.zeros((n_p, n_g))

    for i in range(n_p):
        for j in range(n_g):
            ious[i, j] = iou(pred_xyxy[i], gt_xyxy[j])

    pairs = [(ious[i, j], i, j) for i in range(n_p) for j in range(n_g)]
    pairs.sort(reverse=True)

    used_p, used_g = set(), set()
    matches = []

    for val, i, j in pairs:
        if val < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j, float(val)))

    tp = len(matches)
    fp = n_p - tp
    fn = n_g - tp

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matches": matches,
    }


def evaluate_coco_predictions(
    predictions_dir: str | Path,
    annotations_path: str | Path,
    output_path: str | Path,
    iou_thresholds: list[float] | None = None,
) -> dict[str, Any]:
    predictions_dir = Path(predictions_dir)
    annotations_path = Path(annotations_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.75]

    coco = json.loads(annotations_path.read_text(encoding="utf-8"))

    image_id_by_name = {img["file_name"]: img["id"] for img in coco["images"]}

    gt_by_image_id: dict[int, list[list[float]]] = defaultdict(list)
    for ann in coco["annotations"]:
        gt_by_image_id[ann["image_id"]].append(xywh_to_xyxy(ann["bbox"]))

    pred_files = sorted(predictions_dir.glob("*.json"))
    per_threshold: dict[str, Any] = {}

    for thr in iou_thresholds:
        total_tp = total_fp = total_fn = 0
        per_image = []

        for pred_file in pred_files:
            payload = json.loads(pred_file.read_text(encoding="utf-8"))
            image_name = payload["image_name"]
            image_id = image_id_by_name.get(image_name)

            if image_id is None:
                continue

            pred_boxes = [item["bbox_2d"] for item in payload.get("boxes", []) if "bbox_2d" in item]
            gt_boxes = gt_by_image_id.get(image_id, [])

            result = match_predictions(pred_boxes, gt_boxes, thr=thr)

            total_tp += result["tp"]
            total_fp += result["fp"]
            total_fn += result["fn"]

            per_image.append(
                {
                    "image_name": image_name,
                    "image_id": image_id,
                    "metrics": result,
                }
            )

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        per_threshold[str(thr)] = {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "per_image": per_image,
        }

    summary = {
        "predictions_dir": str(predictions_dir),
        "annotations_path": str(annotations_path),
        "iou_thresholds": iou_thresholds,
        "results": per_threshold,
        "note": "This is a simple IoU-based evaluation. It is not full COCO mAP.",
    }

    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
