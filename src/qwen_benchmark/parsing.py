from __future__ import annotations

import json
import re
from typing import Any


def parse_qwen_bboxes(text: str) -> list[dict[str, Any]]:
    """Extract bbox dictionaries from a Qwen text response."""

    if not text:
        return []

    cleaned = text.strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if not match:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []

    if isinstance(data, dict):
        data = [data]

    if not isinstance(data, list):
        return []

    valid_boxes: list[dict[str, Any]] = []

    for item in data:
        if not isinstance(item, dict):
            continue

        bbox = item.get("bbox_2d")
        label = item.get("label", "qwen")

        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        try:
            x1, y1, x2, y2 = [int(float(v)) for v in bbox]
        except (TypeError, ValueError):
            continue

        if x2 <= x1 or y2 <= y1:
            continue

        valid_boxes.append(
            {
                "bbox_2d": [x1, y1, x2, y2],
                "label": str(label),
            }
        )

    return valid_boxes


def clamp_boxes_to_image(boxes: list[dict[str, Any]], width: int, height: int) -> list[dict[str, Any]]:
    """Clamp boxes to image boundaries."""

    clamped: list[dict[str, Any]] = []

    for item in boxes:
        bbox = item.get("bbox_2d", [])
        label = item.get("label", "qwen")

        if len(bbox) != 4:
            continue

        x1, y1, x2, y2 = [int(v) for v in bbox]

        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        clamped.append({"bbox_2d": [x1, y1, x2, y2], "label": str(label)})

    return clamped
