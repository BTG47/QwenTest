from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from qwen_benchmark.parsing import clamp_boxes_to_image


def draw_boxes_on_image(
    image_path: str | Path,
    boxes: list[dict[str, Any]],
    output_path: str | Path,
) -> str:
    """Draw bbox predictions on an image and save the visualization."""

    image_path = Path(image_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    safe_boxes = clamp_boxes_to_image(boxes, width=width, height=height)

    img_np_rgb = np.array(image)
    img_np_bgr = cv2.cvtColor(img_np_rgb, cv2.COLOR_RGB2BGR)

    box_color = (0, 0, 255)
    text_color = (0, 0, 255)
    thickness = 3
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7

    for item in safe_boxes:
        x1, y1, x2, y2 = item["bbox_2d"]
        label = str(item.get("label", "qwen"))

        cv2.rectangle(img_np_bgr, (x1, y1), (x2, y2), box_color, thickness)
        cv2.putText(
            img_np_bgr,
            label,
            (x1, max(y1 - 8, 20)),
            font,
            font_scale,
            text_color,
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(output_path), img_np_bgr)
    return str(output_path)
