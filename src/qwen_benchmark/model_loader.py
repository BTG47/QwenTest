from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


@dataclass
class LoadedQwenModel:
    model: Any
    processor: Any
    model_id: str
    model_load_sec: float
    processor_load_sec: float
    device_summary: dict


def get_device_summary() -> dict:
    summary = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }

    if torch.cuda.is_available():
        current = torch.cuda.current_device()
        summary.update(
            {
                "cuda_current_device": current,
                "cuda_device_name": torch.cuda.get_device_name(current),
                "cuda_memory_allocated_mb": round(torch.cuda.memory_allocated(current) / (1024**2), 2),
                "cuda_memory_reserved_mb": round(torch.cuda.memory_reserved(current) / (1024**2), 2),
            }
        )

    return summary


def load_qwen_model(
    model_id: str = DEFAULT_MODEL_ID,
    torch_dtype: str = "auto",
    device_map: str = "auto",
    cache_dir: str | None = None,
) -> LoadedQwenModel:
    """Load Qwen VLM model and processor, measuring load times separately."""

    processor_start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
    processor_load_sec = time.perf_counter() - processor_start

    model_start = time.perf_counter()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device_map,
        cache_dir=cache_dir,
    )
    model.eval()
    model_load_sec = time.perf_counter() - model_start

    return LoadedQwenModel(
        model=model,
        processor=processor,
        model_id=model_id,
        model_load_sec=model_load_sec,
        processor_load_sec=processor_load_sec,
        device_summary=get_device_summary(),
    )
