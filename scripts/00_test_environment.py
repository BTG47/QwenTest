#!/usr/bin/env python3
from __future__ import annotations

import importlib
import platform
import subprocess
import sys


def try_import(module_name: str, package_name: str | None = None) -> tuple[bool, str]:
    try:
        module = importlib.import_module(module_name)
        version = getattr(module, "__version__", "version unknown")
        return True, f"{package_name or module_name}: OK ({version})"
    except Exception as exc:
        return False, f"{package_name or module_name}: FAIL ({type(exc).__name__}: {exc})"


def main() -> int:
    print("=== Python / System ===")
    print("Python:", sys.version.replace("\n", " "))
    print("Executable:", sys.executable)
    print("Platform:", platform.platform())

    print("\n=== Package imports ===")
    checks = [
        ("numpy", "numpy"),
        ("cv2", "opencv-python/cv2"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("transformers", "transformers"),
        ("qwen_vl_utils", "qwen-vl-utils"),
        ("accelerate", "accelerate"),
        ("PIL", "Pillow/PIL"),
        ("yaml", "PyYAML"),
        ("tqdm", "tqdm"),
    ]

    failed = False
    for module_name, package_name in checks:
        ok, message = try_import(module_name, package_name)
        print(message)
        failed = failed or not ok

    print("\n=== PyTorch / CUDA ===")
    try:
        import torch

        print("Torch:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        print("CUDA device count:", torch.cuda.device_count() if torch.cuda.is_available() else 0)
        if torch.cuda.is_available():
            current = torch.cuda.current_device()
            print("Current CUDA device:", current)
            print("GPU:", torch.cuda.get_device_name(current))
    except Exception as exc:
        print("Torch/CUDA check failed:", type(exc).__name__, exc)
        failed = True

    print("\n=== pip check ===")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "check"],
            text=True,
            capture_output=True,
            check=False,
        )
        print(result.stdout.strip() or result.stderr.strip())
        if result.returncode != 0:
            failed = True
    except Exception as exc:
        print("pip check failed:", type(exc).__name__, exc)
        failed = True

    print("\nRESULT:", "FAILED" if failed else "OK")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
