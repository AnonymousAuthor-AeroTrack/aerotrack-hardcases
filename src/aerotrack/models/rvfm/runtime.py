from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class RVFMRuntimeConfig:
    device: str = "cuda_if_available"
    precision: str = "bf16_or_fp16"
    batch_size: int = 1
    grad_accum_steps: int = 1
    num_workers: int = 0
    pin_memory: bool = True


def runtime_config_from_mapping(data: Mapping[str, Any]) -> RVFMRuntimeConfig:
    return RVFMRuntimeConfig(
        device=str(data.get("device", "cuda_if_available")),
        precision=str(data.get("precision", "bf16_or_fp16")),
        batch_size=int(data.get("batch_size", 1)),
        grad_accum_steps=int(data.get("grad_accum_steps", 1)),
        num_workers=int(data.get("num_workers", 0)),
        pin_memory=bool(data.get("pin_memory", True)),
    )


def resolve_device(device: str = "cuda_if_available") -> torch.device:
    requested = str(device)
    if requested == "cuda_if_available":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {requested!r}, but CUDA is not available")
    return torch.device(requested)


def select_amp_dtype(device: torch.device, precision: str = "bf16_or_fp16") -> torch.dtype | None:
    precision = str(precision)
    if device.type != "cuda" or precision in {"fp32", "float32", "none"}:
        return None
    if precision in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if precision in {"fp16", "float16"}:
        return torch.float16
    if precision == "bf16_or_fp16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    raise ValueError(f"unsupported precision: {precision}")


def autocast_context(device: torch.device, precision: str = "bf16_or_fp16"):
    dtype = select_amp_dtype(device, precision)
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
    return out
