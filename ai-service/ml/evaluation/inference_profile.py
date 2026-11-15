"""Repeatable, dataset-free model inference profiling helpers."""

from __future__ import annotations

import io
import math
import platform
import statistics
import time
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class InferenceProfile:
    model_identifier: str
    device: str
    device_name: str
    platform: str
    input_shape: tuple[int, int, int]
    batch_size: int
    warmup_iterations: int
    measurement_iterations: int
    total_parameters: int
    trainable_parameters: int
    serialized_state_dict_bytes: int
    mean_batch_latency_ms: float
    median_batch_latency_ms: float
    throughput_images_per_second: float
    peak_cuda_allocated_bytes: int | None
    p95_batch_latency_ms: float
    input_source: str = "synthetic zero tensor; no dataset images used"


def profile_inference(
    model: nn.Module,
    *,
    model_identifier: str,
    device: torch.device,
    input_shape: tuple[int, int, int],
    batch_size: int = 1,
    warmup_iterations: int = 5,
    measurement_iterations: int = 30,
) -> InferenceProfile:
    """Measure model-only forward latency on synthetic inputs.

    The model's prior train/eval mode is restored. CUDA memory is reported only
    when profiling on CUDA; host peak memory is intentionally not estimated.
    """
    if batch_size <= 0 or warmup_iterations < 0 or measurement_iterations <= 0:
        raise ValueError("batch_size and measurement_iterations must be positive; warmup_iterations cannot be negative")
    if len(input_shape) != 3 or any(dimension <= 0 for dimension in input_shape):
        raise ValueError("input_shape must contain three positive channel/height/width dimensions")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA profiling requested but CUDA is unavailable")

    model = model.to(device)
    was_training = model.training
    model.eval()
    inputs = torch.zeros((batch_size, *input_shape), dtype=torch.float32, device=device)
    parameters = tuple(model.parameters())
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    try:
        with torch.inference_mode():
            for _ in range(warmup_iterations):
                model(inputs)
            synchronize()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            measurements: list[float] = []
            for _ in range(measurement_iterations):
                synchronize()
                started = time.perf_counter()
                model(inputs)
                synchronize()
                measurements.append(time.perf_counter() - started)

        elapsed = sum(measurements)
        peak_memory = (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        )
        selected_device_name = (
            torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "CPU"
        )
        return InferenceProfile(
            model_identifier=model_identifier,
            device=str(device),
            device_name=selected_device_name,
            platform=platform.platform(),
            input_shape=input_shape,
            batch_size=batch_size,
            warmup_iterations=warmup_iterations,
            measurement_iterations=measurement_iterations,
            total_parameters=sum(parameter.numel() for parameter in parameters),
            trainable_parameters=sum(parameter.numel() for parameter in parameters if parameter.requires_grad),
            serialized_state_dict_bytes=buffer.tell(),
            mean_batch_latency_ms=statistics.fmean(measurements) * 1000.0,
            median_batch_latency_ms=statistics.median(measurements) * 1000.0,
            p95_batch_latency_ms=sorted(measurements)[math.ceil(0.95 * len(measurements)) - 1] * 1000.0,
            throughput_images_per_second=batch_size * measurement_iterations / elapsed,
            peak_cuda_allocated_bytes=peak_memory,
        )
    finally:
        model.train(was_training)
