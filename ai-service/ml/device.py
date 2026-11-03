"""Optional PyTorch device detection with an explicit CPU fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

DevicePreference = Literal["auto", "cpu", "cuda"]


@dataclass(frozen=True)
class DeviceInfo:
    requested: DevicePreference
    selected: Literal["cpu", "cuda"]
    cuda_available: bool
    torch_available: bool
    torch_version: str | None
    cuda_runtime_version: str | None
    device_name: str
    reason: str


def _import_torch() -> Any | None:
    try:
        import torch
    except (ImportError, OSError):
        return None
    return torch


def detect_device(
    requested: DevicePreference = "auto",
    *,
    torch_module: Any | None = None,
) -> DeviceInfo:
    """Select CUDA only when PyTorch reports it usable; otherwise use CPU.

    ``torch_module`` is injectable for deterministic tests. Intel integrated
    graphics are not treated as CUDA devices.
    """
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("requested must be one of: auto, cpu, cuda")

    torch = torch_module if torch_module is not None else _import_torch()
    if torch is None:
        return DeviceInfo(
            requested=requested,
            selected="cpu",
            cuda_available=False,
            torch_available=False,
            torch_version=None,
            cuda_runtime_version=None,
            device_name="CPU",
            reason="PyTorch is not installed or could not be loaded; using CPU.",
        )

    cuda = getattr(torch, "cuda", None)
    try:
        cuda_available = bool(cuda is not None and cuda.is_available())
    except (RuntimeError, OSError):
        cuda_available = False

    torch_version = str(getattr(torch, "__version__", "unknown"))
    torch_version_info = getattr(torch, "version", None)
    cuda_runtime = getattr(torch_version_info, "cuda", None)
    cuda_runtime_version = str(cuda_runtime) if cuda_runtime else None

    if requested == "cpu":
        return DeviceInfo(
            requested=requested,
            selected="cpu",
            cuda_available=cuda_available,
            torch_available=True,
            torch_version=torch_version,
            cuda_runtime_version=cuda_runtime_version,
            device_name="CPU",
            reason="CPU was explicitly requested.",
        )

    if cuda_available:
        try:
            name = str(cuda.get_device_name(0))
        except (RuntimeError, OSError, IndexError):
            name = "CUDA device"
        return DeviceInfo(
            requested=requested,
            selected="cuda",
            cuda_available=True,
            torch_available=True,
            torch_version=torch_version,
            cuda_runtime_version=cuda_runtime_version,
            device_name=name,
            reason="PyTorch reports CUDA available.",
        )

    return DeviceInfo(
        requested=requested,
        selected="cpu",
        cuda_available=False,
        torch_available=True,
        torch_version=torch_version,
        cuda_runtime_version=cuda_runtime_version,
        device_name="CPU",
        reason=(
            "CUDA was requested but is unavailable; using CPU."
            if requested == "cuda"
            else "CUDA is unavailable; using CPU."
        ),
    )
