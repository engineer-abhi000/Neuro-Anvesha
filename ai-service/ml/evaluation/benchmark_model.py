"""Command line tool for a dataset-free model inference profile."""

from __future__ import annotations

import argparse
import json
import ctypes
import platform
from dataclasses import asdict, replace
from pathlib import Path

import torch

from ml.config import DEFAULT_CONFIG_PATH, load_config
from ml.device import detect_device
from ml.evaluation.inference_profile import profile_inference
from ml.models.factory import create_configured_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mobilenet_v3_small", "efficientnet_b0", "resnet18"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup-iterations", type=int, default=5)
    parser.add_argument("--measurement-iterations", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True, help="new JSON output path outside the repository")
    parser.add_argument("--checkpoint", type=Path, help="validated serving checkpoint; otherwise profile random initialization")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--interop-threads", type=int, default=1)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.interop_threads)

    output = args.output.expanduser().resolve()
    repository_root = Path(__file__).resolve().parents[3]
    if output == repository_root or repository_root in output.parents:
        parser.error(f"Output must be outside the Git repository: {output}")
    if output.exists():
        parser.error(f"Refusing to overwrite existing profile: {output}")

    config = load_config(args.config, environ={})
    if config.model.pretrained:
        parser.error("Inference profiling requires pretrained=false and will not download model weights")
    if args.device is not None:
        config = replace(config, experiment=replace(config.experiment, device=args.device))
    config = replace(config, model=replace(config.model, architecture=args.model, pretrained=False))
    device_info = detect_device(config.experiment.device)
    device = torch.device(device_info.selected)
    loaded = None
    if args.checkpoint:
        from app.services.model_loader import load_checkpoint
        loaded = load_checkpoint(args.checkpoint, requested_device=str(device))
        if loaded.model_identifier != args.model:
            parser.error("Serving checkpoint architecture does not match --model")
        model = loaded.model
    else:
        model = create_configured_model(config)
    result = profile_inference(
        model,
        model_identifier=args.model,
        device=device,
        input_shape=loaded.input_dimensions if loaded else (config.model.input_channels, config.experiment.image_height, config.experiment.image_width),
        batch_size=args.batch_size,
        warmup_iterations=args.warmup_iterations,
        measurement_iterations=args.measurement_iterations,
    )
    report = {
        **asdict(result),
        "device_info": asdict(device_info),
        "random_initialization": loaded is None,
        "checkpoint_sha256": loaded.checkpoint_sha256 if loaded else None,
        "model_version_id": str(loaded.model_version_id) if loaded else None,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "pytorch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "research_performance_claims": False,
        "config": asdict(config),
    }
    if platform.system() == "Windows":
        from ctypes import wintypes
        class MemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize",
                "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
        if not get_memory(get_process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        report["peak_process_working_set_bytes"] = counters.PeakWorkingSetSize
        report["peak_memory_method"] = "Windows GetProcessMemoryInfo PeakWorkingSetSize; process lifetime including imports, checkpoint loading, state serialization, warmup and inference; not incremental model memory"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
