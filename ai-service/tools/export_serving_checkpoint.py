"""Package trusted training weights against an existing backend registry UUID.

Run from ai-service with python -m tools.export_serving_checkpoint --help.
The source is hash-pinned; only TorchVersion is allowlisted during export.
Serving uses the unchanged, restricted loader without any allowlist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from uuid import UUID

import torch
from torch.torch_version import TorchVersion

from app.services.model_loader import load_configured_model


def export(source: Path, source_sha256: str, output: Path, model_version_id: str,
           registry_url: str) -> dict:
    source, output = source.resolve(), output.resolve()
    identity = str(UUID(model_version_id))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != source_sha256.lower():
        raise ValueError("Source SHA-256 mismatch")
    if output == source or output.exists():
        raise FileExistsError("Serving output must be a new file separate from training artifacts")
    with torch.serialization.safe_globals([TorchVersion]):
        trained = torch.load(source, map_location="cpu", weights_only=True)
    with urlopen(registry_url.rstrip("/") + "/models", timeout=10) as response:
        rows = json.load(response)["items"]
    row = next((row for row in rows if row["id"] == identity), None)
    labels = trained["configuration"]["experiment"]["class_names"]
    if (row is None or row["status"] != "active"
            or row["architecture"] != trained["model_identifier"]
            or Path(row["checkpointReference"]).resolve() != output
            or row["classMapping"] != {label: str(i) for i, label in enumerate(labels)}):
        raise ValueError("Registry identity, active status, architecture, path or class mapping mismatch")
    keys = ("format_version", "model_identifier", "epoch", "seed", "metric_name",
            "metric_value", "epoch_metrics", "dataset_version", "used_splits",
            "model_metadata", "run_identifier")
    metadata = {key: trained[key] for key in keys}
    # Propagate rejection markers so packaging cannot promote smoke/synthetic runs.
    for key in ("run_mode", "research_performance_claims"):
        if key in trained:
            metadata[key] = trained[key]
    metadata["configuration"] = {key: trained["configuration"][key]
                                 for key in ("experiment", "model", "preprocessing")}
    metadata.update(model_version_id=identity,
                    preprocessing_version=row["preprocessingVersion"],
                    source_checkpoint_sha256=digest,
                    source_checkpoint_filename=source.name,
                    software_versions={k: str(v) for k, v in trained["software_versions"].items()})
    # JSON round trip guarantees plain serializable metadata, including versions.
    payload = json.loads(json.dumps(metadata, allow_nan=False))
    payload["model_state_dict"] = dict(trained["model_state_dict"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save(payload, stream)
    if torch.serialization.get_unsafe_globals_in_checkpoint(output):
        raise ValueError("Serving copy contains nonstandard serialization globals")
    serving_digest = hashlib.sha256(output.read_bytes()).hexdigest()
    loaded = load_configured_model({
        "NEUROANVESHA_MODEL_CHECKPOINT": str(output),
        "NEUROANVESHA_MODEL_CHECKPOINT_SHA256": serving_digest,
        "NEUROANVESHA_MODEL_DEVICE": "cpu",
    })
    assert loaded is not None and str(loaded.model_version_id) == identity
    for key, tensor in loaded.model.state_dict().items():
        if not torch.equal(tensor.cpu(), trained["model_state_dict"][key]):
            raise ValueError("Export changed model weights")
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError("Source checkpoint changed during export")
    return {"checkpoint": str(output), "sha256": serving_digest,
            "source_sha256": digest, "model_version_id": identity,
            "class_names": loaded.class_names, "device": str(loaded.device),
            "preprocessing_version": row["preprocessingVersion"],
            "verified": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-version-id", required=True)
    parser.add_argument("--registry-url", default="http://127.0.0.1:8080/api/v1")
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.source_sha256, args.output,
                            args.model_version_id, args.registry_url), indent=2))


if __name__ == "__main__":
    main()
