"""Atomic checkpoint and history persistence for explicitly selected run paths."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from uuid import uuid4

import torch
from torch import nn


_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")


class CheckpointManager:
    """Save best/latest state and a JSON history under a configured run directory."""

    def __init__(self, directory: str | Path, run_id: str) -> None:
        if not _SAFE_RUN_ID.fullmatch(run_id):
            raise ValueError("run_id must be a simple filename-safe identifier (letters, digits, '.', '_' or '-')")
        self.directory = Path(directory).expanduser().resolve()
        repository_root = Path(__file__).resolve().parents[3]
        try:
            self.directory.relative_to(repository_root)
        except ValueError:
            pass
        else:
            raise ValueError(
                f"Checkpoint directory must be outside the Git repository: {self.directory}; "
                "set NEUROANVESHA_CHECKPOINT_DIR to an external location"
            )
        self.run_id = run_id
        self.best_path = self.directory / f"{run_id}-best.pt"
        self.latest_path = self.directory / f"{run_id}-latest.pt"
        self.history_path = self.directory / f"{run_id}-history.json"

    def save_epoch(
        self,
        payload: dict[str, object],
        history: dict[str, object],
        *,
        is_best: bool,
    ) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._atomic_torch_save(payload, self.latest_path)
        if is_best:
            self._atomic_torch_save(payload, self.best_path)
        self._atomic_text(json.dumps(history, indent=2, sort_keys=True), self.history_path)

    @staticmethod
    def _atomic_torch_save(payload: dict[str, object], destination: Path) -> None:
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
        try:
            torch.save(payload, temporary)
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _atomic_text(content: str, destination: Path) -> None:
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(content, encoding="utf-8")
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()


def restore_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: object | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, object]:
    """Restore model and optional optimizer/scheduler state from a trusted file."""
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"Checkpoint has an unsupported format: {path}")
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None:
        if "optimizer_state_dict" not in payload:
            raise ValueError("Checkpoint does not contain optimizer state")
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None:
        if "scheduler_state_dict" not in payload:
            raise ValueError("Checkpoint does not contain scheduler state")
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return payload
