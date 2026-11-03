"""Early stopping over one predeclared validation metric."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EarlyStopping:
    patience: int
    mode: str = "max"
    min_delta: float = 0.0
    best_value: float | None = None
    best_epoch: int | None = None
    bad_epochs: int = 0

    def __post_init__(self) -> None:
        if self.patience < 0 or self.min_delta < 0:
            raise ValueError("patience and min_delta cannot be negative")
        if self.mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")

    def update(self, value: float, epoch: int) -> bool:
        """Record a value and return True when no further epochs are warranted."""
        improved = self.best_value is None
        if self.best_value is not None:
            improved = (
                value > self.best_value + self.min_delta
                if self.mode == "max"
                else value < self.best_value - self.min_delta
            )
        if improved:
            self.best_value = float(value)
            self.best_epoch = epoch
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs > self.patience
