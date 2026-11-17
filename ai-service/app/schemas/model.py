"""Schemas for model lifecycle endpoints."""

from pydantic import BaseModel


class ModelStatus(BaseModel):
    loaded: bool
    inference_available: bool
    model_name: str | None
    message: str
    architecture: str | None = None
    class_names: list[str] | None = None
    input_dimensions: tuple[int, int, int] | None = None
    device: str | None = None
    model_version_id: str | None = None
    checkpoint_sha256: str | None = None
    models: list["ModelStatus"] | None = None
