"""Schemas for model lifecycle endpoints."""

from pydantic import BaseModel


class ModelStatus(BaseModel):
    loaded: bool
    inference_available: bool
    model_name: str | None
    message: str
