"""Versioned AI service routes."""

from fastapi import APIRouter

from app.schemas.model import ModelStatus
from app.services.model_status import get_model_status

router = APIRouter()


@router.get("/model/status", response_model=ModelStatus, tags=["model"])
def model_status() -> ModelStatus:
    """Report readiness honestly; this foundation does not fabricate results."""
    return get_model_status()
