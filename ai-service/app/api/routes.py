"""Versioned AI service routes."""

from fastapi import APIRouter

from app.schemas.model import ModelStatus
from app.services.model_status import get_model_status
from app.services.inference import router as inference_router

router = APIRouter()
router.include_router(inference_router)


@router.get("/model/status", response_model=ModelStatus, tags=["model"])
def model_status() -> ModelStatus:
    return get_model_status()
