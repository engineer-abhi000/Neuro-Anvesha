"""Model readiness response adapter."""

from app.schemas.model import ModelStatus
from app.services.inference import InferenceService


def get_model_status(service: InferenceService) -> ModelStatus:
    """Reflect the validated runtime state; never infer readiness from config alone."""
    return service.status()
