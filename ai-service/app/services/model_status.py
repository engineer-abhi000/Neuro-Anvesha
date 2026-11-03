"""Model readiness reporting without loading or inventing model outputs."""

from app.schemas.model import ModelStatus


def get_model_status() -> ModelStatus:
    """Return the safe initial state when no approved weights are configured."""
    return ModelStatus(
        loaded=False,
        inference_available=False,
        model_name=None,
        message="No trained model weights are configured; inference is unavailable.",
    )
