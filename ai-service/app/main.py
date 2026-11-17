"""FastAPI application entry point for the NeuroAnvesha AI service."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.services.inference import InferenceService


def create_app(*, inference_service: InferenceService | None = None) -> FastAPI:
    """Build the API; absent/invalid checkpoints leave inference unavailable."""
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if inference_service is None:
            application.state.inference_service = InferenceService.from_environment()
        yield

    application = FastAPI(
        title="NeuroAnvesha AI Service",
        version="0.1.0",
        description="Objective 1 service; inference is available only when a compatible trained checkpoint is loaded.",
        lifespan=lifespan,
    )
    application.state.inference_service = inference_service or InferenceService.unavailable()
    application.include_router(router, prefix="/api/v1")

    @application.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "neuroanvesha-ai"}

    return application


app = create_app()
