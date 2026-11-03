"""FastAPI application entry point for the NeuroAnvesha AI service."""

from fastapi import FastAPI

from app.api.routes import router


def create_app() -> FastAPI:
    """Build the API without requiring a dataset or trained checkpoint."""
    application = FastAPI(
        title="NeuroAnvesha AI Service",
        version="0.1.0",
        description="Objective 1 service foundation; inference is unavailable until a model is approved and loaded.",
    )
    application.include_router(router, prefix="/api/v1")

    @application.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "neuroanvesha-ai"}

    return application


app = create_app()
