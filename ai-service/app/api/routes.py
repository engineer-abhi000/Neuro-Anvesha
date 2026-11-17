"""Versioned AI service routes."""

from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.schemas.model import ModelStatus
from app.schemas.prediction import PredictionResponse
from app.services.inference import (
    MAX_IMAGE_BYTES,
    InferenceUnavailableError,
    InvalidInferenceImageError,
    ModelIdentityMismatchError,
)
from app.services.model_status import get_model_status

router = APIRouter()


@router.get("/model/status", response_model=ModelStatus, response_model_exclude_unset=True, tags=["model"])
def model_status(request: Request) -> ModelStatus:
    """Report readiness honestly; this foundation does not fabricate results."""
    return get_model_status(request.app.state.inference_service)


@router.post(
    "/predictions",
    response_model=PredictionResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
                "image/png": {"schema": {"type": "string", "format": "binary"}},
            },
        }
    },
    tags=["inference"],
)
async def predict_image(
    request: Request,
    expected_model_version_id: UUID = Header(..., alias="X-Model-Version-Id"),
) -> PredictionResponse:
    """Classify the raw JPEG/PNG request body using the loaded checkpoint."""
    if not isinstance(expected_model_version_id, UUID):
        raise HTTPException(status_code=422, detail="A valid X-Model-Version-Id header is required.")
    service = request.app.state.inference_service
    if not service.status().inference_available:
        raise HTTPException(status_code=503, detail="Model inference is unavailable.")
    try:
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="The uploaded image exceeds the 100 MB limit.")
        payload = bytearray()
        async for chunk in request.stream():
            payload.extend(chunk)
            if len(payload) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="The uploaded image exceeds the 100 MB limit.")
        return await run_in_threadpool(
            service.predict, bytes(payload), request.headers.get("content-type"), expected_model_version_id
        )
    except InferenceUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except InvalidInferenceImageError as exc:
        status = 413 if "100 MB" in str(exc) or "dimensions" in str(exc) else 415 if "Only JPEG" in str(exc) or "contents must be JPEG" in str(exc) else 422
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except ModelIdentityMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Model inference could not complete.") from exc
