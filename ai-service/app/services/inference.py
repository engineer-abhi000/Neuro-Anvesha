"""Runtime state and deterministic image-to-prediction service."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from dataclasses import dataclass
from uuid import UUID

from app.schemas.model import ModelStatus
from app.schemas.prediction import ClassScore, PredictionResponse
from app.services.model_loader import LoadedModel, load_configured_model

MAX_IMAGE_BYTES = 100 * 1024 * 1024
MAX_IMAGE_PIXELS = 100_000_000
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}


class InferenceUnavailableError(RuntimeError):
    """Raised when no validated checkpoint is available."""


class InvalidInferenceImageError(ValueError):
    """Raised for a malformed, unsupported, or oversized image."""


class ModelIdentityMismatchError(ValueError):
    """Raised when a request targets a different loaded registry model version."""


@dataclass
class InferenceService:
    loaded_model: LoadedModel | None
    unavailable_message: str = "No trained model weights are configured; inference is unavailable."
    models: dict[UUID, InferenceService] | None = None

    @classmethod
    def unavailable(cls, message: str | None = None) -> "InferenceService":
        return cls(None, message or "No trained model weights are configured; inference is unavailable.")

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> "InferenceService":
        env = os.environ if environ is None else environ
        catalog_path = env.get("NEUROANVESHA_MODEL_REGISTRY")
        if catalog_path:
            try:
                catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8-sig"))
                services = {}
                for entry in catalog["models"]:
                    loaded = load_configured_model({
                        "NEUROANVESHA_MODEL_CHECKPOINT": os.path.expandvars(entry["checkpoint"]),
                        "NEUROANVESHA_MODEL_CHECKPOINT_SHA256": entry["sha256"],
                        "NEUROANVESHA_MODEL_DEVICE": env.get("NEUROANVESHA_MODEL_DEVICE", "cpu"),
                    })
                    if (loaded is None or str(loaded.model_version_id) != entry["model_version_id"]
                            or loaded.model_identifier != entry["architecture"]
                            or loaded.model_version_id in services):
                        raise ValueError("Invalid or duplicate catalog identity")
                    services[loaded.model_version_id] = cls(loaded, "Model loaded and ready.")
                default = services[UUID(catalog["default_model_version_id"])]
                return cls(default.loaded_model, "Configured models loaded and ready.", services)
            except Exception:
                return cls.unavailable("Configured model registry is invalid; inference is unavailable.")
        try:
            loaded = load_configured_model(environ)
        except Exception:
            return cls.unavailable("Configured model checkpoint is invalid; inference is unavailable.")
        if loaded is None:
            return cls.unavailable()
        return cls(loaded, "Model loaded and ready.")

    def status(self) -> ModelStatus:
        loaded = self.loaded_model
        if loaded is None:
            return ModelStatus(
                loaded=False,
                inference_available=False,
                model_name=None,
                message=self.unavailable_message,
            )
        return ModelStatus(
            loaded=True,
            inference_available=True,
            model_name=loaded.model_identifier,
            message=self.unavailable_message,
            architecture=loaded.model_identifier,
            class_names=list(loaded.class_names),
            input_dimensions=loaded.input_dimensions,
            device=str(loaded.device),
            model_version_id=str(loaded.model_version_id),
            checkpoint_sha256=loaded.checkpoint_sha256,
            **({"models": [service.status() for service in self.models.values()]} if self.models is not None else {}),
        )

    def predict(
        self,
        image_bytes: bytes,
        content_type: str | None,
        expected_model_version_id: UUID | None,
    ) -> PredictionResponse:
        if self.models is not None:
            if expected_model_version_id not in self.models:
                raise ModelIdentityMismatchError("Requested model version is not loaded.")
            return self.models[expected_model_version_id].predict(image_bytes, content_type, expected_model_version_id)
        if self.loaded_model is None:
            raise InferenceUnavailableError("Model inference is unavailable.")
        if expected_model_version_id is None:
            raise ModelIdentityMismatchError("Expected model-version identity is required.")
        if expected_model_version_id != self.loaded_model.model_version_id:
            raise ModelIdentityMismatchError("Requested model version does not match the loaded checkpoint.")
        normalized_content_type = (content_type or "").split(";", maxsplit=1)[0].strip().lower()
        if normalized_content_type not in ALLOWED_CONTENT_TYPES:
            raise InvalidInferenceImageError("Only JPEG and PNG images are supported for inference.")
        if not image_bytes:
            raise InvalidInferenceImageError("The uploaded image is empty.")
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise InvalidInferenceImageError("The uploaded image exceeds the 100 MB limit.")

        from PIL import Image
        from ml.preprocessing.transforms import EvaluationTransform, ImageTransformConfig
        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                if source.format not in {"JPEG", "PNG"}:
                    raise InvalidInferenceImageError("Image contents must be JPEG or PNG.")
                width, height = source.size
                if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                    raise InvalidInferenceImageError("Image dimensions exceed the supported limit.")
                source.load()
                transform = EvaluationTransform(
                    ImageTransformConfig(
                        width=self.loaded_model.image_width,
                        height=self.loaded_model.image_height,
                        mean=self.loaded_model.normalization_mean,
                        std=self.loaded_model.normalization_std,
                    )
                )
                tensor = transform(source).unsqueeze(0).to(self.loaded_model.device)
        except InvalidInferenceImageError:
            raise
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise InvalidInferenceImageError("The uploaded image could not be decoded.") from exc

        try:
            import torch

            with torch.inference_mode():
                logits = self.loaded_model.model(tensor)
                if tuple(logits.shape) != (1, 4) or not torch.isfinite(logits).all():
                    raise RuntimeError("Model returned invalid logits")
                probabilities = torch.softmax(logits[0], dim=0).detach().cpu()
            if not torch.isfinite(probabilities).all():
                raise RuntimeError("Model returned invalid probabilities")
            scores = [float(value) for value in probabilities.tolist()]
            if abs(sum(scores) - 1.0) > 1e-5 or any(not 0.0 <= score <= 1.0 for score in scores):
                raise RuntimeError("Model returned invalid class probabilities")
            predicted_index = max(range(len(scores)), key=scores.__getitem__)
            return PredictionResponse(
                predictedClass=self.loaded_model.class_names[predicted_index],
                confidence=scores[predicted_index],
                classScores=[
                    ClassScore(**{"class": label, "score": score})
                    for label, score in zip(self.loaded_model.class_names, scores, strict=True)
                ],
                modelName=self.loaded_model.model_identifier,
                modelVersionId=self.loaded_model.model_version_id,
            )
        except Exception as exc:
            raise RuntimeError("Model inference failed.") from exc
