"""Controlled synthetic checkpoint/image tests; no real MRI data is used."""

from __future__ import annotations

import hashlib
import io
import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import torch
from fastapi import HTTPException
from PIL import Image

from app.api import routes
from app.main import create_app
from app.services.inference import InferenceService, ModelIdentityMismatchError
from app.services.model_loader import (
    CHECKPOINT_ENV,
    CHECKPOINT_SHA256_ENV,
    DEVICE_ENV,
    CheckpointLoadError,
    load_checkpoint,
)
from ml.config import DEFAULT_CONFIG_PATH, load_config
from ml.models.factory import create_model
from ml.models.metadata import get_model_metadata

ARCHITECTURES = ("mobilenet_v3_small", "efficientnet_b0", "resnet18")
MODEL_VERSION_ID = "b8c6111a-9061-4a62-938a-d4d32b56798b"


class CheckpointFixture:
    """Create one controlled artifact under the already-existing tests folder."""

    def __init__(self, architecture: str = "resnet18", *, mutate=None) -> None:
        self.path = Path(__file__).parent / f".b1-fixture-{uuid4().hex}.pt"
        base = load_config(DEFAULT_CONFIG_PATH, environ={})
        config = replace(base, model=replace(base.model, architecture=architecture))
        model = create_model(architecture, config)
        # Uniform logits make this a deterministic software fixture, not a research model.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        payload = {
            "format_version": 1,
            "model_identifier": architecture,
            "model_version_id": MODEL_VERSION_ID,
            "model_state_dict": model.state_dict(),
            "epoch": 1,
            "metric_name": "f1_macro",
            "metric_value": 0.5,
            "epoch_metrics": {"validation_metrics": {"f1_macro": 0.5}},
            "configuration": asdict(config),
            "device_info": {"selected": "cpu"},
            "dataset_version": "controlled-fixture-v1",
            "used_splits": ["train", "validation"],
            "model_metadata": asdict(get_model_metadata(model, architecture, config)),
        }
        if mutate is not None:
            mutate(payload)
        torch.save(payload, self.path)
        del model

    def cleanup(self) -> None:
        if self.path.exists():
            self.path.unlink()


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (17, 13), (40, 90, 160)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeRequest:
    def __init__(self, service: InferenceService, payload: bytes, content_type: str) -> None:
        self.app = type("Application", (), {"state": type("State", (), {"inference_service": service})()})()
        self.headers = {"content-type": content_type, "content-length": str(len(payload))}
        self.payload = payload

    async def stream(self):
        yield self.payload


def run_immediate_coroutine(coroutine):
    """Drive the route's async body with immediate test doubles, without sockets."""
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Controlled API coroutine unexpectedly suspended on external I/O")


class InferenceLoaderTests(unittest.TestCase):
    def test_loader_accepts_each_supported_architecture_on_cpu(self) -> None:
        for architecture in ARCHITECTURES:
            fixture = CheckpointFixture(architecture)
            try:
                loaded = load_checkpoint(fixture.path, requested_device="cpu")
                self.assertEqual(loaded.model_identifier, architecture)
                self.assertEqual(str(loaded.model_version_id), MODEL_VERSION_ID)
                self.assertEqual(loaded.class_names, ("glioma", "meningioma", "pituitary_tumor", "no_tumor"))
                self.assertEqual(loaded.input_dimensions, (3, 224, 224))
                self.assertEqual(str(loaded.device), "cpu")
                self.assertFalse(loaded.model.training)
                self.assertEqual(loaded.checkpoint_sha256, hashlib.sha256(fixture.path.read_bytes()).hexdigest())
                del loaded
            finally:
                fixture.cleanup()

    def test_loader_checks_optional_checkpoint_digest(self) -> None:
        fixture = CheckpointFixture()
        try:
            with self.assertRaisesRegex(CheckpointLoadError, "SHA-256"):
                load_checkpoint(fixture.path, expected_sha256="0" * 64, requested_device="cpu")
        finally:
            fixture.cleanup()

    def test_loader_rejects_noncanonical_class_order(self) -> None:
        def mutate(payload):
            payload["configuration"]["experiment"]["class_names"] = [
                "meningioma", "glioma", "pituitary_tumor", "no_tumor"
            ]

        fixture = CheckpointFixture(mutate=mutate)
        try:
            with self.assertRaisesRegex(CheckpointLoadError, "class order"):
                load_checkpoint(fixture.path, requested_device="cpu")
        finally:
            fixture.cleanup()

    def test_loader_rejects_architecture_metadata_mismatch(self) -> None:
        fixture = CheckpointFixture(
            mutate=lambda payload: payload.update(model_identifier="efficientnet_b0")
        )
        try:
            with self.assertRaisesRegex(CheckpointLoadError, "architecture metadata"):
                load_checkpoint(fixture.path, requested_device="cpu")
        finally:
            fixture.cleanup()

    def test_loader_rejects_input_dimension_metadata_mismatch(self) -> None:
        def mutate(payload):
            payload["model_metadata"]["expected_input_dimensions"] = (3, 128, 128)

        fixture = CheckpointFixture(mutate=mutate)
        try:
            with self.assertRaisesRegex(CheckpointLoadError, "metadata"):
                load_checkpoint(fixture.path, requested_device="cpu")
        finally:
            fixture.cleanup()

    def test_loader_rejects_training_only_smoke_checkpoint(self) -> None:
        fixture = CheckpointFixture(mutate=lambda payload: payload.update(run_mode="training_only_smoke_test"))
        try:
            with self.assertRaisesRegex(CheckpointLoadError, "smoke-test"):
                load_checkpoint(fixture.path, requested_device="cpu")
        finally:
            fixture.cleanup()

    def test_loader_rejects_synthetic_dataset_metadata(self) -> None:
        fixture = CheckpointFixture(mutate=lambda payload: payload.update(dataset_version="synthetic-fixture"))
        try:
            with self.assertRaisesRegex(CheckpointLoadError, "synthetic"):
                load_checkpoint(fixture.path, requested_device="cpu")
        finally:
            fixture.cleanup()

    def test_loader_rejects_missing_or_malformed_model_version_identity(self) -> None:
        for mutate, message in (
            (lambda payload: payload.pop("model_version_id"), "missing"),
            (lambda payload: payload.update(model_version_id="not-a-uuid"), "invalid"),
        ):
            fixture = CheckpointFixture(mutate=mutate)
            try:
                with self.assertRaisesRegex(CheckpointLoadError, f"identity metadata is {message}"):
                    load_checkpoint(fixture.path, requested_device="cpu")
            finally:
                fixture.cleanup()


class InferenceApiTests(unittest.TestCase):
    def test_route_is_registered_with_structured_response(self) -> None:
        app = create_app()
        operation = app.openapi()["paths"]["/api/v1/predictions"]["post"]
        self.assertIn("requestBody", operation)
        self.assertTrue(any(
            parameter["name"] == "X-Model-Version-Id" and parameter["in"] == "header" and parameter["required"]
            for parameter in operation["parameters"]
        ))
        response_schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
        self.assertEqual(response_schema["$ref"], "#/components/schemas/PredictionResponse")

    def test_unavailable_status_contract_and_prediction_503(self) -> None:
        service = InferenceService.unavailable()
        self.assertEqual(service.status().model_dump(exclude_unset=True), {
            "loaded": False,
            "inference_available": False,
            "model_name": None,
            "message": "No trained model weights are configured; inference is unavailable.",
        })

        async def immediate(function, *args):
            return function(*args)

        with patch.object(routes, "run_in_threadpool", side_effect=immediate):
            with self.assertRaises(HTTPException) as caught:
                run_immediate_coroutine(routes.predict_image(
                    FakeRequest(service, png_bytes(), "image/png"), UUID(MODEL_VERSION_ID)
                ))
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(caught.exception.detail, "Model inference is unavailable.")

    def test_controlled_fixture_produces_four_class_response(self) -> None:
        fixture = CheckpointFixture()
        digest = hashlib.sha256(fixture.path.read_bytes()).hexdigest()
        service = InferenceService.from_environment({
            CHECKPOINT_ENV: str(fixture.path),
            CHECKPOINT_SHA256_ENV: digest,
            DEVICE_ENV: "cpu",
        })
        try:
            status = service.status()
            self.assertTrue(status.inference_available)
            self.assertEqual(status.architecture, "resnet18")
            self.assertEqual(status.model_version_id, MODEL_VERSION_ID)
            self.assertEqual(status.checkpoint_sha256, hashlib.sha256(fixture.path.read_bytes()).hexdigest())
            response = service.predict(png_bytes(), "image/png", UUID(MODEL_VERSION_ID))
            result = response.model_dump(by_alias=True, mode="json")
            self.assertEqual(result["modelName"], "resnet18")
            self.assertEqual(result["modelVersionId"], MODEL_VERSION_ID)
            self.assertEqual(result["predictedClass"], "glioma")
            self.assertAlmostEqual(result["confidence"], 0.25, places=6)
            self.assertEqual([item["class"] for item in result["classScores"]], [
                "glioma", "meningioma", "pituitary_tumor", "no_tumor"
            ])
            self.assertTrue(all(item["score"] == 0.25 for item in result["classScores"]))

            async def immediate(function, *args):
                return function(*args)

            with patch.object(routes, "run_in_threadpool", side_effect=immediate):
                routed = run_immediate_coroutine(
                    routes.predict_image(
                        FakeRequest(service, png_bytes(), "image/png"), UUID(MODEL_VERSION_ID)
                    )
                )
            self.assertEqual(routed.model_dump(by_alias=True, mode="json"), result)
        finally:
            fixture.cleanup()

    def test_invalid_and_unsupported_images_are_rejected(self) -> None:
        fixture = CheckpointFixture()
        service = InferenceService.from_environment({CHECKPOINT_ENV: str(fixture.path), DEVICE_ENV: "cpu"})
        try:
            async def immediate(function, *args):
                return function(*args)

            with patch.object(routes, "run_in_threadpool", side_effect=immediate):
                with self.assertRaises(HTTPException) as invalid:
                    run_immediate_coroutine(routes.predict_image(
                        FakeRequest(service, b"not-image", "image/png"), UUID(MODEL_VERSION_ID)
                    ))
                with self.assertRaises(HTTPException) as unsupported:
                    run_immediate_coroutine(
                        routes.predict_image(
                            FakeRequest(service, png_bytes(), "application/dicom"),
                            UUID(MODEL_VERSION_ID),
                        )
                    )
            self.assertEqual(invalid.exception.status_code, 422)
            self.assertEqual(unsupported.exception.status_code, 415)
        finally:
            fixture.cleanup()

    def test_missing_or_malformed_expected_identity_is_rejected_by_route(self) -> None:
        service = InferenceService.unavailable()
        for expected_id in (None, "not-a-uuid"):
            with self.subTest(expected_id=expected_id):
                with self.assertRaises(HTTPException) as caught:
                    run_immediate_coroutine(routes.predict_image(
                        FakeRequest(service, png_bytes(), "image/png"), expected_id
                    ))
                self.assertEqual(caught.exception.status_code, 422)

    def test_mismatched_expected_identity_is_rejected_before_image_inference(self) -> None:
        fixture = CheckpointFixture()
        service = InferenceService.from_environment({CHECKPOINT_ENV: str(fixture.path), DEVICE_ENV: "cpu"})
        try:
            with self.assertRaisesRegex(ModelIdentityMismatchError, "does not match"):
                service.predict(png_bytes(), "image/png", UUID("a5f7eafb-cfd9-4f91-8e2d-4519b395a24f"))
        finally:
            fixture.cleanup()

    def test_route_returns_conflict_for_checkpoint_identity_mismatch(self) -> None:
        fixture = CheckpointFixture()
        service = InferenceService.from_environment({CHECKPOINT_ENV: str(fixture.path), DEVICE_ENV: "cpu"})
        try:
            async def immediate(function, *args):
                return function(*args)

            with patch.object(routes, "run_in_threadpool", side_effect=immediate):
                with self.assertRaises(HTTPException) as caught:
                    run_immediate_coroutine(routes.predict_image(
                        FakeRequest(service, png_bytes(), "image/png"),
                        UUID("a5f7eafb-cfd9-4f91-8e2d-4519b395a24f"),
                    ))
            self.assertEqual(caught.exception.status_code, 409)
        finally:
            fixture.cleanup()

    def test_response_schema_requires_model_version_identity(self) -> None:
        from pydantic import ValidationError
        from app.schemas.prediction import PredictionResponse

        with self.assertRaises(ValidationError):
            PredictionResponse.model_validate({
                "predictedClass": "glioma", "confidence": 1.0,
                "classScores": [{"class": name, "score": 0.25} for name in (
                    "glioma", "meningioma", "pituitary_tumor", "no_tumor"
                )],
                "modelName": "resnet18",
            })

    def test_invalid_checkpoint_status_does_not_expose_path(self) -> None:
        missing = Path(__file__).parent / f".missing-b1-{uuid4().hex}.pt"
        service = InferenceService.from_environment({CHECKPOINT_ENV: str(missing)})
        status = service.status().model_dump(exclude_none=True)
        self.assertFalse(status["inference_available"])
        self.assertNotIn(str(missing), json.dumps(status))


if __name__ == "__main__":
    unittest.main()
