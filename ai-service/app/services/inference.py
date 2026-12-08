
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import Lock
from dataclasses import replace
from io import BytesIO

import torch
from PIL import Image, UnidentifiedImageError
from fastapi import APIRouter, File, HTTPException, UploadFile

from ml.config import load_config
from ml.models.factory import create_model
from ml.preprocessing.transforms import ImageTransformConfig, EvaluationTransform

router = APIRouter()
MODEL_DIR = Path("/content/drive/MyDrive/Neuro_Anvesha_Data/experiments")

CHECKPOINTS = {
    "mobilenet_v3_small": MODEL_DIR / "mobilenet_v3_small_transfer-best.pt",
    "efficientnet_b0": MODEL_DIR / "efficientnet_b0_transfer-best.pt",
    "resnet18": MODEL_DIR / "resnet18_transfer-best.pt",
}

MODEL_CACHE = {}
MODEL_LOCK = Lock()


def load_trained_model(architecture):
    if architecture not in CHECKPOINTS:
        raise ValueError(f"Unsupported architecture: {architecture}")

    with MODEL_LOCK:
        if architecture in MODEL_CACHE:
            return MODEL_CACHE[architecture]

        checkpoint_path = CHECKPOINTS[architecture]
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        from torch.torch_version import TorchVersion
        with torch.serialization.safe_globals([TorchVersion]):
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )

        saved_config = checkpoint["configuration"]
        experiment = saved_config["experiment"]
        preprocessing = saved_config["preprocessing"]

        config = load_config()
        config = replace(
            config,
            experiment=replace(
                config.experiment,
                class_names=tuple(experiment["class_names"]),
                image_width=int(experiment["image_width"]),
                image_height=int(experiment["image_height"]),
            ),
            preprocessing=replace(
                config.preprocessing,
                normalization_mean=tuple(preprocessing["normalization_mean"]),
                normalization_std=tuple(preprocessing["normalization_std"]),
            ),
            model=replace(
                config.model,
                architecture=architecture,
                num_classes=int(saved_config["model"]["num_classes"]),
                input_channels=int(saved_config["model"]["input_channels"]),
                pretrained=False,
            ),
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = create_model(architecture, config)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device)
        model.eval()

        transform = EvaluationTransform(
            ImageTransformConfig(
                width=config.experiment.image_width,
                height=config.experiment.image_height,
                mean=config.preprocessing.normalization_mean,
                std=config.preprocessing.normalization_std,
            )
        )

        MODEL_CACHE[architecture] = (
            model, transform, config.experiment.class_names, device
        )
        return MODEL_CACHE[architecture]


@router.post("/predict/{architecture}", tags=["inference"])
async def predict(
    architecture: str,
    file: UploadFile = File(...),
):
    if architecture not in CHECKPOINTS:
        raise HTTPException(status_code=404, detail="Model not found")

    if file.content_type not in {
        "image/jpeg", "image/png", "image/jpg"
    }:
        raise HTTPException(
            status_code=415,
            detail="Currently supported formats are JPEG and PNG. DICOM inference is not enabled yet.",
        )

    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid image file")

    try:
        model, transform, class_names, device = load_trained_model(architecture)
        tensor = transform(image).unsqueeze(0).to(device)

        with torch.inference_mode():
            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()

        predicted_index = int(torch.tensor(probabilities).argmax().item())

        return {
            "modelIdentifier": architecture,
            "predictedClass": class_names[predicted_index],
            "confidence": probabilities[predicted_index],
            "classScores": [
                {"class": name, "score": float(score)}
                for name, score in zip(class_names, probabilities)
            ],
        }

    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {type(exc).__name__}: {exc}",
        )
