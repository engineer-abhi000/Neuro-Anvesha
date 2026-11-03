"""CPU-only architecture smoke tests; all weights are randomly initialized."""

from __future__ import annotations

import gc
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torchvision.models import EfficientNet, MobileNetV3, ResNet

from ml.config import DEFAULT_CONFIG_PATH, load_config
from ml.models.factory import create_model
from ml.models.metadata import get_model_metadata


MODEL_CASES = (
    ("mobilenet_v3_small", MobileNetV3, "torchvision MobileNetV3-Small"),
    ("efficientnet_b0", EfficientNet, "torchvision EfficientNet-B0"),
    ("resnet18", ResNet, "torchvision ResNet-18"),
)


class ModelArchitectureTests(unittest.TestCase):
    def config_for(self, identifier: str):
        base = load_config(DEFAULT_CONFIG_PATH, environ={})
        return replace(base, model=replace(base.model, architecture=identifier))

    def test_architectures_factory_logits_and_metadata(self) -> None:
        for identifier, expected_type, variant in MODEL_CASES:
            with self.subTest(model=identifier):
                config = self.config_for(identifier)
                model = create_model(identifier, config).cpu().eval()
                self.assertIsInstance(model, expected_type)
                if identifier == "efficientnet_b0":
                    self.assertEqual(model.classifier[1].out_features, 4)
                if identifier == "mobilenet_v3_small":
                    self.assertEqual(model.classifier[-1].out_features, 4)
                if identifier == "resnet18":
                    self.assertEqual(model.fc.out_features, 4)

                with torch.inference_mode():
                    logits = model(torch.zeros(2, 3, 224, 224, device="cpu"))

                self.assertEqual(tuple(logits.shape), (2, 4))
                self.assertEqual(logits.device.type, "cpu")
                metadata = get_model_metadata(model, identifier, config)
                self.assertEqual(metadata.model_identifier, identifier)
                self.assertEqual(metadata.architecture_variant, variant)
                self.assertGreater(metadata.total_parameters, 0)
                self.assertEqual(
                    metadata.total_parameters,
                    sum(parameter.numel() for parameter in model.parameters()),
                )
                self.assertEqual(
                    metadata.trainable_parameters,
                    sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
                )
                self.assertLessEqual(metadata.trainable_parameters, metadata.total_parameters)
                self.assertEqual(metadata.num_classes, 4)
                self.assertEqual(metadata.expected_input_dimensions, (3, 224, 224))
                del model, logits
                gc.collect()

    def test_default_smoke_builds_never_request_pretrained_weights(self) -> None:
        with patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("unexpected weight download")):
            for identifier, _, _ in MODEL_CASES:
                with self.subTest(model=identifier):
                    config = self.config_for(identifier)
                    self.assertFalse(config.model.pretrained)
                    model = create_model(identifier, config)
                    del model
                    gc.collect()

    def test_invalid_identifier_is_rejected(self) -> None:
        config = self.config_for("resnet18")
        with self.assertRaisesRegex(ValueError, "Unknown model identifier.*supported identifiers"):
            create_model("made_up_model", config)

    def test_all_model_heads_have_four_outputs(self) -> None:
        for identifier, _, _ in MODEL_CASES:
            with self.subTest(model=identifier):
                model = create_model(identifier, self.config_for(identifier))
                if identifier == "mobilenet_v3_small":
                    head = model.classifier[-1]
                elif identifier == "efficientnet_b0":
                    head = model.classifier[1]
                else:
                    head = model.fc
                self.assertEqual(head.out_features, 4)
                del model
                gc.collect()


if __name__ == "__main__":
    unittest.main()
