"""Synthetic tests for dataset-free inference profiling."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from ml.evaluation.inference_profile import profile_inference


class InferenceProfileTests(unittest.TestCase):
    def test_cpu_profile_reports_conditions_and_restores_mode(self) -> None:
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 4))
        model.train()
        result = profile_inference(
            model,
            model_identifier="synthetic-linear",
            device=torch.device("cpu"),
            input_shape=(3, 8, 8),
            batch_size=2,
            warmup_iterations=1,
            measurement_iterations=3,
        )
        self.assertTrue(model.training)
        self.assertEqual(result.device, "cpu")
        self.assertEqual(result.input_shape, (3, 8, 8))
        self.assertEqual(result.batch_size, 2)
        self.assertEqual(result.total_parameters, sum(parameter.numel() for parameter in model.parameters()))
        self.assertEqual(result.trainable_parameters, result.total_parameters)
        self.assertGreater(result.serialized_state_dict_bytes, 0)
        self.assertGreater(result.mean_batch_latency_ms, 0)
        self.assertGreater(result.median_batch_latency_ms, 0)
        self.assertGreaterEqual(result.p95_batch_latency_ms, result.median_batch_latency_ms)
        self.assertGreater(result.throughput_images_per_second, 0)
        self.assertIsNone(result.peak_cuda_allocated_bytes)
        self.assertIn("no dataset images", result.input_source)

    def test_invalid_measurement_settings_are_rejected(self) -> None:
        model = nn.Linear(3, 4)
        with self.assertRaisesRegex(ValueError, "measurement_iterations"):
            profile_inference(
                model,
                model_identifier="tiny",
                device=torch.device("cpu"),
                input_shape=(3, 1, 1),
                measurement_iterations=0,
            )


if __name__ == "__main__":
    unittest.main()
