"""Device-selection tests with injected synthetic PyTorch-like objects."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

from ml.device import detect_device


class FakeCuda:
    def __init__(self, available: bool) -> None:
        self.available = available

    def is_available(self) -> bool:
        return self.available

    def get_device_name(self, index: int) -> str:
        return f"Synthetic CUDA {index}"


class DeviceTests(unittest.TestCase):
    def test_selects_cuda_only_when_runtime_reports_it_available(self) -> None:
        torch = SimpleNamespace(
            __version__="synthetic",
            version=SimpleNamespace(cuda="synthetic-cuda"),
            cuda=FakeCuda(True),
        )

        result = detect_device(torch_module=torch)

        self.assertEqual(result.selected, "cuda")
        self.assertTrue(result.cuda_available)
        self.assertEqual(result.device_name, "Synthetic CUDA 0")

    def test_cpu_fallback_when_torch_is_not_installed(self) -> None:
        with patch.dict(sys.modules, {"torch": None}):
            result = detect_device()

        self.assertEqual(result.selected, "cpu")
        self.assertFalse(result.cuda_available)
        self.assertFalse(result.torch_available)

    def test_cpu_fallback_when_cuda_is_unavailable(self) -> None:
        torch = SimpleNamespace(
            __version__="synthetic",
            version=SimpleNamespace(cuda=None),
            cuda=FakeCuda(False),
        )

        result = detect_device("cuda", torch_module=torch)

        self.assertEqual(result.selected, "cpu")
        self.assertFalse(result.cuda_available)
        self.assertIn("unavailable", result.reason)

    def test_explicit_cpu_request_is_respected(self) -> None:
        torch = SimpleNamespace(
            __version__="synthetic",
            version=SimpleNamespace(cuda="synthetic-cuda"),
            cuda=FakeCuda(True),
        )

        result = detect_device("cpu", torch_module=torch)

        self.assertEqual(result.selected, "cpu")
        self.assertTrue(result.cuda_available)


if __name__ == "__main__":
    unittest.main()
