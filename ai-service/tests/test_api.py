"""In-process API tests; no network server or dataset is started."""

import unittest

from fastapi.testclient import TestClient

from app.main import create_app


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(create_app())

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.close()

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "service": "neuroanvesha-ai"})

    def test_model_status_says_inference_is_unavailable(self) -> None:
        response = self.client.get("/api/v1/model/status")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "loaded": False,
                "inference_available": False,
                "model_name": None,
                "message": "No trained model weights are configured; inference is unavailable.",
            },
        )


if __name__ == "__main__":
    unittest.main()
