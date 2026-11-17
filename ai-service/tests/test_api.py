"""API handler contract tests without opening Windows sandbox-blocked sockets."""

import unittest

from app.api.routes import model_status
from app.main import create_app


class ApiTests(unittest.TestCase):
    def test_health_endpoint(self) -> None:
        application = create_app()
        endpoint = next(
            route.endpoint
            for route in application.routes
            if getattr(route, "path", None) == "/health"
        )
        self.assertEqual(endpoint(), {"status": "ok", "service": "neuroanvesha-ai"})

    def test_model_status_preserves_unavailable_response(self) -> None:
        application = create_app()
        request = type("Request", (), {"app": application})()
        result = model_status(request)
        self.assertEqual(
            result.model_dump(exclude_unset=True),
            {
                "loaded": False,
                "inference_available": False,
                "model_name": None,
                "message": "No trained model weights are configured; inference is unavailable.",
            },
        )


if __name__ == "__main__":
    unittest.main()
