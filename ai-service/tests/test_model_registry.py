"""UUID routing and fail-closed catalog checks using controlled checkpoints."""
import hashlib
import json
from pathlib import Path
import unittest
from uuid import uuid4, UUID

from app.services.inference import InferenceService, ModelIdentityMismatchError
from tests.test_inference import CheckpointFixture, png_bytes


class ModelRegistryTests(unittest.TestCase):
    def test_registry_routes_exact_uuid_and_rejects_unknown_identity(self):
        identities = [str(uuid4()), str(uuid4())]
        fixtures = []
        catalog_path = Path(__file__).parent / f'.registry-{uuid4().hex}.json'
        try:
            entries = []
            for architecture, identity in zip(('mobilenet_v3_small', 'resnet18'), identities):
                fixture = CheckpointFixture(architecture, mutate=lambda p, i=identity: p.update(model_version_id=i))
                fixtures.append(fixture)
                entries.append(dict(checkpoint=str(fixture.path),
                                    sha256=hashlib.sha256(fixture.path.read_bytes()).hexdigest(),
                                    architecture=architecture, model_version_id=identity))
            catalog = dict(default_model_version_id=identities[0], models=entries)
            catalog_path.write_text(json.dumps(catalog), encoding='utf-8')
            service = InferenceService.from_environment({'NEUROANVESHA_MODEL_REGISTRY': str(catalog_path)})
            self.assertEqual(len(service.status().models), 2)
            for entry in entries:
                response = service.predict(png_bytes(), 'image/png', UUID(entry['model_version_id']))
                self.assertEqual(response.model_name, entry['architecture'])
                self.assertEqual(str(response.model_version_id), entry['model_version_id'])
            with self.assertRaises(ModelIdentityMismatchError):
                service.predict(png_bytes(), 'image/png', uuid4())
            entries[1]['model_version_id'] = str(uuid4())
            catalog_path.write_text(json.dumps(catalog), encoding='utf-8')
            invalid = InferenceService.from_environment({'NEUROANVESHA_MODEL_REGISTRY': str(catalog_path)})
            self.assertFalse(invalid.status().inference_available)
            self.assertIsNone(invalid.models)
        finally:
            catalog_path.unlink(missing_ok=True)
            for fixture in fixtures:
                fixture.cleanup()
