"""Verify every configured demo model through the frontend's application API."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from uuid import uuid4
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--api-url', default='http://127.0.0.1:5173/api/v1')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite results')
    assert hashlib.sha256(args.manifest.read_bytes()).hexdigest() == 'e508dcd8b329473073a63e276d0a000e9a0582b18571291a0c776fb4f04183ac'
    rows = list(csv.DictReader(args.manifest.open()))
    sample = next(r for r in rows if r['sample_id'] == '0c3c75b041df64970bf7')
    assert sample['split'] == 'validation'
    assert not any(r['file_sha256'] == sample['file_sha256'] for r in rows if r['split'] == 'test')
    image = Path(sample['image_path']).read_bytes()
    assert hashlib.sha256(image).hexdigest() == sample['file_sha256']
    catalog = json.loads((Path(__file__).resolve().parents[1] / 'configs/demo-serving.json').read_text())

    def request(path, body=None, content_type='application/json'):
        with urlopen(Request(args.api_url + path, data=body, headers={'Content-Type': content_type}), timeout=65) as response:
            return json.load(response)

    boundary = uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="validation-demo.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()
            + image + f'\r\n--{boundary}--\r\n'.encode())
    study = request('/studies', body, 'multipart/form-data; boundary=' + boundary)
    results = []
    for entry in catalog['models']:
        started = time.perf_counter()
        run = request('/classifications', json.dumps({'studyId': study['id'], 'modelVersionId': entry['model_version_id']}).encode())
        deadline = time.monotonic() + 65
        while time.monotonic() < deadline:
            run = request('/classifications/' + run['runId'])
            if run['status'] in ('succeeded', 'failed'):
                break
            time.sleep(0.05)
        elapsed = (time.perf_counter() - started) * 1000
        assert run['status'] == 'succeeded', run
        assert run['modelVersionId'] == entry['model_version_id']
        scores = run['result']['classScores']
        assert [s['class'] for s in scores] == ['glioma', 'meningioma', 'pituitary_tumor', 'no_tumor']
        assert abs(sum(s['score'] for s in scores) - 1) < 1e-4
        results.append({'architecture': entry['architecture'], 'version': entry['version'], 'analysis': run,
                        'client_request_and_poll_ms': elapsed,
                        'server_job_ms': (datetime.fromisoformat(run['completedAt'].replace('Z', '+00:00')) - datetime.fromisoformat(run['createdAt'].replace('Z', '+00:00'))).total_seconds() * 1000})
    report = {'sample_id': sample['sample_id'], 'label': sample['canonical_label'], 'split': sample['split'],
              'image_sha256': sample['file_sha256'], 'results': results,
              'timing_note': 'App job and client polling timings include application overhead; separate from model-only benchmark.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
