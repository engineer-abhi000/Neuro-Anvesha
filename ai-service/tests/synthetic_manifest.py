"""Synthetic PNG and manifest fixtures using only the existing tests directory."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw

from ml.data.manifest import REQUIRED_COLUMNS

LABELS = ("glioma", "meningioma", "pituitary_tumor", "no_tumor")
SPLITS = ("train", "validation", "test")


class SyntheticManifest:
    """Owns unique temporary files in the already-existing tests directory.

    New temporary directories are not permitted in this sandbox, so fixtures
    use flat unique filenames and remove only files created by this instance.
    """

    def __init__(self) -> None:
        self.root = Path(__file__).resolve().parent
        self.token = uuid4().hex
        self.manifest_path = self.root / f".m2-synthetic-{self.token}-manifest.csv"
        self.created_paths: list[Path] = [self.manifest_path]
        self.rows: list[dict[str, str]] = []

    def __enter__(self) -> SyntheticManifest:
        try:
            for split_index, split in enumerate(SPLITS):
                for label_index, label in enumerate(LABELS):
                    sample_id = f"synthetic-{split}-{label}"
                    image_path = self.root / f".m2-synthetic-{self.token}-{split}-{label_index}.png"
                    self.created_paths.append(image_path)
                    image = Image.new(
                        "RGB",
                        (13, 9),
                        (20 + label_index * 40, 30 + split_index * 50, 80 + label_index * 15),
                    )
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((8, 1, 11, 4), fill=(255, 255, 255))
                    image.save(image_path, format="PNG")
                    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                    self.rows.append(
                        {
                            "manifest_schema_version": "1",
                            "dataset_version": "synthetic-v1",
                            "sample_id": sample_id,
                            "image_path": str(image_path),
                            "canonical_label": label,
                            "split": split,
                            "file_sha256": digest,
                        }
                    )
            self.write_rows(self.rows)
        except Exception:
            self.cleanup()
            raise
        return self

    def write_rows(self, rows: list[dict[str, str]]) -> None:
        with self.manifest_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=REQUIRED_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    def cleanup(self) -> None:
        for path in reversed(self.created_paths):
            if path.exists():
                path.unlink()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.cleanup()
