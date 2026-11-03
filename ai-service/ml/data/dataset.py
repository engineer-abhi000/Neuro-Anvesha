"""PyTorch dataset for validated, external manifest records."""

from __future__ import annotations

from typing import Callable

from PIL import Image, UnidentifiedImageError
from torch import Tensor
from torch.utils.data import Dataset

from ml.data.manifest import ManifestRecord, SPLITS


class ImageDecodeError(RuntimeError):
    """Raised when a previously validated image cannot be decoded at access time."""


class BrainTumorDataset(Dataset[tuple[Tensor, int]]):
    """One split of the four-class MRI dataset, without patient-level claims."""

    def __init__(
        self,
        records: list[ManifestRecord],
        *,
        split: str,
        class_names: tuple[str, ...],
        transform: Callable[[Image.Image], Tensor],
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {list(SPLITS)}")
        self.records = [record for record in records if record.split == split]
        if not self.records:
            raise ValueError(f"Manifest contains no records for split {split!r}")
        self.split = split
        self.class_to_index = {name: index for index, name in enumerate(class_names)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        record = self.records[index]
        try:
            with Image.open(record.image_path) as source:
                source.load()
                image = source.copy()
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise ImageDecodeError(
                f"Could not decode sample_id={record.sample_id} at {record.image_path}: {exc}"
            ) from exc

        try:
            image_tensor = self.transform(image)
        except Exception as exc:
            raise ImageDecodeError(
                f"Preprocessing failed for sample_id={record.sample_id} at {record.image_path}: {exc}"
            ) from exc
        label = self.class_to_index[record.canonical_label]
        return image_tensor, label
