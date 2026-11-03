"""Manifest-backed dataset and DataLoader factories."""

from __future__ import annotations

import random

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from ml.config import AppConfig
from ml.data.dataset import BrainTumorDataset
from ml.data.manifest import SPLITS, load_manifest
from ml.preprocessing.transforms import ImageTransformConfig, build_transforms


def _seed_worker(worker_id: int) -> None:
    """Seed Python's worker RNG from PyTorch's deterministic worker seed."""
    del worker_id  # PyTorch assigns a distinct initial seed to each worker.
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)


def _validated_records(config: AppConfig):
    manifest_path = config.dataset.manifest_path
    if not manifest_path:
        raise ValueError(
            "No dataset manifest configured; set NEUROANVESHA_DATASET_MANIFEST to an external manifest CSV"
        )
    return load_manifest(manifest_path, class_names=config.experiment.class_names)


def _transforms(config: AppConfig):
    transform_config = ImageTransformConfig(
        width=config.experiment.image_width,
        height=config.experiment.image_height,
        mean=config.preprocessing.normalization_mean,
        std=config.preprocessing.normalization_std,
    )
    return build_transforms(
        transform_config,
        horizontal_flip_probability=config.preprocessing.training_horizontal_flip_probability,
    )


def create_dataset(config: AppConfig, split: str) -> BrainTumorDataset:
    """Load and validate one split using the configured deterministic pipeline."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    return create_datasets(config, (split,))[split]


def create_datasets(
    config: AppConfig,
    splits: tuple[str, ...] = SPLITS,
) -> dict[str, BrainTumorDataset]:
    """Validate a manifest once and build one or more requested split datasets."""
    if not splits or len(set(splits)) != len(splits) or any(split not in SPLITS for split in splits):
        raise ValueError(f"splits must be unique values from {list(SPLITS)}")
    records = _validated_records(config)
    training_transform, evaluation_transform = _transforms(config)
    datasets: dict[str, BrainTumorDataset] = {}
    for split in splits:
        datasets[split] = BrainTumorDataset(
            records,
            split=split,
            class_names=config.experiment.class_names,
            transform=training_transform if split == "train" else evaluation_transform,
        )
    return datasets


def _make_dataloader(config: AppConfig, dataset: Dataset, split: str) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(config.experiment.random_seed)
    return DataLoader(
        dataset,
        batch_size=config.data_loader.batch_size,
        shuffle=(split == "train"),
        num_workers=config.data_loader.num_workers,
        pin_memory=config.data_loader.pin_memory,
        drop_last=config.data_loader.drop_last if split == "train" else False,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def create_dataloaders(
    config: AppConfig,
    splits: tuple[str, ...] = SPLITS,
    *,
    training_sample_limit: int | None = None,
) -> dict[str, DataLoader]:
    """Build several split loaders after one full manifest validation pass."""
    if training_sample_limit is not None and training_sample_limit <= 0:
        raise ValueError("training_sample_limit must be positive")
    datasets = create_datasets(config, splits)
    loaders: dict[str, DataLoader] = {}
    for split, dataset in datasets.items():
        loader_dataset: Dataset = dataset
        if split == "train" and training_sample_limit is not None:
            sample_count = min(training_sample_limit, len(dataset))
            loader_dataset = Subset(dataset, range(sample_count))
        loaders[split] = _make_dataloader(config, loader_dataset, split)
    return loaders


def create_dataloader(config: AppConfig, split: str) -> DataLoader:
    """Create one reproducible loader; only the training split is shuffled."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    return create_dataloaders(config, (split,))[split]
