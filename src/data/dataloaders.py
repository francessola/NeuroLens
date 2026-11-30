from pathlib import Path
import json
import torch

from torch.utils.data import DataLoader, Subset
from torchvision.datasets import OxfordIIITPet

from src.data.transforms import (get_train_transforms, get_eval_transforms)

DATA_DIR = Path("data")
CONFIG_DIR = Path("configs")

BATCH_SIZE = 32
NUM_WORKERS = 0
SEED = 42

def create_dataloaders():
    """Create traning, validation and test DataLoaders"""

    with open(CONFIG_DIR / "dataset_splits.json", "r") as file:
        splits = json.load(file)

    train_dataset = OxfordIIITPet(
        root=DATA_DIR,
        split="trainval",
        target_types="binary-category",
        transform=get_train_transforms(),
        download=False
    )

    val_dataset = OxfordIIITPet(
        root=DATA_DIR,
        split="trainval",
        target_types="binary-category",
        transform=get_eval_transforms(),
        download=False
    )

    test_dataset = OxfordIIITPet(
        root=DATA_DIR,
        split="test",
        target_types="binary-category",
        transform=get_eval_transforms(),
        download=False
    )

    train_subset = Subset(
        train_dataset,
        splits["train_indices"]
    )

    val_subset = Subset(
        val_dataset,
        splits["val_indices"]
    )

    generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    train_loader, val_loader, test_loader = create_dataloaders()

    print("\n=== NeuroLens DataLoaders ===")

    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Testing batches: {len(test_loader)}")

    images, labels = next(iter(train_loader))

    print("\n=== Batch Information ===")
    print(f"Images shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Images dtype: {images.dtype}")
    print(f"Labels dtype: {labels.dtype}")

    print("\nDataLoaders ready")
