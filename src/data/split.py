
from pathlib import Path
from collections import Counter
from torchvision.datasets import OxfordIIITPet
import random
import json

DATA_DIR = Path("data")
CONFIG_DIR = Path("configs")

SEED = 42
VALIDATION_SIZE = 0.20

CLASS_NAMES = {0: "Cat", 1: "Dog"}


def stratified_split(labels):
    """Split indices while preserving class proportions."""

    rng = random.Random(SEED)

    train_indices = []
    val_indices = []

    for label in sorted(set(labels)):

        class_indices = [
            i for i, value in enumerate(labels)
            if value == label
        ]

        rng.shuffle(class_indices)

        val_count = round(
            len(class_indices) * VALIDATION_SIZE
        )

        val_indices.extend(class_indices[:val_count])
        train_indices.extend(class_indices[val_count:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    return train_indices, val_indices


def create_splits():
    """Create reproducible stratified dataset splits."""

    dataset = OxfordIIITPet(
        root=DATA_DIR,
        split="trainval",
        target_types="binary-category",
        download=False
    )

    labels = [label for _, label in dataset]

    train_indices, val_indices = stratified_split(labels)

    assert not set(train_indices).intersection(val_indices)

    assert len(train_indices) + len(val_indices) == len(dataset)

    assert set(train_indices + val_indices) == set(range(len(dataset)))

    splits = {
        "seed": SEED,
        "train_indices": train_indices,
        "val_indices": val_indices
    }

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_DIR / "dataset_splits.json", "w") as file:
        json.dump(splits, file, indent=4)

    print("\n=== NeuroLens Dataset Splits ===")

    for name, subset in [
        ("Training", train_indices),
        ("Validation", val_indices)
    ]:
        counts = Counter(labels[i] for i in subset)

        print(f"\n{name}: {len(subset)} images")

        for label, count in sorted(counts.items()):
            percentage = count / len(subset) * 100

            print(
                f"{CLASS_NAMES[label]}: "
                f"{count} ({percentage:.2f}%)"
            )

    print("\nSplit overlap: None")
    print("Splits saved to configs/dataset_splits.json")


if __name__ == "__main__":
    create_splits()
