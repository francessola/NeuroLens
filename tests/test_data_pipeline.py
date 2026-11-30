
import json
import torch

from pathlib import Path
from src.data.dataloaders import create_dataloaders
from src.data.split import stratified_split


def test_split_integrity():
    """Verify that dataset splits do not overlap."""

    path = Path("configs/dataset_splits.json")

    with open(path, "r") as file:
        splits = json.load(file)

    train = splits["train_indices"]
    val = splits["val_indices"]

    assert len(train) == 2944
    assert len(val) == 736

    assert len(set(train)) == len(train)
    assert len(set(val)) == len(val)

    assert set(train).isdisjoint(val)
    assert set(train + val) == set(range(3680))


def test_split_reproducibility():
    """Verify that stratified splitting is reproducible."""

    labels = [0] * 100 + [1] * 200

    first_split = stratified_split(labels)
    second_split = stratified_split(labels)

    assert first_split == second_split

    train, val = first_split

    assert len(train) == 240
    assert len(val) == 60

    assert sum(labels[i] == 0 for i in val) == 20
    assert sum(labels[i] == 1 for i in val) == 40


def test_dataset_sizes():
    """Verify the size of each dataset."""

    train, val, test = create_dataloaders()

    assert len(train.dataset) == 2944
    assert len(val.dataset) == 736
    assert len(test.dataset) == 3669

    assert len(train) == 92
    assert len(val) == 23
    assert len(test) == 115


def test_batch_format():
    """Verify tensor shapes, types and values."""

    loaders = create_dataloaders()

    for loader in loaders:

        images, labels = next(iter(loader))

        assert images.shape == (32, 3, 224, 224)
        assert labels.shape == (32,)

        assert images.dtype == torch.float32
        assert labels.dtype == torch.int64

        assert torch.isfinite(images).all()

        assert images.min().item() >= 0.0
        assert images.max().item() <= 1.0

        assert torch.all((labels == 0) | (labels == 1))


def test_eval_determinism():
    """Verify that evaluation transformations are deterministic."""

    _, val, test = create_dataloaders()

    for loader in (val, test):

        image1, label1 = loader.dataset[0]
        image2, label2 = loader.dataset[0]

        assert torch.equal(image1, image2)
        assert label1 == label2
