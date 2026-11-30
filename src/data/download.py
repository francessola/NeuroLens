from pathlib import Path
from torchvision.datasets import OxfordIIITPet

DATA_DIR = Path("data")

def download_dataset():
    """Download the Oxford-IIIT Pet dataset"""

    print("Downloading Oxford-IIIT Pet dataset...")

    trainval_dataset = OxfordIIITPet(
        root=DATA_DIR,
        split="trainval",
        target_types="binary-category",
        download=True
    )

    test_dataset = OxfordIIITPet(
        root=DATA_DIR,
        split="test",
        target_types="binary-category",
        download=True
    )

    print("\n=== Dataset Information ===")
    print(f"Train/Validation images: {len(trainval_dataset)}")
    print(f"Test images: {len(test_dataset)}")
    print(f"Total images: {len(trainval_dataset) + len(test_dataset)}")

    print("\nDataset ready")

if __name__ == "__main__":
    download_dataset()