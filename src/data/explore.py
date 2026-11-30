from pathlib import Path
from collections import Counter
from torchvision.datasets import OxfordIIITPet

DATA_DIR = Path("data")

CLASS_NAMES = {0: "Cat", 1: "Dog"}

def explore_dataset(split: str):
    """Analyze the distribution of a dataset split"""

    dataset = OxfordIIITPet(
        root=DATA_DIR,
        split=split,
        target_types="binary-category",
        download=False
    )

    labels = []
    widths = []
    heights = []

    for image, label in dataset:
        labels.append(label)
        widths.append(image.width)
        heights.append(image.height)

    counts = Counter(labels)
    print(f"\n=== {split.upper()} Dataset ===")
    print(f"Total images: {len(dataset)}")

    for label, count in sorted(counts.items()):
        percentage = count / len(dataset) * 100

        print(
            f"{CLASS_NAMES[label]}: "
            f"{count} images ({percentage:.2f}%)"
        )

    print("\nImage Dimensions: ")
    print(f"Minimum width: {min(widths)}")
    print(f"Maximum width: {max(widths)}")
    print(f"Minimum height: {min(heights)}")
    print(f"Maximum height: {max(heights)}")

if __name__ == "__main__":
    explore_dataset("trainval")
    explore_dataset("test")