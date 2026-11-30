from pathlib import Path
import random
import matplotlib.pyplot as plt
from torchvision.datasets import OxfordIIITPet

DATA_DIR = Path("data")
ASSETS_DIR = Path("assets")

CLASS_NAMES = {0: "Cat", 1: "Dog"}

def visualize_samples():
    """Display random samples from the dataset"""

    dataset = OxfordIIITPet(
        root=DATA_DIR,
        split="trainval",
        target_types="binary-category",
        download=False
    )

    random.seed(42)

    indices = random.sample(range(len(dataset)), 12)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    fig.suptitle(
        "NeuroLens | Dataset Exploration",
        fontsize=20,
        fontweight="bold"
    )

    for ax, index in zip(axes.flat, indices):
        image, label = dataset[index]

        ax.imshow(image)
        ax.set_title(
            CLASS_NAMES[label],
            fontsize=12,
            fontweight="bold",
            pad=10
            )
        ax.axis("off")

    fig.subplots_adjust(
            top=0.88,
            bottom=0.04,
            left=0.03,
            right=0.97,
            hspace=0.40,
            wspace=0.15
        )

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        ASSETS_DIR / "dataset_samples.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

if __name__ == "__main__":
    visualize_samples()