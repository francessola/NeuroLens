import torch 
from torch import nn

from src.models.neurolensnet import NeuroLensNet
from src.data.dataloaders import create_dataloaders

CLASS_NAMES = {0: "Cat", 1: "Dog"}

def validate_forward_pass():
    """Validate NeuroLensNet using real dataset images"""

    model = NeuroLensNet()
    model.eval()

    _, val_loader, _ = create_dataloaders()

    images, labels = next(iter(val_loader))

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(logits, dim=1)
        loss = criterion(logits, labels)

    assert logits.shape == (images.shape[0], 2)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(images.shape[0]),
        atol=1e-6
    )

    print("\n=== NeuroLensNet Forward Pass Validation ===")

    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Logits shape:", logits.shape)
    print("Probabilities shape:", probabilities.shape)
    print("Predictions shape:", predictions.shape)

    print(f"\nInitial loss: {loss.item():.4f}")

    print("\n=== Sample Predictions ===")

    for i in range(5):
        actual = CLASS_NAMES[labels[i].item()]

        predicted = CLASS_NAMES[predictions[i].item()]

        confidence = probabilities[i].max().item() * 100

        print(
            f"Image {i + 1}: "
            f"Actual={actual} | "
            f"Predicted={predicted} | "
            f"Confidence={confidence:.2f}%"
        )

    print("\nForward pass validation: PASSED")


if __name__ == "__main__":
    validate_forward_pass()