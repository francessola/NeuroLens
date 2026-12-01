import time
import torch
from torch import nn

from src.models.neurolensnet import NeuroLensNet
from src.data.dataloaders import create_dataloaders
from src.utils.device import get_device

def validate_xpu():
    """Validate a complete training step on Intel XPU"""

    device = get_device()

    if device.type != "xpu":
        raise RuntimeError("Intel XPU is not availabe")

    print("\n=== NeuroLensNet XPU Validation ===")
    print("Device:", device)
    print("GPU:", torch.xpu.get_device_name(0))

    model = NeuroLensNet().to(device)
    model.train()

    train_loader, _, _ = create_dataloaders()
    images, labels = next(iter(train_loader))

    images = images[:8].to(device)
    labels = labels[:8].to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    initial_weights = [
        p.detach().clone()
        for p in model.parameters()
    ]
    optimizer.zero_grad()

    torch.xpu.synchronize()
    start_time = time.perf_counter()

    logits = model(images)
    loss = criterion(logits, labels)

    assert torch.isfinite(loss).item()

    loss.backward()

    gradients_valid = all(
        p.grad is not None
        and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.requires_grad
    )

    assert gradients_valid

    optimizer.step()

    torch.xpu.synchronize()
    elapsed_time = time.perf_counter() - start_time

    weights_updated = any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            initial_weights,
            model.parameters()
        )
    )

    assert weights_updated
    assert logits.device.type == "xpu"
    assert logits.shape == (8, 2)

    print("\n=== Training Step Results ===")

    print("Images device:", images.device)
    print("Model device:", next(model.parameters()).device)
    print("Logits device:", logits.device)

    print("Input shape:", images.shape)
    print("Output shape:", logits.shape)

    print(f"Loss: {loss.item():.4f}")
    print("Gradients valid:", gradients_valid)
    print("Weights updated:", weights_updated)

    print(f"Execution time: {elapsed_time:.4f} seconds")

    print("\nXPU training step validation: PASSED")


if __name__ == "__main__":
    validate_xpu()
