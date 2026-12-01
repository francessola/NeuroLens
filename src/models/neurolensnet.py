import torch
from torch import nn

from src.models.blocks import ConvBlock
from src.models.classifier import ClassificationHead

class NeuroLensNet(nn.Module):
    """Custom convolutional neural network for image classification"""

    def __init__(self, num_classes=2, dropout=0.3):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256)
        )

        self.classifier = ClassificationHead(
            in_channels=256,
            hidden_features=128,
            num_classes=num_classes,
            dropout=dropout
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)

        return x

if __name__ == "__main__":
    model = NeuroLensNet()
    model.eval()

    x = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        features = model.features(x)
        output = model(x)

    print("\n=== NeuroLensNet V1 ===")

    print("Input shape:", x.shape)
    print("Feature shape:", features.shape)
    print("Output shape:", output.shape)

    print("\nClassification logits:")
    print(output)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", parameters)