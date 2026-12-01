import torch
from torch import nn

class ClassificationHead(nn.Module):
    """Convert extracted features into classification logits"""

    def __init__(self, in_channels=256, hidden_features=128, num_classes=2, dropout=0.3):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Linear(in_channels, hidden_features),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_features, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)

if __name__ == "__main__":
    classifier = ClassificationHead()
    classifier.eval()

    x = torch.randn(4, 256, 14, 14)

    with torch.no_grad():
        output = classifier(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print("\nClassification logits:")
    print(output)

    parameters = sum(
        p.numel()
        for p in classifier.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", parameters)