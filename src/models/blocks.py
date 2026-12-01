import torch
from torch import nn

class ConvBlock(nn.Module):
    """Reusable convolutional feature extraction block"""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

    def forward(self, x):
        return self.block(x)

if __name__ == "__main__":
    block = ConvBlock(3, 32)

    x = torch.randn(1, 3, 224, 224)

    with torch.no_grad():
        output = block(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)