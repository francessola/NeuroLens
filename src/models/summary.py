import torch

from src.models.neurolensnet import NeuroLensNet

def count_parameters(module):
    """Count trainable parameters in a module"""

    return sum(
        p.numel()
        for p in module.parameters()
        if p.requires_grad
    )

def model_summary():
    """Display architecture dimensions and parameter counts"""

    model = NeuroLensNet()
    model.eval()

    x = torch.randn(1, 3, 224, 224)

    print("\n=== NeuroLensNet V1 - Model Summary ===")
    print("-" * 65)

    print(
        f"{'Layer':<25}"
        f"{'Output Shape':<25}"
        f"{'Parameters':>15}"
    )

    print("-" * 65)

    with torch.no_grad():
        for index, block in enumerate(model.features, start=1):

            x = block(x)
            params = count_parameters(block)

            print(
                f"{'ConvBlock ' + str(index):<25}"
                f"{str(list(x.shape)):<25}"
                f"{params:>15,}"
            )

        x = model.classifier(x)
        params = count_parameters(model.classifier)

        print(
            f"{'Classification Head':<25}"
            f"{str(list(x.shape)):<25}"
            f"{params:>15,}"
        )

    total_params = count_parameters(model)

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    parameter_memory = parameter_bytes / (1024 ** 2)

    print("-" * 65)

    print(f"Total trainable parameters: {total_params:,}")
    print(f"Parameter memory: {parameter_memory:.2f} MiB")

if __name__ == "__main__":
    model_summary()