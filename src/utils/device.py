import torch

def get_device() -> torch.device:
    """Select the best available computing device"""

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")

    return torch.device("cpu")

def get_device_info() -> dict:
    """Return information about the selected device"""

    device = get_device()

    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)

    elif device.type == "xpu":
        name = torch.xpu.get_device_name(0)

    else:
        name = "CPU"

    return {
        "device": str(device),
        "name": name,
        "pytorch_version": torch.__version__,
        "accelerated": device.type != "cpu"
    }

if __name__ == "__main__":
    info = get_device_info()

    print("\n=== NeuroLens System Information ===")

    for key, value in info.items():
        print(f"{key}: {value}")