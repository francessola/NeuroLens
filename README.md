# NeuroLens

**Deep Learning, Computer Vision & Adversarial Robustness Platform**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

## Overview

NeuroLens is an independent computer vision project focused on designing, training, evaluating, and deploying a custom convolutional neural network from scratch.

The project aims to combine deep learning, interactive model analysis, explainable AI, and adversarial robustness within a modular and accessible platform.

Its core architecture, NeuroLensNet, will be developed and trained without pretrained weights, allowing full control over its architecture, training pipeline, and optimization process.

## Project Objectives

- Design and train a custom convolutional neural network.
- Develop a reproducible image classification pipeline.
- Benchmark model performance against established architectures.
- Build an interactive dashboard for image classification and model analysis.
- Explore explainable AI through feature visualization and Grad-CAM.
- Evaluate model robustness against image perturbations and adversarial attacks.
- Support hardware acceleration across compatible computing devices.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| PyTorch | Deep learning |
| Torchvision | Image processing and datasets |
| Streamlit | Interactive dashboard |
| Plotly | Interactive visualizations |
| Scikit-learn | Model evaluation |
| NumPy and Pandas | Numerical and data analysis |
| Pytest | Automated testing |

## Hardware Acceleration

NeuroLens includes an automatic device selection module supporting:

- CUDA-compatible GPUs
- Intel XPU-compatible GPUs
- CPU fallback

Initial development environment:

- Intel Core Ultra X7 358H
- Intel Arc B390 GPU
- 16 GB RAM
- Windows
- Python 3.12.10
- PyTorch 2.15.0+xpu

GPU detection, matrix multiplication, and gradient computation have been successfully validated on Intel XPU.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/francessola/NeuroLens.git
cd NeuroLens
```

Create and activate a virtual environment using Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install PyTorch and Torchvision according to your hardware using the official PyTorch installation instructions.

For compatible Intel XPU devices:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
```

Install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

Verify hardware detection:

```powershell
python -m src.utils.device
```

## Dataset Exploration

![NeuroLens Dataset Samples](assets/dataset_samples.png)

For detailed information about the data pipeline,
see [Data Engineering Documentation](docs/data_pipeline.md).

## NeuroLensNet V1

A lightweight custom convolutional neural network built from scratch using PyTorch.

| Specification | Value |
|---|---|
| Input resolution | 224 × 224 RGB |
| Convolutional blocks | 4 |
| Trainable parameters | 422,050 |
| Parameter memory | 1.61 MiB (FP32) |
| Output classes | 2 |
| Intel XPU compatibility | Validated |
| Automated tests | 12/12 passed |
| Training status | Pending |

### Architecture

```text
Input (3 × 224 × 224)
        ↓
ConvBlock 1 (32 × 112 × 112)
        ↓
ConvBlock 2 (64 × 56 × 56)
        ↓
ConvBlock 3 (128 × 28 × 28)
        ↓
ConvBlock 4 (256 × 14 × 14)
        ↓
Global Average Pooling
        ↓
Fully Connected (256 → 128)
        ↓
ReLU + Dropout
        ↓
Fully Connected (128 → 2)
        ↓
Classification Logits
```

For detailed architecture specifications and validation results, see [Model Architecture Documentation](docs/model_architecture.md).

## Development Roadmap

- [x] Phase 1 — Project Setup and Hardware Validation
- [x] Phase 2 — Data Engineering
- [ ] Phase 3 — NeuroLensNet Architecture
- [ ] Phase 4 — Training and Optimization
- [ ] Phase 5 — Evaluation and Benchmarking
- [ ] Phase 6 — Interactive Dashboard
- [ ] Phase 7 — Explainable AI
- [ ] Phase 8 — Adversarial Robustness
- [ ] Phase 9 — Software Testing
- [ ] Phase 10 — Documentation and Deployment

## Project Status

NeuroLens is currently in active development. Model architectures, experimental results, and application features will be documented as implementation progresses.

## License

This project is licensed under the MIT License.
