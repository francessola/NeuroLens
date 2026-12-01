# NeuroLensNet V1 — Model Architecture

## 1. Overview

NeuroLensNet V1 is a custom convolutional neural network developed from scratch using PyTorch for binary image classification. The model is designed to distinguish between cats and dogs using the Oxford-IIIT Pet Dataset.

The architecture uses randomly initialized weights and does not rely on pretrained models or transfer learning.

## 2. Architecture Design

The network consists of four convolutional feature extraction blocks followed by a classification head.

Each convolutional block contains:

- 2D Convolution (3 × 3 kernel, stride 1, padding 1)
- Batch Normalization
- ReLU activation
- Max Pooling (2 × 2, stride 2)

The classification head consists of:

- Global Average Pooling
- Flatten
- Fully Connected Layer (256 → 128)
- ReLU activation
- Dropout (0.3)
- Fully Connected Layer (128 → 2)

The final layer produces raw classification logits compatible with PyTorch's CrossEntropyLoss.

## 3. Architecture Summary

| Layer | Output Shape | Trainable Parameters |
|---|---|---:|
| Input | [N, 3, 224, 224] | 0 |
| ConvBlock 1 | [N, 32, 112, 112] | 928 |
| ConvBlock 2 | [N, 64, 56, 56] | 18,560 |
| ConvBlock 3 | [N, 128, 28, 28] | 73,984 |
| ConvBlock 4 | [N, 256, 14, 14] | 295,424 |
| Classification Head | [N, 2] | 33,154 |
| **Total** | | **422,050** |

Parameter memory: approximately 1.61 MiB using FP32.

This estimate excludes intermediate activations, gradients, optimizer states, and non-parameter buffers.

## 4. Design Decisions

- Modular convolutional blocks improve maintainability and reusability.
- Batch Normalization supports training stability.
- Max Pooling progressively reduces spatial dimensions.
- Global Average Pooling reduces the number of classification parameters.
- Dropout provides regularization during training.
- Raw logits are returned for numerical compatibility with CrossEntropyLoss.

## 5. Forward Pass Validation

The model was validated using a batch of 32 real images from the validation dataset.

| Metric | Result |
|---|---|
| Input shape | [32, 3, 224, 224] |
| Logits shape | [32, 2] |
| Probability shape | [32, 2] |
| Prediction shape | [32] |
| Initial loss | 0.6882 |
| Finite outputs | PASS |
| Probability normalization | PASS |

Validation status: PASSED.

The model was untrained during this validation. Predictions do not represent trained classification performance.

## 6. Intel XPU Compatibility

A complete training step was successfully executed using Intel GPU acceleration.

### Hardware and Environment

- Operating System: Windows
- GPU: Intel Arc B390
- Framework: PyTorch with XPU support
- Batch size: 8
- Optimizer: Adam
- Learning rate: 0.001

### Validation Results

| Operation | Result |
|---|---|
| GPU model allocation | PASS |
| GPU tensor allocation | PASS |
| Forward propagation | PASS |
| Loss calculation | PASS |
| Backpropagation | PASS |
| Gradient validation | PASS |
| Parameter updates | PASS |
| Training loss | 0.7058 |
| Execution time | 2.1882 seconds |

Validation status: PASSED.

The execution time represents a single training step and is not a formal performance benchmark.

## 7. Automated Testing

Validation date: November 30, 2026.

| Test | Status |
|---|---|
| Convolutional block | PASS |
| Classification head | PASS |
| Model output shape | PASS |
| Parameter count | PASS |
| Finite outputs | PASS |
| Evaluation determinism | PASS |
| Training step | PASS |

Model test suite: 7 passed in 2.88 seconds.

Combined project test suite: 12 passed in 3.36 seconds.

## 8. Implementation Files

| File | Responsibility |
|---|---|
| src/models/blocks.py | Reusable convolutional blocks |
| src/models/classifier.py | Classification head |
| src/models/neurolensnet.py | Complete CNN architecture |
| src/models/summary.py | Architecture and parameter analysis |
| src/models/validate.py | Real-image forward pass validation |
| src/models/validate_xpu.py | Intel XPU training step validation |
| tests/test_model.py | Automated architecture tests |

## 9. Current Limitations

- Full training has not yet been performed.
- Classification accuracy and generalization remain unmeasured.
- Full-epoch GPU performance has not been evaluated.
- Robustness against adversarial perturbations has not been evaluated.
- Comparison against ResNet18 remains pending.

## 10. Next Steps

Phase 4 will focus on implementing the training pipeline, experiment configuration, validation metrics, checkpoint management, and training NeuroLensNet from scratch.

**Phase 3 Status: Architecture implementation and validation completed.**