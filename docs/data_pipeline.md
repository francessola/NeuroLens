# NeuroLens — Data Engineering

## Overview

Phase 2 establishes a reproducible data pipeline for binary image classification using the Oxford-IIIT Pet Dataset.

The pipeline handles dataset acquisition, exploratory data analysis, visualization, stratified splitting, image preprocessing, data augmentation, and batch loading.

## Dataset

- Source: Oxford-IIIT Pet Dataset
- Total images: 7,349
- Original breeds: 37
- Classification task: Binary image classification
- Class 0: Cat
- Class 1: Dog

## Dataset Distribution

| Class | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| Cat | 950 | 238 | 1,183 | 2,371 |
| Dog | 1,994 | 498 | 2,486 | 4,978 |
| Total | 2,944 | 736 | 3,669 | 7,349 |

The dataset presents a class imbalance of approximately 2.1 dog images per cat image.

A majority-class classifier would achieve approximately 67.76% test accuracy without learning meaningful visual features. Therefore, future evaluation will include class-specific metrics and balanced accuracy.

## Dataset Visualization

![Dataset Samples](../assets/dataset_samples.png)

## Implemented Modules

| File | Responsibility |
|---|---|
| `src/data/download.py` | Dataset acquisition |
| `src/data/explore.py` | Exploratory data analysis |
| `src/data/visualize.py` | Dataset sample visualization |
| `src/data/split.py` | Custom stratified splitting |
| `src/data/transforms.py` | Image preprocessing and augmentation |
| `src/data/dataloaders.py` | Dataset batching and loading |
| `configs/dataset_splits.json` | Reproducible dataset indices |
| `tests/test_data_pipeline.py` | Automated pipeline validation |

## Stratified Splitting

A custom stratified splitting algorithm was implemented using Python's standard library.

The official trainval dataset was divided into 80% training and 20% validation while preserving class proportions.

The official test dataset remains unchanged.

- Random seed: 42
- Training/validation overlap: None
- Missing indices: None

## Image Preprocessing

- Input resolution: 224 × 224
- Color channels: RGB
- Tensor format: CHW
- Data type: float32
- Pixel range: [0, 1]

## Data Augmentation

Training transformations include:

- Random resized cropping
- Random horizontal flipping
- Random rotation up to 15 degrees
- Brightness, contrast, and saturation variations

Validation and testing use deterministic resizing and center cropping.

## DataLoader Configuration

| Parameter | Value |
|---|---|
| Batch size | 32 |
| Number of workers | 0 |
| Training batches | 92 |
| Validation batches | 23 |
| Testing batches | 115 |
| Training shuffle | Enabled |
| Evaluation shuffle | Disabled |
| Label data type | int64 |

## Automated Validation

Test results recorded on November 30, 2026.

| Test | Result |
|---|---|
| Split integrity | PASS |
| Split reproducibility | PASS |
| Dataset sizes | PASS |
| Batch format | PASS |
| Evaluation determinism | PASS |

**Final result: 5 passed in 3.68 seconds.**

## Technical Challenges

Windows Application Control blocked a compiled SciPy component during Scikit-learn initialization.

To continue development without disabling security protections, a custom stratified splitting algorithm was implemented.

The SciPy compatibility issue remains unresolved.

## Future Considerations

- Class imbalance mitigation during training.
- Channel-wise image normalization.
- DataLoader performance optimization.
- Expanded automated test coverage.
- SciPy compatibility investigation.

## Status

Phase 2 — Data Engineering: Completed.

The initial data pipeline has been implemented and validated. It is ready for integration with the custom NeuroLensNet architecture.