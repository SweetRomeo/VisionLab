
# Learning-Based Lane Detection Baseline

## Overview

This module implements an experimental Tiny U-Net baseline for
lane-marking segmentation using the CULane dataset.

The objective is to study learning-based lane detection, including
future comparisons under low-light conditions.

This is an offline research baseline, not a production-ready
vehicle lane detection system.

## Dataset

Dataset: CULane

Local dataset directory:
`benchmarks/data/lane_dataset/`

Available official split lists:

| Split | Images |
|---|---:|
| Training | 88,880 |
| Validation | 9,675 |
| Night test | 7,029 |

Training and validation samples are selected independently.
An initial audit found no shared video directories across
the train, validation, and night-test lists.

The night-test split is reserved for future holdout evaluation.

### Ground-truth masks

Binary segmentation masks are generated from CULane `.lines.txt`
polyline annotations.

- Original line thickness: 8 pixels
- Network input resolution: 224 x 640 (height x width)
- Image interpolation: INTER_AREA
- Mask interpolation: INTER_NEAREST
- Pixel values: 0 (background), 1 (lane)

These generated masks are proxy segmentation targets, not the
official CULane segmentation labels.

## Model

Architecture: Tiny U-Net

- Input: RGB image, 3 channels
- Output: single-channel segmentation logits
- Parameters: approximately 488,001
- Encoder-decoder with skip connections
- Batch normalization and ReLU activations

Training is performed on an NVIDIA RTX 5050 Laptop GPU.
Hailo-8 deployment has not yet been validated.

## Training configuration

- Optimizer: Adam
- Learning rate: 0.001
- Loss: weighted BCEWithLogitsLoss + soft Dice loss
- Positive class weight: 15.0
- Batch size: 4
- Training subset seed: 42
- Validation subset seed: 43
- Checkpoint selection: validation Dice at threshold 0.5

Example:

```bash
python -m benchmarks.lane.learning.train_tiny_unet \
  --train-samples 4096 \
  --val-samples 256 \
  --epochs 10 \
  --batch-size 4
```

## Experimental results

| Train samples | Val samples | Epochs | Best Dice at 0.5 |
|---:|---:|---:|---:|
| 128 | 64 | 5 | 0.1830 |
| 1,024 | 256 | 10 | 0.3435 |
| 4,096 | 256 | 10 | 0.4040 |

The 128-sample experiment used a smaller validation subset,
so its scores are not directly comparable.

### Validation threshold evaluation

The following results use the same 256-image validation subset.

| Training samples | Threshold | Precision | Recall | Dice | IoU |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.8 | 0.4187 | 0.3497 | 0.3811 | 0.2354 |
| 4,096 | 0.8 | 0.4516 | 0.4131 | 0.4315 | 0.2751 |

Threshold 0.8 produced the highest Dice among the evaluated
thresholds for the 4,096-sample checkpoint.

These are validation results, not final holdout-test results.

## Evaluation

Evaluate classification thresholds:

```bash
python -m benchmarks.lane.learning.evaluate_thresholds
```

Visualize predictions:

```bash
python -m benchmarks.lane.learning.visualize_predictions
```

## Current limitations

- False positives around vehicles and roadside structures
- Incomplete or fragmented lane predictions
- Degraded predictions under strong glare
- Proxy mask quality depends on annotation conversion
- Night-test performance has not been measured
- Hailo-8 compatibility and inference latency are unverified

## Planned work

1. Improve reproducibility and dataset validation.
2. Compare image enhancement methods on controlled splits.
3. Evaluate against existing geometric lane detector baselines.
4. Evaluate the frozen model on the reserved night-test split.
5. Investigate Raspberry Pi 5 and Hailo-8 deployment feasibility.

## Repository policy

CULane images, generated predictions, and model checkpoints
remain local and are excluded from Git.

Related issue: #87
