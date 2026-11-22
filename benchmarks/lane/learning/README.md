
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

### Effect of image enhancement at inference

The epoch-10 checkpoint trained on 4,096 images was evaluated on the same
256 validation images for every method. Images were resized to 224 × 640
(height × width) before enhancement. The shared VisionLab adapter applied
gamma 0.6, global histogram equalization, or CLAHE (clip limit 4.0,
8 × 8 grid) to the lightness channel. All four modes used identical proxy
masks. The metrics pool pixel counts over the full subset.

| Input | Threshold | Precision | Recall | Dice | IoU |
|---|---:|---:|---:|---:|---:|
| Original | 0.8 | 0.4516 | 0.4131 | 0.4315 | 0.2751 |
| Gamma | 0.8 | 0.4447 | 0.4030 | 0.4228 | 0.2681 |
| Histogram equalization | 0.8 | 0.4644 | 0.3642 | 0.4082 | 0.2565 |
| CLAHE | 0.8 | 0.5061 | 0.2786 | 0.3593 | 0.2190 |

Original, Gamma and Histogram equalization each reached their highest
validation Dice at 0.8 among seven thresholds from 0.3 to 0.9 (step 0.1).
For CLAHE, lowering the threshold from 0.8 to 0.5 increased recall from
0.2786 to 0.3609 and Dice from 0.3593 to 0.3743. Precision fell from
0.5061 to 0.3887. Original had the highest Dice in this experiment.
Threshold selection and scoring used the same validation subset. The
reserved night-test split remains available for an independent evaluation.

To reproduce the fixed-threshold table from the repository root, run

```bash
python -m benchmarks.lane.learning.evaluate_enhancements
```

To repeat the threshold comparison, run

```bash
python -m benchmarks.lane.learning.evaluate_enhancements --thresholds 0.3 0.4 0.5 0.6 0.7 0.8 0.9
```

The evaluator uses the local `benchmarks/results/lane/learning/best_tiny_unet_4096_10e.pt`
checkpoint and samples `benchmarks/data/lane_dataset/list/val_gt.txt` with seed 43.
It prints two SHA-256 digests for comparison with this run.

| Run input | SHA-256 |
|---|---|
| Checkpoint | `cb3d7ef5628bc228fa92e489e930968ff83eeb2067ec8a4761f7372b764b8641` |
| Ordered validation image paths | `2fad3af97a60c232d61d203aa63c7f9e644799288c7091e87961924496e4d1c1` |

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
2. Freeze the inference configuration for the geometric and night-test comparisons.
3. Evaluate against existing geometric lane detector baselines.
4. Evaluate the frozen model on the reserved night-test split.
5. Investigate Raspberry Pi 5 and Hailo-8 deployment feasibility.

## Repository policy

CULane images, generated predictions, and model checkpoints
remain local and are excluded from Git.

Related issue: #87
