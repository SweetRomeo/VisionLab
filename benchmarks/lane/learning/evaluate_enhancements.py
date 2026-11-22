"""Compare inference-time image enhancement on the frozen CULane validation subset."""

import argparse
import hashlib
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from benchmarks.lane.learning.culane_segmentation_dataset import (
    CulaneSegmentationDataset,
)
from benchmarks.lane.learning.tiny_unet import TinyUNet
from tools.image_enhancement_api.enhancement_adapter import enhance_frame


ROOT = Path("benchmarks/data/lane_dataset")
CHECKPOINT = Path("benchmarks/results/lane/learning/best_tiny_unet_4096_10e.pt")
ALGORITHMS = ("original", "gamma", "histogram", "clahe")


def prepare_batch(images, algorithm):
    processed = []
    for image in images:
        rgb = image.permute(1, 2, 0).numpy()
        rgb_uint8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
        enhanced = enhance_frame(bgr, algorithm)
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        processed.append((enhanced_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(processed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--thresholds", nargs="+", type=float, default=[0.8],
        help="Segmentation probability thresholds (default: 0.8).",
    )
    args = parser.parse_args()
    if any(not 0 < value < 1 for value in args.thresholds):
        parser.error("Each threshold must be between 0 and 1, exclusive.")
    thresholds = sorted(set(args.thresholds))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model = TinyUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = CulaneSegmentationDataset(
        root=ROOT, list_file=ROOT / "list/val_gt.txt", image_size=(224, 640)
    )
    indices = random.Random(43).sample(range(len(dataset)), 256)
    paths = [dataset.samples[i][0].relative_to(ROOT).as_posix() for i in indices]
    manifest = "\n".join(paths) + "\n"
    print(f"Device: {device}, checkpoint epoch: {checkpoint['epoch']}")
    print("Checkpoint SHA-256:", hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest())
    print(f"Validation images: {len(indices)}, seed: 43")
    print("Selected paths SHA-256:", hashlib.sha256(manifest.encode("utf-8")).hexdigest())
    loader = DataLoader(Subset(dataset, indices), batch_size=4, shuffle=False)

    keys = [(name, threshold) for name in ALGORITHMS for threshold in thresholds]
    true_positive = dict.fromkeys(keys, 0)
    predicted_positive = dict.fromkeys(keys, 0)
    target_positive = 0
    with torch.inference_mode():
        for images, masks in loader:
            targets = masks.to(device) >= 0.5
            target_positive += int(targets.sum().item())
            for name in ALGORITHMS:
                inputs = prepare_batch(images, name).to(device)
                probabilities = torch.sigmoid(model(inputs))
                for threshold in thresholds:
                    predictions = probabilities >= threshold
                    true_positive[name, threshold] += int((predictions & targets).sum().item())
                    predicted_positive[name, threshold] += int(predictions.sum().item())

    print("Algorithm | Threshold | Precision | Recall | Dice | IoU")
    for name, threshold in keys:
        tp = true_positive[name, threshold]
        pred = predicted_positive[name, threshold]
        precision = tp / pred if pred else 0.0
        recall = tp / target_positive if target_positive else 0.0
        total = pred + target_positive
        dice = 2 * tp / total if total else 1.0
        union = total - tp
        iou = tp / union if union else 1.0
        print(
            f"{name:9} | {threshold:g} | {precision:.4f} | {recall:.4f} | "
            f"{dice:.4f} | {iou:.4f}"
        )


if __name__ == "__main__":
    main()
