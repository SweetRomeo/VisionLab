
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader, Subset

from benchmarks.lane.learning.culane_segmentation_dataset import (
    CulaneSegmentationDataset,
)
from benchmarks.lane.learning.tiny_unet import TinyUNet


ROOT = Path("benchmarks/data/lane_dataset")
CHECKPOINT = Path(
    "benchmarks/results/lane/learning/best_tiny_unet.pt"
)

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True,
    )

    model = TinyUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = CulaneSegmentationDataset(
        root=ROOT,
        list_file=ROOT / "list/val_gt.txt",
        image_size=(224, 640),
    )

    indices = random.Random(43).sample(
        range(len(dataset)), 256
    )

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    results = {
        t: {"tp": 0, "pred": 0, "gt": 0}
        for t in THRESHOLDS
    }

    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device)
            targets = masks.to(device) >= 0.5

            probabilities = torch.sigmoid(model(images))

            for threshold in THRESHOLDS:
                predictions = probabilities >= threshold

                stats = results[threshold]
                stats["tp"] += int(
                    (predictions & targets).sum().item()
                )
                stats["pred"] += int(predictions.sum().item())
                stats["gt"] += int(targets.sum().item())

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Samples:", len(indices))
    print()
    print("Threshold | Precision | Recall | Dice | IoU")

    for threshold, stats in results.items():
        tp = stats["tp"]
        pred = stats["pred"]
        gt = stats["gt"]

        precision = tp / pred if pred else 0.0
        recall = tp / gt if gt else 0.0

        denominator = pred + gt
        dice = 2 * tp / denominator if denominator else 1.0

        union = pred + gt - tp
        iou = tp / union if union else 1.0

        print(
            f"{threshold:.1f}       | "
            f"{precision:.4f}    | "
            f"{recall:.4f} | "
            f"{dice:.4f} | "
            f"{iou:.4f}"
        )


if __name__ == "__main__":
    main()
