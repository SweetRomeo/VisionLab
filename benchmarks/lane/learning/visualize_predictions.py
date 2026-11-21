
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from benchmarks.lane.learning.culane_segmentation_dataset import (
    CulaneSegmentationDataset,
)
from benchmarks.lane.learning.tiny_unet import TinyUNet


ROOT = Path("benchmarks/data/lane_dataset")

CHECKPOINT = Path(
    "benchmarks/results/lane/learning/best_tiny_unet.pt"
)

OUTPUT = Path(
    "benchmarks/results/lane/learning/prediction_preview_4096_t08"
)


def make_overlay(image, mask, color):
    result = image.copy()
    result[mask] = color

    return cv2.addWeighted(
        image, 0.65,
        result, 0.35,
        0,
    )


def add_label(image, label):
    result = image.copy()

    cv2.putText(
        result,
        label,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    return result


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
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Checkpoint Dice:", checkpoint["val_dice"])

    dataset = CulaneSegmentationDataset(
        root=ROOT,
        list_file=ROOT / "list/val_gt.txt",
        image_size=(224, 640),
    )

    # Eğitimde kullanılan aynı doğrulama alt kümesi
    rng = random.Random(43)
    indices = rng.sample(
        range(len(dataset)),
        min(64, len(dataset)),
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    with torch.inference_mode():
        for i, index in enumerate(indices[:6]):
            image, target = dataset[index]

            logits = model(
                image.unsqueeze(0).to(device)
            )

            probability = torch.sigmoid(
                logits
            )[0, 0].cpu().numpy()

            prediction = probability >= 0.8

            ground_truth = (
                target[0].numpy() >= 0.5
            )

            rgb = (
                image.permute(1, 2, 0)
                .numpy() * 255
            ).astype(np.uint8)

            bgr = cv2.cvtColor(
                rgb, cv2.COLOR_RGB2BGR
            )

            gt_overlay = make_overlay(
                bgr,
                ground_truth,
                (0, 255, 0),
            )

            pred_overlay = make_overlay(
                bgr,
                prediction,
                (0, 0, 255),
            )

            comparison = np.hstack([
                add_label(bgr, "Original"),
                add_label(gt_overlay, "Ground Truth"),
                add_label(pred_overlay, "Prediction"),
            ])

            output_path = (
                OUTPUT / f"comparison_{i:02d}.jpg"
            )

            cv2.imwrite(
                str(output_path),
                comparison,
            )

            print(
                f"Sample {i} | "
                f"GT pixels: {int(ground_truth.sum())} | "
                f"Predicted: {int(prediction.sum())} | "
                f"Max probability: {probability.max():.4f}"
            )

    print("Outputs:", OUTPUT)


if __name__ == "__main__":
    main()
