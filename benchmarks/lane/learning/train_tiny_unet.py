
import argparse
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from benchmarks.lane.learning.culane_segmentation_dataset import (
    CulaneSegmentationDataset,
)
from benchmarks.lane.learning.tiny_unet import TinyUNet


ROOT = Path("benchmarks/data/lane_dataset")


def dice_loss(logits, targets, eps=1.0):
    probabilities = torch.sigmoid(logits)

    intersection = (
        probabilities * targets
    ).sum(dim=(1, 2, 3))

    denominator = (
        probabilities.sum(dim=(1, 2, 3))
        + targets.sum(dim=(1, 2, 3))
    )

    dice = (
        2.0 * intersection + eps
    ) / (denominator + eps)

    return 1.0 - dice.mean()



def combined_loss(logits, targets):
    pos_weight = torch.tensor(
        15.0,
        device=logits.device,
        dtype=logits.dtype,
    )

    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=pos_weight,
    )

    dice = dice_loss(logits, targets)

    return bce + dice


def sample_subset(dataset, count, seed):
    if count <= 0:
        raise ValueError("Sample count must be positive")

    rng = random.Random(seed)
    indices = rng.sample(
        range(len(dataset)),
        min(count, len(dataset)),
    )
    return Subset(dataset, indices)


def run_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = combined_loss(logits, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()

    total_loss = 0.0
    intersection = 0
    predicted_pixels = 0
    target_pixels = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = combined_loss(logits, masks)

        total_loss += loss.item() * images.size(0)

        predictions = torch.sigmoid(logits) >= 0.5
        targets = masks >= 0.5

        intersection += (
            predictions & targets
        ).sum().item()

        predicted_pixels += predictions.sum().item()
        target_pixels += targets.sum().item()

    print(
        "Validation pixels | "
        f"Predicted: {int(predicted_pixels)} | "
        f"Ground truth: {int(target_pixels)} | "
        f"Intersection: {int(intersection)}"
    )

    denominator = predicted_pixels + target_pixels

    dice = (
        2 * intersection / denominator
        if denominator > 0
        else 1.0
    )

    return total_loss / len(loader.dataset), dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-samples", type=int, default=128)
    parser.add_argument("--val-samples", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("Epochs and batch size must be positive")

    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_dataset = CulaneSegmentationDataset(
        ROOT, ROOT / "list/train_gt.txt"
    )

    val_dataset = CulaneSegmentationDataset(
        ROOT, ROOT / "list/val_gt.txt"
    )

    train_subset = sample_subset(
        train_dataset, args.train_samples, seed
    )

    val_subset = sample_subset(
        val_dataset, args.val_samples, seed + 1
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = TinyUNet().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-3
    )

    print("Device:", device)
    print("Training samples:", len(train_subset))
    print("Validation samples:", len(val_subset))
    print("Batch size:", args.batch_size)


    checkpoint_dir = Path(
        "benchmarks/results/lane/learning"
    )
    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_val_dice = -1.0


    for epoch in range(args.epochs):
        train_loss = run_epoch(
            model, train_loader, optimizer, device
        )

        val_loss, val_dice = validate(
            model, val_loader, device
        )

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f}"
        )


        if val_dice > best_val_dice:
            best_val_dice = val_dice

            checkpoint_path = (
                checkpoint_dir / "best_tiny_unet.pt"
            )

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_dice": val_dice,
                    "train_samples": len(train_subset),
                    "val_samples": len(val_subset),
                    "seed": seed,
                    "image_size": (224, 640),
                    "pos_weight": 15.0,
                    "threshold": 0.5,
                },
                checkpoint_path,
            )

            print(
                f"Best model saved | "
                f"Epoch: {epoch + 1} | "
                f"Dice: {val_dice:.4f}"
            )


    print("TRAINING SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
