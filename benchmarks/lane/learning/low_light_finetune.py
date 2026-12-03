"""Paired training experiment using the frozen Tiny U-Net as the starting point."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from tempfile import mkdtemp

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from benchmarks.lane.learning.culane_segmentation_dataset import (
    CulaneSegmentationDataset, validation_sample,
)
from benchmarks.lane.learning.evaluate_enhancements import CHECKPOINT, ROOT
from benchmarks.lane.learning.tiny_unet import TinyUNet
from benchmarks.lane.learning.train_tiny_unet import run_epoch, sample_subset


SEED = 44
LR = 0.0001
THRESHOLD = 0.8
VALIDATION_GAIN = 0.5


class DarkenedTrainingSubset(Dataset):
    def __init__(self, subset):
        self.subset = subset
        rng = random.Random(SEED)
        self.gains = [1.0] * len(subset)
        for i in rng.sample(range(len(subset)), len(subset) // 2):
            self.gains[i] = rng.uniform(0.35, 0.75)

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, mask = self.subset[index]
        return image * self.gains[index], mask


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    counts = {name: [0, 0, 0] for name in ("original", "darkened")}
    for images, masks in loader:
        images = images.to(device)
        targets = masks.to(device) >= 0.5
        for name, gain in (("original", 1.0), ("darkened", VALIDATION_GAIN)):
            predictions = model(images * gain).sigmoid() >= THRESHOLD
            totals = counts[name]
            totals[0] += int((predictions & targets).sum().item())
            totals[1] += int(predictions.sum().item())
            totals[2] += int(targets.sum().item())
    scores = {}
    for name, (tp, predicted, target) in counts.items():
        union = predicted + target - tp
        scores[name] = {
            "dice": 2 * tp / (predicted + target) if predicted + target else 1.0,
            "iou": tp / union if union else 1.0,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / target if target else 0.0,
            "true_positive": tp, "predicted_positive": predicted, "target_positive": target,
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-samples", type=int, default=1024)
    parser.add_argument("--dataset-root", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=CHECKPOINT.parent)
    args = parser.parse_args()
    root = args.dataset_root
    training = CulaneSegmentationDataset(root, root / "list/train_gt.txt")
    validation = CulaneSegmentationDataset(root, root / "list/val_gt.txt")
    if not 2 <= args.train_samples <= len(training):
        parser.error("--train-samples must be between 2 and the training split size")
    subset = sample_subset(training, args.train_samples, SEED)
    indices, val_hash = validation_sample(validation)
    train_paths = [training.samples[i][0].relative_to(root).as_posix() for i in subset.indices]
    val_paths = [validation.samples[i][0].relative_to(root).as_posix() for i in indices]
    if set(Path(p).parent for p in train_paths) & set(Path(p).parent for p in val_paths):
        raise ValueError("Training and validation share a video directory.")
    train_hash = hashlib.sha256(("\n".join(train_paths) + "\n").encode()).hexdigest()
    val_loader = DataLoader(Subset(validation, indices), batch_size=4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = TinyUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="low_light_finetune_", dir=args.output_dir))
    print(f"Run directory: {output.resolve()}", flush=True)
    config = {
        "seed": SEED, "epochs": 1, "lr": LR, "batch_size": 4, "threshold": THRESHOLD,
        "train_samples": len(subset), "train_paths_sha256": train_hash,
        "validation_samples": len(indices), "validation_paths_sha256": val_hash,
        "train_gain_range": [0.35, 0.75], "augmented_train_samples": len(subset) // 2,
        "validation_gain": VALIDATION_GAIN, "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "parent_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    }
    scores = {"baseline": evaluate(model, val_loader, device)}
    for name, data in (("control", subset), ("augmented", DarkenedTrainingSubset(subset))):
        model.load_state_dict(checkpoint["model_state_dict"])
        loader = DataLoader(data, batch_size=4, shuffle=True,
                            generator=torch.Generator().manual_seed(SEED))
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        loss = run_epoch(model, loader, optimizer, device)
        scores[name] = evaluate(model, val_loader, device)
        torch.save({"model_state_dict": model.state_dict(), "epoch": checkpoint["epoch"] + 1,
                    "experiment": config, "arm": name}, output / f"{name}.pt")
        print(f"{name}: loss={loss:.4f}, scores={scores[name]}", flush=True)
    (output / "results.json").write_text(
        json.dumps({"config": config, "scores": scores}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
