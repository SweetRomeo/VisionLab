"""Fine-tune an offline YOLO11 segment checkpoint using reviewed training polygons only."""

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ..tape_dataset import digest, read_json, reviewed_samples
from .metrics import match_masks
from .model import as_tensor, infer, input_img, load


def dataset(samples):
    result = {"train": [], "val": []}
    for f, img, _, _ in samples:
        if img.shape[:2] != (720, 1280):
            raise ValueError("Expected 1280x720 field images")
        masks = []
        for poly in f["polygons"]:
            a = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(a, [np.array(poly, np.int32)], 1)
            masks.append(
                np.pad(
                    cv2.resize(a, (640, 360), interpolation=cv2.INTER_NEAREST),
                    ((12, 12), (0, 0)),
                )
            )
        result[f["split"]].append((f["id"], input_img(img), np.array(masks)))
    return result


def batch(items, rng, device):
    imgs = []
    boxes = []
    labels = []
    for name, im, masks in items:
        mat = cv2.getRotationMatrix2D(
            (320, 192), rng.uniform(-5, 5), rng.uniform(0.83, 1.02)
        )
        mat[:, 2] += np.array([rng.uniform(-55, 55), rng.uniform(-18, 4)])
        im = cv2.warpAffine(im, mat, (640, 384), borderValue=(114, 114, 114))
        masks = [
            cv2.warpAffine(m, mat, (640, 384), flags=cv2.INTER_NEAREST) for m in masks
        ]
        if rng.random() < 0.5:
            im = im[:, ::-1]
            masks = [np.ascontiguousarray(m[:, ::-1]) for m in masks]
        im = np.clip(
            im.astype("float32") * rng.uniform(0.65, 1.25) + rng.uniform(-16, 16),
            0,
            255,
        ).astype("uint8")
        imgs.append(im)
        for m in masks:
            x, y, w, h = cv2.boundingRect(m)
            if not w * h:
                raise ValueError(f"Empty augmented mask in {name}")
            boxes.append([(x + w / 2) / 640, (y + h / 2) / 384, w / 640, h / 384])
            labels.append(cv2.resize(m, (160, 96), interpolation=cv2.INTER_NEAREST))
    return {
        "img": as_tensor(imgs, device),
        "batch_idx": torch.arange(len(imgs), device=device).repeat_interleave(2),
        "cls": torch.zeros((len(boxes), 1), device=device),
        "bboxes": torch.tensor(boxes, device=device),
        "masks": torch.tensor(np.stack(labels), device=device, dtype=torch.float32),
    }


def evaluate(net, val):
    stats = []
    for start in range(0, len(val), 4):
        batch = val[start : start + 4]
        det = infer(net, [row[1] for row in batch])
        stats.extend(match_masks(d, r[2]) for d, r in zip(det, batch))
    return {
        "pairs": sum(s[2] for s in stats),
        "mean_iou": round(float(np.mean([s[1] for s in stats])), 6),
        "extra": sum(max(0, s[0] - 2) for s in stats),
    }


def fit(ds, weights, annotations, out, device, epochs, seed):
    import ultralytics
    from ultralytics.cfg import get_cfg

    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    exclusions = read_json(annotations)["evaluation"]
    net = load(weights, device, exclusions)
    net.args = get_cfg(overrides={"task": "segment", "overlap_mask": False})
    for i, layer in enumerate(net.model):
        for name, par in layer.named_parameters():
            par.requires_grad_(i >= 11 and "dfl." not in name)
    opt = torch.optim.AdamW(
        [v for v in net.parameters() if v.requires_grad],
        lr=0.00045,
        weight_decay=0.0005,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=0.000045
    )
    best = -1
    history = []
    base = evaluate(net, ds["val"])
    print("before", base)
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        net.train()
        for layer in net.model[:11]:
            layer.eval()
        order = rng.sample(ds["train"], len(ds["train"]))
        losses = []
        for i in range(0, len(order), 4):
            b = batch(order[i : i + 4], rng, device)
            opt.zero_grad(set_to_none=True)
            loss, _ = net.loss(b)
            loss = loss.sum() / len(b["img"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 10, error_if_nonfinite=True
            )
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        metrics = evaluate(net, ds["val"])
        stat = dict(epoch=epoch, loss=round(float(np.mean(losses)), 5), **metrics)
        history.append(stat)
        if metrics["mean_iou"] > best:
            best = metrics["mean_iou"]
            best_stat = stat
            torch.save(net.state_dict(), out / "best_state.pt")
        if epoch == 1 or epoch % 5 == 0:
            print(stat, flush=True)
    info = {
        "source": digest(weights),
        "state": digest(out / "best_state.pt"),
        "annotations": digest(annotations),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "torch": str(torch.__version__),
        "ultralytics": ultralytics.__version__,
        "seed": seed,
        "elapsed": round(time.monotonic() - start, 2),
        "baseline": base,
        "best": best_stat,
        "history": history,
    }

    # Rebuild from the source to keep the loss graph and optimizer out of the checkpoint.
    selected = load(weights, "cpu")
    selected.load_state_dict(
        torch.load(out / "best_state.pt", map_location="cpu", weights_only=True)
    )
    torch.save(
        {
            "model": selected,
            "epoch": best_stat["epoch"] - 1,
            "version": ultralytics.__version__,
            "train_args": {"task": "segment", "imgsz": 640},
            "visionlab": {
                "evaluation": exclusions,
                "annotations": info["annotations"],
                "source": info["source"],
            },
        },
        out / "best.pt",
    )
    info["checkpoint"] = digest(out / "best.pt")
    info["samples"] = {k: len(v) for k, v in ds.items()}
    (out / "training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("selected", best_stat)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "annotations", "weights", "root", "output"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument(
        "--labels",
        nargs=2,
        type=Path,
        required=True,
        help="Original point label files for split exclusions",
    )
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=115)
    ap.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("epochs must be positive")
    torch.set_num_threads(4)
    samples = reviewed_samples(args.root, args.labels, args.folder, args.annotations)
    fit(
        dataset(samples),
        args.weights,
        args.annotations,
        args.output,
        args.device,
        args.epochs,
        args.seed,
    )


if __name__ == "__main__":
    main()
