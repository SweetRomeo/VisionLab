"""Suggest editable training polygons without approving or labeling validation frames."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ..tape_dataset import digest, encode, review


def draft(rows, size):
    # If more than two detections, missing sides or ambiguous geometry, leave the frame blank.
    black = [m for k, c, m in rows if k == 0]
    if len(black) != 2:
        return None
    polygons = []
    for mask in black:
        a = cv2.resize(mask[12:372], tuple(size), interpolation=cv2.INTER_NEAREST)
        cs = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not cs:
            return None
        contour = max(cs, key=cv2.contourArea)
        if cv2.contourArea(contour) < 0.8 * a.sum():
            return None
        poly = cv2.approxPolyDP(contour, 0.002 * size[0], True).reshape(-1, 2)
        if len(poly) < 3 or np.any(poly <= 0) or np.any(poly >= np.array(size) - 1):
            return None
        polygons.append(poly.tolist())
    polygons.sort(key=lambda a: np.mean(a, axis=0)[0])
    try:
        encode(polygons, size)
    except ValueError:
        return None
    return polygons


def run(folder, predict, model_sha):
    doc = json.loads((folder / "manifest.json").read_text(encoding="utf-8-sig"))
    target = folder / "training_drafts.json"
    html = folder / "review_drafts.html"
    if target.exists() or html.exists():
        raise FileExistsError("Drafts exist")
    count = 0
    for row in doc["frames"]:
        if row["status"] != "pending" or row["polygons"] != [[], []]:
            raise ValueError("Draft only on a fresh manifest")
        if row["split"] != "train":
            continue
        if row["day"] not in doc["train"] or row["day"] in doc["val"]:
            raise ValueError("Invalid training day")
        image = cv2.imread(str(folder / "images" / (row["id"] + ".png")))
        if (
            image is None
            or list(image.shape[1::-1]) != row["size"]
            or hashlib.sha256(image.tobytes()).hexdigest() != row["pixels"]
        ):
            raise ValueError("Image mismatch")
        polys = draft(predict(image), row["size"])
        if polys:
            row.update(polygons=polys, draft_model_sha256=model_sha)
            count += 1
    with target.open("x", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    with tempfile.TemporaryDirectory() as tmp:
        review(Path(tmp), doc)
        with html.open("xb") as f:
            f.write((Path(tmp) / "review.html").read_bytes())
    print(count, "drafts; review required for all", len(doc["frames"]), "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    from .model import infer, input_img, load

    net = load(args.weights, args.device)
    run(
        args.folder,
        lambda image: infer(net, [input_img(image)])[0],
        digest(args.weights),
    )
