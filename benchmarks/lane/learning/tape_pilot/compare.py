"""Compare named YOLO11 checkpoints on the same labelled field frames."""

import argparse
import base64
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from ..tape_dataset import digest, holdout, read_json
from .metrics import measure, summary


def samples(root, labels):
    holdout(labels)
    videos = defaultdict(list)
    for path in root.rglob("field_*.avi"):
        videos[path.stem].append(path)
    verified = {}
    seen = set()
    for group, file in zip(("light", "pose"), labels):
        data = read_json(file)
        if data["size"] != [640, 224] or data["rows"] != [95, 140, 185]:
            raise ValueError("Unexpected evaluation coordinates")
        for f in data["frames"]:
            sha = f["sha"].lower()
            index = f["index"]
            if index < 0 or f["n"] != index + 1 or (sha, index) in seen:
                raise ValueError("Duplicate or invalid frame index")
            seen.add((sha, index))
            if sha not in verified:
                match = next((p for p in videos[f["video"]] if digest(p) == sha), None)
                if match is None:
                    raise ValueError(f"Missing or changed video: {f['video']}")
                verified[sha] = match
            cap = cv2.VideoCapture(str(verified[sha]))
            try:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError("Frame seek failed")
                ok, img = cap.read()
                if (
                    not ok
                    or img.shape[:2] != (720, 1280)
                    or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1
                ):
                    raise ValueError("Unexpected recording frame or resolution")
            finally:
                cap.release()
            yield group, f, img


def groups(rows):
    subsets = defaultdict(list)
    for row in rows:
        subsets["all"].append(row)
        subsets[row["group"]].append(row)
        if row["group"] == "pose":
            subsets["pose/" + row["pose"]].append(row)
        else:
            phase = "night" if row["night"] else "day"
            subgroup = phase + ("/on" if row["headlights"] else "/off")
            for key in (phase, subgroup, subgroup + "/" + str(row["level"])):
                subsets[key].append(row)
    return {k: summary(rs) for k, rs in subsets.items()}


def contours(detections):
    result = []
    for cls, score, mask in sorted(detections, key=lambda d: -d[1]):
        if cls != 0:
            continue
        shapes = cv2.findContours(
            mask[12:372], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        result.append(
            [
                cv2.approxPolyDP(c, 1, True).reshape(-1, 2).tolist()
                for c in shapes
                if len(c) > 2
            ]
        )
    return result


def source_counts(archive, predict):
    """Count black instances on the single-strip source test split, without scoring IoU."""
    counts = {}
    with ZipFile(archive) as data:
        for name in sorted(data.namelist()):
            if not name.startswith("test/images/") or not name.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                continue
            image = cv2.imdecode(
                np.frombuffer(data.read(name), np.uint8), cv2.IMREAD_COLOR
            )
            if image is None or image.shape[:2] != (480, 640) or name in counts:
                raise ValueError("Expected unique 640x480 source test images")
            counts[name] = sum(cls == 0 for cls, _, _ in predict(image))
    if not counts:
        raise ValueError("No source test images")
    return counts


def evaluate(root, labels, models, output, device, source_test=None):
    from .model import infer, input_img, load

    hashes = sorted(digest(p) for p in labels)
    frames = [(g, f, input_img(img)) for g, f, img in samples(root, labels)]
    output.mkdir(parents=True, exist_ok=False)
    cards = []
    for g, f, img in frames:
        ok, jpeg = cv2.imencode(".jpg", img[12:372])
        if not ok:
            raise ValueError("Cannot encode preview")
        cards.append(
            {
                "name": f"{f['video']} / {f['n']}",
                "points": f["points"],
                "jpg": base64.b64encode(jpeg).decode(),
                "predictions": {},
            }
        )
    report = {}
    all_rows = []
    for name, path in models.items():
        net = load(path, device, hashes)
        rows = []
        for start in range(0, len(frames), 4):
            batch = frames[start : start + 4]
            outputs = infer(net, [img for _, _, img in batch])
            for i, ((group, f, _), det) in enumerate(zip(batch, outputs, strict=True)):
                row = measure(name, group, f, det)
                rows.append(row)
                cards[start + i]["predictions"][name] = {
                    "hit": row["both_all_rows"],
                    "masks": contours(det),
                }
        report[name] = {"checkpoint": digest(path), "metrics": groups(rows)}
        if source_test:
            report[name]["source_counts"] = source_counts(
                source_test, lambda img, model=net: infer(model, [img], padding=0)[0]
            )
        del net
        print(name, report[name]["metrics"]["all"])
        all_rows.extend(rows)
    with (output / "field.csv").open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(all_rows)
    result = {"labels": hashes, "models": report, "confidence": 0.25, "nms_iou": 0.7}
    if source_test:
        result["source_sha256"] = digest(source_test)
    (output / "field.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps({"cards": cards, "models": report}).replace("<", r"\u003c")
    (output / "report.html").write_text(
        template.replace("/*RESULTS*/", payload), encoding="utf-8"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument(
        "--labels", nargs=2, metavar=("LIGHT", "POSE"), type=Path, required=True
    )
    ap.add_argument(
        "--model", action="append", nargs=2, metavar=("NAME", "WEIGHTS"), required=True
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--source-test", type=Path, help="Optional single-strip source ZIP")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = ap.parse_args()
    models = {}
    for name, path in args.model:
        if name in models or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            ap.error("Use unique alphanumeric model names")
        models[name] = Path(path)
    evaluate(args.root, args.labels, models, args.output, args.device, args.source_test)


if __name__ == "__main__":
    main()
