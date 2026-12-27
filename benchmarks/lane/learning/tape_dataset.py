"""Prepare a local two-strip pilot and export reviewed YOLO instance polygons."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def holdout(paths):
    if len(paths) != 2:
        raise ValueError("Provide distinct lighting and pose evaluation files")
    names, hashes, dates = set(), set(), set()
    for path in paths:
        frames = read_json(path)["frames"]
        if not frames:
            raise ValueError(f"Empty evaluation file: {path}")
        if hashes.intersection(f["sha"].lower() for f in frames):
            raise ValueError("Provide distinct lighting and pose evaluation files")
        for frame in frames:
            name, sha = frame["video"], frame["sha"].lower()
            match = re.fullmatch(r"field_(\d{8})_\w+", name)
            if not match or not re.fullmatch("[0-9a-f]{64}", sha):
                raise ValueError(f"Invalid evaluation source: {name}")
            names.add(name)
            hashes.add(sha)
            dates.add(match[1])
    return names, hashes, dates


def midpoint(path, count):
    cap = cv2.VideoCapture(str(path))
    try:
        index = count // 2
        if count <= 0 or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
            raise ValueError(f"Frame count mismatch: {path}")
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError(f"Cannot seek: {path}")
        ok, image = cap.read()
        if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
            raise ValueError(f"Cannot read midpoint: {path}")
        return image
    finally:
        cap.release()


def inventory(root, labels, train, val):
    names, hashes, dates = holdout(labels)
    if set(train) & set(val) or dates.intersection(train + val):
        raise ValueError("Training, validation and evaluation days must be disjoint")
    seen, pixels = set(), set()
    rows, skipped = [], []
    for path in sorted(root.rglob("*.avi")):
        source = path.relative_to(root).as_posix()
        sha = digest(path)
        match = re.fullmatch(r"field_(\d{8})_\w+", path.stem)
        summary = path.with_name("summary.json")
        if sha in hashes or path.stem in names:
            reason = "evaluation"
        elif match and match[1] in dates:
            reason = "evaluation_day"
        elif not match or match[1] not in train + val:
            reason = "outside_selected_days"
        elif sha in seen:
            reason = "duplicate_video"
        elif not summary.is_file():
            reason = "missing_summary"
        else:
            meta = read_json(summary)
            if (meta.get("status") != "complete" or meta.get("stop_reason") != "duration_reached"
                    or meta.get("video") != path.name):
                reason = "incomplete"
            else:
                count = meta["decoded_video_frames"]
                image = midpoint(path, count)
                key = hashlib.sha256(image.tobytes()).hexdigest()
                if key not in pixels:
                    pixels.add(key)
                    seen.add(sha)
                    rows.append(dict(source=source, sha=sha, day=match[1],
                                     split="train" if match[1] in train else "val",
                                     count=count, index=count // 2, pixels=key,
                                     size=list(image.shape[1::-1]),
                                     id=f"{path.stem}_{count // 2}_{sha[:10]}"))
                    continue
                reason = "duplicate_frame"
        skipped.append(dict(source=source, sha=sha, reason=reason))
    for item in skipped:
        if item["sha"] in seen:
            item["reason"] = "duplicate_video"
    if {row["split"] for row in rows} != {"train", "val"}:
        raise ValueError("Need eligible recordings on both training and validation days")
    return rows, skipped


def prepare(root, labels, train, val, folder):
    rows, skipped = inventory(root, labels, train, val)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "images").mkdir()
    for row in rows:
        path = root / row["source"]
        image = midpoint(path, row["count"])
        if not cv2.imwrite(str(folder / "images" / (row["id"] + ".png")), image):
            raise OSError(path)
        row.update(status="pending", polygons=[[], []])
    manifest = dict(train=train, val=val, evaluation=sorted(digest(p) for p in labels),
                    frames=rows, skipped=skipped)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    review(folder, manifest)
    print(Counter(r["split"] for r in rows), Counter(r["reason"] for r in skipped))


def review(folder, manifest):
    template = Path(__file__).with_name("tape_review.html").read_text(encoding="utf-8")
    data = json.dumps(manifest).replace("<", r"\u003c")
    (folder / "review.html").write_text(template.replace("/*MANIFEST*/", data), encoding="utf-8")


def intersects(a, b, c, d):
    def cross(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])

    for i in (0, 1):
        if max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i]):
            return False
    return cross(a, b, c) * cross(a, b, d) <= 0 and cross(c, d, a) * cross(c, d, b) <= 0


def encode(polygons, size):
    if len(polygons) != 2:
        raise ValueError("Expected two instances")
    masks, lines = [], []
    for points in polygons:
        arr = np.asarray(points)
        n = len(points)
        if (n < 3 or arr.shape != (n, 2) or arr.dtype.kind not in "iu"
                or (arr < 0).any() or (arr >= size).any() or len(set(map(tuple, points))) != n):
            raise ValueError("Invalid vertices")
        for i in range(n):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                if intersects(points[i], points[i+1], points[j], points[(j+1) % n]):
                    raise ValueError("Self-intersection")
        poly = arr.astype(np.int32)
        if cv2.contourArea(poly) < 1:
            raise ValueError("Degenerate polygon")
        mask = np.zeros(size[::-1], dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 1)
        masks.append(mask)
        lines.append("0 " + " ".join(f"{v:.8f}" for v in (arr / size).ravel()))
    if (masks[0] & masks[1]).any():
        raise ValueError("Overlapping tape instances")
    return "\n".join(lines) + "\n"


def reviewed_samples(root, labels, folder, reviewed):
    """Validate the original split, reviewed polygons and pixels for export or training."""
    manifest = read_json(reviewed)
    original = read_json(folder / "manifest.json")
    if any(manifest[k] != original[k] for k in ("train", "val", "evaluation")):
        raise ValueError("Review does not match the prepared split or evaluation files")
    if manifest["evaluation"] != sorted(digest(p) for p in labels):
        raise ValueError("Evaluation files changed")
    rows, _ = inventory(root, labels, manifest["train"], manifest["val"])
    frames = manifest["frames"]
    if len(rows) != len(frames) or len(rows) != len(original["frames"]):
        raise ValueError("Inventory changed")
    counts = Counter()
    for row, frame, prepared in zip(rows, frames, original["frames"]):
        key, split = row["id"], row["split"]
        if any(frame[k] != v or prepared[k] != v for k, v in row.items()):
            raise ValueError(f"Source or split changed: {key}")
        if frame["status"] == "reject":
            continue
        if frame["status"] != "accept":
            raise ValueError(f"Pending review: {key}")
        png = (folder / "images" / (key + ".png")).read_bytes()
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        if (img is None or list(img.shape[1::-1]) != row["size"]
                or hashlib.sha256(img.tobytes()).hexdigest() != row["pixels"]):
            raise ValueError(f"Image mismatch: {key}")
        encoded = encode(frame["polygons"], row["size"])
        counts[split] += 1
        yield frame, img, png, encoded
    if not counts["train"] or not counts["val"]:
        raise ValueError("Empty training or validation split")


def export(root, labels, folder, reviewed, output):
    files = {"data.yaml": "train: images/train\nval: images/val\nnc: 1\nnames: [black_line]\n"}
    counts = Counter()
    for frame, _, png, encoded in reviewed_samples(root, labels, folder, reviewed):
        key, split = frame["id"], frame["split"]
        files[f"images/{split}/{key}.png"] = png
        files[f"labels/{split}/{key}.txt"] = encoded
        counts[split] += 1
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    print(output, counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "review", "export"):
        sub = subs.add_parser(name)
        sub.add_argument("folder", type=Path)
        if name != "review":
            sub.add_argument("--root", type=Path, default=Path("benchmarks/results/lane"))
            sub.add_argument("--labels", type=Path, nargs=2, required=True)
        if name == "prepare":
            sub.add_argument("--train", nargs="+", required=True)
            sub.add_argument("--val", nargs="+", required=True)
        else:
            sub.add_argument("--annotations", type=Path, required=True)
        if name == "export":
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.labels, args.train, args.val, args.folder)
    elif args.action == "review":
        review(args.folder, read_json(args.annotations))
    else:
        export(args.root, args.labels, args.folder, args.annotations, args.output)


if __name__ == "__main__":
    main()
