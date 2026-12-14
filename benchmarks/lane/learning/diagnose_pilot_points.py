"""Trace visible pilot lane-marking points through the frozen Tiny U-Net pipeline."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
import torch

from benchmarks.lane.learning.compare_lane_detectors import (
    CHECKPOINT, COMPONENT_BRANCHED, COMPONENT_PASSED, COMPONENT_SHORT, HEIGHT, THRESHOLD, WIDTH,
    LaneDetector, TinyUNet, learned_mask, mask_to_pair,
)
from benchmarks.lane.learning.video_roi_comparison import wider_top_detector

LABELS = Path(__file__).resolve().parents[1] / "config/night_pilot_points.json"
RADIUS = 5


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def validate_labels(labels):
    if labels["size"] != [WIDTH, HEIGHT]:
        raise ValueError("Labels must use the detector input coordinates.")
    frames = labels["frames"]
    indices = [frame["index"] for frame in frames]
    if not indices or sorted(set(indices)) != indices or any(
        type(i) is not int or not 0 <= i < labels["decoded_frames"] for i in indices
    ):
        raise ValueError("Frame indices must be unique, ordered and in range.")
    for frame in frames:
        for side in ("left", "right"):
            p = frame[side]
            if p is not None and not (
                len(p) == 2 and all(type(v) is int for v in p)
                and 0 <= p[0] < WIDTH and 0 <= p[1] < HEIGHT
            ):
                raise ValueError(f"Invalid {side} point in frame {frame['index']}")


def point_error(point, pair, side):
    line = getattr(pair, side)
    if point is None or not pair.found or line is None:
        return None
    x, y = point
    if not line.y2 <= y <= line.y1 or line.y1 == line.y2:
        return None
    line_x = line.x2 + (line.x1 - line.x2) * (y - line.y2) / (line.y1 - line.y2)
    return abs(line_x - x)


def trace(point, mask, roi, stages, pair, side):
    if point is None:
        return {"stage": "unlabelled"}
    x, y = point
    window = slice(max(0, x - RADIUS), min(mask.shape[1], x + RADIUS + 1))
    if not mask[y, window].any():
        stage = "no_mask_near_point"
    elif not stages[y, window].any():
        stage = "removed_by_roi"
    elif not (stages[y, window] == COMPONENT_PASSED).any():
        stage = "removed_by_component_filters"
    else:
        stage = "component_retained"
    return {"stage": stage, "point": point, "point_inside_roi": bool(roi[y, x]),
            "nearby_component_classes": [
                name for value, name in ((COMPONENT_SHORT, "short"), (COMPONENT_BRANCHED, "branched"),
                                         (COMPONENT_PASSED, "retained"))
                if (stages[y, window] == value).any()
            ],
            "selected_error_px": point_error(point, pair, side)}


def render(frame, mask, roi, label, pair):
    source = frame.copy()
    prediction = frame.copy()
    prediction[mask] = (prediction[mask] // 2) + np.array([48, 96, 0], dtype=np.uint8)
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(prediction, contours, -1, (255, 200, 0), 1)
    for side in ("left", "right"):
        line = getattr(pair, side)
        if line is not None:
            cv2.line(prediction, (line.x1, line.y1), (line.x2, line.y2), (0, 255, 0), 1)
        point = label[side]
        if point is not None:
            for panel in (source, prediction):
                cv2.circle(panel, tuple(point), RADIUS, (0, 195, 255), 1, cv2.LINE_AA)
    joined = cv2.hconcat((source, prediction))
    joined = cv2.copyMakeBorder(joined, 26, 0, 0, 0, cv2.BORDER_CONSTANT)
    for x, title in ((6, f"Frame {label['index']} | reference points"),
                     (WIDTH + 6, f"Mask + ROI | {pair.status}")):
        cv2.putText(joined, title, (x, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return joined


@torch.inference_mode()
def run(video, labels_path, checkpoint, output_root, wider_roi=False, min_span_ratio=None):
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    validate_labels(labels)
    if digest(video) != labels["video_sha256"]:
        raise ValueError("This annotation manifest belongs to a different video.")
    labels_by_frame = {row["index"]: row for row in labels["frames"]}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyUNet().to(device).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model_state_dict"])
    detector = LaneDetector()
    if wider_roi:
        detector = wider_top_detector(detector)
    if min_span_ratio is not None:
        detector = LaneDetector(replace(detector.parameters, minimum_boundary_coverage_ratio=min_span_ratio))
    roi = detector._apply_region_of_interest(np.ones((HEIGHT, WIDTH), np.uint8))
    output_root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="pilot_points_", dir=output_root))
    counts = {side: Counter() for side in ("left", "right")}
    results = []
    decoded = 0
    capture = cv2.VideoCapture(str(video))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            label = labels_by_frame.get(decoded)
            decoded += 1
            if label is None:
                continue
            resized = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            mask = learned_mask(model, device, resized)
            stages = np.zeros_like(roi)
            pair = mask_to_pair(mask, detector, component_stages=stages)
            row = {"index": label["index"], "pair": asdict(pair)}
            for side in counts:
                row[side] = trace(label[side], mask, roi, stages, pair, side)
                counts[side][row[side]["stage"]] += 1
            results.append(row)
            path = folder / f"frame_{label['index']:04}.png"
            if not cv2.imwrite(str(path), render(resized, mask, roi, label, pair)):
                raise OSError(f"Could not write {path}")
    finally:
        capture.release()
    if decoded != labels["decoded_frames"] or len(results) != len(labels_by_frame):
        raise ValueError(f"Video and annotation frame counts disagree after decoding {decoded} frames.")
    report = {"video": video.name, "video_sha256": labels["video_sha256"],
              "checkpoint_sha256": digest(checkpoint), "labels_sha256": digest(labels_path),
              "provenance": labels["provenance"], "decoded_frames": decoded,
              "horizontal_radius_px": RADIUS, "threshold": THRESHOLD,
              "geometry": asdict(detector.parameters), "counts": counts, "frames": results}
    (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return folder, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=CHECKPOINT.parent)
    parser.add_argument("--wider-roi", action="store_true",
                        help="Evaluate the existing wider upper ROI from the paired video pilot.")
    parser.add_argument("--min-span-ratio", type=float,
                        help="Minimum vertical component span as a fraction of the ROI height.")
    args = parser.parse_args()
    folder, counts = run(args.video, args.labels, args.checkpoint, args.output_dir,
                         args.wider_roi, args.min_span_ratio)
    print(folder.resolve())
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
