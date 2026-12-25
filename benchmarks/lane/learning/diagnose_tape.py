"""Replay labelled position captures with frozen Tiny U-Net, tape refinement and V2."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

import cv2
import numpy as np
import torch

from benchmarks.lane.learning.compare_lane_detectors import (
    CHECKPOINT, COMPONENT_PASSED, HEIGHT, THRESHOLD, WIDTH, LaneDetector, LaneDetectorV2,
    ProcessingParameters, TinyUNet, enhance_frame, geometric_pair, learned_mask,
)
from benchmarks.lane.learning.diagnose_pilot_points import digest, trace
from benchmarks.lane.learning.tape_refinement import (
    GAMMA, LEFT_RADIUS_SCALE, PROFILE, evaluate_adaptive_mask, evaluate_tape_mask, wider_left,
)
from lane_detection_compare import load_detector_parameters


MODES = ("original", "gamma")


def validate_labels(labels, bounds, *, allow_uncertain=False):
    if labels["size"] != [WIDTH, HEIGHT] or labels["source"] != "manual":
        raise ValueError("Expected manual labels in detector coordinates.")
    rows = labels["rows"]
    top, bottom = bounds
    if (not rows or any(type(y) is not int or not top <= y <= bottom for y in rows)
            or sorted(set(rows)) != rows):
        raise ValueError("Expected increasing, distinct rows inside the ROI.")
    groups = defaultdict(list)
    seen = set()
    for frame in labels["frames"]:
        i, points = frame["index"], frame["points"]
        key = (frame["sha"], i)
        if type(i) is not int or i < 0 or i + 1 != frame["n"] or key in seen:
            raise ValueError("Invalid or duplicate labelled frame.")
        seen.add(key)
        if allow_uncertain and points == [-1] * (2 * len(rows)):
            groups[frame["video"]].append(frame)
            continue
        if (len(points) != len(rows) * 2
                or any(type(x) is not int or not 0 <= x < WIDTH for x in points)
                or any(left >= right for left, right in zip(points[::2], points[1::2]))):
            raise ValueError("Each row needs an ordered pair of visible x coordinates.")
        groups[frame["video"]].append(frame)
    if not groups:
        raise ValueError("No labelled frames.")
    return groups


def read_frames(root, groups):
    videos = defaultdict(list)
    for path in root.rglob("*.avi"):
        videos[path.stem].append(path)
    for name, group in groups.items():
        if len(videos[name]) != 1:
            raise ValueError(f"Expected exactly one recording for {name}")
        video, = videos[name]
        if {f["sha"] for f in group} != {digest(video)}:
            raise ValueError(f"Video checksum mismatch for {name}")
        capture = cv2.VideoCapture(str(video))
        try:
            for frame in group:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame["index"]):
                    raise OSError(f"Cannot seek in {name}")
                ok, image = capture.read()
                if not ok or capture.get(cv2.CAP_PROP_POS_FRAMES) != frame["n"]:
                    raise OSError(f"Cannot verify frame {frame['n']} in {name}")
                yield frame, cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        finally:
            capture.release()


def x_at(line, y):
    return line.x2 + (line.x1 - line.x2) * (y - line.y2) / (line.y1 - line.y2)


def score(pair, rows, points):
    errors = []
    if pair.found:
        for y, left, right in zip(rows, points[::2], points[1::2]):
            dl = x_at(pair.left, y) - left
            dr = x_at(pair.right, y) - right
            errors.append(dict(y=y, left=dl, right=dr, center=(dl + dr) / 2))
    return {**asdict(pair), "errors": errors}


def mask_offsets(stages, pair, rows, points, radius):
    """Nearest retained run is a proxy. Do not impute support on extrapolated rows."""
    offsets = []
    if not pair.found:
        return offsets
    for y, left, right in zip(rows, points[::2], points[1::2]):
        changes = np.flatnonzero(np.diff(np.r_[0, stages[y] == COMPONENT_PASSED, 0]))
        centers = (changes[::2] + changes[1::2] - 1) / 2
        if not len(centers):
            continue
        for side, x in (("left", left), ("right", right)):
            fitted = x_at(getattr(pair, side), y)
            nearest = float(centers[np.argmin(abs(centers - fitted))])
            if abs(nearest - fitted) <= radius:
                offsets.append(dict(y=y, side=side, mask_dx=nearest - x, fit_dx=fitted - nearest))
    return offsets


def analyze(mask, image, detector, v2_pair, rows, points, *, segment=None, recover_left_fit=False):
    stages = np.zeros_like(mask, dtype=np.uint8)
    lines = []
    extra = {}
    if segment is None:
        result = evaluate_tape_mask(mask, image, detector, candidate_lines=lines,
                                    component_stages=stages)
    else:
        adaptive = evaluate_adaptive_mask(mask, image, detector, segment,
                                          candidate_lines=lines, component_stages=stages,
                                          recover_left_fit=recover_left_fit)
        result = adaptive.initial
        extra = dict(adaptive=score(adaptive.pair, rows, points), stage=adaptive.stage,
                     missing_left_fit=result.missing_left_fit,
                     wide_attempt=asdict(adaptive.wide) if adaptive.wide else None,
                     gamma_attempt=asdict(adaptive.gamma) if adaptive.gamma else None)
    roi = detector._apply_region_of_interest(np.ones_like(stages))
    support = [trace((x, y), mask, roi, stages, result.raw, side)
               for y, left, right in zip(rows, points[::2], points[1::2])
               for side, x in (("left", left), ("right", right))]
    params = detector.parameters
    anchor = WIDTH * params.ego_anchor_x_ratio
    clearance = WIDTH * params.anchor_clearance_ratio
    return dict(
        raw=score(result.raw, rows, points), hybrid=score(result.hybrid, rows, points),
        retry=score(result.retry, rows, points) if result.retry is not None else None,
        v2=score(v2_pair, rows, points), support=support,
        candidates=[asdict(line) for line in lines],
        left_candidates=sum(line.x1 < anchor - clearance for line in lines),
        right_candidates=sum(line.x1 > anchor + clearance for line in lines),
        offsets=mask_offsets(stages, result.raw, rows, points,
                             round(WIDTH * params.lane_consensus_tolerance_ratio)),
        **extra,
    )


def metrics(records, arm):
    errors = [e for r in records for e in r[arm]["errors"]]
    result = dict(frames=len(records), pairs=sum(bool(r[arm]["errors"]) for r in records),
                  rows=len(errors))
    for key in ("left", "right", "center"):
        result[key + "_mae"] = mean(abs(e[key]) for e in errors) if errors else None
        result[key + "_bias"] = mean(e[key] for e in errors) if errors else None
    return result


def summarize(records):
    arms = ("raw", "hybrid", "v2")
    common = [r for r in records if all(r[a]["errors"] for a in arms)]
    gained = [r for r in records if r["hybrid"]["errors"] and not r["raw"]["errors"]]
    offsets = [o for r in records for o in r["offsets"]]
    return dict(
        all_frames={a: metrics(records, a) for a in arms},
        matched={a: metrics(common, a) for a in arms},
        recovered=metrics(gained, "hybrid"),
        lost=sum(bool(r["raw"]["errors"]) and not r["hybrid"]["errors"] for r in records),
        statuses={a: Counter(r[a]["status"] for r in records) for a in arms},
        missing_candidates=Counter(
            "both" if not r["candidates"] else "left" if not r["left_candidates"] else "right"
            for r in records if r["raw"]["status"] in ("missing_boundary", "no_supported_boundaries")
        ),
        point_stages=Counter(p["stage"] for r in records for p in r["support"]),
        retained_run_points=len(offsets),
        mask_bias=mean(o["mask_dx"] for o in offsets) if offsets else None,
        fit_bias=mean(o["fit_dx"] for o in offsets) if offsets else None,
    )


def summarize_adaptive(records):
    """Compare the adaptive branch against the initial hybrid on the same frames."""
    common = [r for r in records if r["adaptive"]["errors"] and r["v2"]["errors"]]
    gained = [r for r in records if r["adaptive"]["errors"] and not r["hybrid"]["errors"]]
    stages = Counter(r["stage"] for r in records)
    return dict(
        all_frames=metrics(records, "adaptive"),
        matched_v2={a: metrics(common, a) for a in ("adaptive", "v2")},
        statuses=Counter(r["adaptive"]["status"] for r in records),
        final_stage=stages,
        model_calls=len(records) + stages["gamma"],
        recovered=metrics(gained, "adaptive"),
        recovered_by_stage=Counter(r["stage"] for r in gained),
        lost=sum(bool(r["hybrid"]["errors"]) and not r["adaptive"]["errors"] for r in records),
    )


@torch.inference_mode()
def run(labels_path, videos, checkpoint, output_root, *, recover_left_fit=False):
    labels = json.loads(labels_path.read_text(encoding="utf-8-sig"))
    params = load_detector_parameters(PROFILE)
    detector, geometric = LaneDetector(params), LaneDetectorV2(params)
    groups = validate_labels(labels, detector._roi_y_bounds(HEIGHT))
    model = TinyUNet().eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model_state_dict"])
    enhancement = ProcessingParameters(gamma_value=GAMMA)
    device = torch.device("cpu")

    def segment(image):
        return learned_mask(model, device, image)

    results = []
    for frame, image in read_frames(videos, groups):
        record = dict(frame)
        for mode in MODES:
            data = enhance_frame(image, mode, enhancement)
            mask = segment(data)
            record[mode] = analyze(mask, image, detector, geometric_pair(geometric, data),
                                   labels["rows"], frame["points"],
                                   segment=segment if mode == "original" else None,
                                   recover_left_fit=recover_left_fit)
        results.append(record)
    report = dict(
        checkpoint_sha256=digest(checkpoint), labels_sha256=digest(labels_path),
        threshold=THRESHOLD, parameters=asdict(params), gamma=enhancement.gamma_value,
        recover_left_fit=recover_left_fit,
        left_radius_scale=LEFT_RADIUS_SCALE if recover_left_fit else None,
        wide_parameters=asdict(wider_left(params)),
        rows=labels["rows"], videos=len(groups), frames=results,
        summary={mode: summarize([r[mode] for r in results]) for mode in MODES},
        adaptive=summarize_adaptive([r["original"] for r in results]),
    )
    output_root.mkdir(exist_ok=True, parents=True)
    path = Path(mkdtemp(prefix="tape_", dir=output_root)) / "summary.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("videos", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--recover-left-fit", action="store_true",
                        help="Enable V2-confirmed left tape recovery in adaptive hybrid")
    parser.add_argument("--output-root", type=Path, default=Path("benchmarks/results/lane/learning"))
    args = parser.parse_args()
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    print(run(args.labels, args.videos, args.checkpoint, args.output_root,
              recover_left_fit=args.recover_left_fit))
