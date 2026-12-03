"""Paired replay experiment on the width of the upper edge of the detector ROI."""

import hashlib
import random
from collections import Counter
from dataclasses import asdict, replace

import cv2
import numpy as np
import torch

from benchmarks.lane.learning.compare_lane_detectors import (
    HEIGHT, THRESHOLD, WIDTH, LaneDetector, learned_mask, mask_to_pair,
)
from benchmarks.lane.learning.video_mask_review import write_mask_outputs


def comparison_row(frame, index, fps, detectors, pairs):
    panels = []
    for name, detector, pair in zip(("Baseline", "Wider top"), detectors, pairs):
        panel = frame.copy()
        region = detector._apply_region_of_interest(np.ones(frame.shape[:2], np.uint8))
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, contours, -1, (255, 230, 0), 1)
        if pair.found:
            for line in (pair.left, pair.right):
                cv2.line(panel, (line.x1, line.y1), (line.x2, line.y2), (0, 255, 0), 2)
        panel = cv2.copyMakeBorder(panel, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
        title = f"{name} | frame {index} | {index / fps:.2f} s | {pair.status}"
        cv2.putText(panel, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)
    return cv2.hconcat(panels)


def wider_top_detector(baseline):
    return LaneDetector(replace(baseline.parameters, roi_top_left_x_ratio=0.25,
                                roi_top_right_x_ratio=0.75))


@torch.inference_mode()
def compare_rois(capture, fps, model, device, baseline, video, checkpoint):
    wider = wider_top_detector(baseline)
    detectors = (baseline, wider)
    counts = {"both": 0, "neither": 0, "gained": 0, "lost": 0}
    changed = {"gained": [], "lost": []}
    examples = {"gained": [], "lost": []}
    statuses = [Counter(), Counter()]
    rng = random.Random(42)
    index = 0
    first = None
    print("Comparing both ROIs on every frame...", flush=True)
    while True:
        ok, source = capture.read()
        if not ok:
            break
        frame = cv2.resize(source, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        mask = learned_mask(model, device, frame)
        before, after = pairs = tuple(mask_to_pair(mask, detector) for detector in detectors)
        for counter, pair in zip(statuses, pairs):
            counter[pair.status] += 1
        if before.found == after.found:
            outcome = "both" if before.found else "neither"
        else:
            outcome = "gained" if after.found else "lost"
        counts[outcome] += 1
        if outcome in changed:
            changed[outcome].append(index)
            sample = examples[outcome]
            slot = len(sample) if len(sample) < 3 else rng.randrange(counts[outcome])
            if slot < 3:
                item = (index, comparison_row(frame, index, fps, detectors, pairs))
                if len(sample) < 3:
                    sample.append(item)
                else:
                    sample[slot] = item
        elif index == 0:
            first = comparison_row(frame, index, fps, detectors, pairs)
        index += 1
        if index % 150 == 0:
            print(f"Scanned {index} frames", flush=True)
    if not index:
        raise ValueError("Video contained no decodable frames.")
    samples = sorted(examples["gained"] + examples["lost"], key=lambda item: item[0])
    if not samples:
        samples = [(0, first)]
    summary = {
        "video": video.name, "frames_scanned": index, "source_fps": fps,
        "input": "original", "width": WIDTH, "height": HEIGHT, "threshold": THRESHOLD,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "baseline_parameters": asdict(baseline.parameters), "wider_parameters": asdict(wider.parameters),
        "baseline_statuses": statuses[0], "wider_statuses": statuses[1],
        "pair_counts": counts, "changed_frame_indices": changed,
        "shown_frame_indices": [i for i, _ in samples],
    }
    print(f"Scanned {index} frames. Pair availability: {counts}", flush=True)
    return write_mask_outputs(video, summary, [row for _, row in samples], prefix="roi_comparison")
