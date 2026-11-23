"""Review mask and boundary selection on frames of a recorded video."""

import json
import math
import random
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
import torch

from benchmarks.lane.learning.compare_lane_detectors import (
    COMPONENT_BRANCHED, COMPONENT_PASSED, COMPONENT_SHORT, HEIGHT, THRESHOLD, WIDTH,
    learned_mask, mask_to_pair,
)


RESULTS_DIR = Path("benchmarks/results/lane/learning")


def write_mask_outputs(video, summary, panels, *, prefix="mask_review"):
    """Keep the numerical result even if the preview image cannot be saved."""
    summary_text = json.dumps(summary, indent=2) + "\n"
    try:
        try:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            run_dir = Path(mkdtemp(prefix=f"{prefix}_", dir=RESULTS_DIR))
        except OSError as error:
            print(f"Cannot create a run folder in {RESULTS_DIR}: {error}. Using the temp directory.")
            run_dir = Path(mkdtemp(prefix=f"visionlab_{prefix}_"))
        summary_path = run_dir / f"{prefix}_{video.stem}.json"
        summary_path.write_text(summary_text, encoding="utf-8")
    except OSError:
        print(summary_text, flush=True)
        raise
    print(f"Diagnostic counts: {summary_path.resolve()}", flush=True)

    output = summary_path.with_suffix(".png")
    try:
        ok, encoded = cv2.imencode(".png", cv2.vconcat(panels))
        if not ok:
            raise OSError("OpenCV PNG encoding failed")
        output.write_bytes(encoded.tobytes())
    except (cv2.error, OSError) as error:
        print(f"Could not save preview to {output}: {error}", flush=True)
        return None
    return output


def review_row(frame, mask, candidates, pair, detector, index, fps):
    def panel(image, title):
        canvas = cv2.copyMakeBorder(image, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(canvas, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.53, (255, 255, 255), 1, cv2.LINE_AA)
        return canvas

    binary = cv2.cvtColor(mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
    overlay = frame.copy()
    roi = detector._apply_region_of_interest(np.ones(mask.shape, np.uint8))
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(binary, contours, -1, (255, 230, 0), 1)
    cv2.drawContours(overlay, contours, -1, (255, 230, 0), 1)
    for line in candidates:
        cv2.line(overlay, (line.x1, line.y1), (line.x2, line.y2), (0, 165, 255), 3)
    if pair.found:
        for line in (pair.left, pair.right):
            cv2.line(overlay, (line.x1, line.y1), (line.x2, line.y2), (0, 255, 0), 1)

    return cv2.hconcat([
        panel(frame, f"Original | frame {index} | {index / fps:.2f} s"),
        panel(binary, f"Tiny U-Net mask >= {THRESHOLD:g}"),
        panel(overlay, f"Candidates: {len(candidates)} | {pair.status}"),
    ])


def missing_side_evidence(mask, stages, candidates, detector):
    """Describe foreground on the half-image whose bottom candidate is missing."""
    anchor = mask.shape[1] * detector.parameters.ego_anchor_x_ratio
    # In missing_boundary frames all fitted bottom endpoints are on one side.
    missing = "left" if candidates[0].x1 > anchor else "right"
    cut = math.ceil(anchor)
    half = slice(None, cut) if missing == "left" else slice(cut, None)
    if not mask[:, half].any():
        return missing, "no_mask_pixels"
    inside = stages[:, half]
    if not inside.any():
        return missing, "mask_only_outside_roi"
    if np.any(inside == COMPONENT_PASSED):
        return missing, "passed_component_pixels_without_candidate_on_side"
    short = np.any(inside == COMPONENT_SHORT)
    branched = np.any(inside == COMPONENT_BRANCHED)
    if short and branched:
        return missing, "inside_roi_short_and_branched"
    return missing, "inside_roi_short_only" if short else "inside_roi_branched_only"


@torch.inference_mode()
def save_mask_review(capture, fps, model, device, detector, video):
    # Uniform sampling among matching frames, with a fixed seed for repeatability.
    rng = random.Random(42)
    rows = []
    fallback = None
    by_side = {side: Counter() for side in ("left", "right")}
    stages = np.empty((HEIGHT, WIDTH), dtype=np.uint8)
    matches = processed = 0
    print("Scanning video for missing_boundary frames...", flush=True)
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frame = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        mask = learned_mask(model, device, frame)
        candidates = []
        pair = mask_to_pair(mask, detector, candidate_lines=candidates, component_stages=stages)
        if pair.status == "missing_boundary":
            side, reason = missing_side_evidence(mask, stages, candidates, detector)
            by_side[side][reason] += 1
            matches += 1
            slot = matches - 1 if matches <= 3 else rng.randrange(matches)
            if slot < 3:
                row = (processed, review_row(frame, mask, candidates, pair, detector, processed, fps))
                if matches <= 3:
                    rows.append(row)
                else:
                    rows[slot] = row
        elif processed == 0:
            fallback = review_row(frame, mask, candidates, pair, detector, processed, fps)
        processed += 1
        if processed % 150 == 0:
            print(f"Scanned {processed} frames; {matches} missing_boundary", flush=True)
    if not processed:
        raise ValueError("Video contained no decodable frames.")
    panels = [row for _, row in sorted(rows)] if rows else [fallback]
    print(f"Scanned {processed} frames; {matches} missing_boundary; showing {len(panels)}.")
    summary = {
        "video": video.name, "threshold": THRESHOLD, "frames_scanned": processed,
        "missing_boundary_frames": matches, "missing_side_frame_counts": by_side,
        "shown_frame_indices": [index for index, _ in sorted(rows)] if rows else [0],
    }
    return write_mask_outputs(video, summary, panels)
