"""Review mask and boundary selection on frames of a recorded video."""

import random
from pathlib import Path

import cv2
import numpy as np
import torch

from benchmarks.lane.learning.compare_lane_detectors import (
    HEIGHT, THRESHOLD, WIDTH, learned_mask, mask_to_pair,
)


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


@torch.inference_mode()
def save_mask_review(capture, fps, model, device, detector, video):
    # Uniform sampling among matching frames, with a fixed seed for repeatability.
    rng = random.Random(42)
    rows = []
    fallback = None
    matches = processed = 0
    print("Scanning video for missing_boundary frames...", flush=True)
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frame = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        mask = learned_mask(model, device, frame)
        candidates = []
        pair = mask_to_pair(mask, detector, candidate_lines=candidates)
        if pair.status == "missing_boundary":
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
    output = Path("benchmarks/results/lane/learning") / f"mask_review_{video.stem}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), cv2.vconcat(panels)):
        raise OSError(f"Could not write {output}")
    return output
