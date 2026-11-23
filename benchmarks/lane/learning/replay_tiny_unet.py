"""Replay a constant-frame-rate video on a PC with Original + Tiny U-Net."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep

import cv2
import numpy as np
import torch

from benchmarks.lane.learning.compare_lane_detectors import (
    CHECKPOINT, HEIGHT, THRESHOLD, WIDTH, LaneDetector, TinyUNet, learned_pair,
)


def draw_result(frame, pair):
    if pair.found:
        for line in (pair.left, pair.right):
            cv2.line(frame, (line.x1, line.y1), (line.x2, line.y2), (0, 255, 0), 2)
    label = "pair found" if pair.found else f"no pair: {pair.status}"
    cv2.putText(frame, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2, cv2.LINE_AA)


def replay(capture, fps, predict, preview):
    index = skipped = current_missing = longest_missing = 0
    statuses = Counter()
    latencies = []
    stopped = False
    origin = perf_counter()

    while True:
        # Keep the newest due frame when inference takes longer than a frame period.
        if index:
            due = int((perf_counter() - origin) * fps)
            while index < due and capture.grab():
                index += 1
                skipped += 1
                current_missing = 0
        scheduled = origin + index / fps
        sleep(max(0.0, scheduled - perf_counter()))
        ok, source = capture.read()
        if not ok:
            break
        frame = cv2.resize(source, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        pair = predict(frame)
        draw_result(frame, pair)
        if preview:
            cv2.imshow("Original + Tiny U-Net", frame)
            stopped = (cv2.waitKey(1) & 0xff) in (27, ord("q"))
        finished = perf_counter()
        latencies.append((finished - scheduled) * 1000)
        statuses[pair.status] += 1
        current_missing = 0 if pair.found else current_missing + 1
        longest_missing = max(longest_missing, current_missing)
        index += 1
        if stopped:
            break
    if not latencies:
        raise ValueError("Video contained no decodable frames.")
    elapsed = perf_counter() - origin
    return {
        "source_fps": fps, "processed_frames": len(latencies), "skipped_frames": skipped,
        "elapsed_s": elapsed, "processed_fps": len(latencies) / elapsed,
        "scheduled_to_result_ms_p50": float(np.percentile(latencies, 50)),
        "scheduled_to_result_ms_p95": float(np.percentile(latencies, 95)),
        "statuses": dict(statuses), "longest_observed_no_pair_s": longest_missing / fps,
        "stopped_by_user": stopped,
    }


def choose_video():
    from tkinter import Tk, filedialog

    window = Tk()
    window.withdraw()
    try:
        return filedialog.askopenfilename(title="Select a recorded road video")
    finally:
        window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?", help="Video file (opens a picker if omitted)")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--no-preview", action="store_true", help="Measure without opening a preview")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-roi", action="store_true", help="Compare default and wider upper ROIs")
    modes.add_argument("--mask-view", action="store_true",
                       help="Save annotated mask diagnostic frames instead of a timed replay")
    args = parser.parse_args()
    video = args.video or choose_video()
    if not video:
        return
    video = Path(video)
    if not video.is_file():
        parser.error(f"Video file not found: {video}")
    capture = cv2.VideoCapture(str(video))
    preview = not args.no_preview
    try:
        if not capture.isOpened():
            parser.error(f"Could not open video: {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            parser.error("Video must have a known positive frame rate.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model = TinyUNet().to(device).eval()
        model.load_state_dict(checkpoint["model_state_dict"])
        detector = LaneDetector()

        if args.mask_view or args.compare_roi:
            if args.compare_roi:
                from benchmarks.lane.learning.video_roi_comparison import compare_rois
                output = compare_rois(capture, fps, model, device, detector, video, args.checkpoint)
            else:
                from benchmarks.lane.learning.video_mask_review import save_mask_review
                output = save_mask_review(capture, fps, model, device, detector, video)
            if output is not None:
                print(f"Review image: {output.resolve()}", flush=True)
                if preview and os.name == "nt":
                    os.startfile(str(output.resolve()))
            return

        def predict(frame):
            return learned_pair(model, device, detector, frame)

        with torch.inference_mode():
            predict(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
            metrics = replay(capture, fps, predict, preview)
    finally:
        capture.release()
        if preview and not (args.mask_view or args.compare_roi):
            cv2.destroyAllWindows()

    report = {
        "video": video.name, "input": "original", "width": WIDTH, "height": HEIGHT,
        "threshold": THRESHOLD, "preview": preview,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch": str(torch.__version__), "opencv": cv2.__version__,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        **metrics,
    }
    folder = Path("benchmarks/results/lane/learning")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"video_pilot_{video.stem}.json"
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            json.dump(report, temp, indent=2, allow_nan=False)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Processed {metrics['processed_frames']} frames, skipped {metrics['skipped_frames']}.")
    print(f"Report: {output.resolve()}")


if __name__ == "__main__":
    main()
