"""Replay the two black-tape V2 profiles on the same decoded frames."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import cv2
import numpy as np

from benchmarks.lane.field_replay import field_videos, sample_indices

PURE_PYTHON = str(Path(__file__).resolve().parents[2] / "pure-python")
if PURE_PYTHON not in sys.path:
    sys.path.insert(0, PURE_PYTHON)

from lane_detection_compare import load_detector_parameters
from lane_detection_v2 import LaneDetectorV2


CONFIG = Path(__file__).with_name("config")
BASELINE = CONFIG / "black_tape_pilot.json"
TRIAL = CONFIG / "black_tape_wide_left.json"
SIZE = (640, 224)


def outcome(before, after):
    if before == after:
        return "both" if before else "neither"
    return "gained" if after else "lost"


def panel(detector, result, name, number):
    image = result.output_frame.copy()
    mask = detector._apply_region_of_interest(np.ones(image.shape[:2], np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (0, 215, 255), 1)
    image = cv2.copyMakeBorder(image, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
    text = f"{name} | frame {number} | {result.status}"
    cv2.putText(image, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def compare_clip(video, expected, samples, profiles, folder):
    cv2.setNumThreads(1)
    detectors = {name: LaneDetectorV2(params) for name, params in profiles.items()}
    counts = Counter(both=0, neither=0, gained=0, lost=0)
    missing = {name: Counter(left=0, right=0) for name in detectors}
    examples = {}
    folder.mkdir()
    capture = cv2.VideoCapture(str(video))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or (expected is not None and count != expected):
            raise ValueError(f"Cannot open recording or frame count disagrees with summary: {video}")
        indices = sample_indices(count, samples)
        selected = set(indices)
        with (folder / "frames.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = None
            for index in range(count):
                if not capture.grab():
                    raise ValueError(f"Unexpected end of {video} at frame {index + 1}")
                if index not in selected:
                    continue
                ok, source = capture.retrieve()
                if not ok:
                    raise ValueError(f"Could not decode frame {index + 1} of {video}")
                frame = cv2.resize(source, SIZE, interpolation=cv2.INTER_AREA)
                results = {name: detector.detect(frame) for name, detector in detectors.items()}
                change = outcome(results["baseline"].success, results["trial"].success)
                counts[change] += 1
                row = {"frame": index + 1, "outcome": change}
                for name, result in results.items():
                    row[f"{name}_status"] = result.status
                    row[f"{name}_reason"] = result.diagnostics.rejection_reason
                    for side, line in (("left", result.left_lane), ("right", result.right_lane)):
                        missing[name][side] += int(line is None)
                        for key in ("x1", "y1", "x2", "y2"):
                            row[f"{name}_{side}_{key}"] = getattr(line, key, None)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                labels = ["middle"] if index == indices[len(indices) // 2] else []
                if change in ("gained", "lost") and change not in examples:
                    labels.append(change)
                if labels:
                    image = cv2.hconcat([panel(d, results[n], n, index + 1) for n, d in detectors.items()])
                    for label in labels:
                        if not cv2.imwrite(str(folder / f"{label}.jpg"), image):
                            raise OSError(f"Cannot write comparison to {folder}")
                        examples[label] = index + 1
            if capture.grab():
                raise ValueError(f"More frames than reported in {video}")
    finally:
        capture.release()
    return {
        "video": str(video), "output": folder.name, "source_frames": count,
        "sampled_frames": len(indices), "pairs": counts, "missing": missing, "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Video files or field run directories")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--samples", type=int, default=30, help="Midpoints per clip (default 30)")
    selection.add_argument("--all-frames", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="Parallel clips")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/lane/roi"))
    args = parser.parse_args()
    if args.samples < 1 or args.workers < 1:
        parser.error("--samples and --workers must be positive")
    videos, skipped = field_videos(args.inputs)
    samples = None if args.all_frames else args.samples
    profiles = {"baseline": load_detector_parameters(BASELINE), "trial": load_detector_parameters(TRIAL)}
    args.output_dir.mkdir(exist_ok=True, parents=True)
    folder = Path(mkdtemp(prefix="v2_roi_", dir=args.output_dir))
    print(f"Run directory: {folder.resolve()}", flush=True)
    report = {
        "opencv": cv2.__version__, "input_size": SIZE, "samples_per_clip": samples,
        "profiles": {name: asdict(params) for name, params in profiles.items()},
        "planned_clips": len(videos), "skipped_runs": skipped, "clips": [], "pairs": Counter(),
    }
    with ProcessPoolExecutor(max_workers=min(args.workers, len(videos))) as pool:
        jobs = [pool.submit(compare_clip, video, expected, samples, profiles, folder / f"clip_{i:03d}")
                for i, (video, expected) in enumerate(videos.items(), 1)]
        for i, job in enumerate(jobs, 1):
            clip = job.result()
            report["clips"].append(clip)
            report["pairs"].update(clip["pairs"])
            report["status"] = "complete" if i == len(jobs) else "partial"
            tmp = folder / "summary.tmp"
            tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            tmp.replace(folder / "summary.json")
            print(f"[{i}/{len(jobs)}] {clip['video']} {dict(clip['pairs'])}", flush=True)
    print(f"Summary: {folder / 'summary.json'}")


if __name__ == "__main__":
    main()
