"""Replay matched frames from Pi field recordings through all 12 CPU pipelines."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean, pstdev
from tempfile import mkdtemp
from time import perf_counter_ns, process_time_ns

import cv2
import numpy as np
import psutil
import torch

from benchmarks.experiments.ai_hat_preflight import collect_environment
from benchmarks.lane.learning.compare_lane_detectors import (
    ALGORITHMS, CHECKPOINT, DETECTORS, HEIGHT, THRESHOLD, WIDTH, build_detectors,
)
from benchmarks.lane.learning.diagnose_pilot_points import digest, point_error, validate_labels
from tools.image_enhancement_api.enhancement_adapter import ProcessingParameters, enhance_frame
from lane_detection_compare import load_detector_parameters

PROFILE = Path(__file__).with_name("config") / "black_tape_pilot.json"
COMBINATIONS = list(product(ALGORITHMS, DETECTORS))
TEMPERATURE = Path("/sys/class/thermal/thermal_zone0/temp")


def field_videos(inputs):
    """Directory inputs select complete pilot runs. Explicit videos allow direct replay."""
    videos = {}
    skipped = []
    for path in inputs:
        if path.is_file():
            videos.setdefault(path.resolve(), None)
            continue
        if not path.is_dir():
            raise FileNotFoundError(path)
        for summary in sorted(path.rglob("summary.json")):
            if not summary.parent.name.startswith("field_"):
                continue
            report = json.loads(summary.read_text(encoding="utf-8"))
            if report.get("status") != "complete" or report.get("stop_reason") != "duration_reached":
                skipped.append(str(summary))
                continue
            video = summary.parent / report["video"]
            if video.parent.resolve() != summary.parent.resolve() or not video.is_file():
                raise ValueError(f"Invalid field recording in {summary}")
            videos[video.resolve()] = report["decoded_video_frames"]
    if not videos:
        raise ValueError("No complete field recordings found")
    return videos, skipped


def sample_indices(count, samples):
    """Return zero-based midpoints without repeating frames on short clips."""
    if count <= 0:
        raise ValueError("Video has no reported frames")
    n = count if samples is None else min(samples, count)
    if n <= 0:
        raise ValueError("Choose a positive sample count")
    return [(2 * i + 1) * count // (2 * n) for i in range(n)]


def temperature_c():
    try:
        return int(TEMPERATURE.read_text().strip()) / 1000
    except (OSError, ValueError):
        return None


def measure(frame, mode, predict, params, process):
    cpu_start = process_time_ns()
    start = perf_counter_ns()
    enhanced = enhance_frame(frame, mode, params)
    split = perf_counter_ns()
    pair = predict(enhanced)
    end = perf_counter_ns()
    cpu_ns = process_time_ns() - cpu_start
    metrics = {
        "enhancement_ms": (split - start) / 1e6,
        "detector_ms": (end - split) / 1e6,
        "total_ms": (end - start) / 1e6,
        "process_cpu_ms": cpu_ns / 1e6,
        "process_rss_bytes": process.memory_info().rss,
        "temperature_c": temperature_c(),
    }
    return pair, metrics


def prediction_fields(pair, label):
    values = {"status": pair.status, "found": pair.found, "bottom_center_px": None}
    if pair.found:
        values["bottom_center_px"] = (pair.left.x1 + pair.right.x1) / 2
    for side in ("left", "right"):
        line = getattr(pair, side)
        for key in ("x1", "y1", "x2", "y2"):
            values[f"{side}_{key}"] = getattr(line, key, None)
        values[f"{side}_error_px"] = point_error(label.get(side), pair, side)
    return values


def summarize(rows):
    centers = [r["bottom_center_px"] for r in rows if r["found"]]
    errors = [r[key] for r in rows for key in ("left_error_px", "right_error_px")
              if r[key] is not None]
    temperatures = [r["temperature_c"] for r in rows if r["temperature_c"] is not None]
    total_ms = sum(r["total_ms"] for r in rows)
    result = {
        "frames": len(rows), "pairs": len(centers), "pair_rate": len(centers) / len(rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "bottom_center_std_px": pstdev(centers) if len(centers) > 1 else None,
        "scored_points": len(errors), "position_mae_px": mean(errors) if errors else None,
        "processing_fps": 1000 * len(rows) / total_ms,
        "process_cpu_percent": 100 * sum(r["process_cpu_ms"] for r in rows) / total_ms,
        "peak_sampled_rss_bytes": max(r["process_rss_bytes"] for r in rows),
        "max_temperature_c": max(temperatures, default=None),
    }
    for key in ("enhancement_ms", "detector_ms", "total_ms"):
        values = [r[key] for r in rows]
        result[key] = {"mean": mean(values)}
        for percentile, value in zip((50, 95, 99), np.percentile(values, [50, 95, 99])):
            result[key][f"p{percentile}"] = float(value)
    return result


def comparison_image(frame, pairs, params, number):
    strips = []
    for mode in ALGORITHMS:
        enhanced = enhance_frame(frame, mode, params)
        panels = []
        for name in DETECTORS:
            panel = enhanced.copy()
            pair = pairs[mode, name]
            if pair.found:
                for line in (pair.left, pair.right):
                    cv2.line(panel, (line.x1, line.y1), (line.x2, line.y2), (0, 255, 0), 2)
            title = f"{mode} / {name} / frame {number} / {pair.status}"
            panel = cv2.copyMakeBorder(panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(panel, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            panels.append(panel)
        strips.append(cv2.hconcat(panels))
    return cv2.vconcat(strips)


def replay(video, expected, detectors, params, samples, labels, folder):
    video_hash = digest(video)
    process = psutil.Process()
    groups = defaultdict(list)
    capture = cv2.VideoCapture(str(video))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or (expected is not None and count != expected):
            raise ValueError(f"Cannot open recording or frame count disagrees with summary: {video}")
        points = {}
        if labels is not None:
            if labels["video_sha256"] != video_hash or labels["decoded_frames"] != count:
                raise ValueError("Reference points belong to a different video or frame count")
            points = {row["index"]: row for row in labels["frames"]}
        indices = list(points) if points else sample_indices(count, samples)
        selected = set(indices)
        preview_index = indices[len(indices) // 2]
        sample = 0
        for index in range(count):
            if not capture.grab():
                raise ValueError(f"Unexpected end of {video} at frame {index + 1}")
            if index not in selected:
                continue
            ok, source = capture.retrieve()
            if not ok:
                raise ValueError(f"Could not decode frame {index + 1} of {video}")
            frame = cv2.resize(source, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            if sample == 0:
                for mode, name in COMBINATIONS:
                    detectors[name](enhance_frame(frame, mode, params))

            # Rotate the starting pipeline to distribute execution order across samples.
            offset = sample % len(COMBINATIONS)
            pairs = {}
            for mode, name in COMBINATIONS[offset:] + COMBINATIONS[:offset]:
                pair, metrics = measure(frame, mode, detectors[name], params, process)
                pairs[mode, name] = pair
                groups[mode, name].append({
                    "frame": index + 1, "enhancement": mode, "detector": name,
                    **prediction_fields(pair, points.get(index, {})), **metrics,
                })
            if index == preview_index:
                grid = comparison_image(frame, pairs, params, index + 1)
                if not cv2.imwrite(str(folder / "comparison.jpg"), grid):
                    raise OSError(f"Could not write comparison in {folder}")
            sample += 1
        if capture.grab():
            raise ValueError(f"More frames than reported in {video}")
    finally:
        capture.release()

    with (folder / "frames.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(groups.values()))[0].keys())
        writer.writeheader()
        for rows in groups.values():
            writer.writerows(rows)
    return {
        "video": str(video), "video_sha256": video_hash, "source_frames": count,
        "output": folder.name, "sampled_frames": len(indices), "comparison_frame": preview_index + 1,
        "results": {mode: {name: summarize(groups[mode, name]) for name in DETECTORS}
                    for mode in ALGORITHMS},
    }


@torch.inference_mode()
def run(args):
    videos, skipped = field_videos(args.inputs)
    labels = None
    if args.labels:
        if len(videos) != 1:
            raise ValueError("--labels requires a single video")
        labels = json.loads(args.labels.read_text(encoding="utf-8"))
        validate_labels(labels)
    geometry = load_detector_parameters(args.detector_config)
    params = ProcessingParameters()
    detectors, epoch = build_detectors(geometry, args.checkpoint, torch.device("cpu"))
    report = {
        "device": "CPU", "environment": collect_environment(),
        "opencv": cv2.__version__, "torch": str(torch.__version__),
        "opencv_threads": cv2.getNumThreads(), "torch_threads": torch.get_num_threads(),
        "input_size": [WIDTH, HEIGHT], "geometry": asdict(geometry), "enhancement": asdict(params),
        "checkpoint_sha256": digest(args.checkpoint), "epoch": epoch, "threshold": THRESHOLD,
        "labels_sha256": digest(args.labels) if labels else None,
        "label_provenance": labels.get("provenance") if labels else None,
        "requested_samples_per_clip": None if labels else args.samples,
        "skipped_runs": skipped, "clips": [], "planned_clips": len(videos),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="comparison_", dir=args.output_dir))
    print(f"Run directory: {folder.resolve()}", flush=True)
    for number, (video, expected) in enumerate(videos.items(), 1):
        print(f"[{number}/{len(videos)}] {video}", flush=True)
        target = folder / f"clip_{number:03d}"
        target.mkdir()
        report["clips"].append(replay(video, expected, detectors, params, args.samples, labels, target))
        # A long Pi run can be interrupted. Publish only fully scored clips.
        report["status"] = "complete" if number == len(videos) else "partial"
        temporary = folder / "summary.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(folder / "summary.json")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Video files or Pi field run directories")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--detector-config", type=Path, default=PROFILE)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--samples", type=int, default=30, help="Midpoints per clip (default 30)")
    selection.add_argument("--all-frames", action="store_true")
    selection.add_argument("--labels", type=Path, help="Pilot points JSON for one clip")
    parser.add_argument("--threads", type=int, default=1, help="Threads for each CPU library")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/lane/comparison"))
    args = parser.parse_args()
    if args.samples <= 0 or args.threads <= 0:
        parser.error("--samples and --threads must be positive")
    if args.all_frames:
        args.samples = None
    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    folder = run(args)
    print(f"Summary: {folder / 'summary.json'}")


if __name__ == "__main__":
    main()
