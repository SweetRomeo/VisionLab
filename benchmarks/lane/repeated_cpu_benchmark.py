"""Compare three lane detectors on identical, preloaded field frames on CPU."""

import argparse
import csv
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import mkdtemp
from time import perf_counter_ns, process_time_ns

import cv2
import numpy as np
import torch

from benchmarks.experiments.ai_hat_preflight import collect_environment
from benchmarks.lane.field_replay import field_videos, sample_indices
from benchmarks.lane.learning.compare_lane_detectors import (
    CHECKPOINT, HEIGHT, THRESHOLD, WIDTH, LaneDetector, LaneDetectorV2, TinyUNet,
    geometric_pair, learned_mask, learned_pair,
)
from benchmarks.lane.learning.diagnose_pilot_points import digest
from benchmarks.lane.learning.tape_refinement import (
    GAMMA, LEFT_RADIUS_SCALE, PROFILE, evaluate_adaptive_mask, wider_left,
)
from benchmarks.lane.pi_lane_benchmark import prediction_fields, temperature_c
from lane_detection_compare import load_detector_parameters

METHODS = ("v2", "tiny_unet", "adaptive_hybrid")
METRICS = ("mean_ms", "p50_ms", "p95_ms", "fps", "process_cpu_percent", "pair_rate")


def build_predictors(params, checkpoint, *, recover_left_fit=False):
    device = torch.device("cpu")
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = TinyUNet().eval()
    model.load_state_dict(state["model_state_dict"])
    v2 = LaneDetectorV2(params)
    detector = LaneDetector(params)

    def segment(image):
        return learned_mask(model, device, image)

    def adaptive(image):
        # Only the weights are shared. Each method pays for its own inference.
        result = evaluate_adaptive_mask(segment(image), image, detector, segment,
                                        recover_left_fit=recover_left_fit)
        return result.pair, result.stage

    return {
        "v2": lambda image: (geometric_pair(v2, image), None),
        "tiny_unet": lambda image: (learned_pair(model, device, detector, image), None),
        "adaptive_hybrid": adaptive,
    }


def load_samples(video, expected, samples):
    capture = cv2.VideoCapture(str(video))
    frames = []
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or (expected is not None and count != expected):
            raise ValueError(f"Unreadable clip or frame count mismatch: {video}")
        selected = set(sample_indices(count, samples))
        for index in range(count):
            if not capture.grab():
                raise ValueError(f"Unexpected end of {video} at frame {index + 1}")
            if index in selected:
                ok, source = capture.retrieve()
                if not ok:
                    raise ValueError(f"Could not decode {video} frame {index + 1}")
                frame = cv2.resize(source, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                frames.append((index + 1, frame))
        if capture.grab():
            raise ValueError(f"Extra frames in {video}")
    finally:
        capture.release()
    return count, frames


def measure(predict, frames):
    rows = []
    for number, frame in frames:
        cpu_start = process_time_ns()
        start = perf_counter_ns()
        pair, stage = predict(frame)
        elapsed = perf_counter_ns() - start
        cpu = process_time_ns() - cpu_start
        rows.append(dict(frame=number, elapsed_ms=elapsed / 1e6, cpu_ms=cpu / 1e6,
                         stage=stage, **prediction_fields(pair, {})))
    return rows


def statistics_for(rows):
    times = [row["elapsed_ms"] for row in rows]
    total = sum(times)
    pairs = sum(row["found"] for row in rows)
    p50, p95 = np.percentile(times, [50, 95])
    return dict(
        frames=len(rows), pairs=pairs, pair_rate=pairs / len(rows),
        mean_ms=mean(times), p50_ms=float(p50), p95_ms=float(p95),
        fps=1000 * len(rows) / total,
        process_cpu_percent=100 * sum(row["cpu_ms"] for row in rows) / total,
        statuses=Counter(row["status"] for row in rows),
        final_stages=Counter(row["stage"] for row in rows if row["stage"]),
    )


def across_repeats(repeats):
    """Each completed repetition contributes one observation per metric."""
    result = {}
    for method in METHODS:
        observations = [r["results"][method] for r in repeats]
        result[method] = {}
        for key in METRICS:
            values = [row[key] for row in observations]
            result[method][key] = {
                "mean": mean(values), "sample_std": stdev(values) if len(values) > 1 else None,
            }
    return result


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def publish(folder, report):
    # Only entries referenced by summary.json count as completed repetitions.
    rows = []
    for clip in report["clips"]:
        for repeat in clip["repetitions"]:
            for position, method in enumerate(repeat["order"], 1):
                stats = repeat["results"][method]
                rows.append(dict(
                    clip=clip["output"], video_sha256=clip["video_sha256"],
                    repetition=repeat["number"], position=position, method=method,
                    frames=stats["frames"], pairs=stats["pairs"],
                    **{k: stats[k] for k in METRICS},
                    **{k: stats["final_stages"].get(k, 0)
                       for k in ("initial", "wide", "gamma", "v2_refit")},
                    temperature_c=stats["temperature_c"],
                ))
    if rows:
        write_csv(folder / "repetitions.csv", rows)
    temp = folder / "summary.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(folder / "summary.json")


@torch.inference_mode()
def run(args):
    videos, skipped = field_videos(args.inputs)
    params = load_detector_parameters(PROFILE)
    recover = args.recover_left_fit
    predictors = build_predictors(params, args.checkpoint, recover_left_fit=recover)
    report = dict(
        status="partial", started_utc=datetime.now(timezone.utc).isoformat(),
        device="CPU", environment=collect_environment(), opencv=cv2.__version__,
        torch=str(torch.__version__), numpy=np.__version__,
        opencv_threads=cv2.getNumThreads(), torch_threads=torch.get_num_threads(),
        checkpoint_sha256=digest(args.checkpoint), threshold=THRESHOLD, gamma=GAMMA,
        geometry=asdict(params), wide_geometry=asdict(wider_left(params)),
        recover_left_fit=recover, left_radius_scale=LEFT_RADIUS_SCALE if recover else None,
        input_size=[WIDTH, HEIGHT], requested_samples=args.samples, repeats=args.repeats,
        warmup_per_method=args.warmup, planned_videos=[str(path) for path in videos],
        skipped_runs=skipped, clips=[],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="cpu_", dir=args.output_dir))
    print(f"Run directory: {folder.resolve()}", flush=True)
    publish(folder, report)
    for index, (video, expected) in enumerate(videos.items(), 1):
        print(f"[{index}/{len(videos)}] {video}", flush=True)
        count, frames = load_samples(video, expected, args.samples)
        fingerprints = hashlib.sha256()
        for _, image in frames:
            fingerprints.update(image)
        clip = dict(
            output=f"clip_{index:03d}", video=str(video), video_sha256=digest(video),
            source_frames=count, sampled_frames=[number for number, _ in frames],
            resized_bgr_sha256=fingerprints.hexdigest(), repetitions=[],
        )
        report["clips"].append(clip)
        destination = folder / clip["output"]
        destination.mkdir()
        for method in METHODS:
            for n in range(args.warmup):
                predictors[method](frames[n % len(frames)][1])

        for n in range(args.repeats):
            offset = n % len(METHODS)
            order = METHODS[offset:] + METHODS[:offset]
            print(f"  Repeat {n + 1}/{args.repeats}: {', '.join(order)}", flush=True)
            results, rows = {}, []
            for method in order:
                measured = measure(predictors[method], frames)
                results[method] = dict(**statistics_for(measured), temperature_c=temperature_c())
                rows.extend(dict(method=method, **row) for row in measured)
            filename = f"repeat_{n + 1:03d}.csv"
            write_csv(destination / filename, rows)
            clip["repetitions"].append(dict(number=n + 1, order=order, results=results,
                                            frames_csv=filename))
            clip["across_repeats"] = across_repeats(clip["repetitions"])
            if index == len(videos) and n + 1 == args.repeats:
                report["status"] = "complete"
            publish(folder, report)
        for method, stats in clip["across_repeats"].items():
            print(f"  {method}: {stats['mean_ms']['mean']:.2f} ms, "
                  f"{stats['fps']['mean']:.2f} FPS, pairs {stats['pair_rate']['mean']:.1%}",
                  flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Videos or field recording directories")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/lane/repeated_cpu"))
    parser.add_argument("--samples", type=int, default=30, help="Midpoint samples per clip")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3, help="Untimed frames per method and clip")
    parser.add_argument("--threads", type=int, default=4, help="Threads per CPU library")
    parser.add_argument("--recover-left-fit", action="store_true",
                        help="Enable V2-confirmed left tape recovery in adaptive hybrid")
    args = parser.parse_args()
    if min(args.samples, args.repeats, args.threads) < 1 or args.warmup < 0:
        parser.error("Samples, repeats and threads must be positive. Warm-up must be non-negative.")
    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    folder = run(args)
    print(f"Summary: {folder / 'summary.json'}")


if __name__ == "__main__":
    main()
