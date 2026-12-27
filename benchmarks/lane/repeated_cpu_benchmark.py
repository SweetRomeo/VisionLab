"""Compare CPU and optional CUDA or Hailo-8 lane detectors on preloaded frames."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from tempfile import mkdtemp
from time import perf_counter_ns, process_time_ns

import cv2
import numpy as np
import psutil
import torch

from benchmarks.experiments.ai_hat_preflight import collect_environment, identify_hailo
from benchmarks.lane.field_replay import field_videos, sample_indices
from benchmarks.lane.frozen_replay import read_clip
from benchmarks.lane.hailo_tiny_unet import open_segmenter
from benchmarks.lane.jetson_preflight import cuda_info
from benchmarks.lane.learning.compare_lane_detectors import (
    CHECKPOINT,
    HEIGHT,
    THRESHOLD,
    WIDTH,
    LaneDetector,
    LaneDetectorV2,
    TinyUNet,
    geometric_pair,
    learned_mask,
    mask_to_pair,
)
from benchmarks.lane.learning.diagnose_pilot_points import digest
from benchmarks.lane.learning.diagnose_tape import score, validate_labels
from benchmarks.lane.learning.tape_refinement import (
    GAMMA,
    LEFT_RADIUS_SCALE,
    PROFILE,
    evaluate_adaptive_mask,
    wider_left,
)
from benchmarks.lane.pi_lane_benchmark import prediction_fields, temperature_c

# The benchmark imports above register the pure-python module directory.
from lane_detection_compare import load_detector_parameters  # isort: skip

METHODS = ("v2", "tiny_unet", "adaptive_hybrid")
SIDES = ("left", "right", "center")
METRICS = ("mean_ms", "p50_ms", "p95_ms", "fps", "process_cpu_percent", "pair_rate",
           "peak_sampled_rss_bytes", "temperature_c", "left_mae_px", "right_mae_px",
           "center_mae_px", "matched_center_mae_px")


def learned_predictors(segment, detector, recover_left_fit):
    """Both backends pay for every mask, including any adaptive gamma retry."""
    def tiny(image):
        return mask_to_pair(segment(image), detector), None

    def adaptive(image):
        result = evaluate_adaptive_mask(segment(image), image, detector, segment,
                                        recover_left_fit=recover_left_fit)
        return result.pair, result.stage

    return {"tiny_unet": tiny, "adaptive_hybrid": adaptive}


def build_predictors(params, checkpoint, *, recover_left_fit=False, cuda=False, skip_cpu_learned=False):
    v2 = LaneDetectorV2(params)
    predictors = {"v2": lambda image: (geometric_pair(v2, image), None)}
    if skip_cpu_learned and not cuda:
        return predictors
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)

    def add_backend(device, suffix):
        model = TinyUNet().eval()
        model.load_state_dict(state["model_state_dict"])
        model.to(device)

        def segment(image):
            return learned_mask(model, device, image)

        for name, predict in learned_predictors(segment, LaneDetector(params), recover_left_fit).items():
            predictors[name + suffix] = predict

    if not skip_cpu_learned:
        add_backend(torch.device("cpu"), "")
    if cuda:
        add_backend(torch.device("cuda"), "_cuda")
    return predictors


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


def measure(predict, frames, labels, *, synchronize=None):
    rows = []
    process = psutil.Process()
    if synchronize:
        synchronize()
    for number, frame in frames:
        cpu_start = process_time_ns()
        start = perf_counter_ns()
        pair, stage = predict(frame)
        if synchronize:
            synchronize()
        elapsed = perf_counter_ns() - start
        cpu = process_time_ns() - cpu_start
        row = dict(frame=number, elapsed_ms=elapsed / 1e6, cpu_ms=cpu / 1e6,
                   process_rss_bytes=process.memory_info().rss, stage=stage,
                   labelled=number in labels, **prediction_fields(pair, {}))
        errors = score(pair, *labels[number])["errors"] if number in labels else []
        for side in SIDES:
            row[f"{side}_error_px"] = mean(abs(e[side]) for e in errors) if errors else None
        rows.append(row)
    return rows


def statistics_for(rows):
    times = [row["elapsed_ms"] for row in rows]
    total = sum(times)
    pairs = sum(row["found"] for row in rows)
    p50, p95 = np.percentile(times, [50, 95])
    scored = [r for r in rows if r.get("center_error_px") is not None]
    return dict(
        frames=len(rows), pairs=pairs, pair_rate=pairs / len(rows),
        mean_ms=mean(times), p50_ms=float(p50), p95_ms=float(p95),
        fps=1000 * len(rows) / total,
        process_cpu_percent=100 * sum(row["cpu_ms"] for row in rows) / total,
        peak_sampled_rss_bytes=max((r["process_rss_bytes"] for r in rows
                                    if "process_rss_bytes" in r), default=None),
        scored_frames=len(scored),
        **{f"{side}_mae_px": mean(r[f"{side}_error_px"] for r in scored) if scored else None
           for side in SIDES},
        statuses=Counter(row["status"] for row in rows),
        final_stages=Counter(row["stage"] for row in rows if row["stage"]),
    )


def matched_errors(results, measurements):
    """Compare CPU and accelerator errors only on shared labelled detections."""
    suffix = "_cuda" if "tiny_unet_cuda" in measurements else "_hailo"
    for method, rows in measurements.items():
        base = method.removesuffix(suffix)
        peer = base if method != base else base + suffix
        other = {r["frame"] for r in measurements.get(peer, []) if r["found"]}
        errors = [r["center_error_px"] for r in rows
                  if r["frame"] in other and r["center_error_px"] is not None]
        results[method].update(matched_frames=len(errors),
                               matched_center_mae_px=mean(errors) if errors else None)


def across_repeats(repeats):
    """Each completed repetition contributes one observation per metric."""
    result = {}
    for method in repeats[0]["results"]:
        observations = [r["results"][method] for r in repeats]
        result[method] = {}
        for key in METRICS:
            values = [row[key] for row in observations if row[key] is not None]
            result[method][key] = {
                "mean": mean(values) if values else None, "count": len(values),
                "sample_std": stdev(values) if len(values) > 1 else None,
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
                    scored_frames=stats["scored_frames"], matched_frames=stats["matched_frames"],
                ))
    if rows:
        write_csv(folder / "repetitions.csv", rows)
    temp = folder / "summary.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(folder / "summary.json")


def load_labels(path, params):
    if path is None:
        return {}
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    bounds = LaneDetector(params)._roi_y_bounds(HEIGHT)
    groups = validate_labels(doc, bounds, allow_uncertain=True)
    by_hash = {}
    for group in groups.values():
        for f in group:
            label = None if f["points"][0] == -1 else (doc["rows"], f["points"])
            by_hash.setdefault(f["sha"], {})[f["n"]] = label
    return by_hash


@torch.inference_mode()
def run(args):
    videos, skipped = field_videos(args.inputs)
    params = load_detector_parameters(PROFILE)
    recover = args.recover_left_fit
    labels_path = getattr(args, "labels", None)
    labels = load_labels(labels_path, params)
    hef = getattr(args, "hef", None)
    skip_cpu = getattr(args, "skip_cpu_learned", False)
    cuda = getattr(args, "cuda", False)
    if skip_cpu and not (cuda or hef):
        raise ValueError("--skip-cpu-learned requires --cuda or --hef")
    if cuda and hef is not None:
        raise ValueError("Choose CUDA or Hailo-8 for this run")
    gpu = cuda_info(torch) if cuda else None
    predictors = build_predictors(params, args.checkpoint, recover_left_fit=recover,
                                  cuda=cuda, skip_cpu_learned=skip_cpu)
    report = dict(
        status="partial", started_utc=datetime.now(timezone.utc).isoformat(),
        device="CPU+CUDA" if cuda else ("CPU" if hef is None else "CPU+Hailo-8"),
        environment=collect_environment(), opencv=cv2.__version__,
        labels_sha256=digest(labels_path) if labels_path else None,
        torch=str(torch.__version__), numpy=np.__version__,
        opencv_threads=cv2.getNumThreads(), torch_threads=torch.get_num_threads(),
        checkpoint_sha256=digest(args.checkpoint), threshold=THRESHOLD, gamma=GAMMA,
        geometry=asdict(params), wide_geometry=asdict(wider_left(params)),
        recover_left_fit=recover, left_radius_scale=LEFT_RADIUS_SCALE if recover else None,
        input_size=[WIDTH, HEIGHT], requested_samples=args.samples, repeats=args.repeats,
        warmup_per_method=args.warmup, planned_videos=[str(path) for path in videos],
        skipped_runs=skipped, clips=[],
    )
    with ExitStack() as stack:
        if cuda:
            report["cuda"] = {**gpu, "precision": "float32", "cudnn_allow_tf32": False,
                              "synchronize_per_frame": True}
            report["environment"]["accelerator_detection"] = "CUDA"
            stack.enter_context(torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled, benchmark=False,
                deterministic=True, allow_tf32=False))
        if hef is not None:
            report["environment"]["accelerator_detection"] = identify_hailo()
            segment, report["hailo"] = stack.enter_context(
                open_segmenter(hef, HEIGHT, WIDTH, THRESHOLD))
            for name, predict in learned_predictors(segment, LaneDetector(params), recover).items():
                predictors[name + "_hailo"] = predict
        return replay(args, videos, predictors, report, labels)


def replay(args, videos, predictors, report, labels):
    methods = tuple(predictors)
    report["methods"] = methods
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "cuda_" if "cuda" in report else ("mixed_" if "hailo" in report else "cpu_")
    folder = Path(mkdtemp(prefix=prefix, dir=args.output_dir))
    print(f"Run directory: {folder.resolve()}", flush=True)
    publish(folder, report)
    for index, (video, expected) in enumerate(videos.items(), 1):
        print(f"[{index}/{len(videos)}] {video}", flush=True)
        frozen = video.suffix.lower() == ".npz"
        if frozen:
            count, frames, video_hash = read_clip(video, args.samples, HEIGHT, WIDTH)
        else:
            count, frames = load_samples(video, expected, args.samples)
            video_hash = digest(video)
        fingerprints = hashlib.sha256()
        for _, image in frames:
            fingerprints.update(image)
        clip = dict(
            output=f"clip_{index:03d}", video=str(video), video_sha256=video_hash,
            input_kind="frozen_bgr" if frozen else "video",
            source_frames=count, sampled_frames=[number for number, _ in frames],
            resized_bgr_sha256=fingerprints.hexdigest(), repetitions=[],
        )
        annotations = labels.get(clip["video_sha256"], {})
        sampled = set(clip["sampled_frames"])
        if labels and (not sampled.intersection(annotations) or max(annotations) > count):
            raise ValueError(f"No matching labels or invalid frame number for {video}. "
                             "Check the video hash, label manifest and --samples.")
        valid = {n: label for n, label in annotations.items() if n in sampled and label is not None}
        clip["labelled_frames"] = sorted(valid)
        clip["uncertain_frames"] = sorted(n for n in sampled.intersection(annotations)
                                          if annotations[n] is None)
        report["clips"].append(clip)
        destination = folder / clip["output"]
        destination.mkdir()
        for method in methods:
            for n in range(args.warmup):
                predictors[method](frames[n % len(frames)][1])

        for n in range(args.repeats):
            offset = n % len(methods)
            order = methods[offset:] + methods[:offset]
            print(f"  Repeat {n + 1}/{args.repeats}: {', '.join(order)}", flush=True)
            results, rows, measurements = {}, [], {}
            for method in order:
                sync = torch.cuda.synchronize if method.endswith("_cuda") else None
                measured = measure(predictors[method], frames, valid, synchronize=sync)
                measurements[method] = measured
                results[method] = dict(**statistics_for(measured), temperature_c=temperature_c())
                rows.extend(dict(method=method, **row) for row in measured)
            matched_errors(results, measurements)
            if "hailo" in report or "cuda" in report:
                report["environment"]["sample_inference"] = "completed"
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
    accelerator = parser.add_mutually_exclusive_group()
    accelerator.add_argument("--hef", type=Path, help="Add Hailo-8 Tiny U-Net and adaptive hybrid")
    accelerator.add_argument("--cuda", action="store_true", help="Add CUDA Tiny U-Net and adaptive hybrid")
    parser.add_argument("--skip-cpu-learned", action="store_true",
                        help="Keep CPU V2 and the two accelerated methods only")
    parser.add_argument("--labels", type=Path, help="Manual 640x224 row labels matched by video SHA-256")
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
