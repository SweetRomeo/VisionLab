"""Pair repeated lane results only when the workload and actual input pixels agree."""

import argparse
import csv
import json
from pathlib import Path

SETTINGS = (
    "checkpoint_sha256",
    "labels_sha256",
    "input_size",
    "geometry",
    "wide_geometry",
    "recover_left_fit",
    "left_radius_scale",
    "threshold",
    "gamma",
    "requested_samples",
    "repeats",
    "warmup_per_method",
    "opencv_threads",
    "torch_threads",
)
CLIP_KEYS = (
    "video_sha256",
    "source_frames",
    "sampled_frames",
    "resized_bgr_sha256",
    "labelled_frames",
    "uncertain_frames",
)
METRICS = ("mean_ms", "p50_ms", "p95_ms", "fps", "pair_rate", "process_cpu_percent")


def checked_clips(report):
    clips = report["clips"]
    if (
        report["status"] != "complete"
        or not clips
        or len(clips) != len(report["planned_videos"])
        or len({c["video_sha256"] for c in clips}) != len(clips)
    ):
        raise ValueError("Expected complete results with distinct videos")
    for clip in clips:
        if len(clip["repetitions"]) != report["repeats"]:
            raise ValueError("Missing repetitions")
        for method in report["methods"]:
            if any(
                clip["across_repeats"][method][metric]["count"] != report["repeats"]
                for metric in METRICS
            ):
                raise ValueError(f"Incomplete measurements for {method}")
    return clips


def compare(first, second):
    for key in SETTINGS:
        if first[key] != second[key]:
            raise ValueError(f"Different benchmark settings: {key}")
    a, b = checked_clips(first), checked_clips(second)

    def families(report):
        return [
            m.removesuffix("_cuda").removesuffix("_hailo") for m in report["methods"]
        ]

    if families(first) != families(second):
        raise ValueError("Different detector sets or order")
    if len(a) != len(b):
        raise ValueError("Different video counts")
    rows = []
    for left, right in zip(a, b):
        for key in CLIP_KEYS:
            if left[key] != right[key]:
                raise ValueError(f"{left['output']} mismatch: {key}")
        for tag, report, clip in (("a", first, left), ("b", second, right)):
            env = report["environment"]
            for method in report["methods"]:
                stats = clip["across_repeats"][method]
                backend = "CPU"
                if method.endswith("_cuda"):
                    backend = report["cuda"]["name"]
                elif method.endswith("_hailo"):
                    backend = "Hailo-8"
                row = {
                    "clip": clip["output"],
                    "video_sha256": clip["video_sha256"],
                    "run": tag,
                    "model": env.get("device_model") or env["architecture"],
                    "backend": backend,
                    "method": method,
                    "repeats": report["repeats"],
                    "frames_per_repeat": len(clip["sampled_frames"]),
                }
                for metric in METRICS:
                    row[metric] = stats[metric]["mean"]
                    row[metric + "_std"] = stats[metric]["sample_std"]
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = compare(
        *(json.loads(path.read_text(encoding="utf-8")) for path in args.summaries)
    )
    with args.output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} matched workload rows written to {args.output}")


if __name__ == "__main__":
    main()
