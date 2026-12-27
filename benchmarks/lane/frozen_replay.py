"""Freeze resized BGR inputs once for byte-identical cross-device lane replay."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from benchmarks.lane.field_replay import sample_indices


def freeze_clip(path, video_hash, count, frames):
    numbers, images = zip(*frames)
    bgr = np.stack(images)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            video_sha256=video_hash,
            source_frames=count,
            sampled_frames=numbers,
            bgr=bgr,
            resized_bgr_sha256=hashlib.sha256(bgr).hexdigest(),
        )


def read_clip(path, samples, height, width):
    with np.load(path, allow_pickle=False) as data:
        count = data["source_frames"].item()
        numbers = data["sampled_frames"].tolist()
        video_hash = data["video_sha256"].item()
        bgr = data["bgr"]
        if type(count) is not int or not re.fullmatch("[0-9a-f]{64}", video_hash):
            raise ValueError(f"Invalid clip metadata in {path}")
        expected = [i + 1 for i in sample_indices(count, samples)]
        if numbers != expected or bgr.shape != (len(expected), height, width, 3):
            raise ValueError(f"Frozen frame shape or --samples mismatch in {path}")
        if (
            bgr.dtype != np.uint8
            or not bgr.flags.c_contiguous
            or (hashlib.sha256(bgr).hexdigest() != data["resized_bgr_sha256"].item())
        ):
            raise ValueError(f"Invalid BGR data in {path}")
    return count, list(zip(expected, bgr)), video_hash


def main():
    from benchmarks.lane.repeated_cpu_benchmark import digest, load_samples

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("Choose a positive sample count")
    args.output.mkdir(parents=True, exist_ok=False)
    clips = []
    for index, video in enumerate(args.videos, 1):
        count, frames = load_samples(video, None, args.samples)
        video_hash = digest(video)
        path = args.output / f"clip_{index:03d}.npz"
        freeze_clip(path, video_hash, count, frames)
        clips.append(
            {
                "video": video.name,
                "video_sha256": video_hash,
                "file": path.name,
                "file_sha256": digest(path),
                "frames": [n for n, _ in frames],
            }
        )
        print(f"{path}: {len(frames)} frames from {video.name}", flush=True)
    (args.output / "manifest.json").write_text(
        json.dumps(clips, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
