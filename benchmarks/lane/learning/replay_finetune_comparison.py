"""Compare the three frozen checkpoints on every decoded frame of the same clip."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import torch

from benchmarks.lane.learning.compare_lane_detectors import (
    HEIGHT, THRESHOLD, WIDTH, LaneDetector, learned_pair,
)
from benchmarks.lane.learning.evaluate_enhancements import CHECKPOINT
from benchmarks.lane.learning.tiny_unet import TinyUNet


@torch.inference_mode()
def compare(run_dir, video, baseline):
    training = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = {"baseline": baseline, "control": run_dir / "control.pt",
                   "augmented": run_dir / "augmented.pt"}
    models = {}
    hashes = {}
    for name, path in checkpoints.items():
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if name == "baseline" and hashes[name] != training["config"]["parent_sha256"]:
            raise ValueError("Baseline checkpoint differs from the fine-tuning parent.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if name != "baseline" and (
            checkpoint["experiment"] != training["config"] or checkpoint["arm"] != name
        ):
            raise ValueError(f"Checkpoint does not match the recorded {name} experiment.")
        model = TinyUNet().to(device).eval()
        model.load_state_dict(checkpoint["model_state_dict"])
        models[name] = model

    detector = LaneDetector()
    capture = cv2.VideoCapture(str(video))
    counts = {name: Counter() for name in models}
    pair_indices = {name: [] for name in models}
    frames = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {video}")
        while True:
            ok, source = capture.read()
            if not ok:
                break
            frame = cv2.resize(source, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            for name, model in models.items():
                result = learned_pair(model, device, detector, frame)
                counts[name][result.status] += 1
                if result.found:
                    pair_indices[name].append(frames)
            frames += 1
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No decodable frames in {video}")
    return {"video": video.name, "decoded_frames": frames, "threshold": THRESHOLD,
            "checkpoint_sha256": hashes, "statuses": counts, "pair_indices": pair_indices}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--baseline", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    report = compare(args.run_dir, args.video, args.baseline)
    output = args.run_dir / f"paired_replay_{args.video.stem}.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["decoded_frames"], report["statuses"], output)


if __name__ == "__main__":
    main()
