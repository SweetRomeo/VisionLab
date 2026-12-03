"""Score 20% and 10% minimum component spans on identical CULane validation masks."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import mkdtemp

import cv2
import torch

from benchmarks.lane.learning.compare_lane_detectors import (
    CHECKPOINT, HEIGHT, ROOT, THRESHOLD, WIDTH, LaneDetector, TinyUNet,
    comparison_samples, error_means, learned_mask, mask_to_pair, reference_pair, score_pair,
)
from benchmarks.lane.learning.diagnose_pilot_points import digest
from benchmarks.lane.learning.video_roi_comparison import wider_top_detector


def span_detectors():
    wide = wider_top_detector(LaneDetector())
    return {
        name: LaneDetector(replace(wide.parameters, minimum_boundary_coverage_ratio=ratio))
        for name, ratio in (("span20", 0.20), ("span10", 0.10))
    }


def summarize(rows):
    eligible = [r for r in rows if r["reference"]["found"]]
    both = [r for r in eligible if r["span20"]["found"] and r["span10"]["found"]]
    gained = [r for r in eligible if not r["span20"]["found"] and r["span10"]["found"]]
    lost = [r for r in eligible if r["span20"]["found"] and not r["span10"]["found"]]
    arms = {}
    for name in ("span20", "span10"):
        found = [r[name] for r in eligible if r[name]["found"]]
        arms[name] = {
            "pair_count": len(found),
            "pair_rate": len(found) / len(eligible) if eligible else None,
            "all_returned_errors": error_means(found),
            "matched_errors": error_means([r[name] for r in both]),
        }
    return {
        "sampled": len(rows), "evaluable": len(eligible), "arms": arms,
        "both": len(both), "gained": len(gained), "lost": len(lost),
        "neither": len(eligible) - len(both) - len(gained) - len(lost),
        "gained_errors": error_means([r["span10"] for r in gained]),
        "lost_errors": error_means([r["span20"] for r in lost]),
    }


@torch.inference_mode()
def run(root, checkpoint):
    samples, selection = comparison_samples(root)
    detectors = span_detectors()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyUNet().to(device).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model_state_dict"])
    rows = []
    for path, annotation in samples:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Cannot read validation image: {path}")
        reference = reference_pair(annotation, image.shape[1], image.shape[0], detectors["span20"].parameters)
        resized = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        mask = learned_mask(model, device, resized)
        row = {"path": path.relative_to(root).as_posix(),
               "reference": {**asdict(reference), "found": reference.found}}
        for name, detector in detectors.items():
            pair = mask_to_pair(mask, detector)
            row[name] = {**asdict(pair), "found": pair.found, **score_pair(reference, pair)}
        rows.append(row)
    return {
        "config": {**selection, "checkpoint_sha256": digest(checkpoint), "input": "original",
                   "size": [WIDTH, HEIGHT], "threshold": THRESHOLD, "torch": str(torch.__version__),
                   "opencv": cv2.__version__, "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                   "geometry": {k: asdict(d.parameters) for k, d in detectors.items()}},
        "summary": summarize(rows), "frames": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=CHECKPOINT.parent)
    args = parser.parse_args()
    report = run(args.dataset_root, args.checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="component_span_", dir=args.output_dir)) / "validation.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(output.resolve())
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
