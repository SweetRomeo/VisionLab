"""Compare ego-lane boundary pairs on CULane validation or the frozen night holdout."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean, median
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2
import numpy as np
import torch

from benchmarks.lane.dataset_adapters.culane import (
    fit_culane_boundaries, parse_culane_annotation, select_target_lane,
)
from benchmarks.lane.lane_dataset_evaluation import (
    boundary_to_lane_line, normalize_detected_line,
)
from benchmarks.lane.learning.culane_segmentation_dataset import (
    VALIDATION_SAMPLES, VALIDATION_SEED, CulaneSegmentationDataset, validation_sample,
)
from benchmarks.lane.learning.evaluate_enhancements import ALGORITHMS, CHECKPOINT, ROOT
from benchmarks.lane.learning.tiny_unet import TinyUNet
from lane_detection import LaneDetectionParameters, LaneDetector, LaneLine
from lane_detection_v2 import LaneDetectorV2
from lane_evaluation import LaneEvaluator
from tools.image_enhancement_api.enhancement_adapter import ProcessingParameters, enhance_frame


WIDTH, HEIGHT = 640, 224
THRESHOLD = 0.8
DETECTORS = ("v1", "v2", "tiny_unet")
DEFAULT_OUTPUT = Path("benchmarks/results/lane/learning/detector_comparison.json")

NIGHT_HOLDOUT_SHA256 = "dac7955c48e4446bb8f6d1d1181e8efb1cbb4cb1a8f83209e9c49510031831ac"


@dataclass(frozen=True)
class Pair:
    status: str
    left: LaneLine | None
    right: LaneLine | None

    @property
    def found(self):
        return self.status == "detected" and self.left is not None and self.right is not None


def select_pair(polylines, width, height, params, *, candidate_lines=None):
    bounds = dict(
        roi_top_y=int(height * params.roi_top_y_ratio),
        roi_bottom_y=min(height - 1, int(height * params.roi_bottom_y_ratio)),
    )
    boundaries = fit_culane_boundaries(polylines, **bounds)
    if candidate_lines is not None:
        candidate_lines.extend(boundary_to_lane_line(line, **bounds) for line in boundaries)
    target = select_target_lane(
        boundaries, **bounds, image_width=width,
        ego_anchor_x_ratio=params.ego_anchor_x_ratio,
        anchor_clearance_ratio=params.anchor_clearance_ratio,
        minimum_lane_width_ratio=params.minimum_lane_width_ratio,
        maximum_lane_width_ratio=params.maximum_lane_width_ratio,
    )
    if not target.success:
        return Pair(target.status, None, None)
    return Pair(
        target.status,
        boundary_to_lane_line(target.left_boundary, **bounds),
        boundary_to_lane_line(target.right_boundary, **bounds),
    )


def reference_pair(annotation, source_width, source_height, params):
    # OpenCV resizing maps pixel centres by (x + 0.5) * scale - 0.5.
    scaled = []
    for line in parse_culane_annotation(annotation):
        points = [
            ((x + 0.5) * WIDTH / source_width - 0.5, (y + 0.5) * HEIGHT / source_height - 0.5)
            for x, y in line if 0 <= x < source_width and 0 <= y < source_height
        ]
        scaled.append(points)
    return select_pair(scaled, WIDTH, HEIGHT, params)


# Codes for foreground pixels after clipping to the detector ROI.
COMPONENT_SHORT, COMPONENT_BRANCHED, COMPONENT_PASSED = 1, 2, 3


def mask_to_pair(mask, detector, *, candidate_lines=None, component_stages=None):
    """Fit one centreline per unbranched component in the detector's trapezoid."""
    height, width = mask.shape
    roi = detector._apply_region_of_interest(mask.astype(np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
    if component_stages is not None:
        component_stages.fill(0)
        component_stages[roi != 0] = COMPONENT_SHORT
    top, bottom = detector._roi_y_bounds(height)
    min_span = (bottom - top) * detector.parameters.minimum_boundary_coverage_ratio
    lines = []
    for label in range(1, count):
        x, y, w, h, _ = stats[label]
        if h - 1 < min_span:
            continue
        component = labels[y:y + h, x:x + w] == label
        # A merged/forked marking has multiple runs in at least one row.
        # An averaged x between branches would invent a lane boundary.
        columns = np.pad(component, ((0, 0), (1, 0)))
        run_starts = columns[:, 1:] & ~columns[:, :-1]
        branched = np.any(np.count_nonzero(run_starts, axis=1) > 1)
        if component_stages is not None:
            region = component_stages[y:y + h, x:x + w]
            region[component] = COMPONENT_BRANCHED if branched else COMPONENT_PASSED
        if branched:
            continue
        first = component.argmax(axis=1)
        last = w - 1 - component[:, ::-1].argmax(axis=1)
        centres = x + (first + last) / 2
        lines.append(list(zip(centres, range(y, y + h))))
    return select_pair(lines, width, height, detector.parameters, candidate_lines=candidate_lines)


def geometric_pair(detector, image):
    result = detector.detect(image)
    top, bottom = detector._roi_y_bounds(image.shape[0])
    bounds = dict(roi_top_y=top, roi_bottom_y=bottom)
    return Pair(
        result.status,
        normalize_detected_line(result.left_lane, **bounds),
        normalize_detected_line(result.right_lane, **bounds),
    )


def learned_mask(model, device, image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    tensor = tensor.to(device=device, dtype=torch.float32).div_(255.0)
    return (model(tensor.unsqueeze(0))[0, 0].sigmoid() >= THRESHOLD).cpu().numpy()


def learned_pair(model, device, detector, image):
    return mask_to_pair(learned_mask(model, device, image), detector)


def score_pair(reference, prediction):
    if not (reference.found and prediction.found):
        return {"position_error_px": None, "angle_error_deg": None}
    score = LaneEvaluator.evaluate(
        prediction.left, prediction.right, reference.left, reference.right
    )
    return {
        "position_error_px": score.mean_position_error_px,
        "angle_error_deg": score.mean_angle_error_deg,
    }


def error_means(rows):
    return {
        key: mean(row[key] for row in rows) if rows else None
        for key in ("position_error_px", "angle_error_deg")
    }


def summarize(frames):
    eligible = [frame for frame in frames if frame["reference"]["found"]]
    summary = {}
    for mode in ALGORITHMS:
        common = [
            frame for frame in eligible
            if all(frame[mode][name]["found"] for name in DETECTORS)
        ]
        by_detector = {}
        for name in DETECTORS:
            all_rows = [frame[mode][name] for frame in frames]
            paired = [frame[mode][name] for frame in eligible if frame[mode][name]["found"]]
            by_detector[name] = {
                "pair_count": len(paired),
                "pair_rate_on_evaluable": len(paired) / len(eligible) if eligible else None,
                "own_pairs": error_means(paired),
                "common_pairs": error_means([frame[mode][name] for frame in common]),
                "statuses_all_images": dict(Counter(row["status"] for row in all_rows)),
                "median_detector_ms_all_images": median(row["detector_ms"] for row in all_rows),
            }
        summary[mode] = {
            "evaluable_images": len(eligible),
            "common_pair_count": len(common),
            "detectors": by_detector,
        }
    return summary


def comparison_samples(root, sample_count=None, night_holdout=None):
    if night_holdout is not None:
        if sample_count is not None:
            raise ValueError("The frozen night holdout must be evaluated in full.")
        manifest = night_holdout.read_bytes()
        digest = hashlib.sha256(manifest).hexdigest()
        if digest != NIGHT_HOLDOUT_SHA256:
            raise ValueError(f"Unexpected night holdout SHA-256: {digest}")
        paths = [root / line for line in manifest.decode("utf-8").splitlines()]
        samples = [(path, path.with_suffix(".lines.txt")) for path in paths]
        return samples, {
            "split": "night_holdout", "sample_count": len(samples), "seed": None,
            "selected_paths_sha256": digest,
        }

    dataset = CulaneSegmentationDataset(root, root / "list/val_gt.txt")
    count = VALIDATION_SAMPLES if sample_count is None else sample_count
    indices, digest = validation_sample(dataset, count)
    return [dataset.samples[i] for i in indices], {
        "split": "list/val_gt.txt", "sample_count": count, "seed": VALIDATION_SEED,
        "selected_paths_sha256": digest,
    }


def build_detectors(params, checkpoint_path, device):
    """Use the same geometry for both detectors and Tiny U-Net mask fitting."""
    v1, v2 = LaneDetector(params), LaneDetectorV2(params)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = TinyUNet().to(device).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    detectors = {
        "v1": lambda image: geometric_pair(v1, image),
        "v2": lambda image: geometric_pair(v2, image),
        "tiny_unet": lambda image: learned_pair(model, device, v1, image),
    }
    return detectors, checkpoint.get("epoch")


def run(root, checkpoint_path, sample_count=None, *, night_holdout=None):
    samples, selection = comparison_samples(root, sample_count, night_holdout)
    params = LaneDetectionParameters()
    enhancement_params = ProcessingParameters()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detectors, epoch = build_detectors(params, checkpoint_path, device)
    frames = []
    with torch.inference_mode():
        for path, annotation in samples:
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(f"Cannot read dataset image: {path}")
            height, width = image.shape[:2]
            reference = reference_pair(annotation, width, height, params)
            resized = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            frame = {
                "path": path.relative_to(root).as_posix(),
                "reference": {**asdict(reference), "found": reference.found},
            }
            if not frames:
                for predict in detectors.values():
                    predict(resized)
            for mode in ALGORITHMS:
                enhanced = enhance_frame(resized, mode, enhancement_params)
                frame[mode] = {}
                for name, predict in detectors.items():
                    start = perf_counter()
                    prediction = predict(enhanced)
                    elapsed_ms = (perf_counter() - start) * 1000
                    frame[mode][name] = {
                        **asdict(prediction), "found": prediction.found, "detector_ms": elapsed_ms,
                        **score_pair(reference, prediction),
                    }
            frames.append(frame)
    return {
        "config": {
            **selection,
            "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "checkpoint_epoch": epoch, "threshold": THRESHOLD,
            "width": WIDTH, "height": HEIGHT, "geometry": asdict(params),
            "algorithms": ALGORITHMS, "enhancement": asdict(enhancement_params),
            "v2_source": "6bf1088469c49d52c77d24f1333a271eca732790",
            "opencv": cv2.__version__, "torch": str(torch.__version__), "cpu": platform.processor(),
            "model_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        },
        "summary": summarize(frames), "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--samples", type=int, help="Number of validation frames (default: 256)")
    selection.add_argument("--night-holdout", type=Path, metavar="PATH",
                           help="Evaluate the complete frozen night path list in file order")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default_output = DEFAULT_OUTPUT
    if args.night_holdout is not None:
        default_output = DEFAULT_OUTPUT.with_name("detector_comparison_night_holdout.json")
    elif args.samples is not None and args.samples != VALIDATION_SAMPLES:
        default_output = DEFAULT_OUTPUT.with_name(f"detector_comparison_{args.samples}.json")
    output = args.output or default_output
    report = run(args.dataset_root, args.checkpoint, args.samples, night_holdout=args.night_holdout)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            json.dump(report, temp, indent=2, allow_nan=False)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Wrote {len(report['frames'])} images to {output}")


if __name__ == "__main__":
    main()
