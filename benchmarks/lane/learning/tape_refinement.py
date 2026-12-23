"""Opt-in black-tape experiment on a frozen segmentation mask."""

from dataclasses import dataclass, replace
from pathlib import Path

import cv2

from benchmarks.lane.learning.compare_lane_detectors import (
    LaneDetector, Pair, ProcessingParameters, enhance_frame, mask_to_pair, select_pair,
)
from lane_detection_v2 import LaneCandidate

PROFILE = Path(__file__).resolve().parents[1] / "config/black_tape_wide_left.json"
MISSING = ("missing_boundary", "no_supported_boundaries")
GAMMA = 0.6


@dataclass(frozen=True)
class TapeResult:
    raw: Pair
    retry: Pair | None
    hybrid: Pair

    @property
    def missing_candidates(self):
        # A refit can move both lines to one side of the anchor. Even if its
        # status is "missing_boundary", that is a geometry veto, not a lost seed.
        return (self.retry or self.raw).status in MISSING


@dataclass(frozen=True)
class AdaptiveResult:
    initial: TapeResult
    wide: TapeResult | None = None
    gamma: TapeResult | None = None

    @property
    def stage(self):
        if self.gamma is not None:
            return "gamma"
        return "wide" if self.wide is not None else "initial"

    @property
    def pair(self):
        return (self.gamma or self.wide or self.initial).hybrid


def wider_left(params):
    """Move only the left edge halfway toward the image border."""
    return replace(params, roi_top_left_x_ratio=params.roi_top_left_x_ratio / 2,
                   roi_bottom_left_x_ratio=params.roi_bottom_left_x_ratio / 2)


def refine_tape_pair(pair, image, detector):
    """Refit two learned seeds on the unenhanced frame, with full support gates."""
    if detector.parameters.marking_polarity != "dark":
        raise ValueError("Tape refinement requires a dark marking profile.")
    if not pair.found:
        return pair
    height, width = image.shape[:2]
    top, bottom = detector._roi_y_bounds(height)
    paint = detector._marking_mask(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    polylines = []
    for side in ("left", "right"):
        line = getattr(pair, side)
        if (line.y1, line.y2) != (bottom, top):
            raise ValueError("Seed and refinement ROI bounds must match.")
        seed = LaneCandidate(bottom_x=line.x1, top_x=line.x2)
        fit = detector._refine_boundary(seed, paint, top, bottom)
        if fit is None or not detector._has_marking_support(fit, gray, paint, top, bottom):
            return Pair(f"unsupported_{side}_tape", None, None)
        polylines.append([(fit.bottom_x, bottom), (fit.top_x, top)])
    # The corrected lines must still straddle the anchor and pass width checks.
    return select_pair(polylines, width, height, detector.parameters)


def evaluate_tape_mask(mask, image, detector, *, candidate_lines=None, component_stages=None):
    """Only retry missing candidates. Keep geometric vetoes and the raw result."""
    if mask.shape != image.shape[:2]:
        raise ValueError("Mask and original frame must have identical dimensions.")
    raw = mask_to_pair(mask, detector, candidate_lines=candidate_lines,
                       component_stages=component_stages)
    retry = None
    if raw.status in MISSING:
        # As in compare_component_span, halve the required vertical span for
        # segmentation components only. Tape support uses the original profile.
        params = detector.parameters
        relaxed = replace(
            params, minimum_boundary_coverage_ratio=params.minimum_boundary_coverage_ratio / 2,
        )
        retry = mask_to_pair(mask, LaneDetector(relaxed))
    seed = raw if retry is None else retry
    return TapeResult(raw, retry, refine_tape_pair(seed, image, detector))


def evaluate_adaptive_mask(mask, image, detector, segment, *, candidate_lines=None,
                           component_stages=None):
    """Reuse the original mask first. Only a missing candidate permits another pass.

    The optional diagnostic buffers describe the original mask at the initial span.
    The segment callback runs at most once, on gamma-corrected input. All tape
    support checks use the unmodified image.
    """
    initial = evaluate_tape_mask(mask, image, detector, candidate_lines=candidate_lines,
                                 component_stages=component_stages)
    if not initial.missing_candidates:
        return AdaptiveResult(initial)

    wide = evaluate_tape_mask(mask, image, LaneDetector(wider_left(detector.parameters)))
    if not wide.missing_candidates:
        return AdaptiveResult(initial, wide)

    enhanced = enhance_frame(image, "gamma", ProcessingParameters(gamma_value=GAMMA))
    gamma = evaluate_tape_mask(segment(enhanced), image, detector)
    return AdaptiveResult(initial, wide, gamma)
