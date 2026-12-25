"""Opt-in black-tape experiment on a frozen segmentation mask."""

from dataclasses import dataclass, replace
from pathlib import Path

import cv2

from benchmarks.lane.learning.compare_lane_detectors import (
    LaneDetector, LaneDetectorV2, Pair, ProcessingParameters, enhance_frame, geometric_pair,
    mask_to_pair, select_pair,
)
from lane_detection_v2 import LaneCandidate

PROFILE = Path(__file__).resolve().parents[1] / "config/black_tape_wide_left.json"
MISSING = ("missing_boundary", "no_supported_boundaries")
GAMMA = 0.6
LEFT_RADIUS_SCALE = 1.5


@dataclass(frozen=True)
class TapeResult:
    raw: Pair
    retry: Pair | None
    hybrid: Pair
    missing_left_fit: bool = False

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
    refit: Pair | None = None

    @property
    def stage(self):
        if self.refit is not None:
            return "v2_refit"
        if self.gamma is not None:
            return "gamma"
        return "wide" if self.wide is not None else "initial"

    @property
    def pair(self):
        if self.refit is not None:
            return self.refit
        return (self.gamma or self.wide or self.initial).hybrid


def wider_left(params):
    """Move only the left edge halfway toward the image border."""
    return replace(params, roi_top_left_x_ratio=params.roi_top_left_x_ratio / 2,
                   roi_bottom_left_x_ratio=params.roi_bottom_left_x_ratio / 2)


def refine_tape_pair(pair, image, detector):
    """Refit two learned seeds on the unenhanced frame, with full support gates."""
    return _fit_pair(pair, image, detector)[0]


def _fit_pair(pair, image, detector, *, left_detector=None):
    """Keep the original pair status and distinguish a missing left fit from a veto."""
    if detector.parameters.marking_polarity != "dark":
        raise ValueError("Tape refinement requires a dark marking profile.")
    if not pair.found:
        return pair, False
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
        fitter = left_detector if side == "left" and left_detector is not None else detector
        fit = fitter._refine_boundary(seed, paint, top, bottom)
        if fit is None or not detector._has_marking_support(fit, gray, paint, top, bottom):
            return Pair(f"unsupported_{side}_tape", None, None), side == "left" and fit is None
        polylines.append([(fit.bottom_x, bottom), (fit.top_x, top)])
    # The corrected lines must still straddle the anchor and pass width checks.
    return select_pair(polylines, width, height, detector.parameters), False


def _recover_left_fit(initial, image, detector):
    """Expand only the left search. Require a separately detected V2 pair to agree."""
    params = detector.parameters
    expanded = replace(params, lane_consensus_tolerance_ratio=min(
        1.0, params.lane_consensus_tolerance_ratio * LEFT_RADIUS_SCALE))
    candidate, _ = _fit_pair(initial.retry or initial.raw, image, detector,
                             left_detector=LaneDetector(expanded))
    if not candidate.found:
        return candidate
    reference = geometric_pair(LaneDetectorV2(params), image)
    if not reference.found:
        return Pair("no_v2_confirmation", None, None)
    # Bound disagreement at both ends by one minimum tape width.
    tolerance = max(1, round(image.shape[1] * params.dark_min_width_ratio))
    for line, other in ((candidate.left, reference.left), (candidate.right, reference.right)):
        if max(abs(line.x1 - other.x1), abs(line.x2 - other.x2)) > tolerance:
            return Pair("v2_disagreement", None, None)
    return candidate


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
    hybrid, missing_left_fit = _fit_pair(seed, image, detector)
    return TapeResult(raw, retry, hybrid, missing_left_fit)


def evaluate_adaptive_mask(mask, image, detector, segment, *, candidate_lines=None,
                           component_stages=None, recover_left_fit=False):
    """Only missing mask candidates permit ROI or gamma retries.

    Optional left-fit recovery operates on the initial seeds and original frame.
    It never overrides a failed marking check or an invalid pair.
    The optional diagnostic buffers describe the original mask at the initial span.
    The segment callback runs at most once, on gamma-corrected input. All tape
    support checks use the unmodified image.
    """
    initial = evaluate_tape_mask(mask, image, detector, candidate_lines=candidate_lines,
                                 component_stages=component_stages)
    if recover_left_fit and initial.missing_left_fit:
        return AdaptiveResult(initial, refit=_recover_left_fit(initial, image, detector))
    if not initial.missing_candidates:
        return AdaptiveResult(initial)

    wide = evaluate_tape_mask(mask, image, LaneDetector(wider_left(detector.parameters)))
    if not wide.missing_candidates:
        return AdaptiveResult(initial, wide)

    enhanced = enhance_frame(image, "gamma", ProcessingParameters(gamma_value=GAMMA))
    gamma = evaluate_tape_mask(segment(enhanced), image, detector)
    return AdaptiveResult(initial, wide, gamma)
