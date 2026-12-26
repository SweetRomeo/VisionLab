"""Select one straight marked lane containing a calibrated image anchor.

The target is bounded by the nearest supported marking on each side of the
anchor at the ROI bottom. For ego-lane use, calibrate the anchor and width
limits to the vehicle/camera; an arbitrary road photograph may have no clear
ego lane. Vertical dividers are supported. A failed inner pair is never
replaced by a farther pair of road edges.

This is a geometric marking baseline, not semantic segmentation. White/yellow
markings are the default; dark tape on a bright floor requires an explicit
dark-polarity calibration. Missing markings or aligned objects can cause errors.
Calibrate on separate images, freeze settings, and compare with labelled lane
boundaries. ``success`` means an accepted pair, not measured accuracy.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LaneDetectionParameters:
    blur_kernel_size: int = 5
    canny_low_threshold: int = 50
    canny_high_threshold: int = 150
    hough_rho: float = 2.0
    hough_theta_degrees: float = 1.0
    hough_threshold: int = 20
    hough_min_line_length: int = 20
    hough_max_line_gap: int = 100
    minimum_absolute_slope: float = 0.3
    # No upper limit by default: vertical/steep dividers are valid markings.
    maximum_absolute_slope: float | None = None
    roi_top_y_ratio: float = 0.65
    roi_top_left_x_ratio: float = 0.35
    roi_top_right_x_ratio: float = 0.65
    roi_bottom_left_x_ratio: float = 0.08
    roi_bottom_right_x_ratio: float = 0.92
    use_color_filter: bool = True
    white_min_lightness: int = 160
    white_max_saturation: int = 100
    color_mask_dilation_size: int = 5
    bottom_extrapolation_margin_ratio: float = 0.15
    lane_consensus_tolerance_ratio: float = 0.03
    roi_bottom_y_ratio: float = 1.0
    # Position within the target lane at the ROI bottom, not a vanishing point.
    ego_anchor_x_ratio: float = 0.5
    anchor_clearance_ratio: float = 0.02
    minimum_boundary_coverage_ratio: float = 0.20
    # Projected target-lane width at the ROI bottom / image width.
    # These gates need camera calibration; they are not lane widths in metres.
    minimum_lane_width_ratio: float = 0.20
    maximum_lane_width_ratio: float = 0.95
    minimum_marking_run_ratio: float = 0.15
    marking_min_contrast: float = 15.0
    # Opt-in physical-pilot mode; real-road defaults remain bright markings.
    marking_polarity: str = "bright"
    dark_max_lightness: int = 180
    dark_background_kernel_size: int = 151
    dark_min_width_ratio: float = 0.005
    marking_flank_distance_ratio: float = 0.025


@dataclass(frozen=True)
class LaneLine:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class LaneDetectionResult:
    output_frame: np.ndarray
    edge_frame: np.ndarray
    roi_edge_frame: np.ndarray
    # Legacy names retained: these are two boundaries of ONE target lane.
    left_lane: LaneLine | None
    right_lane: LaneLine | None
    status: str = "unknown"

    @property
    def success(self) -> bool:
        return self.left_lane is not None and self.right_lane is not None


@dataclass(frozen=True)
class _Boundary:
    bottom_x: float
    top_x: float


class LaneDetector:
    def __init__(self, parameters: LaneDetectionParameters | None = None) -> None:
        self.parameters = parameters if parameters is not None else LaneDetectionParameters()
        self._validate_parameters()

    def detect(
        self, frame: np.ndarray, *, preserve_partial: bool = False
    ) -> LaneDetectionResult:
        self._validate_frame(frame)
        p = self.parameters
        grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(grayscale, (p.blur_kernel_size, p.blur_kernel_size), 0)
        edges = cv2.Canny(blurred, p.canny_low_threshold, p.canny_high_threshold)
        roi_edges = self._apply_region_of_interest(edges)
        paint_mask = (self._marking_mask(frame) if p.use_color_filter
                      else np.full(grayscale.shape, 255, dtype=np.uint8))
        if p.use_color_filter:
            size = p.color_mask_dilation_size
            roi_edges = cv2.bitwise_and(
                roi_edges, cv2.dilate(paint_mask, np.ones((size, size), dtype=np.uint8))
            )
        segments = cv2.HoughLinesP(
            roi_edges, rho=p.hough_rho, theta=np.deg2rad(p.hough_theta_degrees),
            threshold=p.hough_threshold, minLineLength=p.hough_min_line_length,
            maxLineGap=p.hough_max_line_gap,
        )
        left, right, status = self._select_lane_boundaries(
            segments, frame.shape[1], frame.shape[0], grayscale, paint_mask,
            preserve_partial=preserve_partial,
        )
        output = frame.copy()
        if left is not None and right is not None:
            self._draw_target_lane(output, left, right)
        return LaneDetectionResult(output, edges, roi_edges, left, right, status)

    def _roi_y_bounds(self, height: int) -> tuple[int, int]:
        return (int(height * self.parameters.roi_top_y_ratio),
                min(height - 1, int(height * self.parameters.roi_bottom_y_ratio)))

    def _apply_region_of_interest(self, edges: np.ndarray) -> np.ndarray:
        height, width = edges.shape
        top, bottom = self._roi_y_bounds(height)
        mask = np.zeros_like(edges)
        if bottom > top:
            p = self.parameters
            polygon = np.array([[
                (int(width * p.roi_bottom_left_x_ratio), bottom),
                (int(width * p.roi_top_left_x_ratio), top),
                (int(width * p.roi_top_right_x_ratio), top),
                (int(width * p.roi_bottom_right_x_ratio), bottom),
            ]], dtype=np.int32)
            cv2.fillPoly(mask, polygon, 255)
        return cv2.bitwise_and(edges, mask)

    def _marking_mask(self, frame: np.ndarray) -> np.ndarray:
        p = self.parameters
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        if p.marking_polarity == "dark":
            # A global darkness threshold alone also includes shaded floor.
            # Require local contrast so refinement follows a tape run.
            lightness = hls[:, :, 1]
            size = p.dark_background_kernel_size
            background = cv2.medianBlur(lightness, size)
            local_dark = cv2.compare(
                cv2.subtract(background, lightness), p.marking_min_contrast, cv2.CMP_GE,
            )
            absolute_dark = cv2.inRange(hls, (0, 0, 0), (180, p.dark_max_lightness, 255))
            return cv2.bitwise_and(local_dark, absolute_dark)
        white = cv2.inRange(hls, (0, p.white_min_lightness, 0),
                            (180, 255, p.white_max_saturation))
        yellow = cv2.inRange(hls, (15, 60, 100), (40, 255, 255))
        return cv2.bitwise_or(white, yellow)

    def _lane_color_mask(self, frame: np.ndarray) -> np.ndarray:
        size = self.parameters.color_mask_dilation_size
        return cv2.dilate(self._marking_mask(frame), np.ones((size, size), dtype=np.uint8))

    def _has_marking_support(self, candidate: _Boundary, grayscale: np.ndarray,
                             paint_mask: np.ndarray, top: int, bottom: int) -> bool:
        """Require a visible paint run, not just Hough gaps through texture.

        A dashed boundary needs one sufficiently long visible dash. The centre
        band must match the mask and have the configured contrast polarity
        against both nearby flanks. All enhancement methods use the same rule.
        """
        width = grayscale.shape[1]
        rows = np.arange(top, bottom + 1)
        xs = np.rint(candidate.top_x + (rows - top)
                     * (candidate.bottom_x - candidate.top_x) / (bottom - top)).astype(int)
        half = max(1, round(width * 0.005))
        distance = max(5, round(width * self.parameters.marking_flank_distance_ratio))
        valid = (xs >= distance + 2) & (xs < width - distance - 2)
        support = np.zeros(len(rows), dtype=bool)
        if valid.any():
            y, x = rows[valid], xs[valid]
            centre_x = x[:, None] + np.arange(-half, half + 1)
            colour = paint_mask[y[:, None], centre_x] > 0
            pixels = grayscale[y[:, None], centre_x].astype(np.int16)
            left = np.median(grayscale[y[:, None], x[:, None] - distance + np.arange(-2, 3)], axis=1)
            right = np.median(grayscale[y[:, None], x[:, None] + distance + np.arange(-2, 3)], axis=1)
            if self.parameters.marking_polarity == "dark":
                centre = np.where(colour, pixels, 256).min(axis=1)
                contrast = np.minimum(left, right) - centre
            else:
                centre = np.where(colour, pixels, -1).max(axis=1)
                contrast = centre - np.maximum(left, right)
            support[valid] = contrast >= self.parameters.marking_min_contrast
        # No gap filling: dispersed gravel highlights must not become a dash.
        changes = np.flatnonzero(np.diff(np.r_[False, support, False].astype(np.int8)))
        longest_run = max(changes[1::2] - changes[::2], default=0)
        return longest_run >= max(3, (bottom - top) * self.parameters.minimum_marking_run_ratio)

    def _dark_run_points(self, candidate: _Boundary, paint_mask: np.ndarray,
                         top: int, bottom: int, radius: int) -> np.ndarray:
        """Choose the nearest complete tape run per row, including image edges."""
        # Padding pairs every run start with its exclusive end in row-major
        # order. Never crop to the search radius before measuring tape width.
        roi = paint_mask[top:bottom + 1] > 0
        padded = np.zeros((len(roi), roi.shape[1] + 2), dtype=bool)
        padded[:, 1:-1] = roi
        edges = np.flatnonzero(padded[:, 1:] != padded[:, :-1])
        starts, ends = edges[::2], edges[1::2]
        min_width = max(1, round(roi.shape[1] * self.parameters.dark_min_width_ratio))
        wide = ends - starts >= min_width
        rows, left = np.divmod(starts[wide], roi.shape[1] + 1)
        centres = left + (ends[wide] - starts[wide] - 1) / 2.0
        predicted = candidate.top_x + rows * (candidate.bottom_x - candidate.top_x) / (bottom - top)
        distances = np.abs(centres - predicted)

        # Keep the leftmost run on an exact tie, as in the per-row argmin.
        nearest = np.full(len(roi), np.inf)
        np.minimum.at(nearest, rows, distances)
        best = np.flatnonzero((distances <= radius) & (distances == nearest[rows]))
        best = best[np.diff(rows[best], prepend=-1) != 0]
        return np.column_stack((centres[best], rows[best] + top))

    def _refine_boundary(self, candidate: _Boundary, paint_mask: np.ndarray,
                         top: int, bottom: int) -> _Boundary | None:
        """Fit paint-run centres instead of extrapolating short Hough edges.

        A short diagonal edge can intersect a real marking yet extrapolate to
        the wrong bottom position. Use at most one nearby paint-run centre per
        image row and a robust fit; thick paint must not get extra row weight.
        """
        width = paint_mask.shape[1]
        radius = max(3, round(width * self.parameters.lane_consensus_tolerance_ratio))
        if self.parameters.marking_polarity == "dark":
            points = self._dark_run_points(candidate, paint_mask, top, bottom, radius)
            return self._fit_boundary_points(points, top, bottom)

        points = []
        for y in range(top, bottom + 1):
            predicted = (candidate.top_x + (y - top)
                         * (candidate.bottom_x - candidate.top_x) / (bottom - top))
            low, high = max(0, round(predicted) - radius), min(width, round(predicted) + radius + 1)
            if high <= low:
                continue
            row = paint_mask[y, low:high] > 0
            changes = np.flatnonzero(np.diff(np.r_[False, row, False].astype(np.int8)))
            if not len(changes):
                continue
            centres = low + (changes[::2] + changes[1::2] - 1) / 2.0
            points.append((float(centres[np.argmin(abs(centres - predicted))]), float(y)))
        return self._fit_boundary_points(points, top, bottom)

    def _fit_boundary_points(self, points, top: int, bottom: int) -> _Boundary | None:
        if len(points) < (bottom - top) * self.parameters.minimum_boundary_coverage_ratio:
            return None
        vx, vy, x0, y0 = cv2.fitLine(np.asarray(points, dtype=np.float32),
                                    cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
        if abs(float(vy)) < 1e-6:
            return None
        a = float(vx) / float(vy)
        b = float(x0) - a * float(y0)
        return _Boundary(a * bottom + b, a * top + b)

    @staticmethod
    def _coverage(intervals: list[tuple[float, float]]) -> float:
        """Union of vertical support; duplicate Hough edges add no coverage."""
        if not intervals:
            return 0.0
        ordered = sorted(intervals)
        start, end = ordered[0]
        total = 0.0
        for next_start, next_end in ordered[1:]:
            if next_start > end:
                total += end - start
                start, end = next_start, next_end
            else:
                end = max(end, next_end)
        return total + end - start

    def _boundary_candidates(self, segments: np.ndarray | None,
                             width: int, height: int, grayscale: np.ndarray | None = None,
                             paint_mask: np.ndarray | None = None) -> list[_Boundary]:
        top, bottom = self._roi_y_bounds(height)
        if segments is None or bottom <= top:
            return []
        p = self.parameters
        margin = width * p.bottom_extrapolation_margin_ratio
        tolerance = width * p.lane_consensus_tolerance_ratio
        values = []
        # x = a*y + b handles vertical markings without dividing by delta_x.
        for segment in np.asarray(segments).reshape(-1, 4):
            x1, y1, x2, y2 = map(float, segment)
            if not np.isfinite([x1, y1, x2, y2]).all():
                continue
            dx, dy = x2 - x1, y2 - y1
            if abs(dy) < 1.0 or abs(dy) < p.minimum_absolute_slope * abs(dx):
                continue
            if p.maximum_absolute_slope is not None:
                if dx == 0 or abs(dy / dx) > p.maximum_absolute_slope:
                    continue
            a = dx / dy
            b = x1 - a * y1
            bottom_x, top_x = a * bottom + b, a * top + b
            if not (-margin <= bottom_x <= width - 1 + margin):
                continue
            if not (width * p.roi_top_left_x_ratio <= top_x
                    <= width * p.roi_top_right_x_ratio):
                continue
            start, end = max(top, min(y1, y2)), min(bottom, max(y1, y2))
            if end > start:
                values.append((bottom_x, top_x, float(np.hypot(dx, dy)), start, end))

        # Keep separate markings, rather than averaging all left/right segments.
        # A group has bounded spread at BOTH rows, preventing chain merging.
        groups: list[list[tuple[float, float, float, float, float]]] = []
        for value in sorted(values):
            possible = []
            for index, group in enumerate(groups):
                bs = [v[0] for v in group] + [value[0]]
                ts = [v[1] for v in group] + [value[1]]
                if max(bs) - min(bs) <= tolerance and max(ts) - min(ts) <= tolerance:
                    possible.append((abs(value[0] - np.mean(bs))
                                     + abs(value[1] - np.mean(ts)), index))
            if possible:
                groups[min(possible)[1]].append(value)
            else:
                groups.append([value])

        candidates = []
        for group in groups:
            if self._coverage([(v[3], v[4]) for v in group]) < (
                    bottom - top) * p.minimum_boundary_coverage_ratio:
                continue
            weights = [v[2] for v in group]
            candidate = _Boundary(
                float(np.average([v[0] for v in group], weights=weights)),
                float(np.average([v[1] for v in group], weights=weights)),
            )
            if grayscale is not None and paint_mask is not None:
                # Refinement may improve a supported marking; it must not
                # turn unsupported texture into a newly accepted marking.
                if not self._has_marking_support(candidate, grayscale, paint_mask, top, bottom):
                    continue
                candidate = self._refine_boundary(candidate, paint_mask, top, bottom)
                if candidate is None:
                    continue
                if (not -margin <= candidate.bottom_x <= width - 1 + margin
                        or not width * p.roi_top_left_x_ratio <= candidate.top_x
                        <= width * p.roi_top_right_x_ratio):
                    continue
                inverse_slope = abs((candidate.bottom_x - candidate.top_x) / (bottom - top))
                if inverse_slope > 1.0 / p.minimum_absolute_slope:
                    continue
                if p.maximum_absolute_slope is not None and inverse_slope < 1.0 / p.maximum_absolute_slope:
                    continue
                if not self._has_marking_support(candidate, grayscale, paint_mask, top, bottom):
                    continue
            candidates.append(candidate)
        return candidates

    def _select_lane_boundaries(
        self,
        segments: np.ndarray | None,
        width: int,
        height: int,
        grayscale: np.ndarray | None = None,
        paint_mask: np.ndarray | None = None,
        *,
        preserve_partial: bool = False,
    ) -> tuple[LaneLine | None, LaneLine | None, str]:
        candidates = self._boundary_candidates(
            segments, width, height, grayscale, paint_mask
        )
        if not candidates:
            return None, None, "no_supported_boundaries"

        p = self.parameters
        anchor = width * p.ego_anchor_x_ratio
        clearance = width * p.anchor_clearance_ratio
        if any(abs(c.bottom_x - anchor) <= clearance for c in candidates):
            return None, None, "anchor_on_boundary"

        lefts = [c for c in candidates if c.bottom_x < anchor - clearance]
        rights = [c for c in candidates if c.bottom_x > anchor + clearance]
        top, bottom = self._roi_y_bounds(height)

        def visible_line(candidate: _Boundary) -> LaneLine | None:
            visible, lower, upper = cv2.clipLine(
                (0, 0, width, height),
                (round(candidate.bottom_x), bottom),
                (round(candidate.top_x), top),
            )
            if not visible or lower[1] <= upper[1]:
                return None
            return LaneLine(lower[0], lower[1], upper[0], upper[1])

        if not lefts or not rights:
            if not preserve_partial:
                return None, None, "missing_boundary"

            left = max(lefts, key=lambda c: c.bottom_x) if lefts else None
            right = min(rights, key=lambda c: c.bottom_x) if rights else None
            return (
                visible_line(left) if left is not None else None,
                visible_line(right) if right is not None else None,
                "missing_boundary",
            )

        # Select FIRST, then validate. Never substitute farther road edges when
        # this nearest pair fails the calibrated target-lane checks.
        left = max(lefts, key=lambda c: c.bottom_x)
        right = min(rights, key=lambda c: c.bottom_x)
        lane_width = (right.bottom_x - left.bottom_x) / width
        if not p.minimum_lane_width_ratio <= lane_width <= p.maximum_lane_width_ratio:
            return None, None, "lane_width_out_of_range"
        if not 0 < right.top_x - left.top_x < right.bottom_x - left.bottom_x:
            return None, None, "invalid_lane_geometry"

        left_line, right_line = visible_line(left), visible_line(right)
        if (
            left_line is None
            or right_line is None
            or not self._is_valid_lane_pair(left_line, right_line, width)
        ):
            return None, None, "invalid_lane_geometry"

        return left_line, right_line, "detected"

    def _estimate_lane_lines(self, detected_segments: np.ndarray | None,
                             width: int, height: int
                             ) -> tuple[LaneLine | None, LaneLine | None]:
        """Compatibility wrapper; selection returns only one accepted lane."""
        left, right, _ = self._select_lane_boundaries(detected_segments, width, height)
        return left, right

    @staticmethod
    def _x_at_y(line: LaneLine, y: int) -> float:
        return line.x2 + (y - line.y2) * (line.x1 - line.x2) / (line.y1 - line.y2)

    @staticmethod
    def _is_valid_lane_pair(left_lane: LaneLine, right_lane: LaneLine,
                            width: int) -> bool:
        # The anchor is checked at the calibrated ROI row before clipping;
        # the image centre need not be within an explicitly selected lane.
        top = max(left_lane.y2, right_lane.y2)
        bottom = min(left_lane.y1, right_lane.y1)
        if bottom <= top:
            return False
        lower_width = (LaneDetector._x_at_y(right_lane, bottom)
                       - LaneDetector._x_at_y(left_lane, bottom))
        upper_width = (LaneDetector._x_at_y(right_lane, top)
                       - LaneDetector._x_at_y(left_lane, top))
        return 0 < upper_width < lower_width

    @staticmethod
    def _draw_lane(frame: np.ndarray, lane: LaneLine | None) -> None:
        if lane is not None:
            cv2.line(frame, (lane.x1, lane.y1), (lane.x2, lane.y2),
                     (0, 255, 0), 6, cv2.LINE_AA)

    @staticmethod
    def _draw_target_lane(frame: np.ndarray, left: LaneLine, right: LaneLine) -> None:
        top, bottom = max(left.y2, right.y2), min(left.y1, right.y1)
        polygon = np.array([
            (round(LaneDetector._x_at_y(left, bottom)), bottom),
            (round(LaneDetector._x_at_y(left, top)), top),
            (round(LaneDetector._x_at_y(right, top)), top),
            (round(LaneDetector._x_at_y(right, bottom)), bottom),
        ], dtype=np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [polygon], (0, 180, 0))
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, dst=frame)
        LaneDetector._draw_lane(frame, left)
        LaneDetector._draw_lane(frame, right)

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a NumPy array.")
        if frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("frame must be a non-empty H x W x 3 uint8 BGR image.")

    def _validate_parameters(self) -> None:
        p = self.parameters

        def integer(name: str, minimum: int = 0, maximum: int | None = None) -> int:
            value = getattr(p, name)
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, np.integer)) or value < minimum
                    or (maximum is not None and value > maximum)):
                raise ValueError(f"{name} must be an integer in the allowed range.")
            return value

        def finite(name: str, minimum: float, maximum: float | None = None,
                   strictly_positive: bool = False) -> float:
            value = getattr(p, name)
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value) or value < minimum
                    or (strictly_positive and value == minimum)
                    or (maximum is not None and value > maximum)):
                raise ValueError(f"{name} must be finite and in the allowed range.")
            return float(value)

        for name in ("blur_kernel_size", "color_mask_dilation_size", "dark_background_kernel_size"):
            if integer(name, minimum=1) % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer.")
        if p.dark_background_kernel_size < 3:
            raise ValueError("dark_background_kernel_size must be at least 3.")
        low, high = integer("canny_low_threshold"), integer("canny_high_threshold")
        if high <= low:
            raise ValueError("Canny thresholds are invalid.")
        finite("hough_rho", 0.0, strictly_positive=True)
        finite("hough_theta_degrees", 0.0, 180.0, strictly_positive=True)
        integer("hough_threshold", minimum=1)
        integer("hough_min_line_length", minimum=1)
        integer("hough_max_line_gap")
        minimum_slope = finite("minimum_absolute_slope", 0.0, strictly_positive=True)
        if p.maximum_absolute_slope is not None:
            if finite("maximum_absolute_slope", 0.0, strictly_positive=True) <= minimum_slope:
                raise ValueError("Lane slope limits are invalid.")
        top = finite("roi_top_y_ratio", 0.0, 1.0, strictly_positive=True)
        bottom = finite("roi_bottom_y_ratio", 0.0, 1.0, strictly_positive=True)
        if bottom <= top:
            raise ValueError("ROI bottom must be below ROI top.")
        for name in ("roi_top_left_x_ratio", "roi_top_right_x_ratio",
                     "roi_bottom_left_x_ratio", "roi_bottom_right_x_ratio"):
            finite(name, 0.0, 1.0)
        if (p.roi_top_left_x_ratio >= p.roi_top_right_x_ratio
                or p.roi_bottom_left_x_ratio >= p.roi_bottom_right_x_ratio):
            raise ValueError("ROI left bounds must be smaller than right bounds.")
        if not isinstance(p.use_color_filter, bool):
            raise ValueError("use_color_filter must be a bool.")
        integer("white_min_lightness", maximum=255)
        integer("white_max_saturation", maximum=255)
        if not isinstance(p.marking_polarity, str) or p.marking_polarity not in ("bright", "dark"):
            raise ValueError("marking_polarity must be 'bright' or 'dark'.")
        integer("dark_max_lightness", maximum=255)
        finite("dark_min_width_ratio", 0.0, 1.0)
        finite("marking_flank_distance_ratio", 0.0, 0.5, strictly_positive=True)
        finite("bottom_extrapolation_margin_ratio", 0.0, 1.0)
        finite("lane_consensus_tolerance_ratio", 0.0, 1.0, strictly_positive=True)
        anchor = finite("ego_anchor_x_ratio", 0.0, 1.0, strictly_positive=True)
        if anchor >= 1.0:
            raise ValueError("ego_anchor_x_ratio must be between 0 and 1.")
        clearance = finite("anchor_clearance_ratio", 0.0, 0.5)
        if not clearance < min(anchor, 1.0 - anchor):
            raise ValueError("Anchor clearance must fit within the image.")
        finite("minimum_boundary_coverage_ratio", 0.0, 1.0, strictly_positive=True)
        low_width = finite("minimum_lane_width_ratio", 0.0, 2.0, strictly_positive=True)
        high_width = finite("maximum_lane_width_ratio", 0.0, 2.0, strictly_positive=True)
        if high_width <= low_width:
            raise ValueError("Lane width limits are invalid.")
        finite("minimum_marking_run_ratio", 0.0, 1.0, strictly_positive=True)
        finite("marking_min_contrast", 0.0, 255.0, strictly_positive=True)

