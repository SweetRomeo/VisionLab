"""Diagnostic second-generation lane detector.

LaneDetectorV2 preserves the geometric target-lane concept used by the
baseline detector while exposing candidate-level diagnostics.

The first V2 milestone intentionally keeps the baseline thresholds unchanged.
Its purpose is to explain where lane-boundary candidates are lost before
changing detector behaviour.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from lane_detection import (
    LaneDetectionParameters,
    LaneDetector,
    LaneLine,
)


@dataclass(frozen=True)
class LaneCandidate:
    bottom_x: float
    top_x: float


@dataclass
class LaneDetectionDiagnostics:
    raw_segment_count: int = 0

    geometric_segment_count: int = 0
    geometric_left_count: int = 0
    geometric_right_count: int = 0
    geometric_anchor_count: int = 0

    grouped_candidate_count: int = 0
    grouped_left_count: int = 0
    grouped_right_count: int = 0
    grouped_anchor_count: int = 0

    coverage_rejected_count: int = 0
    coverage_rejected_left_count: int = 0
    coverage_rejected_right_count: int = 0
    coverage_rejected_anchor_count: int = 0

    pre_support_left_count: int = 0
    pre_support_right_count: int = 0
    pre_support_anchor_count: int = 0

    support_rejected_count: int = 0
    support_rejected_left_count: int = 0
    support_rejected_right_count: int = 0
    support_rejected_anchor_count: int = 0

    refinement_rejected_count: int = 0
    geometry_rejected_count: int = 0

    supported_candidate_count: int = 0
    supported_left_count: int = 0
    supported_right_count: int = 0
    supported_anchor_count: int = 0

    anchor_candidate_count: int = 0
    left_candidate_count: int = 0
    right_candidate_count: int = 0

    selected_bottom_width_ratio: float | None = None
    selected_top_bottom_width_ratio: float | None = None
    selected_left_clearance_ratio: float | None = None
    selected_right_clearance_ratio: float | None = None
    selected_anchor_balance_ratio: float | None = None

    selected_left: LaneLine | None = None
    selected_right: LaneLine | None = None

    rejection_reason: str | None = None


@dataclass
class LaneDetectionResultV2:
    output_frame: np.ndarray
    edge_frame: np.ndarray
    roi_edge_frame: np.ndarray

    left_lane: LaneLine | None
    right_lane: LaneLine | None

    status: str
    diagnostics: LaneDetectionDiagnostics = field(
        default_factory=LaneDetectionDiagnostics
    )

    @property
    def success(self) -> bool:
        return (
            self.status == "detected"
            and self.left_lane is not None
            and self.right_lane is not None
        )


class LaneDetectorV2(LaneDetector):
    """Second-generation geometric lane detector.

    V2 preserves the target-lane definition used by V1 while exposing
    diagnostics and applying isolated calibration-driven photometric and
    geometric validation changes. V1 remains the frozen baseline.
    """

    def __init__(
        self,
        parameters: LaneDetectionParameters | None = None,
    ) -> None:
        super().__init__(parameters)

    def _has_marking_support(
        self,
        candidate: LaneCandidate,
        grayscale: np.ndarray,
        paint_mask: np.ndarray,
        top: int,
        bottom: int,
    ) -> bool:
        """Require marking support using hybrid local flank contrast.

    V2 balances the brighter nearby flank with the mean brightness
    of both flanks. This is less strict than the V1 maximum-flank
    rule while remaining more selective than pure mean contrast.
    """
        width = grayscale.shape[1]

        rows = np.arange(
            top,
            bottom + 1,
        )

        xs = np.rint(
            candidate.top_x
            + (
                rows - top
            )
            * (
                candidate.bottom_x
                - candidate.top_x
            )
            / (
                bottom - top
            )
        ).astype(int)

        half = max(
            1,
            round(width * 0.005),
        )

        distance = max(
            5,
            round(width * self.parameters.marking_flank_distance_ratio),
        )

        margin = max(half, distance + 2)
        valid = (
            (xs >= margin) & (xs < width - margin)
        )

        support = np.zeros(
            len(rows),
            dtype=bool,
        )

        if valid.any():
            y = rows[valid]
            x = xs[valid]

            centre_x = (
                x[:, None]
                + np.arange(
                    -half,
                    half + 1,
                )
            )

            colour = (
                paint_mask[
                    y[:, None],
                    centre_x,
                ]
                > 0
            )

            if self.parameters.marking_polarity == "dark":
                centre = np.where(colour, grayscale[y[:, None], centre_x].astype(np.int16), 256).min(axis=1)
            else:
                centre = np.where(
                    colour,
                    grayscale[
                        y[:, None],
                        centre_x,
                    ].astype(np.int16),
                    -1,
                ).max(axis=1)

            left = np.median(
                grayscale[
                    y[:, None],
                    (
                        x[:, None]
                        - distance
                        + np.arange(-2, 3)
                    ),
                ],
                axis=1,
            )

            right = np.median(
                grayscale[
                    y[:, None],
                    (
                        x[:, None]
                        + distance
                        + np.arange(-2, 3)
                    ),
                ],
                axis=1,
            )

            flank_mean = (
                left + right
            ) / 2.0

            if self.parameters.marking_polarity == "dark":
                local_background = (np.minimum(left, right) + flank_mean) / 2.0
                support[valid] = local_background - centre >= self.parameters.marking_min_contrast
            else:
                local_background = (
                    np.maximum(
                        left,
                        right,
                    )
                    + flank_mean
                ) / 2.0
    
                support[valid] = (
                    centre
                    - local_background
                    >= self.parameters.marking_min_contrast
                )

        changes = np.flatnonzero(
            np.diff(
                np.r_[
                    False,
                    support,
                    False,
                ].astype(np.int8)
            )
        )

        longest_run = max(
            (
                changes[1::2]
                - changes[::2]
            ),
            default=0,
        )

        return (
            longest_run
            >= max(
                3,
                (
                    bottom - top
                )
                * self.parameters.minimum_marking_run_ratio,
            )
        )

    def detect(
        self,
        frame: np.ndarray,
    ) -> LaneDetectionResultV2:
        self._validate_frame(frame)

        p = self.parameters

        grayscale = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY,
        )

        blurred = cv2.GaussianBlur(
            grayscale,
            (
                p.blur_kernel_size,
                p.blur_kernel_size,
            ),
            0,
        )

        edges = cv2.Canny(
            blurred,
            p.canny_low_threshold,
            p.canny_high_threshold,
        )

        roi_edges = (
            self._apply_region_of_interest(
                edges
            )
        )

        if p.use_color_filter:
            paint_mask = self._marking_mask(
                frame
            )

            size = (
                p.color_mask_dilation_size
            )

            roi_edges = cv2.bitwise_and(
                roi_edges,
                cv2.dilate(
                    paint_mask,
                    np.ones(
                        (size, size),
                        dtype=np.uint8,
                    ),
                ),
            )
        else:
            paint_mask = np.full(
                grayscale.shape,
                255,
                dtype=np.uint8,
            )

        segments = cv2.HoughLinesP(
            roi_edges,
            rho=p.hough_rho,
            theta=np.deg2rad(
                p.hough_theta_degrees
            ),
            threshold=p.hough_threshold,
            minLineLength=(
                p.hough_min_line_length
            ),
            maxLineGap=(
                p.hough_max_line_gap
            ),
        )

        diagnostics = (
            LaneDetectionDiagnostics()
        )

        candidates = (
            self._boundary_candidates_with_diagnostics(
                segments=segments,
                width=frame.shape[1],
                height=frame.shape[0],
                grayscale=grayscale,
                paint_mask=paint_mask,
                diagnostics=diagnostics,
            )
        )

        (
            left_lane,
            right_lane,
            status,
        ) = self._select_lane_boundaries_with_diagnostics(
            candidates=candidates,
            width=frame.shape[1],
            height=frame.shape[0],
            diagnostics=diagnostics,
        )

        output = frame.copy()

        if (
            status == "detected"
            and left_lane is not None
            and right_lane is not None
        ):
            self._draw_target_lane(
                output,
                left_lane,
                right_lane,
            )
        else:
            # Unlike V1, preserve and draw a valid one-sided
            # boundary during diagnostic runs.
            self._draw_lane(
                output,
                left_lane,
            )

            self._draw_lane(
                output,
                right_lane,
            )

        return LaneDetectionResultV2(
            output_frame=output,
            edge_frame=edges,
            roi_edge_frame=roi_edges,
            left_lane=left_lane,
            right_lane=right_lane,
            status=status,
            diagnostics=diagnostics,
        )

    def _boundary_candidates_with_diagnostics(
        self,
        *,
        segments: np.ndarray | None,
        width: int,
        height: int,
        grayscale: np.ndarray,
        paint_mask: np.ndarray,
        diagnostics: LaneDetectionDiagnostics,
    ) -> list[LaneCandidate]:
        top, bottom = self._roi_y_bounds(
            height
        )

        if (
            segments is None
            or bottom <= top
        ):
            diagnostics.rejection_reason = (
                "no_hough_segments"
            )
            return []

        segment_values = np.asarray(
            segments
        ).reshape(-1, 4)

        diagnostics.raw_segment_count = len(
            segment_values
        )

        p = self.parameters

        margin = (
            width
            * p.bottom_extrapolation_margin_ratio
        )

        tolerance = (
            width
            * p.lane_consensus_tolerance_ratio
        )

        geometric_values: list[
            tuple[
                float,
                float,
                float,
                float,
                float,
            ]
        ] = []

        for segment in segment_values:
            x1, y1, x2, y2 = map(
                float,
                segment,
            )

            if not np.isfinite(
                [x1, y1, x2, y2]
            ).all():
                continue

            dx = x2 - x1
            dy = y2 - y1

            if abs(dy) < 1.0:
                continue

            if (
                abs(dy)
                < p.minimum_absolute_slope
                * abs(dx)
            ):
                continue

            if (
                p.maximum_absolute_slope
                is not None
            ):
                if (
                    dx == 0
                    or abs(dy / dx)
                    > p.maximum_absolute_slope
                ):
                    continue

            a = dx / dy
            b = x1 - a * y1

            bottom_x = (
                a * bottom + b
            )

            top_x = (
                a * top + b
            )

            if not (
                -margin
                <= bottom_x
                <= width - 1 + margin
            ):
                continue

            if not (
                width
                * p.roi_top_left_x_ratio
                <= top_x
                <= width
                * p.roi_top_right_x_ratio
            ):
                continue

            start = max(
                top,
                min(y1, y2),
            )

            end = min(
                bottom,
                max(y1, y2),
            )

            if end <= start:
                continue

            geometric_values.append(
                (
                    bottom_x,
                    top_x,
                    float(
                        np.hypot(
                            dx,
                            dy,
                        )
                    ),
                    start,
                    end,
                )
            )

        diagnostics.geometric_segment_count = (
            len(geometric_values)
        )

        anchor = (
            width
            * p.ego_anchor_x_ratio
        )

        clearance = (
            width
            * p.anchor_clearance_ratio
        )

        def bottom_x_side(
            bottom_x: float,
        ) -> str:
            if (
                abs(
                    bottom_x
                    - anchor
                )
                <= clearance
            ):
                return "anchor"

            if (
                bottom_x
                < anchor - clearance
            ):
                return "left"

            return "right"

        for value in geometric_values:
            side = bottom_x_side(
                value[0]
            )

            attribute = (
                f"geometric_{side}_count"
            )

            setattr(
                diagnostics,
                attribute,
                getattr(
                    diagnostics,
                    attribute,
                )
                + 1,
            )

        groups: list[
            list[
                tuple[
                    float,
                    float,
                    float,
                    float,
                    float,
                ]
            ]
        ] = []

        for value in sorted(
            geometric_values
        ):
            possible_groups: list[
                tuple[float, int]
            ] = []

            for index, group in enumerate(
                groups
            ):
                bottom_positions = [
                    item[0]
                    for item in group
                ] + [value[0]]

                top_positions = [
                    item[1]
                    for item in group
                ] + [value[1]]

                if (
                    max(bottom_positions)
                    - min(bottom_positions)
                    <= tolerance
                    and max(top_positions)
                    - min(top_positions)
                    <= tolerance
                ):
                    distance = (
                        abs(
                            value[0]
                            - np.mean(
                                bottom_positions
                            )
                        )
                        + abs(
                            value[1]
                            - np.mean(
                                top_positions
                            )
                        )
                    )

                    possible_groups.append(
                        (
                            distance,
                            index,
                        )
                    )

            if possible_groups:
                _, selected_index = min(
                    possible_groups
                )

                groups[
                    selected_index
                ].append(
                    value
                )
            else:
                groups.append(
                    [value]
                )

        diagnostics.grouped_candidate_count = (
            len(groups)
        )

        for group in groups:
            weights = [
                value[2]
                for value in group
            ]

            grouped_bottom_x = float(
                np.average(
                    [
                        value[0]
                        for value in group
                    ],
                    weights=weights,
                )
            )

            side = bottom_x_side(
                grouped_bottom_x
            )

            attribute = (
                f"grouped_{side}_count"
            )

            setattr(
                diagnostics,
                attribute,
                getattr(
                    diagnostics,
                    attribute,
                )
                + 1,
            )

        candidates: list[
            LaneCandidate
        ] = []

        anchor = (
            width
            * p.ego_anchor_x_ratio
        )

        clearance = (
            width
            * p.anchor_clearance_ratio
        )

        def candidate_side(
            candidate: LaneCandidate,
        ) -> str:
            if (
                abs(
                    candidate.bottom_x
                    - anchor
                )
                <= clearance
            ):
                return "anchor"

            if (
                candidate.bottom_x
                < anchor - clearance
            ):
                return "left"

            return "right"

        def increment_side_count(
            prefix: str,
            side: str,
        ) -> None:
            attribute = (
                f"{prefix}_{side}_count"
            )

            setattr(
                diagnostics,
                attribute,
                getattr(
                    diagnostics,
                    attribute,
                )
                + 1,
            )

        for group in groups:
            coverage = self._coverage(
                [
                    (
                        value[3],
                        value[4],
                    )
                    for value in group
                ]
            )

            minimum_coverage = (
                (
                    bottom - top
                )
                * p.minimum_boundary_coverage_ratio
            )

            weights = [
                value[2]
                for value in group
            ]

            candidate = LaneCandidate(
                bottom_x=float(
                    np.average(
                        [
                            value[0]
                            for value in group
                        ],
                        weights=weights,
                    )
                ),
                top_x=float(
                    np.average(
                        [
                            value[1]
                            for value in group
                        ],
                        weights=weights,
                    )
                ),
            )

            side = candidate_side(
                candidate
            )

            if coverage < minimum_coverage:
                diagnostics.coverage_rejected_count += 1
                increment_side_count(
                    "coverage_rejected",
                    side,
                )
                continue

            increment_side_count(
                "pre_support",
                side,
            )

            if not self._has_marking_support(
                candidate,
                grayscale,
                paint_mask,
                top,
                bottom,
            ):
                diagnostics.support_rejected_count += 1
                increment_side_count(
                    "support_rejected",
                    side,
                )
                continue

            refined = self._refine_boundary(
                candidate,
                paint_mask,
                top,
                bottom,
            )

            if refined is None:
                diagnostics.refinement_rejected_count += 1
                continue

            if not (
                -margin
                <= refined.bottom_x
                <= width - 1 + margin
            ):
                diagnostics.geometry_rejected_count += 1
                continue

            if not (
                width
                * p.roi_top_left_x_ratio
                <= refined.top_x
                <= width
                * p.roi_top_right_x_ratio
            ):
                diagnostics.geometry_rejected_count += 1
                continue

            inverse_slope = abs(
                (
                    refined.bottom_x
                    - refined.top_x
                )
                / (bottom - top)
            )

            if (
                inverse_slope
                > 1.0
                / p.minimum_absolute_slope
            ):
                diagnostics.geometry_rejected_count += 1
                continue

            if (
                p.maximum_absolute_slope
                is not None
                and inverse_slope
                < 1.0
                / p.maximum_absolute_slope
            ):
                diagnostics.geometry_rejected_count += 1
                continue

            refined_candidate = (
                LaneCandidate(
                    bottom_x=(
                        refined.bottom_x
                    ),
                    top_x=(
                        refined.top_x
                    ),
                )
            )

            refined_side = (
                candidate_side(
                    refined_candidate
                )
            )

            if not self._has_marking_support(
                refined,
                grayscale,
                paint_mask,
                top,
                bottom,
            ):
                diagnostics.support_rejected_count += 1
                increment_side_count(
                    "support_rejected",
                    refined_side,
                )
                continue

            candidates.append(
                refined_candidate
            )

            increment_side_count(
                "supported",
                refined_side,
            )

        diagnostics.supported_candidate_count = (
            len(candidates)
        )

        if not candidates:
            diagnostics.rejection_reason = (
                "all_candidates_rejected"
            )

        return candidates

    def _select_lane_boundaries_with_diagnostics(
        self,
        *,
        candidates: list[LaneCandidate],
        width: int,
        height: int,
        diagnostics: LaneDetectionDiagnostics,
    ) -> tuple[
        LaneLine | None,
        LaneLine | None,
        str,
    ]:
        if not candidates:
            diagnostics.rejection_reason = (
                diagnostics.rejection_reason
                or "no_supported_candidates"
            )

            return (
                None,
                None,
                "no_supported_boundaries",
            )

        p = self.parameters

        anchor = (
            width
            * p.ego_anchor_x_ratio
        )

        clearance = (
            width
            * p.anchor_clearance_ratio
        )

        anchor_candidates = [
            candidate
            for candidate in candidates
            if abs(
                candidate.bottom_x
                - anchor
            )
            <= clearance
        ]

        diagnostics.anchor_candidate_count = (
            len(anchor_candidates)
        )

        if anchor_candidates:
            diagnostics.rejection_reason = (
                "candidate_on_anchor"
            )

            return (
                None,
                None,
                "anchor_on_boundary",
            )

        left_candidates = [
            candidate
            for candidate in candidates
            if (
                candidate.bottom_x
                < anchor - clearance
            )
        ]

        right_candidates = [
            candidate
            for candidate in candidates
            if (
                candidate.bottom_x
                > anchor + clearance
            )
        ]

        diagnostics.left_candidate_count = (
            len(left_candidates)
        )

        diagnostics.right_candidate_count = (
            len(right_candidates)
        )

        selected_left = (
            max(
                left_candidates,
                key=lambda candidate: (
                    candidate.bottom_x
                ),
            )
            if left_candidates
            else None
        )

        selected_right = (
            min(
                right_candidates,
                key=lambda candidate: (
                    candidate.bottom_x
                ),
            )
            if right_candidates
            else None
        )

        top, bottom = self._roi_y_bounds(
            height
        )

        def visible_line(
            candidate: LaneCandidate | None,
        ) -> LaneLine | None:
            if candidate is None:
                return None

            visible, lower, upper = (
                cv2.clipLine(
                    (
                        0,
                        0,
                        width,
                        height,
                    ),
                    (
                        round(
                            candidate.bottom_x
                        ),
                        bottom,
                    ),
                    (
                        round(
                            candidate.top_x
                        ),
                        top,
                    ),
                )
            )

            if (
                not visible
                or lower[1] <= upper[1]
            ):
                return None

            return LaneLine(
                lower[0],
                lower[1],
                upper[0],
                upper[1],
            )

        left_line = visible_line(
            selected_left
        )

        right_line = visible_line(
            selected_right
        )

        diagnostics.selected_left = (
            left_line
        )

        diagnostics.selected_right = (
            right_line
        )

        if (
            selected_left is None
            or selected_right is None
        ):
            if selected_left is None:
                diagnostics.rejection_reason = (
                    "missing_left_boundary"
                )
            else:
                diagnostics.rejection_reason = (
                    "missing_right_boundary"
                )

            return (
                left_line,
                right_line,
                "missing_boundary",
            )

        left_clearance = (
            anchor
            - selected_left.bottom_x
        )

        right_clearance = (
            selected_right.bottom_x
            - anchor
        )

        bottom_width = (
            selected_right.bottom_x
            - selected_left.bottom_x
        )

        top_width = (
            selected_right.top_x
            - selected_left.top_x
        )

        diagnostics.selected_bottom_width_ratio = (
            bottom_width
            / width
        )

        diagnostics.selected_top_bottom_width_ratio = (
            (
                top_width
                / bottom_width
            )
            if bottom_width > 0
            else None
        )

        diagnostics.selected_left_clearance_ratio = (
            left_clearance
            / width
        )

        diagnostics.selected_right_clearance_ratio = (
            right_clearance
            / width
        )

        diagnostics.selected_anchor_balance_ratio = (
            (
                min(
                    left_clearance,
                    right_clearance,
                )
                / max(
                    left_clearance,
                    right_clearance,
                )
            )
            if max(
                left_clearance,
                right_clearance,
            ) > 0
            else None
        )

        lane_width = (
            (
                selected_right.bottom_x
                - selected_left.bottom_x
            )
            / width
        )

        if not (
            p.minimum_lane_width_ratio
            <= lane_width
            <= p.maximum_lane_width_ratio
        ):
            diagnostics.rejection_reason = (
                "lane_width_out_of_range"
            )

            return (
                None,
                None,
                "lane_width_out_of_range",
            )

        top_width = (
            selected_right.top_x
            - selected_left.top_x
        )

        bottom_width = (
            selected_right.bottom_x
            - selected_left.bottom_x
        )

        if not (
            0
            < top_width
            < bottom_width
        ):
            diagnostics.rejection_reason = (
                "invalid_lane_geometry"
            )

            return (
                None,
                None,
                "invalid_lane_geometry",
            )

        if (
            left_line is None
            or right_line is None
        ):
            diagnostics.rejection_reason = (
                "boundary_outside_image"
            )

            return (
                None,
                None,
                "invalid_lane_geometry",
            )

        if not self._is_valid_lane_pair(
            left_line,
            right_line,
            width,
        ):
            diagnostics.rejection_reason = (
                "invalid_lane_pair"
            )

            return (
                None,
                None,
                "invalid_lane_geometry",
            )

        diagnostics.rejection_reason = None

        return (
            left_line,
            right_line,
            "detected",
        )
