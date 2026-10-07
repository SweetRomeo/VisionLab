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
    hough_threshold: int = 40
    hough_min_line_length: int = 40
    hough_max_line_gap: int = 100

    minimum_absolute_slope: float = 0.5
    maximum_absolute_slope: float = 2.5

    roi_top_y_ratio: float = 0.60
    roi_top_left_x_ratio: float = 0.42
    roi_top_right_x_ratio: float = 0.58
    roi_bottom_left_x_ratio: float = 0.08
    roi_bottom_right_x_ratio: float = 0.92


@dataclass(frozen=True)
class LaneLine:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class LaneDetectionResult:
    output_frame: np.ndarray
    edge_frame: np.ndarray
    roi_edge_frame: np.ndarray
    left_lane: LaneLine | None
    right_lane: LaneLine | None

    @property
    def success(self) -> bool:
        return (
            self.left_lane is not None
            and self.right_lane is not None
        )


class LaneDetector:
    def __init__(
        self,
        parameters: LaneDetectionParameters | None = None,
    ) -> None:
        self.parameters = (
            LaneDetectionParameters()
            if parameters is None
            else parameters
        )

        self._validate_parameters()

    def detect(
        self,
        frame: np.ndarray,
    ) -> LaneDetectionResult:
        self._validate_frame(frame)

        grayscale = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY,
        )

        blurred = cv2.GaussianBlur(
            grayscale,
            (
                self.parameters.blur_kernel_size,
                self.parameters.blur_kernel_size,
            ),
            0,
        )

        edges = cv2.Canny(
            blurred,
            self.parameters.canny_low_threshold,
            self.parameters.canny_high_threshold,
        )

        roi_edges = self._apply_region_of_interest(
            edges,
        )

        detected_segments = cv2.HoughLinesP(
            roi_edges,
            rho=self.parameters.hough_rho,
            theta=np.deg2rad(
                self.parameters.hough_theta_degrees
            ),
            threshold=self.parameters.hough_threshold,
            minLineLength=(
                self.parameters.hough_min_line_length
            ),
            maxLineGap=(
                self.parameters.hough_max_line_gap
            ),
        )

        left_lane, right_lane = (
            self._estimate_lane_lines(
                detected_segments,
                frame.shape[1],
                frame.shape[0],
            )
        )

        output_frame = frame.copy()

        self._draw_lane(
            output_frame,
            left_lane,
        )

        self._draw_lane(
            output_frame,
            right_lane,
        )

        return LaneDetectionResult(
            output_frame=output_frame,
            edge_frame=edges,
            roi_edge_frame=roi_edges,
            left_lane=left_lane,
            right_lane=right_lane,
        )

    def _apply_region_of_interest(
        self,
        edges: np.ndarray,
    ) -> np.ndarray:
        height, width = edges.shape

        vertices = np.array(
            [
                [
                    (
                        int(
                            width
                            * self.parameters
                            .roi_bottom_left_x_ratio
                        ),
                        height - 1,
                    ),
                    (
                        int(
                            width
                            * self.parameters
                            .roi_top_left_x_ratio
                        ),
                        int(
                            height
                            * self.parameters
                            .roi_top_y_ratio
                        ),
                    ),
                    (
                        int(
                            width
                            * self.parameters
                            .roi_top_right_x_ratio
                        ),
                        int(
                            height
                            * self.parameters
                            .roi_top_y_ratio
                        ),
                    ),
                    (
                        int(
                            width
                            * self.parameters
                            .roi_bottom_right_x_ratio
                        ),
                        height - 1,
                    ),
                ]
            ],
            dtype=np.int32,
        )

        mask = np.zeros_like(edges)

        cv2.fillPoly(
            mask,
            vertices,
            255,
        )

        return cv2.bitwise_and(
            edges,
            mask,
        )

    def _estimate_lane_lines(
        self,
        detected_segments: np.ndarray | None,
        width: int,
        height: int,
    ) -> tuple[
        LaneLine | None,
        LaneLine | None,
    ]:
        if detected_segments is None:
            return None, None

        left_candidates: list[
            tuple[float, float, float]
        ] = []

        right_candidates: list[
            tuple[float, float, float]
        ] = []

        center_x = width / 2.0

        for segment in detected_segments:
            x1, y1, x2, y2 = segment[0]

            delta_x = x2 - x1
            delta_y = y2 - y1

            if delta_x == 0:
                continue

            slope = delta_y / delta_x
            absolute_slope = abs(slope)

            if (
                absolute_slope
                < self.parameters.minimum_absolute_slope
                or absolute_slope
                > self.parameters.maximum_absolute_slope
            ):
                continue

            intercept = y1 - slope * x1

            length = float(
                np.hypot(
                    delta_x,
                    delta_y,
                )
            )

            average_x = (x1 + x2) / 2.0

            if (
                slope < 0
                and average_x < center_x
            ):
                left_candidates.append(
                    (
                        slope,
                        intercept,
                        length,
                    )
                )

            elif (
                slope > 0
                and average_x > center_x
            ):
                right_candidates.append(
                    (
                        slope,
                        intercept,
                        length,
                    )
                )

        left_lane = self._average_lane(
            left_candidates,
            width,
            height,
        )

        right_lane = self._average_lane(
            right_candidates,
            width,
            height,
        )

        return left_lane, right_lane

    def _average_lane(
        self,
        candidates: list[
            tuple[float, float, float]
        ],
        width: int,
        height: int,
    ) -> LaneLine | None:
        if not candidates:
            return None

        total_weight = sum(
            candidate[2]
            for candidate in candidates
        )

        if total_weight <= 0.0:
            return None

        slope = sum(
            candidate[0] * candidate[2]
            for candidate in candidates
        ) / total_weight

        intercept = sum(
            candidate[1] * candidate[2]
            for candidate in candidates
        ) / total_weight

        if abs(slope) < 1e-9:
            return None

        y1 = height - 1

        y2 = int(
            height
            * self.parameters.roi_top_y_ratio
        )

        x1 = int(
            (y1 - intercept) / slope
        )

        x2 = int(
            (y2 - intercept) / slope
        )

        x1 = int(
            np.clip(
                x1,
                0,
                width - 1,
            )
        )

        x2 = int(
            np.clip(
                x2,
                0,
                width - 1,
            )
        )

        return LaneLine(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
        )

    @staticmethod
    def _draw_lane(
        frame: np.ndarray,
        lane: LaneLine | None,
    ) -> None:
        if lane is None:
            return

        cv2.line(
            frame,
            (lane.x1, lane.y1),
            (lane.x2, lane.y2),
            (0, 255, 0),
            6,
            cv2.LINE_AA,
        )

    @staticmethod
    def _validate_frame(
        frame: np.ndarray,
    ) -> None:
        if not isinstance(
            frame,
            np.ndarray,
        ):
            raise TypeError(
                "frame must be a NumPy array."
            )

        if (
            frame.size == 0
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ValueError(
                "frame must be a non-empty "
                "H x W x 3 uint8 BGR image."
            )

    def _validate_parameters(
        self,
    ) -> None:
        kernel_size = (
            self.parameters.blur_kernel_size
        )

        if (
            kernel_size <= 0
            or kernel_size % 2 == 0
        ):
            raise ValueError(
                "blur_kernel_size must be "
                "a positive odd integer."
            )

        if (
            self.parameters.canny_low_threshold
            < 0
            or self.parameters.canny_high_threshold
            <= self.parameters.canny_low_threshold
        ):
            raise ValueError(
                "Canny thresholds are invalid."
            )

        if (
            self.parameters.minimum_absolute_slope
            <= 0.0
            or self.parameters.maximum_absolute_slope
            <= self.parameters.minimum_absolute_slope
        ):
            raise ValueError(
                "Lane slope limits are invalid."
            )