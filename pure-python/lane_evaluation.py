from dataclasses import dataclass
import math

from lane_detection import LaneLine


@dataclass(frozen=True)
class LaneLineMetrics:
    bottom_position_error_px: float
    top_position_error_px: float
    mean_position_error_px: float
    angle_error_deg: float


@dataclass(frozen=True)
class LaneEvaluationResult:
    left: LaneLineMetrics | None
    right: LaneLineMetrics | None

    @property
    def detected_boundary_count(self) -> int:
        return int(self.left is not None) + int(
            self.right is not None
        )

    @property
    def success(self) -> bool:
        return self.detected_boundary_count == 2

    @property
    def mean_position_error_px(self) -> float | None:
        values = [
            metrics.mean_position_error_px
            for metrics in (self.left, self.right)
            if metrics is not None
        ]

        if not values:
            return None

        return sum(values) / len(values)

    @property
    def mean_angle_error_deg(self) -> float | None:
        values = [
            metrics.angle_error_deg
            for metrics in (self.left, self.right)
            if metrics is not None
        ]

        if not values:
            return None

        return sum(values) / len(values)


class LaneEvaluator:
    @staticmethod
    def evaluate(
        detected_left: LaneLine | None,
        detected_right: LaneLine | None,
        ground_truth_left: LaneLine,
        ground_truth_right: LaneLine,
    ) -> LaneEvaluationResult:
        left_metrics = LaneEvaluator._evaluate_line(
            detected_left,
            ground_truth_left,
        )

        right_metrics = LaneEvaluator._evaluate_line(
            detected_right,
            ground_truth_right,
        )

        return LaneEvaluationResult(
            left=left_metrics,
            right=right_metrics,
        )

    @staticmethod
    def _evaluate_line(
        detected: LaneLine | None,
        ground_truth: LaneLine,
    ) -> LaneLineMetrics | None:
        if detected is None:
            return None

        bottom_error = abs(
            detected.x1 - ground_truth.x1
        )

        top_error = abs(
            detected.x2 - ground_truth.x2
        )

        mean_position_error = (
            bottom_error + top_error
        ) / 2.0

        detected_angle = (
            LaneEvaluator._line_angle_degrees(
                detected
            )
        )

        ground_truth_angle = (
            LaneEvaluator._line_angle_degrees(
                ground_truth
            )
        )

        angle_difference = abs(
            detected_angle - ground_truth_angle
        )

        angle_error = min(
            angle_difference,
            180.0 - angle_difference,
        )

        return LaneLineMetrics(
            bottom_position_error_px=float(
                bottom_error
            ),
            top_position_error_px=float(
                top_error
            ),
            mean_position_error_px=float(
                mean_position_error
            ),
            angle_error_deg=float(
                angle_error
            ),
        )

    @staticmethod
    def _line_angle_degrees(
        line: LaneLine,
    ) -> float:
        delta_x = line.x2 - line.x1
        delta_y = line.y2 - line.y1

        angle = math.degrees(
            math.atan2(
                delta_y,
                delta_x,
            )
        )

        return angle % 180.0