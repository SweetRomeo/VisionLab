import sys
import unittest
from pathlib import Path


PURE_PYTHON_DIRECTORY = (
    Path(__file__).resolve().parents[1]
)

if str(PURE_PYTHON_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(PURE_PYTHON_DIRECTORY),
    )


from lane_detection import LaneLine
from lane_evaluation import LaneEvaluator


class LaneEvaluatorTests(unittest.TestCase):

    def test_perfect_detection_has_zero_error(
        self,
    ) -> None:
        ground_truth_left = LaneLine(
            x1=250,
            y1=719,
            x2=540,
            y2=430,
        )

        ground_truth_right = LaneLine(
            x1=1030,
            y1=719,
            x2=740,
            y2=430,
        )

        result = LaneEvaluator.evaluate(
            detected_left=ground_truth_left,
            detected_right=ground_truth_right,
            ground_truth_left=ground_truth_left,
            ground_truth_right=ground_truth_right,
        )

        self.assertTrue(result.success)

        self.assertEqual(
            result.detected_boundary_count,
            2,
        )

        self.assertIsNotNone(result.left)
        self.assertIsNotNone(result.right)

        self.assertAlmostEqual(
            result.left.mean_position_error_px,
            0.0,
        )

        self.assertAlmostEqual(
            result.right.mean_position_error_px,
            0.0,
        )

        self.assertAlmostEqual(
            result.left.angle_error_deg,
            0.0,
        )

        self.assertAlmostEqual(
            result.right.angle_error_deg,
            0.0,
        )

        self.assertAlmostEqual(
            result.mean_position_error_px,
            0.0,
        )

        self.assertAlmostEqual(
            result.mean_angle_error_deg,
            0.0,
        )

    def test_shifted_detection_has_positive_error(
        self,
    ) -> None:
        ground_truth_left = LaneLine(
            x1=250,
            y1=719,
            x2=540,
            y2=430,
        )

        ground_truth_right = LaneLine(
            x1=1030,
            y1=719,
            x2=740,
            y2=430,
        )

        detected_left = LaneLine(
            x1=245,
            y1=719,
            x2=530,
            y2=430,
        )

        detected_right = LaneLine(
            x1=1020,
            y1=719,
            x2=735,
            y2=430,
        )

        result = LaneEvaluator.evaluate(
            detected_left=detected_left,
            detected_right=detected_right,
            ground_truth_left=ground_truth_left,
            ground_truth_right=ground_truth_right,
        )

        self.assertTrue(result.success)

        self.assertGreater(
            result.left.mean_position_error_px,
            0.0,
        )

        self.assertGreater(
            result.right.mean_position_error_px,
            0.0,
        )

        self.assertGreater(
            result.mean_position_error_px,
            0.0,
        )

    def test_missing_boundaries_are_reported_correctly(
        self,
    ) -> None:
        ground_truth_left = LaneLine(
            x1=250,
            y1=719,
            x2=540,
            y2=430,
        )

        ground_truth_right = LaneLine(
            x1=1030,
            y1=719,
            x2=740,
            y2=430,
        )

        result = LaneEvaluator.evaluate(
            detected_left=None,
            detected_right=None,
            ground_truth_left=ground_truth_left,
            ground_truth_right=ground_truth_right,
        )

        self.assertFalse(result.success)

        self.assertEqual(
            result.detected_boundary_count,
            0,
        )

        self.assertIsNone(result.left)
        self.assertIsNone(result.right)

        self.assertIsNone(
            result.mean_position_error_px
        )

        self.assertIsNone(
            result.mean_angle_error_deg
        )


if __name__ == "__main__":
    unittest.main()