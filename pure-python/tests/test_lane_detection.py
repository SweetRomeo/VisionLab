import sys
import unittest
from pathlib import Path

import cv2
import numpy as np


PURE_PYTHON_DIRECTORY = (
    Path(__file__).resolve().parents[1]
)

if str(PURE_PYTHON_DIRECTORY) not in sys.path:
    sys.path.insert(
        0,
        str(PURE_PYTHON_DIRECTORY),
    )


from lane_detection import LaneDetector, LaneLine


class LaneDetectorTests(unittest.TestCase):

    @staticmethod
    def create_test_road() -> np.ndarray:
        frame = np.zeros(
            (720, 1280, 3),
            dtype=np.uint8,
        )

        cv2.line(
            frame,
            (250, 719),
            (540, 430),
            (255, 255, 255),
            12,
        )

        cv2.line(
            frame,
            (1030, 719),
            (740, 430),
            (255, 255, 255),
            12,
        )

        return frame

    def test_detects_both_lane_boundaries(self) -> None:
        detector = LaneDetector()

        result = detector.detect(
            self.create_test_road()
        )

        self.assertTrue(result.success)

        self.assertIsNotNone(
            result.left_lane
        )

        self.assertIsNotNone(
            result.right_lane
        )

    def test_empty_frame_detects_no_lanes(self) -> None:
        detector = LaneDetector()

        frame = np.zeros(
            (720, 1280, 3),
            dtype=np.uint8,
        )

        result = detector.detect(frame)

        self.assertFalse(result.success)

        self.assertIsNone(
            result.left_lane
        )

        self.assertIsNone(
            result.right_lane
        )

    def test_crossing_lane_pair_is_invalid(self,) -> None:
        left_lane = LaneLine(
            x1=100,
            y1=719,
            x2=700,
            y2=432,
        )

        right_lane = LaneLine(
            x1=1180,
            y1=719,
            x2=580,
            y2=432,
        )

        self.assertFalse(
            LaneDetector._is_valid_lane_pair(
                left_lane,
                right_lane,
                1280,
            )
        )


if __name__ == "__main__":
    unittest.main()