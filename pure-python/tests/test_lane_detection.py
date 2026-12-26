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


from lane_detection import LaneDetectionParameters, LaneDetector, LaneLine, _Boundary


class LaneDetectorTests(unittest.TestCase):

    def test_dark_run_centres_keep_edges_ties_and_inclusive_radius(self):
        detector = LaneDetector(LaneDetectionParameters(
            marking_polarity="dark", dark_min_width_ratio=0.15))
        mask = np.zeros((7, 20), dtype=np.uint8)
        mask[1, :3] = 255
        mask[2, 17:] = 255
        mask[3, 6:9] = mask[3, 12:15] = 255
        mask[4, 8:10] = 255  # narrower than three pixels
        mask[5, 7:13] = 255
        seed = _Boundary(10, 10)
        points = detector._dark_run_points(seed, mask, 1, 5, 9)
        np.testing.assert_array_equal(points, [[1, 1], [18, 2], [7, 3], [9.5, 5]])
        self.assertIsNone(detector._refine_boundary(seed, np.zeros_like(mask), 1, 5))

    def test_dark_run_points_match_row_search(self):
        rng = np.random.default_rng(113)
        detector = LaneDetector(LaneDetectionParameters(
            marking_polarity="dark", dark_min_width_ratio=0.02))
        for width in (37, 128, 640):
            for _ in range(10):
                mask = np.repeat(rng.random((30, width)) > .65, 8, axis=1)[:, :width]
                seed = _Boundary(*rng.uniform(-10, width + 10, size=2))
                radius = max(3, round(width * 0.05))
                expected = []
                for y in range(2, 28):
                    predicted = seed.top_x + (y - 2) * (seed.bottom_x - seed.top_x) / 25
                    edges = np.flatnonzero(np.diff(np.r_[False, mask[y], False]))
                    centres = [(a + b - 1) / 2 for a, b in zip(edges[::2], edges[1::2])
                               if b - a >= max(1, round(width * .02))]
                    if centres:
                        x = min(centres, key=lambda x: abs(x - predicted))
                        if abs(x - predicted) <= radius:
                            expected.append((x, y))
                points = detector._dark_run_points(seed, mask, 2, 27, radius)
                np.testing.assert_array_equal(points, np.asarray(expected).reshape(-1, 2))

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
