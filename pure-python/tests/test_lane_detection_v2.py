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


from lane_detection import LaneDetectionParameters, LaneDetector
from lane_detection_v2 import (
    LaneCandidate,
    LaneDetectionDiagnostics,
    LaneDetectorV2,
)


class LaneDetectorV2Tests(
    unittest.TestCase
):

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

    @staticmethod
    def create_left_only_road() -> np.ndarray:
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

        return frame

    def test_thick_dark_tape_needs_flanks_outside_the_tape(self):
        grayscale = np.full((40, 640), 180, dtype=np.uint8)
        grayscale[:, 295:346] = 40
        paint_mask = np.zeros_like(grayscale)
        paint_mask[:, 295:346] = 255
        candidate = LaneCandidate(bottom_x=320, top_x=320)

        for ratio, expected in [(0.025, False), (0.06, True)]:
            with self.subTest(ratio=ratio):
                detector = LaneDetectorV2(LaneDetectionParameters(
                    marking_polarity="dark", marking_flank_distance_ratio=ratio,
                ))
                self.assertEqual(detector._has_marking_support(
                    candidate, grayscale, paint_mask, 0, 39,
                ), expected)

    def test_v2_hybrid_flank_contrast_can_preserve_asymmetric_support(
            self,
    ) -> None:
        grayscale = np.full(
            (40, 100),
            40,
            dtype=np.uint8,
        )

        paint_mask = np.zeros(
            grayscale.shape,
            dtype=np.uint8,
        )

        top = 10
        bottom = 29

        for row in range(
            top,
            bottom + 1,
        ):
            grayscale[
                row,
                49:52,
            ] = 80

            paint_mask[
                row,
                49:52,
            ] = 255

            grayscale[
                row,
                43:48,
            ] = 20

            grayscale[
                row,
                53:58,
            ] = 80

        candidate = LaneCandidate(
            bottom_x=50.0,
            top_x=50.0,
        )

        v1_support = (
            LaneDetector()._has_marking_support(
                candidate,
                grayscale,
                paint_mask,
                top,
                bottom,
            )
        )

        v2_support = (
            LaneDetectorV2()._has_marking_support(
                candidate,
                grayscale,
                paint_mask,
                top,
                bottom,
            )
        )

        self.assertFalse(
            v1_support
        )

        self.assertTrue(
            v2_support
        )


    def test_v2_hybrid_flank_contrast_rejects_mean_only_support(
            self,
    ) -> None:
        grayscale = np.full(
            (40, 100),
            40,
            dtype=np.uint8,
        )

        paint_mask = np.zeros(
            grayscale.shape,
            dtype=np.uint8,
        )

        top = 10
        bottom = 29

        for row in range(
            top,
            bottom + 1,
        ):
            grayscale[
                row,
                49:52,
            ] = 70

            paint_mask[
                row,
                49:52,
            ] = 255

            grayscale[
                row,
                43:48,
            ] = 20

            grayscale[
                row,
                53:58,
            ] = 80

        candidate = LaneCandidate(
            bottom_x=50.0,
            top_x=50.0,
        )

        v2_support = (
            LaneDetectorV2()._has_marking_support(
                candidate,
                grayscale,
                paint_mask,
                top,
                bottom,
            )
        )

        self.assertFalse(
            v2_support
        )

    def test_v1_and_v2_detect_simple_lane(
        self,
    ) -> None:
        frame = (
            self.create_test_road()
        )

        v1_result = (
            LaneDetector().detect(
                frame
            )
        )

        v2_result = (
            LaneDetectorV2().detect(
                frame
            )
        )

        self.assertTrue(
            v1_result.success
        )

        self.assertTrue(
            v2_result.success
        )

        self.assertEqual(
            v2_result.status,
            "detected",
        )

    def test_empty_frame_has_no_supported_boundaries(
        self,
    ) -> None:
        frame = np.zeros(
            (720, 1280, 3),
            dtype=np.uint8,
        )

        result = (
            LaneDetectorV2().detect(
                frame
            )
        )

        self.assertFalse(
            result.success
        )

        self.assertEqual(
            result.status,
            "no_supported_boundaries",
        )

        self.assertEqual(
            result.diagnostics.raw_segment_count,
            0,
        )

    def test_preserves_single_left_boundary(
        self,
    ) -> None:
        result = (
            LaneDetectorV2().detect(
                self.create_left_only_road()
            )
        )

        self.assertFalse(
            result.success
        )

        self.assertEqual(
            result.status,
            "missing_boundary",
        )

        self.assertIsNotNone(
            result.left_lane
        )

        self.assertIsNone(
            result.right_lane
        )

        self.assertEqual(
            result.diagnostics.rejection_reason,
            "missing_right_boundary",
        )

    def test_diagnostics_track_candidate_reduction(
        self,
    ) -> None:
        result = (
            LaneDetectorV2().detect(
                self.create_test_road()
            )
        )

        diagnostics = (
            result.diagnostics
        )

        self.assertGreater(
            diagnostics.raw_segment_count,
            0,
        )

        self.assertGreaterEqual(
            diagnostics.raw_segment_count,
            diagnostics.geometric_segment_count,
        )

        self.assertEqual(
            (
                diagnostics.geometric_left_count
                + diagnostics.geometric_right_count
                + diagnostics.geometric_anchor_count
            ),
            diagnostics.geometric_segment_count,
        )

        self.assertEqual(
            (
                diagnostics.grouped_left_count
                + diagnostics.grouped_right_count
                + diagnostics.grouped_anchor_count
            ),
            diagnostics.grouped_candidate_count,
        )

        self.assertGreaterEqual(
            diagnostics.grouped_candidate_count,
            diagnostics.supported_candidate_count,
        )

        self.assertEqual(
            diagnostics.left_candidate_count,
            1,
        )

        self.assertEqual(
            diagnostics.right_candidate_count,
            1,
        )

        self.assertGreaterEqual(
            diagnostics.pre_support_left_count,
            diagnostics.supported_left_count,
        )

        self.assertGreaterEqual(
            diagnostics.pre_support_right_count,
            diagnostics.supported_right_count,
        )

        self.assertEqual(
            (
                diagnostics.supported_left_count
                + diagnostics.supported_right_count
                + diagnostics.supported_anchor_count
            ),
            diagnostics.supported_candidate_count,
        )

        self.assertEqual(
            (
                diagnostics.coverage_rejected_left_count
                + diagnostics.coverage_rejected_right_count
                + diagnostics.coverage_rejected_anchor_count
            ),
            diagnostics.coverage_rejected_count,
        )

    def test_records_selected_pair_geometry_diagnostics(
            self,
    ) -> None:
        diagnostics = LaneDetectionDiagnostics()

        left = LaneCandidate(
            bottom_x=200.0,
            top_x=400.0,
        )

        right = LaneCandidate(
            bottom_x=800.0,
            top_x=600.0,
        )

        _, _, status = (
            LaneDetectorV2()
            ._select_lane_boundaries_with_diagnostics(
                candidates=[
                    left,
                    right,
                ],
                width=1000,
                height=720,
                diagnostics=diagnostics,
            )
        )

        self.assertEqual(
            status,
            "detected",
        )

        self.assertAlmostEqual(
            diagnostics.selected_bottom_width_ratio,
            0.6,
        )

        self.assertAlmostEqual(
            diagnostics.selected_top_bottom_width_ratio,
            1.0 / 3.0,
        )

        self.assertAlmostEqual(
            diagnostics.selected_left_clearance_ratio,
            0.3,
        )

        self.assertAlmostEqual(
            diagnostics.selected_right_clearance_ratio,
            0.3,
        )

        self.assertAlmostEqual(
            diagnostics.selected_anchor_balance_ratio,
            1.0,
        )

if __name__ == "__main__":
    unittest.main()
