"""Single-lane selection regressions; run beside lane_detection.py.

    python -m unittest test_lane_detection.py -v

These fixtures have known boundaries. They check lane selection and failure
behaviour, not accuracy on an unlabelled road dataset or live camera timing.
"""

from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import os

import cv2
import numpy as np

from lane_detection import LaneDetector, LaneDetectionParameters
from lane_detection_compare import apply_clahe, load_detector_parameters


class SingleLaneTests(unittest.TestCase):
    def setUp(self):
        self.width, self.height = 1000, 600
        self.params = replace(
            LaneDetectionParameters(), roi_top_y_ratio=0.5,
            roi_top_left_x_ratio=0.0, roi_top_right_x_ratio=1.0,
            roi_bottom_left_x_ratio=0.0, roi_bottom_right_x_ratio=1.0,
        )
        self.blank = np.full((self.height, self.width, 3), 35, dtype=np.uint8)
        self.left = (300, 599, 450, 300)
        self.right = (700, 599, 550, 300)

    @staticmethod
    def draw(frame, line, colour=(235, 235, 235), thickness=6):
        cv2.line(frame, line[:2], line[2:], colour, thickness)

    def assert_fit(self, result, left, right, tolerance=12):
        self.assertTrue(result.success, result.status)
        self.assertEqual(result.status, "detected")
        for actual, expected in zip((result.left_lane, result.right_lane), (left, right)):
            x1, y1, x2, y2 = expected
            for x, y in ((actual.x1, actual.y1), (actual.x2, actual.y2)):
                expected_x = x2 + (y - y2) * (x1 - x2) / (y1 - y2)
                self.assertLessEqual(abs(x - expected_x), tolerance)

    def test_nearest_lane_wins_over_stronger_outer_road_edges(self):
        frame = self.blank.copy()
        for outer in ((80, 599, 400, 300), (920, 599, 600, 300)):
            self.draw(frame, outer, thickness=12)
        for line in (self.left, self.right):
            self.draw(frame, line, thickness=4)
        for image in (frame, apply_clahe(frame)):
            self.assert_fit(LaneDetector(self.params).detect(image), self.left, self.right)

    def test_vertical_divider_selects_right_lane(self):
        frame = self.blank.copy()
        left, right = (450, 599, 450, 300), (800, 599, 570, 300)
        for line in ((80, 599, 320, 300), left, right):
            self.draw(frame, line)
        detector = LaneDetector(replace(self.params, ego_anchor_x_ratio=0.65))
        for image in (frame, apply_clahe(frame)):
            self.assert_fit(detector.detect(image), left, right)

    def test_anchor_on_divider_does_not_select_outer_road(self):
        frame = self.blank.copy()
        for line in ((80, 599, 400, 300), (500, 599, 500, 300), (920, 599, 600, 300)):
            self.draw(frame, line)
        for image in (frame, apply_clahe(frame)):
            result = LaneDetector(self.params).detect(image)
            self.assertFalse(result.success)
            self.assertEqual(result.status, "anchor_on_boundary")
            np.testing.assert_array_equal(result.output_frame, image)

    def test_failed_nearest_pair_is_not_replaced_by_outer_pair(self):
        segments = np.array([
            (80, 599, 400, 300), (920, 599, 600, 300),
            (450, 599, 480, 300), (550, 599, 520, 300),
        ], dtype=np.int32)
        left, right, status = LaneDetector(self.params)._select_lane_boundaries(segments, 1000, 600)
        self.assertIsNone(left)
        self.assertIsNone(right)
        self.assertEqual(status, "lane_width_out_of_range")

    def test_crossing_inner_pair_is_not_replaced_by_outer_pair(self):
        segments = np.array([
            (80, 599, 400, 300), (920, 599, 600, 300),
            (400, 599, 600, 300), (600, 599, 400, 300),
        ], dtype=np.int32)
        result = LaneDetector(self.params)._select_lane_boundaries(segments, 1000, 600)
        self.assertEqual(result, (None, None, "invalid_lane_geometry"))

    def test_missing_divider_and_too_wide_road_fail_calibrated_width_gate(self):
        frame = self.blank.copy()
        for line in ((80, 599, 400, 300), (920, 599, 600, 300)):
            self.draw(frame, line)
        params = replace(self.params, minimum_lane_width_ratio=0.25,
                         maximum_lane_width_ratio=0.55, ego_anchor_x_ratio=0.65)
        result = LaneDetector(params).detect(frame)
        self.assertFalse(result.success)
        self.assertEqual(result.status, "lane_width_out_of_range")

    def test_single_boundary_does_not_draw_a_complete_lane(self):
        frame = self.blank.copy()
        self.draw(frame, self.left)
        result = LaneDetector(self.params).detect(frame)
        self.assertFalse(result.success)
        self.assertEqual(result.status, "missing_boundary")
        np.testing.assert_array_equal(result.output_frame, frame)

    def test_single_boundary_is_preserved_only_when_requested(self):
        detector = LaneDetector(self.params)

        for side, expected in (("left", self.left), ("right", self.right)):
            with self.subTest(side=side):
                frame = self.blank.copy()
                self.draw(frame, expected)

                baseline = detector.detect(frame)
                self.assertEqual(baseline.status, "missing_boundary")
                self.assertFalse(baseline.success)
                self.assertIsNone(baseline.left_lane)
                self.assertIsNone(baseline.right_lane)

                partial = detector.detect(frame, preserve_partial=True)
                self.assertEqual(partial.status, "missing_boundary")
                self.assertFalse(partial.success)
                np.testing.assert_array_equal(partial.output_frame, frame)

                if side == "left":
                    line = partial.left_lane
                    self.assertIsNone(partial.right_lane)
                else:
                    line = partial.right_lane
                    self.assertIsNone(partial.left_lane)

                self.assertIsNotNone(line)
                self.assertGreater(line.y1, line.y2)

                x1, y1, x2, y2 = expected
                for x, y in ((line.x1, line.y1), (line.x2, line.y2)):
                    expected_x = x2 + (y - y2) * (x1 - x2) / (y1 - y2)
                    self.assertAlmostEqual(x, expected_x, delta=12)

    def test_blank_and_horizontal_lines_do_not_create_lane(self):
        frame = self.blank.copy()
        cv2.line(frame, (100, 500), (900, 500), (235, 235, 235), 8)
        for image in (self.blank, frame):
            self.assertFalse(LaneDetector(self.params).detect(image).success)

    def test_sparse_aligned_highlights_are_not_a_paint_dash(self):
        frame = self.blank.copy()
        for line in (self.left, self.right):
            x1, y1, x2, y2 = line
            for y in range(310, 590, 12):
                x = round(x2 + (y-y2)*(x1-x2)/(y1-y2))
                cv2.circle(frame, (x, y), 1, (235, 235, 235), -1)
        for image in (frame, apply_clahe(frame)):
            self.assertFalse(LaneDetector(self.params).detect(image).success)

    def test_dashed_inner_boundaries_win_over_continuous_outer_edges(self):
        frame = self.blank.copy()
        for outer in ((80, 599, 400, 300), (920, 599, 600, 300)):
            self.draw(frame, outer, thickness=10)
        for line in (self.left, self.right):
            x1, y1, x2, y2 = line
            for start, end in ((320, 390), (470, 550)):
                points = [(round(x2+(y-y2)*(x1-x2)/(y1-y2)), y) for y in (start, end)]
                cv2.line(frame, *points, (235, 235, 235), 5)
        for image in (frame, apply_clahe(frame)):
            self.assert_fit(LaneDetector(self.params).detect(image), self.left, self.right)

    def test_roi_bottom_is_reference_for_portrait_road_band(self):
        params = replace(self.params, roi_top_y_ratio=0.42, roi_bottom_y_ratio=0.68,
                         roi_top_left_x_ratio=0.2, roi_top_right_x_ratio=0.8)
        frame = np.full((516, 387, 3), 35, np.uint8)
        left, right = (10, 350, 130, 216), (373, 350, 224, 216)
        for line in (left, right):
            self.draw(frame, line, thickness=5)
        for image in (frame, apply_clahe(frame)):
            result = LaneDetector(params).detect(image)
            self.assert_fit(result, left, right)
            self.assertLessEqual(result.left_lane.y1, 350)
            self.assertFalse(result.roi_edge_frame[:216].any())
            self.assertFalse(result.roi_edge_frame[351:].any())

    def test_white_and_yellow_at_multiple_resolutions(self):
        for width, height in ((640, 480), (1280, 720), (1920, 1080)):
            for colour in ((235, 235, 235), (0, 220, 220)):
                with self.subTest(size=(width, height), colour=colour):
                    frame = np.full((height, width, 3), 35, np.uint8)
                    left = (int(width*.12), height-1, int(width*.43), int(height*.62))
                    right = (int(width*.88), height-1, int(width*.57), int(height*.62))
                    for line in (left, right):
                        self.draw(frame, line, colour, max(5, width//160))
                    for image in (frame, apply_clahe(frame)):
                        self.assert_fit(LaneDetector().detect(image), left, right)

    def test_opencv_segment_layout_and_endpoint_order_do_not_change_selection(self):
        segments = np.array([self.left, self.right], np.int32)
        detector = LaneDetector(self.params)
        expected = detector._estimate_lane_lines(segments, 1000, 600)
        self.assertIsNotNone(expected[0])
        for values in (segments.reshape(-1, 1, 4), segments[:, [2, 3, 0, 1]], segments[::-1]):
            self.assertEqual(detector._estimate_lane_lines(values, 1000, 600), expected)
        self.assertEqual(detector._estimate_lane_lines(np.empty((0, 1, 4), np.int32), 1000, 600),
                         (None, None))

    def test_duplicate_short_segments_do_not_fake_supported_boundary(self):
        segments = np.tile([(450, 500, 450, 510), (700, 500, 698, 510)], (100, 1))
        self.assertEqual(LaneDetector(self.params)._estimate_lane_lines(segments, 1000, 600),
                         (None, None))

    def test_invalid_calibration_is_rejected(self):
        for kwargs in ({"ego_anchor_x_ratio": 0}, {"ego_anchor_x_ratio": True},
                       {"maximum_lane_width_ratio": 0.1}, {"marking_min_contrast": 0},
                       {"minimum_marking_run_ratio": 0}, {"roi_bottom_y_ratio": .4},
                       {"minimum_boundary_coverage_ratio": float("nan")},
                       {"maximum_absolute_slope": .1}, {"anchor_clearance_ratio": .5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LaneDetector(replace(self.params, **kwargs))

    def test_invalid_frames_and_rounded_empty_roi_are_handled(self):
        detector = LaneDetector(self.params)
        for frame in (np.zeros((2, 2), np.uint8), np.zeros((2, 2, 3), float),
                      np.zeros((0, 0, 3), np.uint8)):
            with self.assertRaises(ValueError):
                detector.detect(frame)
        with self.assertRaises(TypeError):
            detector.detect(None)
        self.assertFalse(detector.detect(np.zeros((1, 1, 3), np.uint8)).success)

    def dark_parameters(self):
        return replace(
            self.params, marking_polarity="dark", dark_min_width_ratio=0.015,
            marking_flank_distance_ratio=0.06, lane_consensus_tolerance_ratio=0.05,
        )

    def test_dark_tape_requires_explicit_polarity(self):
        frame = np.full_like(self.blank, 210)
        for line in (self.left, self.right):
            self.draw(frame, line, (35, 35, 35), thickness=24)
        self.assertFalse(LaneDetector(self.params).detect(frame).success)
        self.assert_fit(LaneDetector(self.dark_parameters()).detect(frame), self.left, self.right)

    def test_dark_tape_centres_win_over_thin_floor_joints(self):
        ramp = np.linspace(150, 225, self.width).astype(np.uint8)
        frame = np.repeat(np.tile(ramp, (self.height, 1))[:, :, None], 3, axis=2)
        for line in ((80, 599, 340, 300), (920, 599, 660, 300),
                     (450, 599, 480, 300), (550, 599, 520, 300)):
            self.draw(frame, line, (35, 35, 35), thickness=2)
        for line in (self.left, self.right):
            self.draw(frame, line, (45, 45, 45), thickness=40)
        for image in (frame, apply_clahe(frame)):
            self.assert_fit(LaneDetector(self.dark_parameters()).detect(image),
                            self.left, self.right)

    def test_dark_missing_boundary_and_blank_floor_do_not_draw_lane(self):
        blank = np.full_like(self.blank, 210)
        single = blank.copy()
        self.draw(single, self.left, (35, 35, 35), thickness=24)
        for frame in (blank, single):
            result = LaneDetector(self.dark_parameters()).detect(frame)
            self.assertFalse(result.success)
            np.testing.assert_array_equal(result.output_frame, frame)

    def test_sparse_dark_spots_do_not_create_supported_markings(self):
        frame = np.full_like(self.blank, 210)
        for line in (self.left, self.right):
            x1, y1, x2, y2 = line
            for y in range(310, 590, 12):
                x = round(x2 + (y-y2)*(x1-x2)/(y1-y2))
                cv2.circle(frame, (x, y), 1, (35, 35, 35), -1)
        self.assertFalse(LaneDetector(self.dark_parameters()).detect(frame).success)

    def test_dark_mode_rejects_white_markings_on_dark_floor(self):
        frame = self.blank.copy()
        for line in (self.left, self.right):
            self.draw(frame, line)
        self.assertFalse(LaneDetector(self.dark_parameters()).detect(frame).success)

    def test_invalid_dark_calibration_is_rejected(self):
        for kwargs in ({"marking_polarity": "auto"}, {"marking_polarity": None},
                       {"dark_max_lightness": -1}, {"dark_max_lightness": 256},
                       {"dark_max_lightness": True}, {"dark_background_kernel_size": 2},
                       {"dark_background_kernel_size": 1}, {"dark_min_width_ratio": -0.1},
                       {"dark_min_width_ratio": 1.1}, {"marking_flank_distance_ratio": 0},
                       {"marking_flank_distance_ratio": 0.6}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LaneDetector(replace(self.params, **kwargs))

    def test_configuration_and_cli_record_one_target_with_same_settings(self):
        root = Path(__file__).resolve().parent
        frame = self.blank.copy()
        left, right = (450, 599, 450, 300), (800, 599, 570, 300)
        for line in (left, right):
            self.draw(frame, line)
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            for name in ("lane_detection.py", "lane_detection_compare.py"):
                shutil.copyfile(root/name, tmp/name)
            image_path = tmp/"şerit.png"
            ok, encoded = cv2.imencode(".png", frame)
            self.assertTrue(ok)
            encoded.tofile(image_path)
            config = tmp/"camera.json"
            config.write_text(json.dumps(asdict(self.params)), encoding="utf-8-sig")
            self.assertEqual(load_detector_parameters(config), self.params)
            cmd = [sys.executable, str(tmp/"lane_detection_compare.py"), "--image", str(image_path),
                   "--detector-config", str(config), "--anchor-x", "0.65", "--no-window"]
            child_env = os.environ.copy()
            child_env["PYTHONIOENCODING"] = "utf-8"

            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=child_env,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            output = next((tmp/"lane_test_results").iterdir())
            report = json.loads((output/"results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["schema_version"], 2)
            self.assertEqual(report["lane_detector_parameters"]["ego_anchor_x_ratio"], .65)
            self.assertEqual(report["detection_target"], "single_lane_containing_anchor_at_roi_bottom")
            for method in ("original", "clahe_result"):
                self.assertTrue(report[method]["target_lane_found"])
                self.assertLess(abs(report[method]["left_boundary"]["x1"] - 450), 12)
            self.assertEqual(len(list(output.glob("*.png"))), 6)
            for content in ('[]', '{"ego_ancor_x_ratio": 0.65}', '{'):
                config.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_detector_parameters(config)


if __name__ == "__main__":
    unittest.main()

