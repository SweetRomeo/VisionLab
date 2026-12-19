import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from benchmarks.lane import compare_v2_rois as roi
from benchmarks.lane.pi_field_pilot import make_predictor


def tape(left, right):
    frame = np.full((224, 640, 3), 207, np.uint8)
    if left is not None:
        cv2.line(frame, (left, 56), (left - 100, 201), (30, 30, 30), 18)
    if right is not None:
        cv2.line(frame, (right, 56), (right + 110, 201), (30, 30, 30), 18)
    return frame


class CompareV2RoisTests(unittest.TestCase):
    def setUp(self):
        self.baseline = roi.load_detector_parameters(roi.BASELINE)
        self.trial = roi.load_detector_parameters(roi.TRIAL)
        self.profiles = {"baseline": self.baseline, "trial": self.trial}
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())

    def test_only_upper_left_changes_and_pilot_can_select_profile(self):
        self.assertEqual(self.baseline.roi_top_left_x_ratio, 0.28)
        self.assertEqual(self.trial, replace(self.baseline, roi_top_left_x_ratio=0.16))
        predict, details = make_predictor("v2", None, roi.TRIAL)
        self.assertEqual(details["lane_detector_parameters"]["roi_top_left_x_ratio"], 0.16)
        _, status, left, right = predict(tape(145, 330))
        self.assertEqual(status, "detected")
        for line, top, bottom in ((left, 145, 45), (right, 330, 440)):
            self.assertAlmostEqual(line.x2, top, delta=3)
            self.assertAlmostEqual(line.x1, bottom, delta=3)

    def test_single_marking_cannot_supply_both_boundaries(self):
        detector = roi.LaneDetectorV2(self.trial)
        for left, right in [(145, None), (None, 330), (None, None)]:
            with self.subTest(left=left, right=right):
                result = detector.detect(tape(left, right))
                self.assertFalse(result.success)
                self.assertEqual(result.left_lane is None, left is None)
                self.assertEqual(result.right_lane is None, right is None)

    def test_replay_pairs_same_frames_and_reports_gains_and_losses(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            video = folder / "turn.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, roi.SIZE)
            try:
                self.assertTrue(writer.isOpened())
                for frame in (tape(225, 398), tape(145, 330), tape(None, 330)):
                    writer.write(frame)
            finally:
                writer.release()
            report = roi.compare_clip(video, 3, None, self.profiles, folder / "forward")
            self.assertEqual(report["pairs"], {"both": 1, "gained": 1, "lost": 0, "neither": 1})
            self.assertEqual(report["missing"]["baseline"], {"left": 2, "right": 0})
            self.assertEqual(report["missing"]["trial"], {"left": 1, "right": 0})
            self.assertEqual(report["examples"]["gained"], 2)
            self.assertTrue((folder / "forward" / "gained.jpg").is_file())
            with (folder / "forward" / "frames.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([r["frame"] for r in rows], ["1", "2", "3"])
            self.assertEqual(rows[1]["baseline_reason"], "missing_left_boundary")
            self.assertEqual(rows[1]["baseline_left_x2"], "")
            self.assertAlmostEqual(int(rows[1]["trial_left_x2"]), 145, delta=3)

            reverse = {"baseline": self.trial, "trial": self.baseline}
            report = roi.compare_clip(video, 3, 1, reverse, folder / "reverse")
            self.assertEqual(report["sampled_frames"], 1)
            self.assertEqual(report["pairs"]["lost"], 1)
            self.assertEqual(report["examples"]["lost"], 2)
            with self.assertRaisesRegex(ValueError, "frame count"):
                roi.compare_clip(video, 4, 1, self.profiles, folder / "mismatch")
