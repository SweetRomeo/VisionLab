import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from benchmarks.lane.learning.compare_lane_detectors import HEIGHT, WIDTH, LaneDetector, mask_to_pair
from benchmarks.lane.learning.video_mask_review import missing_side_evidence, review_row, save_mask_review


class VideoMaskTests(unittest.TestCase):
    def test_single_candidate_survives_pair_rejection_and_full_mask_is_visible(self):
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        pixels = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.line(pixels, (145, HEIGHT - 1), (255, 145), 1, 3)
        pixels[10, 10] = 1
        mask = pixels.astype(bool)
        detector = LaneDetector()
        candidates = []
        pair = mask_to_pair(mask, detector, candidate_lines=candidates)
        self.assertEqual(pair, mask_to_pair(mask, detector))
        self.assertEqual(pair.status, "missing_boundary")
        self.assertEqual(len(candidates), 1)
        row = review_row(frame, mask, candidates, pair, detector, 5, 30)
        self.assertTrue(np.array_equal(row[32:, :WIDTH], frame))
        self.assertEqual(row[42, WIDTH + 10].tolist(), [255, 255, 255])
        cyan = np.all(row[32:, WIDTH:WIDTH * 2] == (255, 230, 0), axis=2)
        self.assertTrue(cyan.any())
        self.assertEqual(row[32 + 145, WIDTH + 224].tolist(), [255, 230, 0])
        self.assertTrue(np.any(np.all(row[32:, WIDTH * 2:] == (0, 165, 255), axis=2)))

    def test_actual_component_filters_classify_missing_side_evidence(self):
        detector = LaneDetector()
        for reason in ("no_mask_pixels", "mask_only_outside_roi", "inside_roi_short_only",
                       "inside_roi_branched_only", "inside_roi_short_and_branched"):
            with self.subTest(reason=reason):
                mask = np.zeros((HEIGHT, WIDTH), np.uint8)
                cv2.line(mask, (500, 220), (400, 148), 1, 3)
                if reason == "mask_only_outside_roi":
                    mask[20, 80] = 1
                if "short" in reason:
                    mask[210:213, 150] = 1
                if "branched" in reason:
                    mask[175:202, 210] = 1
                    mask[175:202, 215] = 1
                    mask[201, 210:216] = 1
                candidates = []
                stages = np.empty_like(mask)
                pair = mask_to_pair(mask, detector, candidate_lines=candidates, component_stages=stages)
                self.assertEqual(pair.status, "missing_boundary")
                self.assertEqual(missing_side_evidence(mask, stages, candidates, detector),
                                 ("left", reason))

    def test_crossing_component_uses_fitted_endpoint_for_side(self):
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.line(mask, (260, 150), (440, 220), 1, 3)
        detector = LaneDetector()
        stages = np.empty_like(mask)
        candidates = []
        pair = mask_to_pair(mask, detector, candidate_lines=candidates, component_stages=stages)
        self.assertEqual(pair.status, "missing_boundary")
        self.assertEqual(missing_side_evidence(mask, stages, candidates, detector),
                         ("left", "passed_component_pixels_without_candidate_on_side"))

    def test_review_writes_three_matching_rows_or_first_frame_if_none_match(self):
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        pixels = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.line(pixels, (145, HEIGHT - 1), (255, 145), 1, 3)
        for mask, count in [(pixels.astype(bool), 3), (np.zeros_like(pixels, dtype=bool), 1)]:
            with self.subTest(count=count), TemporaryDirectory() as temp:
                capture = Mock()
                capture.read.side_effect = [(True, frame)] * 8 + [(False, None)]
                with patch("benchmarks.lane.learning.video_mask_review.learned_mask",
                           return_value=mask) as infer, \
                     patch("benchmarks.lane.learning.video_mask_review.Path",
                           return_value=Path(temp)):
                    output = save_mask_review(capture, 30, None, None, LaneDetector(), Path("test.mp4"))
                summary = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
                self.assertEqual(summary["frames_scanned"], 8)
                expected = {"no_mask_pixels": 8} if count == 3 else {}
                self.assertEqual(summary["missing_side_frame_counts"], {"left": {}, "right": expected})
                self.assertEqual(summary["missing_boundary_frames"], sum(expected.values()))
                self.assertEqual(infer.call_count, 8)
                self.assertEqual(cv2.imread(str(output)).shape, (count * (32 + HEIGHT), 3 * WIDTH, 3))
