import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from benchmarks.lane.learning.compare_lane_detectors import HEIGHT, WIDTH, LaneDetector, mask_to_pair
from benchmarks.lane.learning.video_mask_review import missing_side_evidence, review_row, save_mask_review, write_mask_outputs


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
                     patch("benchmarks.lane.learning.video_mask_review.RESULTS_DIR", Path(temp)):
                    output = save_mask_review(capture, 30, None, None, LaneDetector(), Path("test.mp4"))
                summary = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
                self.assertEqual(summary["frames_scanned"], 8)
                expected = {"no_mask_pixels": 8} if count == 3 else {}
                self.assertEqual(summary["missing_side_frame_counts"], {"left": {}, "right": expected})
                self.assertEqual(summary["missing_boundary_frames"], sum(expected.values()))
                self.assertEqual(infer.call_count, 8)
                self.assertEqual(cv2.imread(str(output)).shape, (count * (32 + HEIGHT), 3 * WIDTH, 3))

    def test_repeat_runs_preserve_prior_files_and_accept_unicode_paths(self):
        pixels = np.full((12, 20, 3), 42, np.uint8)
        video = Path("gece_şerit.mp4")
        with TemporaryDirectory() as temp, patch(
            "benchmarks.lane.learning.video_mask_review.RESULTS_DIR", Path(temp) / "ölçüm"
        ):
            first = write_mask_outputs(video, {"run": 1}, [pixels])
            second = write_mask_outputs(video, {"run": 2}, [pixels])
            self.assertNotEqual(first.parent, second.parent)
            self.assertEqual(json.loads(first.with_suffix(".json").read_text()), {"run": 1})
            self.assertEqual(json.loads(second.with_suffix(".json").read_text()), {"run": 2})
            for path in (first, second):
                decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                np.testing.assert_array_equal(decoded, pixels)

    def test_json_is_saved_even_when_png_encoder_fails(self):
        with TemporaryDirectory() as temp, patch(
            "benchmarks.lane.learning.video_mask_review.RESULTS_DIR", Path(temp)
        ), patch.object(cv2, "imencode", return_value=(False, None)):
            output = write_mask_outputs(Path("test.mp4"), {"frames_scanned": 12},
                                        [np.zeros((2, 2, 3), np.uint8)])
            self.assertIsNone(output)
            reports = list(Path(temp).rglob("*.json"))
            self.assertEqual(len(reports), 1)
            self.assertEqual(json.loads(reports[0].read_text()), {"frames_scanned": 12})

    def test_counts_can_be_saved_when_results_directory_is_unavailable(self):
        with TemporaryDirectory() as temp:
            blocked = Path(temp) / "not_a_directory"
            blocked.write_text("keep", encoding="utf-8")
            with patch("benchmarks.lane.learning.video_mask_review.RESULTS_DIR", blocked), \
                 patch("tempfile.tempdir", temp):
                png = write_mask_outputs(Path("test.mp4"), {"frames_scanned": 7},
                                         [np.zeros((2, 2, 3), np.uint8)])
            self.assertEqual(png.parent.parent, Path(temp))
            self.assertEqual(json.loads(png.with_suffix(".json").read_text()), {"frames_scanned": 7})
            self.assertEqual(blocked.read_text(), "keep")
