import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from benchmarks.lane.learning.compare_lane_detectors import (
    ALGORITHMS, HEIGHT, WIDTH, Pair, comparison_samples, mask_to_pair, reference_pair, score_pair, summarize,
)
from lane_detection import LaneDetector


class LaneComparisonTests(unittest.TestCase):
    def setUp(self):
        self.detector = LaneDetector()
        self.top, self.bottom = self.detector._roi_y_bounds(HEIGHT)
        self.mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.line(self.mask, (145, self.bottom), (255, self.top), 1, 3)
        cv2.line(self.mask, (495, self.bottom), (385, self.top), 1, 3)

    def test_mask_and_native_annotation_use_same_roi_and_pixel_centres(self):
        # Native image is 2x larger in x and 3x larger in y.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.lines.txt"
            rows = []
            for lower, upper in ((145, 255), (495, 385)):
                rows.append(f"{2*lower+0.5} {3*self.bottom+1} "
                            f"{2*upper+0.5} {3*self.top+1}")
            path.write_text("\n".join(rows), encoding="utf-8")
            gt = reference_pair(path, 2*WIDTH, 3*HEIGHT, self.detector.parameters)
        self.assertTrue(gt.found)
        self.assertEqual((gt.left.x1, gt.left.y1, gt.left.x2, gt.left.y2),
                         (145, self.bottom, 255, self.top))
        predicted = mask_to_pair(self.mask, self.detector)
        self.assertTrue(predicted.found)
        scores = score_pair(gt, predicted)
        self.assertLessEqual(scores["position_error_px"], 1.0)
        self.assertLess(scores["angle_error_deg"], 1.0)
        self.assertEqual(score_pair(gt, gt), {"position_error_px": 0.0, "angle_error_deg": 0.0})

    def test_empty_partial_and_joined_masks_cannot_invent_pair(self):
        left_only = self.mask.copy()
        left_only[:, WIDTH//2:] = 0
        joined = self.mask.copy()
        cv2.line(joined, (255, self.top+1), (385, self.top+1), 1, 3)
        ref = mask_to_pair(self.mask, self.detector)
        for mask in (np.zeros_like(self.mask), left_only, joined):
            with self.subTest(pixels=int(mask.sum())):
                prediction = mask_to_pair(mask, self.detector)
                self.assertFalse(prediction.found)
                self.assertIsNone(score_pair(ref, prediction)["position_error_px"])
        self.assertFalse(Pair("rejected", ref.left, ref.right).found)

    def test_coverage_and_matched_errors_use_different_denominators(self):
        def frame(evaluable, errors):
            result = {"reference": {"found": evaluable}}
            for mode in ALGORITHMS:
                result[mode] = {
                    name: {"found": err is not None, "position_error_px": err,
                           "angle_error_deg": err, "detector_ms": 1.0,
                           "status": "detected" if err is not None else "missing_boundary"}
                    for name, err in zip(("v1", "v2", "tiny_unet"), errors)
                }
            return result

        frames = [frame(True, [2, 4, 6]), frame(True, [10, None, None]),
                  frame(False, [30, 30, 30])]
        result = summarize(frames)["original"]
        self.assertEqual(result["evaluable_images"], 2)
        self.assertEqual(result["common_pair_count"], 1)
        self.assertEqual(result["detectors"]["v1"]["own_pairs"]["position_error_px"], 6)
        self.assertEqual(result["detectors"]["v1"]["common_pairs"]["position_error_px"], 2)
        self.assertEqual(result["detectors"]["v2"]["pair_rate_on_evaluable"], 0.5)
        no_pairs = summarize(frames[1:])["original"]
        self.assertIsNone(no_pairs["detectors"]["v1"]["common_pairs"]["angle_error_deg"])
        self.assertIsNone(no_pairs["detectors"]["tiny_unet"]["own_pairs"]["position_error_px"])
        no_gt = summarize(frames[2:])["original"]
        self.assertIsNone(no_gt["detectors"]["v1"]["pair_rate_on_evaluable"])


class ComparisonSampleTests(unittest.TestCase):
    def test_frozen_manifest_preserves_order_and_annotation_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "holdout.txt"
            contents = b"driver_b/vid/02.jpg\ndriver_a/vid/01.jpg\n"
            manifest.write_bytes(contents)
            digest = hashlib.sha256(contents).hexdigest()
            with patch("benchmarks.lane.learning.compare_lane_detectors.NIGHT_HOLDOUT_SHA256", digest):
                samples, config = comparison_samples(root, night_holdout=manifest)
                manifest.write_bytes(contents.replace(b"02.jpg", b"03.jpg"))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    comparison_samples(root, night_holdout=manifest)
        paths = [root / name for name in ("driver_b/vid/02.jpg", "driver_a/vid/01.jpg")]
        self.assertEqual(samples, [(path, path.with_suffix(".lines.txt")) for path in paths])
        self.assertEqual(config, {"split": "night_holdout", "sample_count": 2,
                                  "seed": None, "selected_paths_sha256": digest})

    def test_validation_still_uses_seeded_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "list").mkdir()
            (root / "list/val_gt.txt").write_text("/b/02.jpg\n/a/01.jpg\n", encoding="utf-8")
            samples, config = comparison_samples(root, 1)
            self.assertEqual(samples, [(root / "b/02.jpg", root / "b/02.lines.txt")])
            self.assertEqual(config["split"], "list/val_gt.txt")
            self.assertEqual(config["seed"], 43)
            with self.assertRaisesRegex(ValueError, "in full"):
                comparison_samples(root, 1, night_holdout=root / "holdout.txt")
