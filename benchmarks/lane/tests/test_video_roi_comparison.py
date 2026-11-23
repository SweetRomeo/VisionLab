import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from benchmarks.lane.learning.compare_lane_detectors import HEIGHT, WIDTH, LaneDetector
from benchmarks.lane.learning.video_roi_comparison import compare_rois


class RoiComparisonTests(unittest.TestCase):
    def test_paired_replay_covers_all_four_outcomes_from_shared_masks(self):
        empty = np.zeros((HEIGHT, WIDTH), np.uint8)
        right = empty.copy()
        cv2.line(right, (385, 145), (495, 222), 1, 2)
        gained = right.copy()
        cv2.line(gained, (177, 148), (150, 175), 1, 2)
        both = right.copy()
        cv2.line(both, (235, 145), (145, 222), 1, 2)
        lost = both.copy()
        cv2.line(lost, (185, 148), (185, 154), 1, 1)
        cv2.line(lost, (185, 154), (226, 154), 1, 1)
        self.check_replay([empty, gained, both, lost],
                          {"both": 1, "neither": 1, "gained": 1, "lost": 1}, [1, 3])

    def test_review_falls_back_to_first_frame_when_no_pairs_change(self):
        self.check_replay([np.zeros((HEIGHT, WIDTH), np.uint8)] * 2,
                          {"both": 0, "neither": 2, "gained": 0, "lost": 0}, [0])

    def check_replay(self, masks, expected, shown):
        capture = Mock()
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        capture.read.side_effect = [(True, frame)] * len(masks) + [(False, None)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "test.pt"
            checkpoint.write_bytes(b"fixture")
            with patch("benchmarks.lane.learning.video_roi_comparison.learned_mask",
                       side_effect=masks) as infer, \
                 patch("benchmarks.lane.learning.video_mask_review.RESULTS_DIR", root):
                image = compare_rois(capture, 30.0, None, None, LaneDetector(), Path("night.mp4"), checkpoint)
            report = json.loads(image.with_suffix(".json").read_text())
            self.assertEqual(infer.call_count, len(masks))
            self.assertEqual(report["pair_counts"], expected)
            self.assertEqual(report["frames_scanned"], len(masks))
            self.assertEqual(report["shown_frame_indices"], shown)
            if expected["gained"]:
                self.assertEqual(report["changed_frame_indices"], {"gained": [1], "lost": [3]})
            changes = {k for k, v in report["baseline_parameters"].items()
                       if report["wider_parameters"][k] != v}
            self.assertEqual(changes, {"roi_top_left_x_ratio", "roi_top_right_x_ratio"})
            self.assertEqual(cv2.imread(str(image)).shape, ((32 + HEIGHT) * len(shown), 2 * WIDTH, 3))
