import json
import unittest

import numpy as np

from benchmarks.lane.learning.compare_lane_detectors import COMPONENT_PASSED, LaneLine, Pair
from benchmarks.lane.learning.diagnose_pilot_points import LABELS, trace, validate_labels


class PilotPointTests(unittest.TestCase):
    def test_manifest_is_the_midpoint_of_each_of_24_time_bins(self):
        labels = json.loads(LABELS.read_text(encoding="utf-8"))
        validate_labels(labels)
        self.assertEqual([f["index"] for f in labels["frames"]],
                         [(2 * i + 1) * labels["decoded_frames"] // 48 for i in range(24)])
        self.assertEqual(len(bytes.fromhex(labels["video_sha256"])), 32)
        labels["frames"][0]["left"] = [640, 224]
        with self.assertRaises(ValueError):
            validate_labels(labels)

    def test_first_missing_stage_is_scored_on_same_row(self):
        mask = np.zeros((20, 30), bool)
        roi = np.ones(mask.shape, np.uint8)
        stages = np.zeros_like(roi)
        pair = Pair("missing_boundary", None, None)
        def stage(point):
            return trace(point, mask, roi, stages, pair, "left")["stage"]
        mask[10, -1] = True
        mask[11, 0] = True
        self.assertEqual(stage(None), "unlabelled")
        self.assertEqual(stage([0, 10]), "no_mask_near_point")
        mask[10, 5] = True
        roi[10, :6] = 0
        self.assertEqual(stage([0, 10]), "removed_by_roi")
        roi[10, 5] = 1
        stages[10, 5] = 1
        self.assertEqual(stage([0, 10]), "removed_by_component_filters")
        stages[10, 5] = COMPONENT_PASSED
        self.assertEqual(stage([0, 10]), "component_retained")

    def test_distance_is_to_selected_line_on_the_label_row(self):
        pixels = np.ones((20, 30), np.uint8)
        pair = Pair("detected", LaneLine(5, 19, 15, 9), LaneLine(25, 19, 20, 9))
        self.assertEqual(trace([12, 14], pixels, pixels, pixels, pair, "left")["selected_error_px"], 2)
        self.assertIsNone(trace([10, 8], pixels, pixels, pixels, pair, "left")["selected_error_px"])
