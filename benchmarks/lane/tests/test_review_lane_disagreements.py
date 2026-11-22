from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from benchmarks.lane.learning.review_lane_disagreements import build_review, select_cases


def pair(found, error=3.0):
    return {
        "found": found, "status": "detected" if found else "missing_boundary",
        "left": dict(x1=3, y1=15, x2=6, y2=9) if found else None,
        "right": dict(x1=28, y1=15, x2=25, y2=9) if found else None,
        "position_error_px": error if found else None,
        "angle_error_deg": 1.0 if found else None,
    }


def frame(path, original, clahe, reference=True, error=3.0):
    return {"path": path, "reference": pair(reference),
            "original": {"v2": pair(original, error), "tiny_unet": pair(True)},
            "clahe": {"v2": pair(clahe, error), "tiny_unet": pair(False)}}


class DisagreementReviewTests(unittest.TestCase):
    def test_selection_requires_evaluable_reference_and_exactly_one_pair(self):
        frames = [
            frame("small", False, True), frame("lost", True, False),
            frame("both", True, True), frame("neither", False, False),
            frame("no_gt", False, True, reference=False), frame("large", False, True, error=12),
        ]
        groups = select_cases(frames)
        self.assertEqual([f["path"] for f in groups["clahe"]], ["large", "small"])
        self.assertEqual([f["path"] for f in groups["original"]], ["lost"])

    def test_embeds_two_inputs_with_independent_prediction_layers(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            name = "road&mark.png"
            self.assertTrue(cv2.imwrite(str(root / name), np.zeros((16, 32, 3), np.uint8)))
            report = {"config": {"split": "list/val_gt.txt", "width": 32, "height": 16,
                                 "enhancement": {}}, "frames": [frame(name, False, True)]}
            page = build_review(report, root)
            self.assertEqual(page.count("data:image/png;base64,"), 2)
            self.assertIn("road&amp;mark.png", page)
            self.assertEqual(page.count("<title>reference left</title>"), 2)
            self.assertEqual(page.count("<title>v2 left</title>"), 1)
            self.assertEqual(page.count("<title>tiny_unet left</title>"), 1)
            self.assertIn("CLAHE only (1)", page)
            report["config"]["split"] = "list/test.txt"
            with self.assertRaises(ValueError):
                build_review(report, root)
