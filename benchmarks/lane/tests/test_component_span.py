from dataclasses import asdict
import unittest

import cv2
import numpy as np

from benchmarks.lane.learning.compare_component_span import HEIGHT, WIDTH, mask_to_pair, span_detectors, summarize


class ComponentSpanTests(unittest.TestCase):
    def test_only_span_changes_and_short_marking_gains_pair(self):
        detectors = span_detectors()
        control, candidate = (asdict(detectors[k].parameters) for k in ("span20", "span10"))
        self.assertEqual(control.pop("minimum_boundary_coverage_ratio"), 0.20)
        self.assertEqual(candidate.pop("minimum_boundary_coverage_ratio"), 0.10)
        self.assertEqual(control, candidate)
        self.assertEqual((control["roi_top_left_x_ratio"], control["roi_top_right_x_ratio"]), (0.25, 0.75))
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.line(mask, (240, 160), (230, 170), 1, 1)
        cv2.line(mask, (385, 145), (463, 223), 1, 1)
        self.assertFalse(mask_to_pair(mask, detectors["span20"]).found)
        self.assertTrue(mask_to_pair(mask, detectors["span10"]).found)

    def test_coverage_and_error_comparisons_are_paired_on_evaluable_frames(self):
        def row(evaluable, before, after):
            def result(value):
                return {"found": value is not None, "position_error_px": value, "angle_error_deg": value}
            return {"reference": {"found": evaluable}, "span20": result(before), "span10": result(after)}

        rows = [row(True, 2, 3), row(True, 5, None), row(True, None, 9),
                row(True, None, None), row(False, None, 99)]
        summary = summarize(rows)
        self.assertEqual(summary["evaluable"], 4)
        self.assertEqual([summary[k] for k in ("both", "neither", "lost", "gained")], [1, 1, 1, 1])
        self.assertEqual(summary["arms"]["span10"]["pair_rate"], 0.5)
        self.assertEqual(summary["arms"]["span10"]["matched_errors"]["position_error_px"], 3)
        self.assertEqual(summary["arms"]["span20"]["matched_errors"]["position_error_px"], 2)
        self.assertEqual(summary["gained_errors"]["position_error_px"], 9)
        self.assertEqual(summary["lost_errors"]["angle_error_deg"], 5)
        empty = summarize(rows[-1:])
        self.assertIsNone(empty["gained_errors"]["position_error_px"])
        self.assertIsNone(empty["arms"]["span20"]["pair_rate"])
