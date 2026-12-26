from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from benchmarks.lane import pi_field_pilot as pilot
from benchmarks.lane.learning.compare_lane_detectors import (
    HEIGHT, WIDTH, LaneDetector, Pair, enhance_frame, mask_to_pair,
)
from benchmarks.lane.learning.diagnose_tape import (
    analyze, summarize, summarize_adaptive, validate_labels,
)
from benchmarks.lane.learning.tape_refinement import (
    PROFILE, evaluate_adaptive_mask, evaluate_tape_mask,
)
from lane_detection_compare import load_detector_parameters


class TapeTests(unittest.TestCase):
    def setUp(self):
        self.detector = LaneDetector(load_detector_parameters(PROFILE))
        self.image = np.full((HEIGHT, WIDTH, 3), 220, np.uint8)
        self.mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        # The model follows opposite edges. A fixed horizontal shift cannot fix both.
        self.image[:, 165:196] = 30
        cv2.line(self.image, (395, 56), (440, 201), (30, 30, 30), 26)
        self.mask[80:190, 165] = 1
        cv2.line(self.mask, (409, 56), (454, 201), 1)

    def evaluate(self):
        return evaluate_tape_mask(self.mask, self.image, self.detector)

    def displaced_left(self):
        reference = self.evaluate().hybrid
        self.mask[:, 165] = 0
        self.mask[80:190, 140] = 1  # 40 px from the tape centre, between 32 and 48 px.
        return reference

    def recover(self):
        segment = Mock(side_effect=AssertionError("Unexpected second inference"))
        return evaluate_adaptive_mask(self.mask, self.image, self.detector, segment,
                                      recover_left_fit=True)

    def test_recovery_reuses_paint_only_within_one_frame(self):
        reference = self.displaced_left()
        with patch.object(cv2, "medianBlur", wraps=cv2.medianBlur) as blur:
            recovered = self.recover()
            self.assertEqual(recovered.stage, "v2_refit")
            self.assertEqual(recovered.pair, reference)
            self.assertEqual(blur.call_count, 1)
            # Reuse the same camera buffer for a new exposure.
            self.image[:, 165:196] = 220
            self.assertEqual(self.recover().pair.status, "unsupported_left_tape")
            self.assertEqual(blur.call_count, 2)

    def test_missing_seeds_skip_paint_computation(self):
        empty = np.zeros_like(self.mask)
        with patch.object(cv2, "medianBlur", wraps=cv2.medianBlur) as blur:
            result = evaluate_adaptive_mask(empty, self.image, self.detector,
                                            Mock(return_value=empty), recover_left_fit=True)
            self.assertEqual(result.stage, "gamma")
            self.assertFalse(result.pair.found)
            blur.assert_not_called()

    @patch("benchmarks.lane.learning.tape_refinement.geometric_pair")
    def test_left_recovery_requires_independent_confirmation(self, geometric):
        reference = self.displaced_left()
        baseline = evaluate_adaptive_mask(self.mask, self.image, self.detector, Mock())
        self.assertEqual(baseline.pair.status, "unsupported_left_tape")
        self.assertTrue(baseline.initial.missing_left_fit)
        geometric.assert_not_called()
        geometric.return_value = reference
        recovered = self.recover()
        self.assertEqual(recovered.stage, "v2_refit")
        self.assertEqual(recovered.initial, baseline.initial)
        self.assertEqual(recovered.pair, reference)
        geometric.assert_called_once()
        geometric.return_value = Pair("missing_boundary", None, None)
        self.assertEqual(self.recover().pair.status, "no_v2_confirmation")
        for side in ("left", "right"):
            for endpoint in ("x1", "x2"):
                line = getattr(reference, side)
                shifted = replace(line, **{endpoint: getattr(line, endpoint) + 11})
                geometric.return_value = replace(reference, **{side: shifted})
                self.assertEqual(self.recover().pair.status, "v2_disagreement")

    @patch("benchmarks.lane.learning.tape_refinement.geometric_pair")
    def test_refit_is_bounded_and_preserves_vetoes(self, geometric):
        self.assertEqual(self.recover().stage, "initial")
        with patch.object(self.detector, "_has_marking_support", return_value=False):
            veto = self.recover()
            self.assertEqual(veto.pair.status, "unsupported_left_tape")
            self.assertEqual(veto.stage, "initial")
        self.displaced_left()
        with patch("benchmarks.lane.learning.tape_refinement.select_pair",
                   return_value=Pair("invalid_lane_geometry", None, None)):
            self.assertEqual(self.recover().pair.status, "invalid_lane_geometry")
        self.image[:, 165:196] = 220
        self.image[:, 185:216] = 30  # 60 px from the seed
        self.assertEqual(self.recover().pair.status, "unsupported_left_tape")
        self.image[:, 185:216] = 220
        self.assertEqual(self.recover().pair.status, "unsupported_left_tape")
        geometric.assert_not_called()

    def test_refit_preserves_right_search_radius(self):
        self.displaced_left()
        self.mask[:, 320:] = 0
        cv2.line(self.mask, (435, 56), (480, 201), 1)
        self.assertEqual(self.recover().pair.status, "unsupported_right_tape")

    @patch("benchmarks.lane.learning.tape_refinement.geometric_pair")
    def test_diagnostics_preserve_initial_result_and_count_refit(self, geometric):
        reference = self.displaced_left()
        geometric.return_value = reference
        record = analyze(self.mask, self.image, self.detector, reference, [95], [180, 410],
                         segment=Mock(), recover_left_fit=True)
        self.assertTrue(record["missing_left_fit"])
        self.assertEqual(record["hybrid"]["status"], "unsupported_left_tape")
        self.assertEqual(record["adaptive"]["status"], "detected")
        summary = summarize_adaptive([record])
        self.assertEqual(summary["model_calls"], 1)
        self.assertEqual(summary["recovered_by_stage"], {"v2_refit": 1})

    def place_left_outside_roi(self):
        self.mask[:, 165] = 0
        self.image[:, 165:196] = 220
        cv2.line(self.mask, (80, 56), (46, 201), 1)
        cv2.line(self.image, (85, 56), (51, 201), (30, 30, 30), 16)

    def test_initial_success_and_vetoes_stop_before_widening(self):
        segment = Mock()
        for expected in ("detected", "unsupported_left_tape", "anchor_on_boundary"):
            result = evaluate_adaptive_mask(self.mask, self.image, self.detector, segment)
            self.assertEqual(result.pair.status, expected)
            self.assertEqual(result.stage, "initial")
            self.assertIsNone(result.wide)
            if expected == "detected":
                self.image[:, 165:196] = 220
            else:
                self.mask[80:190, 320] = 1
        segment.assert_not_called()

    def test_refit_losing_anchor_is_not_a_missing_seed(self):
        segment = Mock()
        with patch("benchmarks.lane.learning.tape_refinement.select_pair",
                   return_value=Pair("missing_boundary", None, None)):
            result = evaluate_adaptive_mask(self.mask, self.image, self.detector, segment)
        self.assertTrue(result.initial.raw.found)
        self.assertFalse(result.pair.found)
        self.assertEqual(result.stage, "initial")
        segment.assert_not_called()

    def test_wide_pass_reuses_mask_and_respects_tape_veto(self):
        self.place_left_outside_roi()
        segment = Mock()
        for expected in ("detected", "unsupported_left_tape"):
            result = evaluate_adaptive_mask(self.mask, self.image, self.detector, segment)
            self.assertEqual(result.initial.hybrid.status, "missing_boundary")
            self.assertEqual(result.stage, "wide")
            self.assertEqual(result.pair.status, expected)
            self.image[:, :150] = 220
        segment.assert_not_called()

    def test_gamma_runs_once_and_restores_original_roi(self):
        missing = np.zeros_like(self.mask)
        original = self.image.copy()
        segment = Mock(return_value=self.mask)
        result = evaluate_adaptive_mask(missing, self.image, self.detector, segment)
        self.assertTrue(result.pair.found)
        self.assertEqual(result.stage, "gamma")
        segment.assert_called_once()
        np.testing.assert_array_equal(segment.call_args.args[0], enhance_frame(original, "gamma"))
        np.testing.assert_array_equal(self.image, original)
        self.place_left_outside_roi()
        result = evaluate_adaptive_mask(missing, self.image, self.detector, segment)
        self.assertEqual(result.pair.status, "missing_boundary")
        self.assertEqual(segment.call_count, 2)

    def test_gamma_verifies_tape_on_original_exposure(self):
        # Gamma lifts these markings above the dark profile's lightness ceiling.
        self.image[self.image == 30] = 160
        self.assertFalse(self.detector._marking_mask(enhance_frame(self.image, "gamma")).any())
        result = evaluate_adaptive_mask(np.zeros_like(self.mask), self.image, self.detector,
                                        Mock(return_value=self.mask))
        self.assertTrue(result.pair.found)

    def test_adaptive_summary_counts_failed_retries_and_matched_pairs(self):
        v2 = self.evaluate().hybrid
        empty = np.zeros_like(self.mask)
        records = [
            analyze(mask, self.image, self.detector, v2, [95], [180, 410],
                    segment=Mock(return_value=gamma))
            for mask, gamma in ((self.mask, empty), (empty, self.mask), (empty, empty))
        ]
        summary = summarize_adaptive(records)
        self.assertEqual(summary["final_stage"], {"initial": 1, "gamma": 2})
        self.assertEqual(summary["model_calls"], 5)
        self.assertEqual(summary["recovered_by_stage"], {"gamma": 1})
        self.assertEqual(summary["matched_v2"]["v2"]["pairs"], 2)
        self.assertEqual(summary["lost"], 0)

    def test_field_cli_counts_only_processed_frames(self):
        def capture(source, predict, folder, seconds, preview, report):
            _, status, left, right = predict(self.image.copy())
            self.assertEqual(status, "detected")
            self.assertLess(left.x1, right.x1)
            report.update(stop_reason="duration_reached", decoded_video_frames=1,
                          processed_frames=1, processed_fps=1)

        empty = np.zeros_like(self.mask)
        module = "benchmarks.lane.learning.compare_lane_detectors"
        with TemporaryDirectory() as directory:
            weights = Path(directory) / "test.pt"
            weights.write_bytes(b"placeholder")
            args = ["pilot", "--detector", "adaptive-hybrid", "--checkpoint", str(weights),
                    "--output-dir", directory]
            with patch("sys.argv", args), patch("torch.load", return_value={"model_state_dict": {}}), \
                    patch(f"{module}.TinyUNet"), \
                    patch(f"{module}.learned_mask", side_effect=[empty, empty, self.mask]), \
                    patch.object(pilot, "iter_picamera2_frames"), \
                    patch.object(pilot, "run_capture", side_effect=capture), \
                    patch.object(pilot, "identify_hailo", return_value={}):
                pilot.main()
            report = json.loads(next(Path(directory).glob("*/summary.json")).read_text())
        self.assertEqual(report["adaptive_final_stage"], {"initial": 1})
        self.assertEqual(report["wide_parameters"]["roi_top_left_x_ratio"], 0.08)
        self.assertEqual(report["gamma"], 0.6)

    def test_refits_both_edges_without_changing_baseline(self):
        original = self.mask.copy()
        result = self.evaluate()
        self.assertEqual(result.raw, mask_to_pair(original, self.detector))
        self.assertIsNone(result.retry)
        self.assertEqual((result.hybrid.left.x1, result.hybrid.right.x1), (180, 440))
        np.testing.assert_array_equal(original, self.mask)

    def test_relaxed_span_requires_image_confirmation(self):
        self.mask[100:, 165] = 0
        result = self.evaluate()
        self.assertEqual(result.raw.status, "missing_boundary")
        self.assertTrue(result.retry.found)
        self.assertTrue(result.hybrid.found)
        self.image[:, 165:196] = 220
        self.assertEqual(self.evaluate().hybrid.status, "unsupported_left_tape")

    def test_no_seed_or_anchor_veto_cannot_be_overridden(self):
        self.mask[80:190, 320] = 1
        result = self.evaluate()
        self.assertEqual(result.hybrid.status, "anchor_on_boundary")
        self.assertIsNone(result.retry)
        self.mask.fill(0)
        self.assertFalse(self.evaluate().hybrid.found)

    def test_rechecks_width_after_refitting(self):
        self.mask.fill(0)
        self.mask[80:190, 245] = 1
        cv2.line(self.mask, (370, 56), (395, 201), 1)
        self.image.fill(220)
        self.image[:, 245:276] = 30
        cv2.line(self.image, (355, 56), (380, 201), (30, 30, 30), 28)
        result = self.evaluate()
        self.assertTrue(result.raw.found)
        self.assertEqual(result.hybrid.status, "lane_width_out_of_range")

    def test_rejects_mismatched_image_or_bright_profile(self):
        with self.assertRaises(ValueError):
            evaluate_tape_mask(self.mask, self.image[:-1], self.detector)
        with self.assertRaises(ValueError):
            evaluate_tape_mask(self.mask, self.image, LaneDetector())

    def test_recovery_does_not_enter_matched_mae(self):
        reference = self.evaluate().hybrid

        def record():
            return analyze(self.mask, self.image, self.detector, reference, [95], [180, 440])

        full = record()
        self.mask[100:, 165] = 0
        short = record()
        result = summarize([full, short])
        self.assertEqual(result["all_frames"]["hybrid"]["pairs"], 2)
        self.assertEqual(result["matched"]["hybrid"]["pairs"], 1)
        self.assertEqual(result["recovered"]["pairs"], 1)
        self.assertEqual(result["missing_candidates"], {"left": 1})
        self.assertIsNone(summarize([short])["matched"]["raw"]["center_mae"])

    def test_labels_reject_duplicates_unknown_points_and_wrong_row_geometry(self):
        frame = dict(video="sample", sha="hash", index=0, n=1, points=[180, 440])
        labels = dict(size=[WIDTH, HEIGHT], source="manual", rows=[95], frames=[frame])
        bounds = self.detector._roi_y_bounds(HEIGHT)
        self.assertEqual(validate_labels(labels, bounds)["sample"], [frame])
        for change in (dict(frames=[frame, frame]), dict(rows=[10]),
                       dict(frames=[dict(frame, points=[-1, -1])]),
                       dict(frames=[dict(frame, n=2)])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_labels({**labels, **change}, bounds)


if __name__ == "__main__":
    unittest.main()
