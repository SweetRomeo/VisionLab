"""CLI regression for the four-method physical pilot and recorded calibration."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = PROJECT_ROOT / "benchmarks/lane/real_image_lane_pilot.py"


class RealImageLanePilotTests(unittest.TestCase):
    def test_dark_config_and_four_method_results_are_recorded(self):
        frame = np.full((720, 1280, 3), 210, np.uint8)
        left, right = (250, 648, 450, 180), (1030, 648, 830, 180)
        for line in (left, right):
            cv2.line(frame, line[:2], line[2:], (35, 35, 35), 24)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "source.png"
            self.assertTrue(cv2.imwrite(str(image), frame))
            config = root / "calibration.json"
            settings = json.loads((PROJECT_ROOT / "benchmarks/lane/config/black_tape_pilot.json")
                                  .read_text(encoding="utf-8"))
            config.write_text(json.dumps(settings), encoding="utf-8-sig")
            output = root / "results"
            run = subprocess.run(
                [sys.executable, str(SCRIPT), "--input", str(image),
                 "--detector-config", str(config), "--output-dir", str(output)],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["lane_detector_parameters"]["marking_polarity"], "dark")
            self.assertEqual(report["detector_config"], str(config.resolve()))
            for name, value in settings.items():
                self.assertEqual(report["lane_detector_parameters"][name], value)
            self.assertEqual(set(report["algorithms"]),
                             {"original", "gamma_correction", "histogram_equalization", "clahe"})
            for name, result in report["algorithms"].items():
                with self.subTest(method=name):
                    self.assertTrue(result["success"], result["status"])
                    self.assertEqual(result["status"], "detected")
                    self.assertLess(abs(result["left_lane"]["x1"] - 250), 12)
                    self.assertLess(abs(result["right_lane"]["x1"] - 1030), 12)
                    self.assertTrue((output / (name + "_lane_output.png")).is_file())
            self.assertEqual(len(list(output.glob("*.png"))), 17)


if __name__ == "__main__":
    unittest.main()
