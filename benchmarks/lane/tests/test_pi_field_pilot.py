import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from benchmarks.lane import pi_field_pilot as pilot


def frame(value):
    width, height = pilot.CAPTURE_SIZE
    return np.full((height, width, 3), value, np.uint8)


class FieldPilotTests(unittest.TestCase):
    def test_slow_analysis_keeps_all_raw_frames_and_aligns_results(self):
        analyzing = Event()
        source_exhausted = Event()
        intensities = [30, 50, 70, 90, 110, 130]

        def source():
            try:
                for index, value in enumerate(intensities):
                    if index == 1:
                        self.assertTrue(analyzing.wait(5))
                    metadata = {
                        "SensorTimestamp": 10000000000000001 + index,
                        "ExposureTime": 1000 * value,
                    }
                    if index != 2:
                        metadata["AnalogueGain"] = value / 10
                    yield frame(value), metadata
            finally:
                source_exhausted.set()

        def predict(resized):
            analyzing.set()
            self.assertTrue(source_exhausted.wait(5))
            resized[:] = 255
            return resized, "missing_boundary", None, None

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            report = {}
            pilot.run_capture(source(), predict, folder, 30, False, report)
            self.assertEqual(report["decoded_video_frames"], 6)
            self.assertEqual(report["statuses"], {"missing_boundary": 2})
            self.assertEqual(report["replaced_before_inference"], 4)
            self.assertEqual(report["unprocessed_at_stop"], 0)
            self.assertEqual(report["stop_reason"], "source_ended")
            self.assertGreater(report["processed_fps"], 0)
            with (folder / "lanes.csv").open() as file:
                self.assertEqual([int(row["frame"]) for row in csv.DictReader(file)], [1, 6])
            with (folder / "capture.csv").open() as file:
                capture_rows = list(csv.DictReader(file))
            self.assertEqual([int(row["frame"]) for row in capture_rows], list(range(1, 7)))
            for index, (row, value) in enumerate(zip(capture_rows, intensities)):
                self.assertEqual(int(row["sensor_timestamp_ns"]), 10000000000000001 + index)
                self.assertEqual(int(row["exposure_time_us"]), 1000 * value)
                self.assertEqual(row["analogue_gain"], "" if index == 2 else str(value / 10))
                self.assertEqual(row["digital_gain"], "")
            self.assertEqual(report["camera_metadata_frame_counts"], {
                "sensor_timestamp_ns": 6, "exposure_time_us": 6, "analogue_gain": 5, "digital_gain": 0,
            })
            capture = cv2.VideoCapture(str(folder / report["video"]))
            try:
                for expected in intensities:
                    ok, decoded = capture.read()
                    self.assertTrue(ok)
                    self.assertAlmostEqual(float(decoded.mean()), expected, delta=3)
            finally:
                capture.release()

    def test_default_cli_finishes_and_records_hardware_and_counts(self):
        closed = Event()

        def frames(index, **options):
            self.assertTrue(options["include_frame_metadata"])
            options["camera_model_reporter"]("imx296")
            options["capture_mode_reporter"](1280, 720, 30.0)
            try:
                while True:
                    yield frame(40), {"DigitalGain": 1.125}
            finally:
                closed.set()

        with TemporaryDirectory() as directory, patch.object(pilot, "iter_picamera2_frames", frames), \
                patch.object(pilot, "identify_hailo", return_value={"status": "unavailable"}), \
                patch("sys.argv", ["pilot", "--seconds", "0.2", "--output-dir", directory]):
            pilot.main()
            self.assertTrue(closed.is_set())
            summary = next(Path(directory).glob("*/summary.json"))
            report = json.loads(summary.read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["stop_reason"], "duration_reached")
            self.assertEqual(report["camera_model"], "imx296")
            self.assertEqual(report["inference_device"], "CPU")
            self.assertEqual(report["detector"], "v2")
            self.assertIsNone(report["detector_config"])
            self.assertEqual(report["lane_detector_parameters"]["marking_polarity"], "bright")
            self.assertEqual(report["lane_detector_parameters"]["marking_flank_distance_ratio"], 0.025)
            self.assertEqual(report["decoded_video_frames"], report["captured_frames"])
            self.assertEqual(report["camera_metadata_frame_counts"]["digital_gain"], report["captured_frames"])
            self.assertEqual(report["captured_frames"],
                             report["replaced_before_inference"] + report["processed_frames"])

    def test_profile_cli_records_overrides_and_inherited_settings(self):
        profile = Path(__file__).resolve().parents[1] / "config" / "black_tape_pilot.json"
        with TemporaryDirectory() as directory, patch.object(pilot, "iter_picamera2_frames"), \
                patch.object(pilot, "run_capture") as capture, \
                patch.object(pilot, "identify_hailo", return_value={}), \
                patch("sys.argv", ["pilot", "--detector-config", str(profile), "--output-dir", directory]):
            def finish(source, predict, folder, seconds, preview, report):
                report.update(stop_reason="duration_reached", decoded_video_frames=1,
                              processed_frames=1, processed_fps=30)

            capture.side_effect = finish
            pilot.main()
            report = json.loads(next(Path(directory).glob("*/summary.json")).read_text())
            self.assertEqual(report["detector_config"], str(profile))
            _, defaults = pilot.make_predictor("v2", None)
            expected = {**defaults["lane_detector_parameters"], **json.loads(profile.read_text())}
            self.assertEqual(report["lane_detector_parameters"], expected)

    def test_tiny_unet_rejects_v2_profile_before_opening_camera(self):
        with patch("sys.argv", ["pilot", "--detector", "tiny-unet", "--detector-config", "profile.json"]), \
                patch.object(pilot, "iter_picamera2_frames") as camera, \
                self.assertRaises(SystemExit) as error:
            pilot.main()
        self.assertEqual(error.exception.code, 2)
        camera.assert_not_called()

    def test_camera_failure_writes_failed_summary_and_closes_source(self):
        closed = Event()

        def frames(index, **options):
            try:
                yield frame(60)
                raise OSError("camera disconnected")
            finally:
                closed.set()

        with TemporaryDirectory() as directory, patch.object(pilot, "iter_picamera2_frames", frames), \
                patch.object(pilot, "identify_hailo", return_value={"status": "unavailable"}), \
                patch("sys.argv", ["pilot", "--output-dir", directory]):
            with self.assertRaisesRegex(OSError, "camera disconnected"):
                pilot.main()
            self.assertTrue(closed.is_set())
            report = json.loads(next(Path(directory).glob("*/summary.json")).read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["captured_frames"], 1)

    def test_operator_can_stop_in_preview_and_still_open_raw_clip(self):
        road = np.full((224, 640, 3), 40, np.uint8)
        for top, bottom in [(250, 150), (390, 490)]:
            cv2.line(road, (top, 145), (bottom, 223), (255, 255, 255), 5)
        original = cv2.resize(road, pilot.CAPTURE_SIZE)

        def frames():
            while True:
                yield original

        predict, _ = pilot.make_predictor("v2", None)
        with TemporaryDirectory() as directory, patch.object(cv2, "imshow") as show, \
                patch.object(cv2, "waitKey", return_value=ord("q")), \
                patch.object(cv2, "destroyAllWindows") as close_windows:
            report = {}
            pilot.run_capture(frames(), predict, Path(directory), 30, True, report)
            show.assert_called_once()
            close_windows.assert_called_once()
            self.assertEqual(report["stop_reason"], "stopped_by_user")
            self.assertEqual(report["statuses"], {"detected": 1})
            with (Path(directory) / "lanes.csv").open() as file:
                row = next(csv.DictReader(file))
                self.assertLess(int(row["lx2"]), int(row["rx2"]))
            self.assertEqual(report["decoded_video_frames"], report["captured_frames"])
            self.assertEqual(report["captured_frames"],
                             1 + report["unprocessed_at_stop"] + report["replaced_before_inference"])


if __name__ == "__main__":
    unittest.main()
