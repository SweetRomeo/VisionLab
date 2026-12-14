import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from benchmarks.lane import pi_lane_benchmark as benchmark
from benchmarks.lane.learning.compare_lane_detectors import LaneLine, Pair


class PiLaneBenchmarkTests(unittest.TestCase):
    def test_sampling_matches_pilot_and_never_duplicates_short_clips(self):
        self.assertEqual(benchmark.sample_indices(901, 30), list(range(15, 901, 30)))
        self.assertEqual(benchmark.sample_indices(2, 30), [0, 1])
        self.assertEqual(benchmark.sample_indices(4, None), [0, 1, 2, 3])
        for count, samples in [(0, 30), (20, 0)]:
            with self.assertRaises(ValueError):
                benchmark.sample_indices(count, samples)

    def test_directory_discovery_keeps_repeats_and_excludes_early_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i in range(3):
                folder = root / f"field_{i}"
                folder.mkdir()
                (folder / "clip.avi").touch()
                report = {"status": "complete", "video": "clip.avi", "decoded_video_frames": 3,
                          "stop_reason": "duration_reached" if i < 2 else "stopped_by_user"}
                (folder / "summary.json").write_text(json.dumps(report))
            videos, skipped = benchmark.field_videos([root, root / "field_0" / "clip.avi"])
            self.assertEqual(list(videos.values()), [3, 3])
            self.assertEqual(skipped, [str(root / "field_2" / "summary.json")])

    def test_matched_frames_errors_and_missing_pairs(self):
        pair = Pair("detected", LaneLine(100, 200, 200, 50), LaneLine(500, 200, 400, 50))
        missing = Pair("missing_boundary", None, None)
        predictors = {"v1": lambda image: pair, "v2": lambda image: missing,
                      "tiny_unet": lambda image: pair}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            video = folder / "test.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 90))
            try:
                for value in (20, 70, 150):
                    writer.write(np.full((90, 160, 3), value, np.uint8))
            finally:
                writer.release()
            labels = {
                "video_sha256": benchmark.digest(video), "decoded_frames": 3, "size": [640, 224],
                "frames": [{"index": 0, "left": [152, 125], "right": None},
                           {"index": 2, "left": None, "right": [500, 200]}],
            }
            params = benchmark.ProcessingParameters()
            with patch.object(benchmark, "temperature_c", return_value=None):
                result = benchmark.replay(video, 3, predictors, params, 30, labels, folder)
            self.assertEqual(result["sampled_frames"], 2)
            self.assertEqual(result["comparison_frame"], 3)
            self.assertIsNotNone(cv2.imread(str(folder / "comparison.jpg")))
            with (folder / "frames.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 24)
            for mode, name in benchmark.COMBINATIONS:
                frames = [row["frame"] for row in rows
                          if row["enhancement"] == mode and row["detector"] == name]
                self.assertEqual(frames, ["1", "3"])
                stats = result["results"][mode][name]
                self.assertEqual(stats["frames"], 2)
                self.assertIsNone(stats["max_temperature_c"])
                self.assertGreater(stats["processing_fps"], 0)
                if name == "v2":
                    self.assertEqual(stats["pairs"], 0)
                    self.assertIsNone(stats["position_mae_px"])
                    self.assertIsNone(stats["bottom_center_std_px"])
                else:
                    self.assertEqual(stats["scored_points"], 2)
                    self.assertEqual(stats["position_mae_px"], 1)
                    self.assertEqual(stats["bottom_center_std_px"], 0)
            labels["video_sha256"] = "wrong"
            with self.assertRaisesRegex(ValueError, "different video"):
                benchmark.replay(video, 3, predictors, params, 30, labels, folder)

    def test_unlabelled_success_is_not_a_zero_error_measurement(self):
        pair = Pair("detected", LaneLine(10, 20, 11, 2), LaneLine(40, 20, 39, 2))
        fields = benchmark.prediction_fields(pair, {})
        self.assertTrue(fields["found"])
        self.assertIsNone(fields["left_error_px"])
        self.assertIsNone(fields["right_error_px"])


if __name__ == "__main__":
    unittest.main()
