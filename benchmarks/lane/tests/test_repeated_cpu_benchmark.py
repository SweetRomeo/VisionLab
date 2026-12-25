import csv
import json
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from benchmarks.lane import repeated_cpu_benchmark as bench
from benchmarks.lane.learning.compare_lane_detectors import LaneLine, Pair


PAIR = Pair("detected", LaneLine(100, 201, 190, 56), LaneLine(510, 201, 420, 56))
MISS = Pair("missing_boundary", None, None)


class RepeatedCpuTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.video = self.root / "test.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 90))
        try:
            for value in (20, 40, 60, 80, 100, 120):
                writer.write(np.full((90, 160, 3), value, np.uint8))
        finally:
            writer.release()
        weights = self.root / "test.pt"
        weights.write_bytes(b"fake")
        self.args = SimpleNamespace(inputs=[self.video], checkpoint=weights, samples=3,
                                    repeats=5, warmup=2, output_dir=self.root / "runs",
                                    recover_left_fit=False)

    def test_repeated_frames_orders_and_warmup(self):
        calls = {name: [] for name in bench.METHODS}

        def predictor(name):
            def predict(image):
                self.assertEqual(image.shape, (224, 640, 3))
                calls[name].append(int(image[0, 0, 0]))
                if name == "adaptive_hybrid":
                    return PAIR, "gamma"
                return (MISS if name == "tiny_unet" else PAIR), None
            return predict

        predictors = {name: predictor(name) for name in bench.METHODS}
        with patch.object(bench, "build_predictors", return_value=predictors), \
                patch.object(bench, "temperature_c", return_value=None):
            folder = bench.run(self.args)
        report = json.loads((folder / "summary.json").read_text())
        self.assertEqual(report["status"], "complete")
        clip, = report["clips"]
        self.assertEqual(clip["sampled_frames"], [2, 4, 6])
        self.assertEqual(len(clip["resized_bgr_sha256"]), 64)
        self.assertEqual(len(clip["repetitions"]), 5)
        for method in bench.METHODS:
            self.assertEqual(calls[method], [40, 80] + [40, 80, 120] * 5)
        self.assertEqual([r["order"][0] for r in clip["repetitions"]],
                         ["v2", "tiny_unet", "adaptive_hybrid", "v2", "tiny_unet"])
        for repeat in clip["repetitions"]:
            result = repeat["results"]
            self.assertEqual(result["adaptive_hybrid"]["final_stages"], {"gamma": 3})
            self.assertEqual(result["tiny_unet"]["pair_rate"], 0)
            self.assertEqual(result["v2"]["pair_rate"], 1)
            with (folder / clip["output"] / repeat["frames_csv"]).open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["frame"] for row in rows], ["2", "4", "6"] * 3)
            self.assertEqual([r["method"] for r in rows[::3]], repeat["order"])
            self.assertEqual(next(r for r in rows if r["method"] == "v2")["left_x1"], "100")
        with (folder / "repetitions.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 15)

    def test_refit_attempts_include_rejections_in_stage_counts(self):
        self.args.recover_left_fit = True
        self.args.repeats = 1
        self.args.warmup = 0
        predictors = {name: Mock(return_value=(PAIR, None)) for name in bench.METHODS}
        predictors["adaptive_hybrid"].side_effect = [
            (PAIR, "initial"), (PAIR, "v2_refit"), (MISS, "v2_refit")]
        with patch.object(bench, "build_predictors", return_value=predictors) as build:
            folder = bench.run(self.args)
        self.assertTrue(build.call_args.kwargs["recover_left_fit"])
        report = json.loads((folder / "summary.json").read_text())
        self.assertTrue(report["recover_left_fit"])
        with (folder / "repetitions.csv").open() as stream:
            row = next(r for r in csv.DictReader(stream) if r["method"] == "adaptive_hybrid")
        self.assertEqual((row["initial"], row["v2_refit"], row["pairs"]), ("1", "2", "2"))

    def test_interrupt_keeps_complete_repetitions_only(self):
        self.args.warmup = 0
        predictors = {name: Mock(return_value=(PAIR, None)) for name in bench.METHODS}
        predictors["tiny_unet"].side_effect = [(PAIR, None)] * 4 + [KeyboardInterrupt()]
        with patch.object(bench, "build_predictors", return_value=predictors), \
                self.assertRaises(KeyboardInterrupt):
            bench.run(self.args)
        folder, = self.args.output_dir.iterdir()
        report = json.loads((folder / "summary.json").read_text())
        self.assertEqual(report["status"], "partial")
        self.assertEqual(len(report["clips"][0]["repetitions"]), 1)
        self.assertFalse((folder / "clip_001" / "repeat_002.csv").exists())
        with (folder / "repetitions.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 3)

    def test_short_clip_and_mismatched_count(self):
        count, frames = bench.load_samples(self.video, 6, 30)
        self.assertEqual(count, 6)
        self.assertEqual([n for n, _ in frames], list(range(1, 7)))
        with self.assertRaisesRegex(ValueError, "frame count"):
            bench.load_samples(self.video, 7, 3)

    def test_cpu_and_fps_use_total_measured_time_including_misses(self):
        rows = [dict(elapsed_ms=10, cpu_ms=30, status="detected", found=True, stage="initial"),
                dict(elapsed_ms=30, cpu_ms=50, status="missing_boundary", found=False, stage="gamma")]
        result = bench.statistics_for(rows)
        self.assertEqual(result["mean_ms"], 20)
        self.assertEqual(result["p50_ms"], 20)
        self.assertEqual(result["p95_ms"], 29)
        self.assertEqual(result["fps"], 50)
        self.assertEqual(result["process_cpu_percent"], 200)
        self.assertEqual(result["pair_rate"], 0.5)
        self.assertEqual(result["final_stages"], {"initial": 1, "gamma": 1})

    def test_sample_deviation_is_between_repetitions(self):
        repeats = [dict(results={name: dict.fromkeys(bench.METRICS, x) for name in bench.METHODS})
                   for x in (1, 4, 7)]
        self.assertIsNone(bench.across_repeats(repeats[:1])["v2"]["fps"]["sample_std"])
        stats = bench.across_repeats(repeats)["adaptive_hybrid"]["mean_ms"]
        self.assertEqual(stats["mean"], 4)
        self.assertEqual(stats["sample_std"], stdev([1, 4, 7]))

    def test_invalid_counts_rejected_before_loading_model(self):
        for flag, value in (("--warmup", "-1"), ("--repeats", "0"), ("--samples", "0"),
                            ("--threads", "0")):
            with self.subTest(flag=flag), patch("sys.argv", ["bench", "test.avi", flag, value]), \
                    patch.object(bench, "build_predictors") as load, self.assertRaises(SystemExit):
                bench.main()
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
