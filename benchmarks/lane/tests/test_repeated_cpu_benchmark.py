import csv
import json
import unittest
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from benchmarks.lane import repeated_cpu_benchmark as bench
from benchmarks.lane.compare_replays import compare
from benchmarks.lane.frozen_replay import freeze_clip, read_clip
from benchmarks.lane.jetson_preflight import check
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

    def write_manifest(self, sha):
        self.args.labels = self.root / "labels.json"
        doc = dict(size=[640, 224], source="manual", rows=[201], frames=[
            dict(video="test", sha=sha, n=n, index=n-1, points=points)
            for n, points in [(2, [96, 504]), (4, [-1, -1]), (6, [100, 510])]])
        self.args.labels.write_text(json.dumps(doc))

    def test_five_methods_and_paired_errors(self):
        self.write_manifest(bench.digest(self.video))
        self.args.hef = self.root / "test.hef"
        self.args.warmup = 0
        self.args.recover_left_fit = True
        cpu = {name: Mock(return_value=(PAIR, None)) for name in bench.METHODS}
        segment = Mock(return_value=np.zeros((224, 640), dtype=bool))
        hardware = nullcontext((segment, {"hef_sha256": "fake"}))
        with patch.object(bench, "open_segmenter", return_value=hardware), \
                patch.object(bench, "identify_hailo", return_value={}), \
                patch.object(bench, "build_predictors", return_value=cpu), \
                patch.object(bench, "mask_to_pair", side_effect=[PAIR, PAIR, MISS]*5), \
                patch.object(bench, "temperature_c", return_value=None):
            folder = bench.run(self.args)
        report = json.loads((folder / "summary.json").read_text())
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["hailo"]["hef_sha256"], "fake")
        self.assertEqual(report["methods"], [*bench.METHODS, "tiny_unet_hailo", "adaptive_hybrid_hailo"])
        clip, = report["clips"]
        self.assertEqual(clip["labelled_frames"], [2, 6])
        self.assertEqual(clip["uncertain_frames"], [4])
        # Each frame uses 1 tiny inference and 2 hybrid inferences (gamma on empty masks).
        self.assertEqual(segment.call_count, 3 * 3 * 5)
        self.assertEqual([r["order"][0] for r in clip["repetitions"]], report["methods"])
        for repeat in clip["repetitions"]:
            results = repeat["results"]
            self.assertEqual(results["tiny_unet"]["center_mae_px"], 2.5)
            for method in ("tiny_unet", "tiny_unet_hailo"):
                self.assertEqual(results[method]["matched_frames"], 1)
                self.assertEqual(results[method]["matched_center_mae_px"], 5)
            self.assertEqual(results["tiny_unet_hailo"]["scored_frames"], 1)
            self.assertEqual(results["adaptive_hybrid_hailo"]["final_stages"], {"gamma": 3})
            self.assertIsNone(results["adaptive_hybrid_hailo"]["center_mae_px"])
        agg = clip["across_repeats"]["tiny_unet_hailo"]
        self.assertEqual(agg["pair_rate"]["count"], 5)
        self.assertGreater(agg["peak_sampled_rss_bytes"]["mean"], 0)
        self.assertIsNone(agg["temperature_c"]["mean"])
        with (folder / "repetitions.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 25)

    def test_frozen_cuda_replay_and_comparison(self):
        count, frames = bench.load_samples(self.video, 6, 3)
        frozen = self.root / "inputs.npz"
        sha = bench.digest(self.video)
        freeze_clip(frozen, sha, count, frames)
        self.write_manifest(sha)
        self.args.inputs = [frozen]
        self.args.cuda = True
        self.args.repeats = 1
        methods = (*bench.METHODS, "tiny_unet_cuda", "adaptive_hybrid_cuda")
        predictors = {m: Mock(return_value=(PAIR, None)) for m in methods}
        with patch.object(bench, "cuda_info", return_value={"name": "test"}), \
                patch.object(bench.torch.cuda, "synchronize") as sync, \
                patch.object(bench, "build_predictors", return_value=predictors):
            folder = bench.run(self.args)
        self.assertEqual(sync.call_count, 2 * (1 + len(frames)))
        data = json.loads((folder / "summary.json").read_text())
        self.assertEqual(data["device"], "CPU+CUDA")
        clip = data["clips"][0]
        self.assertEqual(clip["video_sha256"], sha)
        self.assertEqual(clip["labelled_frames"], [2, 6])
        self.assertEqual(clip["sampled_frames"], [2, 4, 6])
        self.assertEqual(clip["resized_bgr_sha256"],
                         bench.hashlib.sha256(np.stack([im for _, im in frames])).hexdigest())
        stats = clip["repetitions"][0]["results"]
        for name in methods[1:]:
            self.assertEqual(stats[name]["matched_frames"], 2)
        self.assertEqual(len(compare(data, data)), 10)
        other = deepcopy(data)
        other["clips"][0]["resized_bgr_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "resized_bgr_sha256"):
            compare(data, other)
        other = deepcopy(data)
        other["warmup_per_method"] += 1
        with self.assertRaisesRegex(ValueError, "warmup_per_method"):
            compare(data, other)
        with self.assertRaisesRegex(ValueError, "samples"):
            read_clip(frozen, 2, 224, 640)

    def test_cuda_unavailable_never_falls_back(self):
        self.args.cuda = True
        with patch.object(bench.torch.cuda, "is_available", return_value=False), \
                self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
            bench.run(self.args)
        self.assertFalse(self.args.output_dir.exists())
        self.args.hef = self.root / "model.hef"
        with self.assertRaisesRegex(ValueError, "CUDA or Hailo"):
            bench.run(self.args)

    def test_accelerator_only_keeps_v2_and_skips_cpu_network(self):
        self.args.skip_cpu_learned = True
        with self.assertRaisesRegex(ValueError, "requires"):
            bench.run(self.args)
        self.args.hef = self.root / "test.hef"
        self.args.repeats = 1
        self.args.warmup = 0
        segment = Mock(return_value=np.zeros((224, 640), dtype=bool))
        with patch.object(bench, "open_segmenter", return_value=nullcontext((segment, {}))), \
                patch.object(bench, "identify_hailo", return_value={}), \
                patch.object(bench.torch, "load") as load:
            folder = bench.run(self.args)
        load.assert_not_called()
        report = json.loads((folder / "summary.json").read_text())
        self.assertEqual(report["methods"], ["v2", "tiny_unet_hailo", "adaptive_hybrid_hailo"])

    def test_jetson_preflight_reports_host_and_missing_cuda(self):
        with patch("benchmarks.lane.jetson_preflight.collect_environment",
                   return_value={"device_model": None}), \
                patch.object(bench.torch.cuda, "is_available", return_value=False):
            result = check()
        self.assertFalse(result["jetson"])
        self.assertEqual(result["status"], "failed")
        self.assertIn("Jetson model", result["errors"][0])
        self.assertIn("CUDA unavailable", result["errors"][-1])

    def test_wrong_label_source_is_rejected(self):
        self.write_manifest("0" * 64)
        with patch.object(bench, "build_predictors", return_value={}), \
                self.assertRaisesRegex(ValueError, "video hash"):
            bench.run(self.args)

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
