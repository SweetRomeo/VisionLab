"""Offline checks without model weights or a Raspberry Pi."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from benchmarks.lane.learning.tape_pilot import compare, draft, metrics, session


def mask(x):
    a = np.zeros((384, 640), np.uint8)
    a[40:360, x - 10 : x + 11] = 1
    return a


class MetricsTests(unittest.TestCase):
    def test_source_control_uses_only_test_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "control.zip"
            with ZipFile(path, "w") as archive:
                image = np.zeros((480, 640, 3), np.uint8)
                archive.writestr(
                    "test/images/a.png", cv2.imencode(".png", image)[1].tobytes()
                )
                archive.writestr("train/images/b.png", b"not read")
            counts = compare.source_counts(
                path, lambda img: [*self.two, (2, 0.99, self.left)]
            )
            self.assertEqual(counts, {"test/images/a.png": 2})

    def setUp(self):
        self.frame = {
            "points": [100, 500] * 3,
            "n": 1,
            "night": True,
            "head": False,
            "lv": 3,
            "video": "test",
        }
        self.left, self.right = mask(100), mask(500)
        self.two = [(0, 0.9, self.right), (0, 0.8, self.left)]

    def measure(self, det):
        return metrics.measure("nano", "light", self.frame, det)

    def test_one_to_one_and_missing_instances(self):
        truth = [self.left, self.right]
        self.assertEqual(metrics.match_masks(self.two, truth), (2, 1, 1))
        self.assertEqual(metrics.match_masks(self.two[:1], truth), (1, 0.5, 0))
        self.assertEqual(metrics.match_masks([], truth), (0, 0, 0))
        both = self.left | self.right
        self.assertEqual(metrics.match_masks([(0, 0.9, both)], truth), (1, 0.25, 0))

    def test_highest_confidence_and_extra_predictions(self):
        detections = [(1, 0.99, mask(250)), (0, 0.4, mask(320)), *self.two]
        row = self.measure(detections)
        self.assertEqual((row["both_all_rows"], row["center_mae"]), (1, 0))
        counts = compare.groups([row])["night/off/3"]
        self.assertEqual((counts["extra"], counts["strict_hits"]), (1, 0))
        detections[1] = (0, 0.99, mask(320))
        self.assertEqual(self.measure(detections)["both_all_rows"], 0)

    def test_uncertain_and_missing_rows(self):
        self.left[12:220] = 0
        missing = self.measure(self.two)
        self.assertIsNone(missing["center_mae"])
        self.frame["points"][2] = -1
        unknown = self.measure(self.two)
        summary = metrics.summary([missing, unknown])
        self.assertEqual(
            (summary["valid"], summary["uncertain_pairs"], summary["hits"]), (1, 1, 0)
        )
        self.assertIsNone(summary["mae"])
        self.frame["points"][2] = 640
        with self.assertRaises(ValueError):
            self.measure(self.two)

    def test_draft_requires_two_separate_contours(self):
        self.assertIsNone(draft.draft(self.two[:1], (1280, 720)))
        self.assertIsNone(draft.draft(self.two * 2, (1280, 720)))
        self.assertIsNone(draft.draft(self.two[:1] * 2, (1280, 720)))
        left, right = draft.draft(self.two, (1280, 720))
        self.assertLess(max(x for x, y in left), min(x for x, y in right))

    def test_only_training_drafts_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "images").mkdir()
            image = np.zeros((720, 1280, 3), np.uint8)
            cv2.imwrite(str(folder / "images" / "a.png"), image)
            frames = [
                {
                    "status": "pending",
                    "polygons": [[], []],
                    "split": split,
                    "day": day,
                    "id": day,
                    "size": [1280, 720],
                    "pixels": hashlib.sha256(image.tobytes()).hexdigest(),
                }
                for split, day in [("train", "a"), ("val", "b")]
            ]
            (folder / "manifest.json").write_text(
                json.dumps({"train": ["a"], "val": ["b"], "frames": frames})
            )
            draft.run(folder, lambda img: self.two, "abc")
            rows = json.loads((folder / "training_drafts.json").read_text())["frames"]
            self.assertTrue(rows[0]["polygons"][0])
            self.assertEqual(rows[0]["status"], "pending")
            self.assertEqual(rows[1], frames[1])
            with self.assertRaises(FileExistsError):
                draft.run(folder, lambda img: self.two, "abc")


class SessionTests(unittest.TestCase):
    def test_unique_collection_slots(self):
        slots = list(session.plan())
        self.assertEqual(len(slots), 312)
        self.assertEqual(len(set(slots)), 312)
        self.assertEqual(slots[0], "A/gunduz/seviye_00/far_kapali/merkez")
        self.assertEqual(slots[26], "A/gece/seviye_10/far_kapali/merkez")

    def test_conflicts_and_invalid_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = list(session.plan())
            for name in [paths[0], paths[-1], "unknown"]:
                (root / name / "field_20260101_take").mkdir(parents=True)
            with patch.object(
                session,
                "check",
                side_effect=lambda *args: {
                    "date": "20260101",
                    "pixels": "same",
                    "warnings": [],
                },
            ):
                result = session.audit(root)
            self.assertEqual(len(result["missing"]), 310)
            self.assertEqual((result["errors"], result["warnings"]), (1, 2))
            self.assertIn("session date conflict", result["records"][0]["warnings"])
            self.assertIn("identical midpoint", result["records"][0]["warnings"])

    def test_redecode_and_check_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "field_20260101_take"
            run.mkdir()
            path = run / (run.name + ".avi")
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720)
            )
            try:
                for _ in range(3):
                    writer.write(np.zeros((720, 1280, 3), np.uint8))
            finally:
                writer.release()
            info = {
                "status": "complete",
                "stop_reason": "duration_reached",
                "started_utc": "2026-01-01T12:00:00+00:00",
                "video": path.name,
                "video_bytes": path.stat().st_size,
                "camera_model": "imx296",
                "seconds_requested": 0.1,
                "requested_fps": 30,
                "decoded_video_frames": 3,
                "captured_frames": 3,
                "processed_frames": 1,
                "statuses": {"detected": 1},
            }
            (run / "summary.json").write_text(json.dumps(info))
            with (run / "capture.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "frame",
                        "sensor_timestamp_ns",
                        "exposure_time_us",
                        "analogue_gain",
                        "digital_gain",
                    ]
                )
                for i in range(1, 4):
                    writer.writerow([i, i, 300, 1, 1])
            (run / "lanes.csv").write_text("frame,status\n2,detected\n")
            self.assertEqual(session.check(run, 0.1)["frames"], 3)
            with self.assertRaises(ValueError):
                session.check(run, 0.1, ["20260101"])
            (run / "lanes.csv").write_text("frame,status\n4,detected\n")
            with self.assertRaisesRegex(ValueError, "frame index"):
                session.check(run, 0.1)
