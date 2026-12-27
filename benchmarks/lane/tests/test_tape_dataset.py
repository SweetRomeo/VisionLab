import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

from benchmarks.lane.learning import tape_dataset as tape


LEFT = [[2, 5], [10, 5], [8, 36], [1, 36]]
RIGHT = [[35, 5], [42, 5], [45, 36], [36, 36]]


class TapeDatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "stage"
        self.output = self.root / "tape.zip"
        self.train = ["20261209"]
        self.val = ["20261208"]
        self.video("20261209", 30)
        self.video("20261208", 80)
        self.labels = []
        for day, value in (("20261214", 110), ("20261219", 140)):
            video = self.video(day, value)
            path = self.root / f"{day}.json"
            path.write_text(json.dumps({"frames": [
                {"video": video.stem, "sha": tape.digest(video)}
            ]}))
            self.labels.append(path)

    def video(self, day, value):
        name = f"field_{day}_test"
        folder = self.root / name
        folder.mkdir()
        path = folder / (name + ".avi")
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
        try:
            for i in range(3):
                writer.write(np.full((48, 64, 3), value + i, np.uint8))
        finally:
            writer.release()
        path.with_name("summary.json").write_text(json.dumps(dict(
            video=path.name, decoded_video_frames=3, status="complete",
            stop_reason="duration_reached",
        )))
        return path

    def prepare(self):
        tape.prepare(self.root, self.labels, self.train, self.val, self.folder)
        return tape.read_json(self.folder / "manifest.json")

    def export(self, data):
        path = self.folder / "reviewed.json"
        path.write_text(json.dumps(data))
        tape.export(self.root, self.labels, self.folder, path, self.output)

    def test_holdout_and_aliases(self):
        original = next(self.root.rglob("field_20261214_*.avi"))
        shutil.copy(original, self.root / "field_20261208_renamed.avi")
        shutil.copy(next(self.root.rglob("field_20261209_*.avi")), self.root / "copy.avi")
        data = self.prepare()
        self.assertCountEqual([r["reason"] for r in data["skipped"]],
                              ["evaluation"] * 3 + ["duplicate_video"])
        self.assertEqual([r["index"] for r in data["frames"]], [1, 1])

    def test_split_guards(self):
        for day in (self.train, ["20261214"]):
            with self.assertRaisesRegex(ValueError, "disjoint"):
                tape.inventory(self.root, self.labels, self.train, day)
        with self.assertRaisesRegex(ValueError, "distinct"):
            tape.inventory(self.root, self.labels[:1] * 2, self.train, self.val)
        copy = self.root / "reformatted.json"
        copy.write_text(json.dumps(tape.read_json(self.labels[0]), indent=4))
        with self.assertRaisesRegex(ValueError, "distinct"):
            tape.inventory(self.root, [self.labels[0], copy], self.train, self.val)

    def test_review_cannot_reassign_whole_days(self):
        data = self.prepare()
        data["train"], data["val"] = data["val"], data["train"]
        for row in data["frames"]:
            row["split"] = "val" if row["split"] == "train" else "train"
            row.update(status="accept", polygons=[LEFT, RIGHT])
        with self.assertRaisesRegex(ValueError, "prepared split"):
            self.export(data)
        self.assertFalse(self.output.exists())

    def test_exclude_incomplete_recordings_and_evaluation_days(self):
        (self.root / "field_20261219_extra.avi").write_bytes(b"unlabeled evaluation take")
        extra = self.video("20261210", 190)
        extra.with_name("summary.json").write_text('{"status":"failed"}')
        self.train.append("20261210")
        data = self.prepare()
        self.assertCountEqual([row["reason"] for row in data["skipped"]],
                              ["evaluation", "evaluation", "evaluation_day", "incomplete"])

    def test_polygon_guards(self):
        for pair in ([LEFT], [LEFT, LEFT], [LEFT, [[1, 1], [2, 2], [3, 3]]],
                     [LEFT, [[30, 0], [64, 1], [32, 2]]],
                     [LEFT, [[30, 0], [40, 8], [30, 8], [42, 0]]]):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                tape.encode(pair, [64, 48])

    def test_review_and_export(self):
        data = self.prepare()
        with self.assertRaisesRegex(ValueError, "Pending"):
            self.export(data)
        for row in data["frames"]:
            row.update(status="accept", polygons=[LEFT, RIGHT])
        self.export(data)
        with ZipFile(self.output) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(len(archive.namelist()), 5)
            for row in data["frames"]:
                stem = row["split"] + "/" + row["id"]
                self.assertIn("images/" + stem + ".png", archive.namelist())
                lines = archive.read("labels/" + stem + ".txt").decode().splitlines()
                self.assertEqual(len(lines), 2)
                self.assertEqual(lines[0].split()[:2], ["0", "0.03125000"])

    def test_modified_image_and_source(self):
        data = self.prepare()
        for row in data["frames"]:
            row.update(status="accept", polygons=[LEFT, RIGHT])
        row = data["frames"][0]
        split = row["split"]
        row["split"] = "other"
        with self.assertRaisesRegex(ValueError, "split changed"):
            self.export(data)
        row["split"] = split
        (self.folder / "images" / (row["id"] + ".png")).write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "Image mismatch"):
            self.export(data)
        self.assertFalse(self.output.exists())
