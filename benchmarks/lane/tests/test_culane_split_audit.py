
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.lane.learning import audit_culane_splits


class CulaneSplitAuditTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_splits(self, train, val, night):
        paths = {
            "train": "list/train_gt.txt",
            "val": "list/val_gt.txt",
            "night": "list/test_split/test8_night.txt",
        }

        for name, lines in {
            "train": train,
            "val": val,
            "night": night,
        }.items():
            path = self.root / paths[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines), encoding="utf-8")

    def run_audit(self):
        with patch.object(
            audit_culane_splits, "ROOT", self.root
        ):
            with redirect_stdout(io.StringIO()):
                audit_culane_splits.main()

    def test_disjoint_splits_pass(self):
        self.write_splits(
            train=["/driver_1/video_a/00001.jpg"],
            val=["/driver_2/video_b/00001.jpg"],
            night=["/driver_3/video_c/00001.jpg"],
        )

        self.run_audit()

    def test_shared_video_is_detected(self):
        self.write_splits(
            train=["/driver_1/video_a/00001.jpg"],
            val=["/driver_1/video_a/00002.jpg"],
            night=["/driver_3/video_c/00001.jpg"],
        )

        with self.assertRaisesRegex(
            SystemExit, "Split overlap detected"
        ):
            self.run_audit()

    def test_duplicate_images_are_detected(self):
        self.write_splits(
            train=[
                "/driver_1/video_a/00001.jpg",
                "/driver_1/video_a/00001.jpg",
            ],
            val=["/driver_2/video_b/00001.jpg"],
            night=["/driver_3/video_c/00001.jpg"],
        )

        with self.assertRaisesRegex(
            ValueError, "Duplicate image paths"
        ):
            self.run_audit()


if __name__ == "__main__":
    unittest.main()
