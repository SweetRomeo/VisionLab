import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from benchmarks.lane.training_preflight import collect_hardware, inspect_culane, main


MODULE = "benchmarks.lane.training_preflight"


class TrainingPreflightTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "list").mkdir()
        for split, clip in (("train", "a"), ("val", "b"), ("test", "c")):
            self.add_sample(clip)
            text = f"/driver/{clip}/1.jpg"
            if split == "train":
                text += f" /masks/{clip}/1.png 0 1 1 0"
            name = "train_gt.txt" if split == "train" else f"{split}.txt"
            (self.root / "list" / name).write_text(text + "\n", encoding="utf-8")

    def add_sample(self, clip, number=1):
        for relative in (f"driver/{clip}/{number}.jpg", f"driver/{clip}/{number}.lines.txt",
                         f"masks/{clip}/{number}.png"):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")

    def test_checks_disjoint_lists_and_all_required_file_kinds(self):
        result = inspect_culane(self.root, file_limit=None)
        self.assertEqual(result["status"], "passed_checked_items")
        self.assertEqual(result["splits"]["train"]["rows"], 1)
        self.assertTrue(result["splits"]["train"]["all_rows_file_checked"])
        self.assertEqual(result["image_overlaps"]["train:test"]["count"], 0)
        self.assertIn("image decoding", result["not_checked"])

    def test_rejects_training_from_an_image_only_test_list(self):
        (self.root / "list/train_gt.txt").write_text("/driver/a/1.jpg\n")
        result = inspect_culane(self.root)
        self.assertEqual(result["status"], "failed")
        self.assertGreater(result["splits"]["train"]["problem_count"], 0)

    def test_detects_train_test_overlap_with_different_slash_spelling(self):
        (self.root / "list/test.txt").write_text("driver/a/1.jpg\n")
        result = inspect_culane(self.root)
        self.assertEqual(result["image_overlaps"]["train:test"]["count"], 1)
        self.assertEqual(result["status"], "failed")

    def test_reports_same_sequence_even_when_image_names_are_disjoint(self):
        self.add_sample("a", 2)
        (self.root / "list/val.txt").write_text("/driver/a/2.jpg\n")
        result = inspect_culane(self.root)
        self.assertEqual(result["image_overlaps"]["train:validation"]["count"], 0)
        self.assertEqual(result["sequence_overlap_counts"]["train:validation"], 1)

    def test_missing_training_mask_and_annotation_are_reported(self):
        (self.root / "masks/a/1.png").unlink()
        (self.root / "driver/a/1.lines.txt").unlink()
        result = inspect_culane(self.root)
        self.assertEqual(result["splits"]["train"]["problem_count"], 2)

    def test_duplicate_rows_and_invalid_flags_are_reported(self):
        path = self.root / "list/train_gt.txt"
        original = path.read_text()
        path.write_text(original + original)
        self.assertEqual(inspect_culane(self.root)["status"], "failed")
        path.write_text(original.replace("0 1 1 0", "0 2 1 0"))
        self.assertEqual(inspect_culane(self.root)["status"], "failed")

    def test_rejects_path_escape_and_windows_absolute_path(self):
        path = self.root / "list/test.txt"
        for bad in ("/../outside.jpg", "C:/outside.jpg", "//server/share.jpg"):
            with self.subTest(path=bad):
                path.write_text(bad + "\n")
                self.assertEqual(inspect_culane(self.root)["status"], "failed")

    def test_supports_utf8_bom_crlf_and_validation_gt_fallback(self):
        (self.root / "list/val.txt").unlink()
        (self.root / "list/val_gt.txt").write_text(
            "/driver/b/1.jpg /masks/b/1.png 0 1 1 0\r\n", encoding="utf-8-sig")
        result = inspect_culane(self.root)
        self.assertEqual(result["status"], "passed_checked_items")
        self.assertEqual(result["splits"]["validation"]["list"], "list/val_gt.txt")

    def test_empty_and_missing_splits_fail(self):
        (self.root / "list/val.txt").write_text("\n")
        (self.root / "list/test.txt").unlink()
        self.assertEqual(inspect_culane(self.root)["status"], "failed")

    def test_bounded_file_check_is_explicit_and_full_check_catches_missing_file(self):
        path = self.root / "list/train_gt.txt"
        path.write_text(path.read_text() + "/driver/a/2.jpg /masks/a/2.png 0 1 1 0\n")
        bounded = inspect_culane(self.root, file_limit=1)
        self.assertEqual(bounded["status"], "passed_checked_items")
        self.assertFalse(bounded["splits"]["train"]["all_rows_file_checked"])
        self.assertEqual(inspect_culane(self.root, file_limit=None)["status"], "failed")

    def test_missing_gpu_does_not_claim_cuda_or_start_training(self):
        with patch(f"{MODULE}.shutil.which", return_value=None):
            result = collect_hardware()
        self.assertEqual(result["nvidia_smi"]["status"], "not_found")
        self.assertEqual(result["torch"]["status"], "not_run")

    def test_driver_detection_is_separate_from_torch_cuda(self):
        with patch(f"{MODULE}.shutil.which", return_value="nvidia-smi"), \
             patch(f"{MODULE}.subprocess.run", side_effect=[
                 subprocess.CompletedProcess([], 0, "GPU, 8192, 999\n", ""),
                 subprocess.CompletedProcess([], 0, '{"cuda_available":false}', ""),
             ]):
            result = collect_hardware(probe_torch=True)
        self.assertEqual(result["nvidia_smi"]["status"], "detected")
        self.assertFalse(result["torch"]["cuda_available"])

    def test_probe_timeout_and_malformed_output_are_reported(self):
        with patch(f"{MODULE}.shutil.which", return_value=None):
            for outcome in (subprocess.TimeoutExpired("python", 30),
                            subprocess.CompletedProcess([], 0, "not json", ""),
                            subprocess.CompletedProcess([], 0, '[]', ""),
                            subprocess.CompletedProcess([], 1, "", "No module named torch")):
                with self.subTest(outcome=outcome), \
                     patch(f"{MODULE}.subprocess.run", side_effect=[outcome]):
                    self.assertEqual(collect_hardware(probe_torch=True)["torch"]["status"], "failed")

    def test_cli_emits_one_json_document_and_nonzero_for_bad_data(self):
        output = StringIO()
        (self.root / "list/test.txt").unlink()
        with patch(f"{MODULE}.collect_hardware", return_value={}), redirect_stdout(output):
            code = main(["--data-root", str(self.root), "--check-all-files"])
        self.assertEqual(code, 1)
        report = json.loads(output.getvalue())
        self.assertEqual(report["training_status"], "not_started")

    def test_inventory_only_cli_never_claims_data_checked(self):
        output = StringIO()
        with patch(f"{MODULE}.collect_hardware", return_value={}), redirect_stdout(output):
            self.assertEqual(main([]), 0)
        self.assertEqual(json.loads(output.getvalue())["culane"]["status"], "not_run")


if __name__ == "__main__":
    unittest.main()
