import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from benchmarks.experiments import ai_hat_preflight


MODULE = "benchmarks.experiments.ai_hat_preflight"


class AiHatPreflightTests(unittest.TestCase):
    def test_missing_system_file_returns_none(self):
        with patch.object(
            Path,
            "read_text",
            side_effect=FileNotFoundError,
        ):
            self.assertIsNone(
                ai_hat_preflight.read_system_file(Path("missing"))
            )

    def test_device_model_trailing_null_is_removed(self):
        with patch.object(
            Path,
            "read_text",
            return_value="Raspberry Pi 5 Model B Rev 1.0\x00\n",
        ):
            self.assertEqual(
                ai_hat_preflight.read_system_file(Path("model")),
                "Raspberry Pi 5 Model B Rev 1.0",
            )

    def test_environment_collection_does_not_claim_validation(self):
        with (
            patch(f"{MODULE}.read_system_file", return_value=None),
            patch(f"{MODULE}.shutil.which", return_value=None),
        ):
            result = ai_hat_preflight.collect_environment()

        self.assertIsNone(result["hailortcli_path"])
        self.assertEqual(result["accelerator_detection"], "not_run")
        self.assertEqual(result["sample_inference"], "not_run")
        self.assertEqual(result["camera_validation"], "not_run")

    def test_cli_discovery_records_path_without_claiming_detection(self):
        with (
            patch(f"{MODULE}.read_system_file", return_value=None),
            patch(
                f"{MODULE}.shutil.which",
                return_value="/usr/bin/hailortcli",
            ),
        ):
            result = ai_hat_preflight.collect_environment()

        self.assertEqual(
            result["hailortcli_path"],
            "/usr/bin/hailortcli",
        )
        self.assertEqual(result["accelerator_detection"], "not_run")

    def test_cli_keeps_stdout_parseable_as_json(self):
        expected = {
            "device_model": "Raspberry Pi 5",
            "accelerator_detection": "not_run",
        }
        output = StringIO()
        error = StringIO()

        with (
            patch(f"{MODULE}.collect_environment", return_value=expected),
            redirect_stdout(output),
            redirect_stderr(error),
        ):
            exit_code = ai_hat_preflight.run_cli()

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        self.assertIn(
            "AI HAT operation has not been validated.",
            error.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
