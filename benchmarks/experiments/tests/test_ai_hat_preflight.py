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

    
    def test_default_cli_does_not_query_hardware(self):
        with (
            patch(f"{MODULE}.identify_hailo") as identify,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            exit_code = ai_hat_preflight.run_cli()

        self.assertEqual(exit_code, 0)
        identify.assert_not_called()

    def test_cli_can_check_accelerator(self):
        output = StringIO()
        error = StringIO()

        fake_result = {
            "status": "detected",
            "architecture": "HAILO8",
            "board_name": "Hailo-8",
            "firmware_version": "4.23.0",
        }

        with (
            patch(
                f"{MODULE}.identify_hailo",
                return_value=fake_result,
            ),
            redirect_stdout(output),
            redirect_stderr(error),
        ):
            exit_code = ai_hat_preflight.run_cli(
                check_accelerator=True
            )

        parsed = json.loads(output.getvalue())

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            parsed["accelerator_detection"], fake_result
        )
        self.assertEqual(
            parsed["accelerator_detection"]["architecture"],
            "HAILO8",
        )

    
    def test_hailo_not_installed(self):
        with patch(
            f"{MODULE}.shutil.which",
            return_value=None,
        ):
            result = ai_hat_preflight.identify_hailo()

        self.assertEqual(result["status"], "unavailable")

    def test_hailo_identification_success(self):
        from subprocess import CompletedProcess

        output = """Executing on device: 0001:01:00.0
Identifying board
Firmware Version: 4.23.0 (release,app,extended context switch buffer)
Board Name: Hailo-8\x00\x00
Device Architecture: HAILO8
"""

        with (
            patch(
                f"{MODULE}.shutil.which",
                return_value="/usr/bin/hailortcli",
            ),
            patch(
                f"{MODULE}.subprocess.run",
                return_value=CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=output,
                    stderr="",
                ),
            ),
        ):
            result = ai_hat_preflight.identify_hailo()

        self.assertEqual(result["status"], "detected")
        self.assertEqual(result["architecture"], "HAILO8")
        self.assertEqual(result["board_name"], "Hailo-8")
        self.assertIn("4.23.0", result["firmware_version"])

    
    def test_hailo_identification_timeout(self):
        from subprocess import TimeoutExpired

        with (
            patch(
                f"{MODULE}.shutil.which",
                return_value="/usr/bin/hailortcli",
            ),
            patch(
                f"{MODULE}.subprocess.run",
                side_effect=TimeoutExpired(
                    cmd=["hailortcli", "fw-control", "identify"],
                    timeout=10,
                ),
            ),
        ):
            result = ai_hat_preflight.identify_hailo()

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["reason"], "command_timeout")

    def test_hailo_identification_command_failure(self):
        from subprocess import CompletedProcess

        with (
            patch(
                f"{MODULE}.shutil.which",
                return_value="/usr/bin/hailortcli",
            ),
            patch(
                f"{MODULE}.subprocess.run",
                return_value=CompletedProcess(
                    args=[],
                    returncode=1,
                    stdout="",
                    stderr="Device not found",
                ),
            ),
        ):
            result = ai_hat_preflight.identify_hailo()

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["reason"], "Device not found")

    def test_hailo_identification_missing_architecture(self):
        from subprocess import CompletedProcess

        with (
            patch(
                f"{MODULE}.shutil.which",
                return_value="/usr/bin/hailortcli",
            ),
            patch(
                f"{MODULE}.subprocess.run",
                return_value=CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout="Firmware Version: 4.23.0\n",
                    stderr="",
                ),
            ),
        ):
            result = ai_hat_preflight.identify_hailo()

        self.assertEqual(result["status"], "error")
        self.assertEqual(
            result["reason"],
            "missing_device_architecture",
        )

    def test_hailo_identification_unexpected_device(self):
        from subprocess import CompletedProcess

        with (
            patch(
                f"{MODULE}.shutil.which",
                return_value="/usr/bin/hailortcli",
            ),
            patch(
                f"{MODULE}.subprocess.run",
                return_value=CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=(
                        "Board Name: Other Device\n"
                        "Device Architecture: OTHER\n"
                    ),
                    stderr="",
                ),
            ),
        ):
            result = ai_hat_preflight.identify_hailo()

        self.assertEqual(
            result["status"],
            "unexpected_device",
        )

    
    def test_cli_returns_error_when_accelerator_unavailable(self):
        output = StringIO()
        error = StringIO()

        with (
            patch(
                f"{MODULE}.identify_hailo",
                return_value={
                    "status": "unavailable",
                    "reason": "hailortcli not installed",
                },
            ),
            redirect_stdout(output),
            redirect_stderr(error),
        ):
            exit_code = ai_hat_preflight.run_cli(
                check_accelerator=True
            )

        parsed = json.loads(output.getvalue())

        self.assertEqual(exit_code, 1)
        self.assertEqual(
            parsed["accelerator_detection"]["status"],
            "unavailable",
        )
        self.assertIn("validation failed", error.getvalue())

    def test_cli_returns_error_for_unexpected_device(self):
        with (
            patch(
                f"{MODULE}.identify_hailo",
                return_value={
                    "status": "unexpected_device",
                    "architecture": "OTHER",
                },
            ),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            exit_code = ai_hat_preflight.run_cli(
                check_accelerator=True
            )

        self.assertEqual(exit_code, 1)



if __name__ == "__main__":
    unittest.main()
