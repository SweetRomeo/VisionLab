from __future__ import annotations

import json
import platform
import shutil
import sys
import subprocess
import argparse
from pathlib import Path


def read_system_file(path: Path) -> str | None:
    try:
        return path.read_text(
            encoding="utf-8"
        ).strip("\x00\r\n ")
    except (OSError, UnicodeError):
        return None


def identify_hailo(timeout_seconds: int = 10) -> dict[str, str]:
    cli_path = shutil.which("hailortcli")

    if cli_path is None:
        return {
            "status": "unavailable",
            "reason": "hailortcli not installed",
        }

    try:
        completed = subprocess.run(
            [cli_path, "fw-control", "identify"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "reason": "command_timeout",
        }
    except OSError as exc:
        return {
            "status": "error",
            "reason": str(exc),
        }

    if completed.returncode != 0:
        return {
            "status": "error",
            "reason": completed.stderr.strip() or "command_failed",
        }

    fields = {}

    for line in completed.stdout.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip("\x00\r\n \t")

    architecture = fields.get("Device Architecture")

    if not architecture:
        return {
            "status": "error",
            "reason": "missing_device_architecture",
        }

    return {
        "status": (
            "detected" if architecture == "HAILO8"
            else "unexpected_device"
        ),
        "board_name": fields.get("Board Name", ""),
        "architecture": architecture,
        "firmware_version": fields.get("Firmware Version", ""),
    }

def collect_environment() -> dict[str, object]:
    device_model = read_system_file(
        Path("/proc/device-tree/model")
    )

    os_release = read_system_file(
        Path("/etc/os-release")
    )

    hailortcli = shutil.which("hailortcli")

    return {
        "system": platform.system(),
        "os_release": os_release,
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "device_model": device_model,
        "hailortcli_path": hailortcli,
        "accelerator_detection": "not_run",
        "sample_inference": "not_run",
        "camera_validation": "not_run",
    }




def run_cli(check_accelerator: bool = False) -> int:
    result = collect_environment()
    exit_code = 0

    if check_accelerator:
        detection = identify_hailo()
        result["accelerator_detection"] = detection

        if detection.get("status") != "detected":
            exit_code = 1

    print(json.dumps(result, indent=2, ensure_ascii=False))

    if not check_accelerator:
        message = (
            "Environment information collected. "
            "AI HAT operation has not been validated."
        )
    elif exit_code == 0:
        message = "Hailo accelerator detected successfully."
    else:
        message = "Hailo accelerator validation failed."

    print(message, file=sys.stderr)

    return exit_code


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VisionLab AI HAT environment validation"
    )

    parser.add_argument(
        "--check-accelerator",
        action="store_true",
        help="Query Hailo accelerator and firmware information",
    )

    args = parser.parse_args()

    raise SystemExit(
        run_cli(check_accelerator=args.check_accelerator)
    )



if __name__ == "__main__":
    main()
