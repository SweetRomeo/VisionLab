from __future__ import annotations

import json
import platform
import shutil
import sys
from pathlib import Path


def read_system_file(path: Path) -> str | None:
    try:
        return path.read_text(
            encoding="utf-8"
        ).strip("\x00\r\n ")
    except (OSError, UnicodeError):
        return None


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


def run_cli() -> int:
    result = collect_environment()

    print(json.dumps(result, indent=2, ensure_ascii=False))

    print(
        "\nEnvironment information collected. "
        "AI HAT operation has not been validated.",
        file=sys.stderr,
    )

    return 0


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
