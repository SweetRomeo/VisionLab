"""Check Jetson replay prerequisites without opening cameras or changing power settings."""

import argparse
import importlib
import json
import shutil
import subprocess
from pathlib import Path

from benchmarks.experiments.ai_hat_preflight import (
    collect_environment,
    read_system_file,
)


def power_mode():
    tool = shutil.which("nvpmodel")
    if not tool:
        return None
    try:
        result = subprocess.run(
            [tool, "-q"], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def cuda_info(torch):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Check the installed PyTorch build and device."
        )
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    return {
        "name": props.name,
        "index": device,
        "compute_capability": [props.major, props.minor],
        "total_memory_bytes": props.total_memory,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "tegra_release": read_system_file(Path("/etc/nv_tegra_release")),
        "power_mode": power_mode(),
        "thermal_zone0": read_system_file(
            Path("/sys/class/thermal/thermal_zone0/type")
        ),
    }


def check(allow_host=False):
    env = collect_environment()
    errors = []
    result = {"environment": env, "errors": errors, "packages": {}}
    is_jetson = "jetson" in (env["device_model"] or "").lower()
    result["jetson"] = is_jetson
    if not is_jetson and not allow_host:
        errors.append(
            "Jetson model not detected. Use --allow-host only for desktop checks."
        )
    for name in ("numpy", "cv2", "psutil", "torch"):
        try:
            module = importlib.import_module(name)
            result["packages"][name] = str(module.__version__)
            if name == "torch":
                result["cuda"] = cuda_info(module)
                env["accelerator_detection"] = "CUDA"
                with module.inference_mode():
                    layer = module.nn.Conv2d(3, 1, 3).eval().cuda()
                    output = layer(module.ones((1, 3, 224, 640), device="cuda"))
                    module.cuda.synchronize()
                    if not module.isfinite(output).all().item():
                        raise RuntimeError("Non-finite CUDA convolution result")
                result["cuda_convolution"] = "passed"
        except (
            ImportError,
            AttributeError,
            RuntimeError,
            OSError,
            ValueError,
            AssertionError,
        ) as exc:
            errors.append(f"{name}: {exc}")
    result["status"] = "failed" if errors else "passed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-host", action="store_true")
    args = parser.parse_args()
    result = check(args.allow_host)
    print(json.dumps(result, indent=2))
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
