"""Collect training prerequisites without installing packages or starting training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path, PurePosixPath


def collect_hardware(*, probe_torch: bool = False) -> dict:
    report = {
        "system": platform.system(),
        "python_version": platform.python_version(),
        "nvidia_smi": {"status": "not_found"},
        "torch": {"status": "not_run"},
    }
    executable = shutil.which("nvidia-smi")
    if executable:
        try:
            result = subprocess.run(
                [executable, "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=15, check=False,
            )
            rows = list(csv.reader(io.StringIO(result.stdout)))
            if result.returncode != 0 or not rows or any(len(row) != 3 for row in rows):
                report["nvidia_smi"] = {"status": "failed", "detail": result.stderr.strip()}
            else:
                report["nvidia_smi"] = {
                    "status": "detected",
                    "gpus": [dict(zip(("name", "memory_mib", "driver_version"),
                                      (value.strip() for value in row))) for row in rows],
                }
        except (OSError, subprocess.TimeoutExpired) as error:
            report["nvidia_smi"] = {"status": "failed", "detail": str(error)}

    if probe_torch:
        code = (
            "import json, torch; "
            "available = torch.cuda.is_available(); "
            "print(json.dumps({'version': torch.__version__, "
            "'compiled_cuda': torch.version.cuda, 'cuda_available': available, "
            "'devices': [torch.cuda.get_device_name(i) "
            "for i in range(torch.cuda.device_count())] if available else []}))"
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", code], capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=30, check=False,
            )
            if result.returncode:
                report["torch"] = {"status": "failed", "detail": result.stderr.strip()}
            else:
                value = json.loads(result.stdout)
                if not isinstance(value, dict) or type(value.get("cuda_available")) is not bool:
                    raise ValueError("Unexpected PyTorch probe response")
                report["torch"] = {**value, "status": "probed"}
        except (OSError, subprocess.TimeoutExpired, ValueError) as error:
            report["torch"] = {"status": "failed", "detail": str(error)}
    return report


def dataset_path(root: Path, token: str) -> tuple[str, Path]:
    """CULane's single leading slash denotes a dataset-relative path."""
    if token.startswith("//") or "\\" in token or ":" in token:
        raise ValueError("Expected a CULane relative path")
    relative = PurePosixPath(token.removeprefix("/"))
    if not relative.parts or ".." in relative.parts:
        raise ValueError("Invalid dataset path")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Dataset path escapes the data root")
    return relative.as_posix(), resolved


def inspect_culane(root: Path, *, file_limit: int | None = 20) -> dict:
    """Audit list membership and file presence; do not decode images or train."""
    if file_limit is not None and file_limit <= 0:
        raise ValueError("file_limit must be positive or None")
    root = root.resolve()
    issues = []
    reports = {}
    memberships = {}
    sequences = {}
    specifications = {
        "train": "list/train_gt.txt",
        "validation": "list/val.txt" if (root / "list/val.txt").is_file() else "list/val_gt.txt",
        "test": "list/test.txt",
    }
    for split, relative_list in specifications.items():
        path = root / relative_list
        members = set()
        groups = set()
        memberships[split] = members
        sequences[split] = groups
        info = {"list": relative_list, "rows": 0, "files_checked_for_rows": 0,
                "problem_count": 0, "problem_examples": []}
        reports[split] = info

        def problem(message):
            info["problem_count"] += 1
            if len(info["problem_examples"]) < 10:
                info["problem_examples"].append(message)

        try:
            content = path.read_bytes()
            lines = content.decode("utf-8-sig").splitlines()
        except (OSError, UnicodeError) as error:
            problem(str(error))
            continue
        info["list_sha256"] = hashlib.sha256(content).hexdigest()
        for number, line in enumerate(lines, start=1):
            tokens = line.split()
            if not tokens:
                continue
            info["rows"] += 1
            if len(tokens) not in (1, 6) or (split == "train" and len(tokens) != 6):
                problem(f"Line {number}: expected image/mask/four flags for train, or an image for evaluation")
                continue
            try:
                name, image = dataset_path(root, tokens[0])
                mask = None
                if len(tokens) == 6:
                    _, mask = dataset_path(root, tokens[1])
                    if any(flag not in ("0", "1") for flag in tokens[2:]):
                        raise ValueError("Lane-existence flags must be 0 or 1")
                if name in members:
                    problem(f"Line {number}: duplicate image {name}")
                members.add(name)
                groups.add(PurePosixPath(name).parent.as_posix())
                if file_limit is None or info["files_checked_for_rows"] < file_limit:
                    info["files_checked_for_rows"] += 1
                    required = [image, image.with_suffix(".lines.txt")]
                    if mask is not None:
                        required.append(mask)
                    for required_path in required:
                        if not required_path.is_file():
                            problem(f"Line {number}: missing file {required_path.relative_to(root)}")
            except (OSError, ValueError) as error:
                problem(f"Line {number}: {error}")
        info["unique_images"] = len(members)
        info["sequence_count"] = len(groups)
        info["all_rows_file_checked"] = info["files_checked_for_rows"] == info["rows"]
        if not info["rows"]:
            problem("Split is empty")

    overlaps = {}
    sequence_overlaps = {}
    for first, second in combinations(specifications, 2):
        key = f"{first}:{second}"
        shared = memberships[first] & memberships[second]
        overlaps[key] = {"count": len(shared), "examples": sorted(shared)[:10]}
        sequence_overlaps[key] = len(sequences[first] & sequences[second])
        if shared:
            issues.append(f"Images shared between {first} and {second}: {len(shared)}")
    for split, info in reports.items():
        if info["problem_count"]:
            issues.append(f"{split}: {info['problem_count']} list/file problems")
    return {
        "root": str(root), "status": "failed" if issues else "passed_checked_items",
        "file_check_limit_per_split": file_limit, "splits": reports,
        "image_overlaps": overlaps, "sequence_overlap_counts": sequence_overlaps,
        "issues": issues,
        "not_checked": ["image decoding", "annotation coordinate correctness",
                        "duplicate image content", "temporal proximity of frames",
                        "training cache validity", "training sufficiency"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--probe-torch", action="store_true")
    parser.add_argument("--check-all-files", action="store_true")
    args = parser.parse_args(argv)
    data = {"status": "not_run"}
    if args.data_root is not None:
        data = inspect_culane(args.data_root, file_limit=None if args.check_all_files else 20)
    report = {
        "schema_version": 1,
        "training_status": "not_started",
        "hardware": collect_hardware(probe_torch=args.probe_torch),
        "culane": data,
        "note": "Inventory only. Model setup, a forward/backward smoke run and Hailo deployment remain unvalidated.",
    }
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 1 if data["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
