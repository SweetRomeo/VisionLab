"""Check a local copy of the VisionLab capture tree. Never modify or discard runs."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import cv2

POSES = ["merkez"] + [
    f"{s}_{i:02d}{unit}"
    for unit, angles in [("derece", (3, 1, 2, 5)), ("cm", (5, 10))]
    for i in angles
    for s in ("sag", "sol")
]


def plan():
    for day in "ABC":
        poses = POSES[::-1] if day == "B" else POSES
        for block in ("gunduz", "gece"):
            for level in (
                [0]
                if block == "gunduz"
                else {"A": [10, 5, 3], "B": [3, 5, 10], "C": [5, 10, 3]}[day]
            ):
                for pose in poses:
                    for state in (
                        ["acik", "kapali"] if day == "B" else ["kapali", "acik"]
                    ):
                        yield f"{day}/{block}/seviye_{level:02d}/far_{state}/{pose}"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check(run, seconds=6, reserved=()):
    require(run.name.startswith("field_"), "invalid run directory")
    data = json.loads((run / "summary.json").read_text(encoding="utf-8-sig"))
    require(
        data.get("status") == "complete"
        and data.get("stop_reason") == "duration_reached",
        "incomplete",
    )
    stamp = datetime.fromisoformat(data["started_utc"])
    require(stamp.tzinfo is not None, "missing UTC offset")
    date = stamp.astimezone(UTC).strftime("%Y%m%d")
    require(
        date == run.name.split("_")[1] and date not in reserved,
        "invalid or reserved date",
    )
    require(data["video"] == run.name + ".avi", "filename mismatch")
    video = run / data["video"]
    require(video.stat().st_size == data["video_bytes"], "truncated or changed video")
    require("imx296" in data["camera_model"].lower(), "unexpected camera")
    require(
        data["seconds_requested"] == seconds and data["requested_fps"] == 30,
        "duration or fps setting",
    )
    n = data["decoded_video_frames"]
    require(n > 0 and n == data["captured_frames"], "captured/decoded mismatch")
    with (run / "capture.csv").open(encoding="utf-8-sig", newline="") as f:
        cap = list(csv.DictReader(f))
    with (run / "lanes.csv").open(encoding="utf-8-sig", newline="") as f:
        lanes = list(csv.DictReader(f))
    require(
        len(cap) == n and all(int(r["frame"]) == i + 1 for i, r in enumerate(cap)),
        "capture index",
    )
    require(
        0 < len(lanes) == data["processed_frames"]
        and Counter(r["status"] for r in lanes) == data["statuses"],
        "lane metadata",
    )
    ids = [int(r["frame"]) for r in lanes]
    require(1 <= ids[0] <= ids[-1] <= n and ids == sorted(set(ids)), "lane frame index")
    warnings = []
    if abs(n - 30 * seconds) > max(3, seconds * 1.5):
        warnings.append("check frame rate")
    if any(
        not r.get(k)
        for r in cap
        for k in (
            "exposure_time_us",
            "analogue_gain",
            "digital_gain",
            "sensor_timestamp_ns",
        )
    ):
        warnings.append("missing camera metadata")
    reader = cv2.VideoCapture(str(video))
    count = 0
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            require(frame.shape[:2] == (720, 1280), "frame dimensions")
            if count == n // 2:
                midpoint = hashlib.sha256(frame.tobytes()).hexdigest()
            count += 1
    finally:
        reader.release()
    require(count == n, "decode count")
    return {
        "date": date,
        "frames": n,
        "exposure_us": cap[n // 2].get("exposure_time_us"),
        "gain": cap[n // 2].get("analogue_gain"),
        "sha": hashlib.sha256(video.read_bytes()).hexdigest(),
        "pixels": midpoint,
        "warnings": warnings,
    }


def audit(root, seconds=6, reserved=()):
    expected = list(plan())
    found = defaultdict(list)
    by_hash = defaultdict(list)
    day_dates = defaultdict(set)
    dated = defaultdict(set)
    records = []
    dirs = {p.parent for p in root.rglob("summary.json")} | {
        p for p in root.rglob("field_*") if p.is_dir()
    }
    for run in sorted(dirs):
        slot = run.parent.relative_to(root).as_posix() if run != root else "."
        r = {"slot": slot, "run": run.name, "warnings": []}
        records.append(r)
        try:
            require(slot in expected, "unplanned path")
            r.update(check(run, seconds, reserved))
        except (
            OSError,
            ValueError,
            IndexError,
            KeyError,
            TypeError,
            AttributeError,
            csv.Error,
            cv2.error,
        ) as e:
            r["error"] = str(e)
            continue
        found[slot].append(r)
        by_hash[r["pixels"]].append(r)
        day_dates[slot[0]].add(r["date"])
        dated[r["date"]].add(slot[0])
    for slot, rows in found.items():
        for r in rows:
            if len(rows) > 1:
                r["warnings"].append("multiple runs for slot")
            if len(by_hash[r["pixels"]]) > 1:
                r["warnings"].append("identical midpoint")
            if len(day_dates[slot[0]]) != 1 or len(dated[r["date"]]) != 1:
                r["warnings"].append("session date conflict")
    return {
        "planned": len(expected),
        "passed_slots": len(found),
        "missing": [s for s in expected if s not in found],
        "errors": sum("error" in r for r in records),
        "warnings": sum(bool(r["warnings"]) for r in records),
        "records": records,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root", type=Path, default=Path("benchmarks/results/lane/field/tape_v1")
    )
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument(
        "--reserved",
        nargs="*",
        default=["20261214", "20261219"],
        help="Excluded evaluation days in UTC",
    )
    options = ap.parse_args()
    if not options.root.is_dir():
        ap.error("capture tree missing")
    result = audit(options.root, reserved=options.reserved)
    with options.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print({k: result[k] for k in ("planned", "passed_slots", "errors", "warnings")})
    print("Missing slots:", len(result["missing"]), "Report:", options.report)
    if result["errors"] or result["warnings"] or not result["passed_slots"]:
        raise SystemExit(1)
