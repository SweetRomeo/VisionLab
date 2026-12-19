"""Shared field recording discovery and frame selection for offline comparisons."""

import json


def field_videos(inputs):
    """Directory inputs select complete pilot runs. Explicit videos allow direct replay."""
    videos = {}
    skipped = []
    for path in inputs:
        if path.is_file():
            videos.setdefault(path.resolve(), None)
            continue
        if not path.is_dir():
            raise FileNotFoundError(path)
        for summary in sorted(path.rglob("summary.json")):
            if not summary.parent.name.startswith("field_"):
                continue
            report = json.loads(summary.read_text(encoding="utf-8"))
            if report.get("status") != "complete" or report.get("stop_reason") != "duration_reached":
                skipped.append(str(summary))
                continue
            video = summary.parent / report["video"]
            if video.parent.resolve() != summary.parent.resolve() or not video.is_file():
                raise ValueError(f"Invalid field recording in {summary}")
            videos[video.resolve()] = report["decoded_video_frames"]
    if not videos:
        raise ValueError("No complete field recordings found")
    return videos, skipped


def sample_indices(count, samples):
    """Return zero-based midpoints without repeating frames on short clips."""
    if count <= 0:
        raise ValueError("Video has no reported frames")
    n = count if samples is None else min(samples, count)
    if n <= 0:
        raise ValueError("Choose a positive sample count")
    return [(2 * i + 1) * count // (2 * n) for i in range(n)]
