"""One-to-one mask IoU for validation and three-row point coverage for field testing."""

import cv2
import numpy as np


def match_masks(rows, gt):
    masks = [a for k, c, a in rows if k == 0]
    iou = np.array(
        [[np.count_nonzero(m & t) / np.count_nonzero(m | t) for t in gt] for m in masks]
        + [[0.0, 0.0], [0.0, 0.0]]
    )
    best = max(
        (iou[i, 0] + iou[j, 1], min(iou[i, 0], iou[j, 1]))
        for i in range(len(iou))
        for j in range(len(iou))
        if i != j
    )
    return len(masks), best[0] / 2, int(best[1] >= 0.5)


def measure(tag, g, f, det):
    black = [
        (c, cv2.resize(m[12:372], (640, 224), interpolation=cv2.INTER_NEAREST))
        for k, c, m in det
        if k == 0
    ]
    black = sorted(black, key=lambda a: -a[0])
    if len(f["points"]) != 6 or any(
        v is not None and (type(v) != int or v >= 640 or v < -1) for v in f["points"]
    ):
        raise ValueError("Expected six integer x coordinates, -1 or null")
    ok = all(v is not None and v >= 0 for v in f["points"])
    record = {
        "model": tag,
        "group": g,
        "video": f["video"],
        "frame": f["n"],
        "pose": f.get("position", ""),
        "night": f["night"],
        "headlights": f["head"],
        "level": f["lv"],
        "visible": int(ok),
        "classes": "|".join(str(k) for k, c, m in det),
        "black_masks": len(black),
        "both_all_rows": None,
        "center_mae": None,
        "rows_available": 0,
        "point_error_95": None,
        "point_error_140": None,
        "point_error_185": None,
    }
    if not ok:
        return record
    record["both_all_rows"] = 0
    if len(black) < 2:
        return record
    masks = sorted([m for _, m in black[:2]], key=lambda a: np.nonzero(a)[1].mean())
    errors = []
    hits = []
    for y, l, r in zip([95, 140, 185], f["points"][::2], f["points"][1::2]):
        a, b = masks
        hits.append(int(a[y, l] and b[y, r]))
        if a[y].any() and b[y].any():
            x = (np.flatnonzero(a[y]).mean() + np.flatnonzero(b[y]).mean()) / 2
            err = float(abs(x - (l + r) / 2))
            record["point_error_" + str(y)] = err
            errors.append(err)
    record["rows_available"] = len(errors)
    record["both_all_rows"] = int(all(hits))
    if len(errors) == 3:
        record["center_mae"] = float(np.mean(errors))
    return record


def summary(rows):
    valid = [r for r in rows if r["visible"]]
    invalid = [r for r in rows if not r["visible"]]
    errors = [r["center_mae"] for r in valid if r["center_mae"] is not None]
    return {
        "valid": len(valid),
        "two_plus": sum(r["black_masks"] >= 2 for r in valid),
        "exact_two": sum(r["black_masks"] == 2 for r in valid),
        "hits": sum(r["both_all_rows"] for r in valid),
        "strict_hits": sum(r["black_masks"] == 2 and r["both_all_rows"] for r in valid),
        "extra": sum(r["black_masks"] > 2 for r in valid),
        "measured": len(errors),
        "mae": round(float(np.mean(errors)), 3) if errors else None,
        "p95_frame_mae": round(float(np.percentile(errors, 95)), 3) if errors else None,
        "uncertain": len(invalid),
        "uncertain_pairs": sum(r["black_masks"] >= 2 for r in invalid),
    }
