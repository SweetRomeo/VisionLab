
from pathlib import Path

import cv2
import numpy as np

from benchmarks.lane.dataset_adapters.culane import (
    parse_culane_annotation,
)

ROOT = Path("benchmarks/data/lane_dataset")
OUTPUT = Path("benchmarks/results/lane/learning_night_preview")


def main():
    entries = (ROOT / "list/test_split/test8_night.txt").read_text(
        encoding="utf-8"
    ).splitlines()

    image_path = ROOT / entries[23].split()[0].lstrip("/\\")
    annotation_path = image_path.with_suffix(".lines.txt")

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)

    for lane in parse_culane_annotation(annotation_path):
        segment = []

        for x, y in lane:
            if 0 <= x < width and 0 <= y < height:
                segment.append((round(x), round(y)))
            else:
                if len(segment) >= 2:
                    cv2.polylines(
                        mask,
                        [np.array(segment, dtype=np.int32)],
                        False, 255, 8,
                    )
                segment = []

        if len(segment) >= 2:
            cv2.polylines(
                mask,
                [np.array(segment, dtype=np.int32)],
                False, 255, 8,
            )

    overlay = image.copy()
    overlay[mask > 0] = (0, 0, 255)
    overlay = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(OUTPUT / "mask.png"), mask)
    cv2.imwrite(str(OUTPUT / "overlay.jpg"), overlay)

    print("Image:", image_path)
    print("Resolution:", width, "x", height)
    print("Mask pixels:", np.count_nonzero(mask))
    print("Outputs:", OUTPUT)


if __name__ == "__main__":
    main()
