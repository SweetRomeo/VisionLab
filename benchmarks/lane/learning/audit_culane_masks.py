from pathlib import Path
import random

import cv2
import numpy as np

from benchmarks.lane.dataset_adapters.culane import parse_culane_annotation

ROOT = Path("benchmarks/data/lane_dataset")
OUTPUT = Path("benchmarks/results/lane/learning_audit")
IMAGE_WIDTH = 1640
IMAGE_HEIGHT = 590


def build_mask(annotation_path: Path, width: int, height: int) -> np.ndarray:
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
                        False,
                        255,
                        8,
                    )
                segment = []

        if len(segment) >= 2:
            cv2.polylines(
                mask,
                [np.array(segment, dtype=np.int32)],
                False,
                255,
                8,
            )

    return mask


def collect_entries(list_path: Path) -> list[str]:
    return [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def first_usable_entries(entries: list[str], count: int) -> list[tuple[int, Path]]:
    usable = []

    for idx, entry in enumerate(entries):
        image_path = ROOT / entry.split()[0].lstrip("/\\")
        annotation_path = image_path.with_suffix(".lines.txt")

        if not annotation_path.is_file():
            continue

        lanes = parse_culane_annotation(annotation_path)
        valid_lanes = sum(
            sum(0 <= x < IMAGE_WIDTH and 0 <= y < IMAGE_HEIGHT for x, y in lane) >= 2
            for lane in lanes
        )

        if valid_lanes > 0:
            usable.append((idx, image_path))

        if len(usable) >= count:
            break

    return usable


def write_preview(tag: str, index: int, image_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Cannot read image: {image_path}")
        return

    height, width = image.shape[:2]
    mask = build_mask(image_path.with_suffix(".lines.txt"), width, height)

    overlay = image.copy()
    overlay[mask > 0] = (0, 0, 255)
    overlay = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)

    stem = f"{tag}_{index:03d}_{image_path.stem}"
    cv2.imwrite(str(OUTPUT / f"{stem}_mask.png"), mask)
    cv2.imwrite(str(OUTPUT / f"{stem}_overlay.jpg"), overlay)

    print(f"{tag} | idx={index} | mask_pixels={int(np.count_nonzero(mask))} | {image_path}")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    train_entries = collect_entries(ROOT / "list" / "train_gt.txt")
    night_entries = collect_entries(ROOT / "list" / "test_split" / "test8_night.txt")

    train_samples = first_usable_entries(train_entries, count=6)
    night_samples = first_usable_entries(night_entries, count=6)

    for index, image_path in train_samples:
        write_preview("train", index, image_path)

    for index, image_path in night_samples:
        write_preview("night", index, image_path)

    print("Outputs:", OUTPUT)


if __name__ == "__main__":
    main()