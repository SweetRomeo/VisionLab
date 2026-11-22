
import hashlib
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from benchmarks.lane.dataset_adapters.culane import (
    parse_culane_annotation,
)

VALIDATION_SEED = 43
VALIDATION_SAMPLES = 256


def validation_sample(dataset, sample_count=VALIDATION_SAMPLES):
    """Select the shared ordered validation subset and fingerprint its image paths."""
    if not 1 <= sample_count <= len(dataset):
        raise ValueError(f"Sample count must be between 1 and {len(dataset)}.")
    indices = random.Random(VALIDATION_SEED).sample(range(len(dataset)), sample_count)
    paths = [dataset.samples[i][0].relative_to(dataset.root).as_posix() for i in indices]
    manifest = "\n".join(paths) + "\n"
    return indices, hashlib.sha256(manifest.encode("utf-8")).hexdigest()


class CulaneSegmentationDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        list_file: str | Path,
        image_size: tuple[int, int] = (224, 640),
        line_thickness: int = 8,
    ):
        self.root = Path(root)
        self.image_size = image_size  # height, width
        self.line_thickness = line_thickness

        if min(image_size) <= 0:
            raise ValueError("Invalid image size")

        if line_thickness <= 0:
            raise ValueError("Invalid line thickness")

        rows = Path(list_file).read_text(
            encoding="utf-8"
        ).splitlines()

        self.samples = []

        for row in rows:
            if not row.strip():
                continue

            relative_path = row.split()[0].lstrip("/\\")
            image_path = self.root / relative_path

            annotation_path = image_path.with_suffix(
                ".lines.txt"
            )

            self.samples.append(
                (image_path, annotation_path)
            )

    def __len__(self):
        return len(self.samples)

    def build_mask(self, annotation_path, width, height):
        mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )

        lanes = parse_culane_annotation(annotation_path)

        for lane in lanes:
            segment = []

            def draw_segment():
                if len(segment) >= 2:
                    cv2.polylines(
                        mask,
                        [np.asarray(segment, dtype=np.int32)],
                        isClosed=False,
                        color=255,
                        thickness=self.line_thickness,
                    )

            for x, y in lane:
                if 0 <= x < width and 0 <= y < height:
                    segment.append(
                        (round(x), round(y))
                    )
                else:
                    # Do not connect across invalid points.
                    draw_segment()
                    segment = []

            draw_segment()

        return mask

    def __getitem__(self, index):
        image_path, annotation_path = self.samples[index]

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Cannot read image: {image_path}"
            )

        height, width = image.shape[:2]

        mask = self.build_mask(
            annotation_path,
            width,
            height,
        )

        target_height, target_width = self.image_size

        image = cv2.resize(
            image,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )

        mask = cv2.resize(
            mask,
            (target_width, target_height),
            interpolation=cv2.INTER_NEAREST,
        )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        image = image.astype(np.float32) / 255.0
        mask = (mask > 0).astype(np.float32)

        image_tensor = torch.from_numpy(
            image.transpose(2, 0, 1).copy()
        )

        mask_tensor = torch.from_numpy(
            mask[None, :, :].copy()
        )

        return image_tensor, mask_tensor
