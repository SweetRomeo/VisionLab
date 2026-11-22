
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from benchmarks.lane.learning.culane_segmentation_dataset import (
    CulaneSegmentationDataset,
)
from benchmarks.lane.learning.tiny_unet import TinyUNet
from benchmarks.lane.learning.train_tiny_unet import combined_loss


class LearningLaneBaselineTests(unittest.TestCase):

    def test_dataset_image_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "culane"
            relative = Path("driver_23_30frame/demo/00000.jpg")
            image_path = root / relative
            image_path.parent.mkdir(parents=True)

            image = np.zeros((32, 64, 3), dtype=np.uint8)
            image[:, :, 1] = 150
            self.assertTrue(cv2.imwrite(str(image_path), image))

            image_path.with_suffix(".lines.txt").write_text(
                "12 30 26 4\n",
                encoding="utf-8",
            )

            list_file = Path(tmp) / "train_gt.txt"
            list_file.write_text(
                f"/{relative.as_posix()} 1 0\n",
                encoding="utf-8",
            )

            dataset = CulaneSegmentationDataset(
                root=root,
                list_file=list_file,
                image_size=(32, 64),
                line_thickness=3,
            )

            self.assertEqual(len(dataset), 1)

            image_tensor, mask_tensor = dataset[0]

            self.assertEqual(tuple(image_tensor.shape), (3, 32, 64))
            self.assertEqual(tuple(mask_tensor.shape), (1, 32, 64))
            self.assertEqual(image_tensor.dtype, torch.float32)
            self.assertEqual(mask_tensor.dtype, torch.float32)

            self.assertGreater(mask_tensor.sum().item(), 0)

            unique_values = torch.unique(mask_tensor).tolist()
            self.assertTrue(
                set(unique_values).issubset({0.0, 1.0})
            )

    def test_tiny_unet_output_shape(self):
        model = TinyUNet().eval()
        images = torch.randn(2, 3, 32, 64)

        with torch.inference_mode():
            logits = model(images)

        self.assertEqual(tuple(logits.shape), (2, 1, 32, 64))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_combined_loss_backward(self):
        logits = torch.zeros(
            (2, 1, 16, 16),
            requires_grad=True,
        )

        targets = torch.zeros_like(logits)
        targets[:, :, 4:12, 4:6] = 1.0

        loss = combined_loss(logits, targets)

        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(loss.item(), 0)

        loss.backward()

        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all().item())


if __name__ == "__main__":
    unittest.main()
