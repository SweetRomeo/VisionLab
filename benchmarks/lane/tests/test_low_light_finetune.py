import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from benchmarks.lane.learning.low_light_finetune import DarkenedTrainingSubset, evaluate


class LowLightFinetuneTests(unittest.TestCase):
    def test_darkening_is_repeatable_and_preserves_targets(self):
        data = TensorDataset(torch.ones(8, 3, 4, 4), torch.rand(8, 1, 4, 4))
        augmented = DarkenedTrainingSubset(data)
        self.assertEqual(augmented.gains, DarkenedTrainingSubset(data).gains)
        self.assertEqual(augmented.gains.count(1.0), 4)
        for index, gain in enumerate(augmented.gains):
            image, mask = augmented[index]
            self.assertTrue(gain == 1.0 or 0.35 <= gain <= 0.75)
            self.assertTrue(torch.equal(image, data[index][0] * gain))
            self.assertTrue(torch.equal(mask, data[index][1]))

    def test_validation_uses_same_masks_and_threshold(self):
        images = torch.tensor([[2., 0.], [0., 2.]]).reshape(2, 1, 1, 2)
        masks = (images > 0).float()
        scores = evaluate(torch.nn.Identity(), DataLoader(TensorDataset(images, masks)), "cpu")
        self.assertEqual(scores["original"]["dice"], 1.0)
        self.assertEqual(scores["darkened"]["dice"], 0.0)
        self.assertEqual(scores["original"]["target_positive"], 2)
        self.assertEqual(scores["darkened"]["target_positive"], 2)
