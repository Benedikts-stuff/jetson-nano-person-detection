import unittest

import numpy as np
import torch

from tests._helpers import ROOT  # noqa: F401
import live_demo

MEAN = (0.485, 0.456, 0.406)  # A.Normalize in Training/data_augmentation.py
STD = (0.229, 0.224, 0.225)


class PreprocessTest(unittest.TestCase):
    def test_matches_the_normalisation_used_for_training(self):
        frame = np.random.default_rng(0).integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
        x = live_demo.preprocess(frame, "cpu")
        self.assertEqual(x.shape, (1, 3, 32, 48))
        self.assertEqual(x.dtype, torch.float32)
        for c in range(3):
            expected = (frame[:, :, c].astype(np.float32) / 255.0 - MEAN[c]) / STD[c]
            np.testing.assert_allclose(x[0, c].numpy(), expected, rtol=1e-5, atol=1e-5)


class LoadModelTest(unittest.TestCase):
    def test_loads_pruned_and_full_width_checkpoints(self):
        import os
        import tempfile
        from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic
        cfg = [4, 4, 8, 8, 8, 8, 8, 8]
        with tempfile.TemporaryDirectory() as tmp:
            pruned, full = os.path.join(tmp, "pruned.pt"), os.path.join(tmp, "full.pt")
            torch.save({'sd': TinyYoloV2FusedDynamic(1, cfg).state_dict(), 'cfg': cfg}, pruned)
            torch.save(TinyYoloV2FusedDynamic(1).state_dict(), full)
            self.assertEqual(live_demo.load_model(pruned, "cpu").channels, cfg)
            self.assertEqual(live_demo.load_model(full, "cpu").channels, [16, 32, 64, 128, 256, 512, 1024, 1024])


if __name__ == "__main__":
    unittest.main()
