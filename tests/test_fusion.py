import unittest

import torch

from tests._helpers import ROOT  # noqa: F401  (puts the repo on sys.path)
from Networks.tinyyolov2_default import TinyYoloV2
from Networks.tinyyolov2_fused_weights import TinyYoloV2Fused
from Training.fusing_weights import fuse_weights


class BatchNormFusionTest(unittest.TestCase):
    def test_fused_model_matches_model_with_batchnorm(self):
        torch.manual_seed(1)
        base = TinyYoloV2(num_classes=20)
        with torch.no_grad():
            for i in range(1, 9):
                bn = getattr(base, f"bn{i}")
                bn.running_mean.normal_(0, 0.1)
                bn.running_var.uniform_(0.5, 1.5)
                bn.weight.uniform_(0.5, 1.5)
                bn.bias.normal_(0, 0.1)
        base.eval()

        fused = TinyYoloV2Fused(num_classes=20)
        fused.load_state_dict({k: v.detach() for k, v in fuse_weights(base).items()})
        fused.eval()

        x = torch.randn(2, 3, 160, 160, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            ref, out = base(x.clone(), yolo=False), fused(x.clone(), yolo=False)
        self.assertEqual(out.shape, (2, 125, 5, 5))
        self.assertLess(float((ref - out).abs().max() / ref.abs().max()), 1e-5)

    def test_fused_state_dict_has_no_batchnorm_keys(self):
        sd = fuse_weights(TinyYoloV2(num_classes=20))
        self.assertFalse(any(k.startswith("bn") for k in sd))
        self.assertEqual(set(sd), set(TinyYoloV2Fused(num_classes=20).state_dict()))


if __name__ == "__main__":
    unittest.main()
