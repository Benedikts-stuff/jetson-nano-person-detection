import unittest

import torch

from tests._helpers import use_available_quantized_engine
from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic
from Training.quantization import calibrate_model, tensor_scale_asym, transfer_to_quantized_model


class TensorScaleTest(unittest.TestCase):
    def test_asymmetric_scale_and_zero_point(self):
        self.assertEqual(tensor_scale_asym(torch.tensor([-2.0, 1.0])), (3.0 / 255, 170))
        self.assertEqual(tensor_scale_asym(torch.tensor([0.5, 0.5])), (1.0, 0))
        scale, zp = tensor_scale_asym(torch.tensor([0.1, 4.0]))
        self.assertAlmostEqual(scale, 3.9 / 255, places=7)
        self.assertEqual(zp, 0)  # clamped to the quint8 range


class Int8ConversionTest(unittest.TestCase):
    def test_int8_model_tracks_the_float_model(self):
        use_available_quantized_engine()
        torch.manual_seed(0)
        cfg = [8, 16, 16, 32, 32, 64, 64, 64]
        model = TinyYoloV2FusedDynamic(num_classes=1, channels=cfg).eval()
        g = torch.Generator().manual_seed(1)
        batches = [(torch.rand(1, 3, 160, 160, generator=g), torch.zeros(1, 10, 6)) for _ in range(6)]

        calib = calibrate_model(model, batches, "cpu", num_batches=6)
        self.assertIn("input_scale", calib)
        self.assertIn("conv9_raw_scale", calib)
        self.assertNotIn("conv9_relu_scale", calib)

        qmodel = transfer_to_quantized_model(model, calib).eval()
        x = batches[0][0]
        with torch.no_grad():
            ref, out = model(x, yolo=False), qmodel(x, yolo=False)
            boxes = qmodel(x, yolo=True)
        self.assertEqual(out.shape, ref.shape)
        self.assertEqual(boxes.shape, (1, 5, 5, 5, 6))
        self.assertTrue(torch.isfinite(out).all())
        corr = torch.corrcoef(torch.stack([ref.flatten(), out.flatten()]))[0, 1]
        self.assertGreater(float(corr), 0.95)


if __name__ == "__main__":
    unittest.main()
