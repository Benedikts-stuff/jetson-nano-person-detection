import os
import tempfile
import unittest
from unittest import mock

import torch

from tests._helpers import ROOT  # noqa: F401
import export_onnx
from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic


class OnnxExportTest(unittest.TestCase):
    def test_uses_the_legacy_exporter_with_opset_11(self):
        cfg = [4, 4, 8, 8, 8, 8, 8, 8]
        with tempfile.TemporaryDirectory() as tmp:
            torch.save({'sd': TinyYoloV2FusedDynamic(num_classes=1, channels=cfg).state_dict(), 'cfg': cfg},
                       os.path.join(tmp, "pruned_checkpoint_40pct.pt"))
            with mock.patch("torch.onnx.export") as export:
                export_onnx.run_simple_onnx_export(tmp, os.path.join(tmp, "onnx"))
        self.assertEqual(export.call_count, 1)
        model = export.call_args.args[0]
        self.assertEqual(model.channels, cfg)
        self.assertTrue(export.call_args.args[2].endswith("pruned_checkpoint_40pct.onnx"))
        self.assertEqual(export.call_args.kwargs["opset_version"], 11)
        self.assertIs(export.call_args.kwargs.get("dynamo"), False)


if __name__ == "__main__":
    unittest.main()
