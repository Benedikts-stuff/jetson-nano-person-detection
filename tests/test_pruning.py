"""The pruning schedule only depends on the layer widths, so it can be checked
against the logged run without the trained weights."""
import json
import unittest

import pandas as pd
import torch

from tests._helpers import logs_path
from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic
from Training.pruning import densify_yolo_state_dict, l1_structured_pruning_yolo

FULL = [16, 32, 64, 128, 256, 512, 1024, 1024]


def macs(cfg, num_classes=1):
    """Multiply-accumulates at 320x320 in the torchinfo convention (bias add counted)."""
    chans = [3] + list(cfg)
    sizes = [320, 160, 80, 40, 20, 10, 10, 10]
    total = sum(sizes[i] ** 2 * chans[i + 1] * (chans[i] * 9 + 1) for i in range(8))
    return total + 10 * 10 * (5 * (5 + num_classes)) * (chans[8] + 1)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


class IterativePruningScheduleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        model = TinyYoloV2FusedDynamic(num_classes=1)
        cls.history = pd.read_csv(logs_path("full_pipeline_run", "history_pruning.csv"))
        cls.steps = {}
        sd, remaining = model.state_dict(), 1.0
        for target in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            step = 1.0 - (1.0 - target) / remaining
            dense, cfg = densify_yolo_state_dict(l1_structured_pruning_yolo(sd, step))
            pruned = TinyYoloV2FusedDynamic(num_classes=1, channels=cfg)
            pruned.load_state_dict(dense)
            cls.steps[round(target * 100)] = (cfg, pruned)
            sd, remaining = pruned.state_dict(), 1.0 - target

    def test_channel_widths_match_logged_run(self):
        for _, row in self.history.iloc[1:].iterrows():
            cfg, _ = self.steps[round(row.ratio * 100)]
            self.assertEqual(cfg, json.loads(row.channels), f"{row.ratio:.0%}")

    def test_macs_match_logged_run(self):
        self.assertEqual(macs(FULL), int(self.history.macs.iloc[0]))
        for _, row in self.history.iloc[1:].iterrows():
            cfg, _ = self.steps[round(row.ratio * 100)]
            self.assertEqual(macs(cfg), int(row.macs))

    def test_parameter_counts_match_hardware_benchmark(self):
        bench = pd.read_csv(logs_path("final_hardware_benchmark.csv"))
        rows = bench[bench.Model.str.match(r"pruned_checkpoint_\d+pct\.pt") & (bench.Format == "PT")]
        self.assertGreater(len(rows), 0)
        for _, row in rows.iterrows():
            pct = int(row.Model.split("_")[2].replace("pct.pt", ""))
            self.assertEqual(n_params(self.steps[pct][1]), int(row.Params), row.Model)
        self.assertEqual(n_params(self.steps[40][1]), 5_724_485)


class DensifyTest(unittest.TestCase):
    def test_removing_zeroed_channels_keeps_the_output(self):
        torch.manual_seed(3)
        cfg = [8, 16, 16, 32, 32, 64, 64, 64]
        model = TinyYoloV2FusedDynamic(num_classes=1, channels=cfg).eval()
        masked_sd = l1_structured_pruning_yolo(model.state_dict(), 0.25)
        dense_sd, new_cfg = densify_yolo_state_dict(masked_sd)
        self.assertEqual(new_cfg, [6, 12, 12, 24, 24, 48, 48, 48])

        masked = TinyYoloV2FusedDynamic(num_classes=1, channels=cfg).eval()
        masked.load_state_dict(masked_sd)
        dense = TinyYoloV2FusedDynamic(num_classes=1, channels=new_cfg).eval()
        dense.load_state_dict(dense_sd)
        x = torch.randn(1, 3, 160, 160, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            torch.testing.assert_close(dense(x, yolo=False), masked(x, yolo=False), rtol=1e-4, atol=1e-5)

    def test_pruning_does_not_modify_the_input_state_dict(self):
        torch.manual_seed(4)
        sd = TinyYoloV2FusedDynamic(num_classes=1, channels=[8] * 8).state_dict()
        before = {k: v.clone() for k, v in sd.items()}
        l1_structured_pruning_yolo(sd, 0.5)
        self.assertTrue(all(torch.equal(before[k], sd[k]) for k in sd))


if __name__ == "__main__":
    unittest.main()
