import glob
import os
import unittest

import pandas as pd
import torch

from tests._helpers import logs_path
from Util.ap import ap, precision_recall_levels
from Util.evaluate import run_pareto_analysis
from Util.yolo import filter_boxes, nms


def targets(*boxes):
    """VOC-style target tensor: 10 rows of (cx, cy, w, h, 1, class), padding rows have class -1."""
    t = torch.zeros(10, 6)
    t[:, -1] = -1
    for i, (cx, cy, w, h) in enumerate(boxes):
        t[i] = torch.tensor([cx, cy, w, h, 1.0, 0.0])
    return t


class ElevenPointApTest(unittest.TestCase):
    def test_perfect_detection_gives_ap_one(self):
        gt = targets((0.5, 0.5, 0.3, 0.6), (0.2, 0.3, 0.1, 0.2))
        pred = torch.tensor([[0.5, 0.5, 0.3, 0.6, 0.99, 0.0], [0.2, 0.3, 0.1, 0.2, 0.95, 0.0]])
        p, r = precision_recall_levels(gt, pred)
        self.assertAlmostEqual(ap([p], [r]), 1.0)

    def test_no_detections_give_the_one_in_eleven_floor(self):
        # With no boxes, precision is defined as 1 at recall 0, so the 11-point AP is 1/11.
        # This is why the 80 % pruned models report AP = 0.0909.
        p, r = precision_recall_levels(targets((0.5, 0.5, 0.3, 0.6)), torch.zeros(0, 6))
        self.assertAlmostEqual(ap([p], [r]), 1 / 11)

    def test_filter_and_nms_keep_the_strongest_of_overlapping_boxes(self):
        out = torch.zeros(1, 5, 2, 2, 6)
        out[0, 0, 0, 0] = torch.tensor([0.5, 0.5, 0.4, 0.4, 0.9, 1.0])
        out[0, 1, 0, 0] = torch.tensor([0.52, 0.5, 0.4, 0.4, 0.6, 1.0])
        out[0, 2, 1, 1] = torch.tensor([0.1, 0.1, 0.05, 0.05, 0.05, 1.0])
        kept = nms(filter_boxes(out, 0.1), 0.5)[0]
        self.assertEqual(kept.shape, (1, 6))
        self.assertAlmostEqual(float(kept[0, 4]), 0.9, places=6)


class ParetoAnalysisTest(unittest.TestCase):
    def test_logged_ablation_picks_unfreezing_layers_2_to_8(self):
        files = sorted(glob.glob(logs_path("full_pipeline_run", "history_*.csv")))
        results = {os.path.basename(f)[len("history_"):-4]: pd.read_csv(f)
                   for f in files if not f.endswith("history_pruning.csv")}
        self.assertEqual(len(results), 9)
        pareto = run_pareto_analysis(results, baseline_ap=0.6)
        best = pareto.iloc[0]
        self.assertEqual(best["Scenario"], "unfreeze_(2-3-4-5-6-7-8)")
        self.assertAlmostEqual(best["Peak AP"], 0.4875984665139542, places=12)
        self.assertEqual(int(best["95% Conv. Epoch"]), 31)
        self.assertEqual(pareto.iloc[-1]["Scenario"], "only_head")


if __name__ == "__main__":
    unittest.main()
