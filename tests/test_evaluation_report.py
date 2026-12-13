import unittest

import pandas as pd

from tests._helpers import logs_path
import pruning_test

EXPECTED = {
    "voc_pretrained.pt": ("Baseline", 0),
    "voc_fused.pt": ("Baseline", 0),
    "voc_fused_person_only.pt": ("Baseline", 0),
    "warmup_checkpoint_person_only_15.pt": ("Baseline", 0),
    "ablation_Only_Head.pt": ("Ablation", 0),
    "ablation_Unfreeze_(2-3-4-5-6-7-8).pt": ("Ablation", 0),
    "ablation_Full_Unfreeze_(1-8).pt": ("Ablation", 0),
    "pruned_checkpoint_40pct.pt": ("Pruned", 40),
    "pruned_checkpoint_80pct.pt": ("Pruned", 80),
    "voc_person_only_int8_40pct.pt": ("Quantized", 40),
    "voc_person_only_int8_10pct.pt": ("Quantized", 10),
    "best_pruned_sd.pt": ("Best pruned", 0),
    "voc_fused_person_only_best_pruned.pt": ("Best pruned", 0),
}


class DescribeCheckpointTest(unittest.TestCase):
    def test_labels(self):
        for name, expected in EXPECTED.items():
            is_quantized = "int8" in name or "quantized" in name
            with self.subTest(name):
                self.assertEqual(pruning_test.describe_checkpoint(name, is_quantized), expected)

    def test_pruning_percentages_of_the_committed_report_are_unchanged(self):
        report = pd.read_csv(logs_path("final_evaluation_report.csv"))
        for _, row in report.iterrows():
            with self.subTest(row.Filename):
                _, pct = pruning_test.describe_checkpoint(row.Filename, bool(row.Is_Quantized))
                self.assertEqual(pct, int(row.Pruning_Pct))


if __name__ == "__main__":
    unittest.main()
