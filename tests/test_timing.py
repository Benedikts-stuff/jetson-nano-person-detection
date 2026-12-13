import unittest

import torch

from tests._helpers import ROOT  # noqa: F401
from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic
from Util.evaluate import run_comparison_benchmark, run_comparison_benchmark_person


class TimingBenchmarkTest(unittest.TestCase):
    def test_runs_on_cpu(self):
        model = TinyYoloV2FusedDynamic(num_classes=1, channels=[4] * 8).eval()
        loader = [(torch.rand(1, 3, 64, 64), torch.zeros(1, 10, 6)) for _ in range(4)]
        for bench in (run_comparison_benchmark, run_comparison_benchmark_person):
            with self.subTest(bench.__name__):
                stats = bench({"m": model}, "cpu", num_samples=3, loader=loader)
                self.assertEqual(len(stats["m"]), 3)
                self.assertTrue(all(t > 0 for t in stats["m"]))


if __name__ == "__main__":
    unittest.main()
