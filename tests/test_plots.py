import os
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from tests._helpers import ROOT  # noqa: F401
from Util import visualize  # noqa: E402


class AblationPlotTest(unittest.TestCase):
    def test_baseline_line_uses_the_given_ap(self):
        results = {"a": pd.DataFrame({"epoch": [1, 2, 3], "ap": [0.3, 0.4, 0.45]})}
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            os.makedirs("Plots")
            try:
                show, plt.show = plt.show, lambda *a, **k: None
                visualize.plot_ablation_comparison(results, baseline_ap=0.6056)
            finally:
                plt.show = show
                os.chdir(cwd)
        ax = plt.gcf().axes[0]
        baseline = [line for line in ax.get_lines() if line.get_label().startswith("Baseline")]
        plt.close("all")
        self.assertEqual(len(baseline), 1)
        self.assertEqual(list(baseline[0].get_ydata()), [0.6056, 0.6056])
        self.assertIn("0.61", baseline[0].get_label())


if __name__ == "__main__":
    unittest.main()
