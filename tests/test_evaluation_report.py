import unittest

import pandas as pd

from tests._helpers import logs_path
import pruning_test


class DescribeCheckpointTest(unittest.TestCase):
    def test_reproduces_the_labels_of_the_committed_report(self):
        report = pd.read_csv(logs_path("final_evaluation_report.csv"))
        for _, row in report.iterrows():
            with self.subTest(row.Filename):
                self.assertEqual(pruning_test.describe_checkpoint(row.Filename, bool(row.Is_Quantized)),
                                 (row.Type, int(row.Pruning_Pct)))


if __name__ == "__main__":
    unittest.main()
