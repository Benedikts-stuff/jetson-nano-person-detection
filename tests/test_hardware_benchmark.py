import unittest

import pandas as pd
import torch

from tests._helpers import logs_path, use_available_quantized_engine
import hybrid_benchmark
from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic
from Networks.tinyyolov2_quantized_fused import QTinyYoloV2
from Training.quantization import calibrate_model, transfer_to_quantized_model
from Util.checkpoints import load_int8_state_dict

CFG_40 = [12, 20, 40, 79, 156, 308, 616, 616]  # Logs/full_pipeline_run/history_pruning.csv, 40 %


class ParameterCountTest(unittest.TestCase):
    def test_counts_match_the_logged_jetson_run(self):
        bench = pd.read_csv(logs_path("final_hardware_benchmark.csv")).set_index(["Model", "Format", "Device"])
        expected_fp32 = int(bench.loc[("pruned_checkpoint_40pct.pt", "PT", "CPU"), "Params"])
        expected_int8 = int(bench.loc[("voc_person_only_int8_40pct.pt", "PT", "CPU"), "Params"])

        use_available_quantized_engine()
        torch.manual_seed(0)
        fp32 = TinyYoloV2FusedDynamic(num_classes=1, channels=CFG_40).eval()
        g = torch.Generator().manual_seed(1)
        batches = [(torch.rand(1, 3, 64, 64, generator=g), None) for _ in range(2)]
        int8_sd = transfer_to_quantized_model(fp32, calibrate_model(fp32, batches, "cpu", num_batches=2)).state_dict()
        # loaded the way hybrid_benchmark.py loads INT8 checkpoints
        int8 = load_int8_state_dict(QTinyYoloV2(channels=CFG_40), int8_sd)

        self.assertEqual(hybrid_benchmark.get_model_parameters(fp32), expected_fp32)
        self.assertEqual(hybrid_benchmark.get_model_parameters(int8), expected_int8)


if __name__ == "__main__":
    unittest.main()
