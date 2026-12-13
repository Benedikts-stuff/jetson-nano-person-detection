import unittest

import torch

from tests._helpers import ROOT
from Training.quantization import select_quantized_engine


class QuantizedEngineTest(unittest.TestCase):
    def setUp(self):
        self.before = torch.backends.quantized.engine

    def tearDown(self):
        # before any engine is chosen the value is 'none', which cannot be assigned back
        if self.before in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine = self.before

    def test_prefers_fbgemm_and_falls_back_to_qnnpack(self):
        engine = select_quantized_engine("fbgemm")
        supported = torch.backends.quantized.supported_engines
        self.assertEqual(engine, "fbgemm" if "fbgemm" in supported else "qnnpack")
        self.assertEqual(torch.backends.quantized.engine, engine)

    def test_scripts_do_not_hard_code_an_engine(self):
        # main.py and pruning_test.py used to set 'fbgemm' unconditionally, which raises on ARM
        for script in ("main.py", "pruning_test.py"):
            with open(f"{ROOT}/{script}") as f:
                self.assertNotIn("quantized.engine = 'fbgemm'", f.read(), script)


if __name__ == "__main__":
    unittest.main()
