import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def logs_path(*parts):
    return os.path.join(ROOT, "Logs", *parts)


def use_available_quantized_engine():
    """fbgemm on x86, qnnpack on ARM (Jetson, Apple silicon)."""
    engines = torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = "fbgemm" if "fbgemm" in engines else "qnnpack"
