"""Util.checkpoints replaces four inline copies of the checkpoint handling in the
benchmark, evaluation and export scripts. The reference functions below are the
old inline code, copied verbatim, so the helpers can be compared against them."""
import unittest

import torch

from tests._helpers import use_available_quantized_engine
from Networks.tinyyolov2_default import TinyYoloV2
from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic
from Networks.tinyyolov2_quantized_fused import QTinyYoloV2
from Training.quantization import calibrate_model, transfer_to_quantized_model
from Util.checkpoints import channels_of, load_int8_state_dict, state_dict_of


def old_hybrid_benchmark(checkpoint):
    sd = checkpoint['sd'] if isinstance(checkpoint, dict) and 'sd' in checkpoint else checkpoint

    if isinstance(checkpoint, dict) and 'cfg' in checkpoint:
        cfg = checkpoint['cfg']
    else:
        try:
            prefix = "qconv" if "qconv1.weight" in sd else "conv"
            cfg = [sd[f"{prefix}{i}.weight"].shape[0] for i in range(1, 9)]
        except: cfg = [16, 32, 64, 128, 256, 512, 1024, 1024]  # noqa: E701,E722
    return sd, cfg


def old_benchmark_jetson(checkpoint):
    if isinstance(checkpoint, dict) and 'cfg' in checkpoint:
        cfg = checkpoint['cfg']
        sd = checkpoint['sd']
    else:
        sd = checkpoint
        try:
            prefix = "qconv" if "qconv1.weight" in sd else "conv"

            cfg = []
            for i in range(1, 9):
                channels = sd[f"{prefix}{i}.weight"].shape[0]
                cfg.append(channels)
        except KeyError:
            cfg = [16, 32, 64, 128, 256, 512, 1024, 1024]
    return sd, cfg


def extract_cfg_from_state_dict(sd):
    cfg = []
    for key in sorted(sd.keys()):
        if 'weight' in key and len(sd[key].shape) == 4:
            cfg.append(sd[key].shape[0])
    return cfg


def old_pruning_test(checkpoint):
    sd = checkpoint['sd'] if 'sd' in checkpoint else checkpoint
    cfg = checkpoint.get('cfg', extract_cfg_from_state_dict(sd))
    if len(cfg) > 8: cfg = cfg[:8]  # noqa: E701
    return sd, cfg


def old_load_int8_pruning_test(model, sd):
    for name, loaded_param in sd.items():
        try:
            parts = name.split('.')
            submod = model
            for part in parts[:-1]:
                submod = getattr(submod, part)

            delattr(submod, parts[-1])
            setattr(submod, parts[-1], loaded_param)
        except Exception:
            setattr(model, name, loaded_param)

    model.repack_all()
    return model


def old_load_int8_benchmark(model, sd):
    for name, param in sd.items():
        parts = name.split('.'); target = model  # noqa: E702
        for part in parts[:-1]: target = getattr(target, part)  # noqa: E701
        setattr(target, parts[-1], torch.nn.Parameter(param, requires_grad=False))
    model.repack_all()
    return model


def make_int8(cfg):
    use_available_quantized_engine()
    torch.manual_seed(0)
    model = TinyYoloV2FusedDynamic(num_classes=1, channels=cfg).eval()
    g = torch.Generator().manual_seed(1)
    batches = [(torch.rand(1, 3, 160, 160, generator=g), None) for _ in range(3)]
    return transfer_to_quantized_model(model, calibrate_model(model, batches, "cpu", num_batches=3))


class CheckpointHelpersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(2)
        cfg = [12, 20, 40, 79, 156, 308, 616, 616]
        pruned = TinyYoloV2FusedDynamic(num_classes=1, channels=cfg).state_dict()
        cls.cases = {
            "pretrained (with BatchNorm)": TinyYoloV2(num_classes=20).state_dict(),
            "fused person-only": TinyYoloV2FusedDynamic(num_classes=1).state_dict(),
            "pruned {'sd', 'cfg'}": {'sd': pruned, 'cfg': cfg},
            "pruned plain state dict": pruned,
            "int8": make_int8([8, 16, 16, 32, 32, 64, 64, 64]).state_dict(),
        }

    def test_same_state_dict_and_channels_as_the_old_inline_code(self):
        for name, ckpt in self.cases.items():
            new = (state_dict_of(ckpt), channels_of(ckpt))
            for old in (old_hybrid_benchmark, old_benchmark_jetson, old_pruning_test):
                sd, cfg = old(ckpt)
                with self.subTest(case=name, old=old.__name__):
                    self.assertIs(new[0], sd)
                    self.assertEqual(new[1], cfg)

    def test_int8_loading_matches_both_old_loaders(self):
        sd = self.cases["int8"]
        cfg = channels_of(sd)
        x = torch.rand(1, 3, 160, 160, generator=torch.Generator().manual_seed(5))
        outs = []
        for loader in (load_int8_state_dict, old_load_int8_benchmark, old_load_int8_pruning_test):
            model = loader(QTinyYoloV2(channels=cfg), sd).eval()
            with torch.no_grad():
                outs.append(model(x, yolo=True))
        self.assertTrue(torch.equal(outs[0], outs[1]))
        self.assertTrue(torch.equal(outs[0], outs[2]))


if __name__ == "__main__":
    unittest.main()
