"""Helpers for reading the checkpoints written by the pipeline.

Two formats exist: plain state dicts (voc_*.pt, ablation_*.pt, INT8 models) and
{'sd': state_dict, 'cfg': channels} for the pruned checkpoints.
"""
import torch

FULL_CHANNELS = [16, 32, 64, 128, 256, 512, 1024, 1024]


def state_dict_of(checkpoint):
    """The state dict inside a checkpoint (either format)."""
    if isinstance(checkpoint, dict) and 'sd' in checkpoint:
        return checkpoint['sd']
    return checkpoint


def channels_from_state_dict(sd):
    """Output channels of conv1..conv8 (or qconv1..qconv8 for INT8 models)."""
    prefix = "qconv" if "qconv1.weight" in sd else "conv"
    return [sd[f"{prefix}{i}.weight"].shape[0] for i in range(1, 9)]


def channels_of(checkpoint):
    """Channel configuration of a checkpoint; full width if it cannot be inferred."""
    if isinstance(checkpoint, dict) and 'cfg' in checkpoint:
        return checkpoint['cfg']
    try:
        return channels_from_state_dict(state_dict_of(checkpoint))
    except KeyError:
        return list(FULL_CHANNELS)


def load_int8_state_dict(model, sd):
    """Load an INT8 state dict into a QTinyYoloV2 and rebuild the packed conv weights.

    load_state_dict cannot be used because the quantized weights are stored as
    plain attributes; every entry is set as a frozen parameter instead.
    """
    for name, param in sd.items():
        parts = name.split('.')
        target = model
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], torch.nn.Parameter(param, requires_grad=False))
    model.repack_all()
    return model
