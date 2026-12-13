# tensor_scale_asym is taken from my solution to the quantization exercise of the KIT Embedded
# Machine Learning Lab. Calibration and the INT8 conversion of TinyYOLOv2 are this project's own.

import torch
import tqdm
import numpy as np
from Networks.tinyyolov2_quantized_fused import QTinyYoloV2

def select_quantized_engine(preferred="fbgemm"):
    """Use the preferred quantized backend if this machine supports it, else qnnpack.

    fbgemm only exists on x86; ARM machines such as the Jetson Nano have qnnpack.
    """
    engines = torch.backends.quantized.supported_engines
    engine = preferred if preferred in engines else "qnnpack"
    torch.backends.quantized.engine = engine
    return engine


def tensor_scale(x):
    max_val = float(x.abs().max())
    return max_val / 127.0 if max_val > 0 else 1.0


def tensor_scale_asym(x):
    x_min = float(x.min())
    x_max = float(x.max())
    # quint8 range: 0 to 255
    qmin, qmax = 0, 255 
    if x_max == x_min: return 1.0, 0
    scale = (x_max - x_min) / (qmax - qmin)
    # zero point for the unsigned range
    zp = round(qmin - x_min / scale)
    # clamp to 0-255 (required for quint8)
    zp = max(qmin, min(qmax, zp))
    return scale, int(zp)


def calibrate_model(model, loader, device, num_batches=12):
    model.eval()
    obs = {f"conv{i}_raw": [] for i in range(1, 10)}
    obs.update({f"conv{i}_relu": [] for i in range(1, 9)})
    obs["input"] = []

    with torch.no_grad():
        for i, (images, _) in enumerate(tqdm.tqdm(loader)):
            if i >= num_batches: break
            images = images.to(device)
            obs["input"].append((images.min().item(), images.max().item()))
            
            x = images
            for idx in range(1, 10):
                x = getattr(model, f"conv{idx}")(x)
                # 1. conv output range (for conv_scale)
                obs[f"conv{idx}_raw"].append((x.min().item(), x.max().item()))
                
                if idx < 9: 
                    x = torch.nn.functional.leaky_relu(x, 0.1)
                    # 2. LeakyReLU output range (for relu_scale)
                    obs[f"conv{idx}_relu"].append((x.min().item(), x.max().item()))
                
                if idx <= 5: 
                    x = torch.nn.functional.max_pool2d(x, 2, 2)
                elif idx == 6: 
                    x = torch.nn.functional.max_pool2d(torch.nn.functional.pad(x, (0, 1, 0, 1)), 2, 1)

    calib_dict = {}
    for key, val in obs.items():
        if not val: continue
        # mean of the per-batch extremes instead of the absolute extremes, plus a 10 % margin
        global_max = np.mean([v[1] for v in val]) * 1.1
        global_min = np.mean([v[0] for v in val]) * 1.1
        
        dummy = torch.tensor([global_min, global_max])
        s, zp = tensor_scale_asym(dummy)
        
        if key == "input":
            calib_dict["input_scale"], calib_dict["input_zp"] = s, zp
        else:
            # keys such as "conv1_raw_scale" and "conv1_relu_scale"
            calib_dict[f"{key}_scale"], calib_dict[f"{key}_zp"] = s, zp
            
    return calib_dict


def transfer_to_quantized_model(float_model, calib_dict):
    q_model = QTinyYoloV2(channels=float_model.channels)
    
    q_model.in_scale = torch.tensor(calib_dict["input_scale"])
    q_model.in_zp = torch.tensor(calib_dict["input_zp"])
    
    for i in range(1, 10):
        float_layer = getattr(float_model, f"conv{i}")
        q_layer = getattr(q_model, f"qconv{i}")
        weight = float_layer.weight.data
        
        num_out_channels = weight.shape[0]
        scales = torch.zeros(num_out_channels)
        for c in range(num_out_channels):
            max_val = weight[c].abs().max().item()
            scales[c] = max_val / 127.0 if max_val > 0 else 1.0
        
        zero_points = torch.zeros(num_out_channels, dtype=torch.int32)
        q_weight = torch.quantize_per_channel(weight, scales, zero_points, 0, torch.qint8)
        
        q_layer.weight = torch.nn.Parameter(q_weight, requires_grad=False)
        q_layer.bias = torch.nn.Parameter(float_layer.bias.data, requires_grad=False)
        
        q_layer.conv_scale = torch.tensor(calib_dict[f"conv{i}_raw_scale"])
        q_layer.conv_zp = torch.tensor(calib_dict[f"conv{i}_raw_zp"])

        if i < 9:
            q_layer.relu_scale = torch.tensor(calib_dict[f"conv{i}_relu_scale"])
            q_layer.relu_zp = torch.tensor(calib_dict[f"conv{i}_relu_zp"])
        
    q_model.repack_all()
    
    return q_model
