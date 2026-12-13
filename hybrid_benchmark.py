import argparse
import torch
import csv
import time
import numpy as np
import os
import gc  
from datetime import datetime
from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic
from Networks.tinyyolov2_quantized_fused import QTinyYoloV2
from Networks.tinyyolov2_fused_weights import TinyYoloV2Fused
from Networks.tinyyolov2_default import TinyYoloV2
from Util.checkpoints import channels_of, load_int8_state_dict, state_dict_of

def get_model_parameters(model):
    # INT8 models hold their weights (and quantization scales) as frozen parameters,
    # so counting only trainable ones would report 0 for them
    return sum(p.numel() for p in model.parameters())

def get_file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def default_output_path(base_dir=BASE_DIR, now=None):
    """A new, dated CSV in Logs/jetson_runs/, so a rerun never overwrites a committed result."""
    stamp = (now or datetime.now()).strftime("%Y-%m-%d_%H%M%S")
    return os.path.join(base_dir, "Logs", "jetson_runs", f"{stamp}_hardware_benchmark.csv")


def benchmark_jetson_nano(pt_dir=None, onnx_dir=None, output=None, num_runs=100, warmup=15, synthetic_input=False):
    """Time every checkpoint in pt_dir (PyTorch) and onnx_dir (ONNX Runtime) on CPU and, if available, CUDA."""
    if torch.backends.quantized.engine != 'qnnpack':
        torch.backends.quantized.engine = 'qnnpack'
    
    cuda_available = torch.cuda.is_available()
    base_dir = BASE_DIR
    pt_dir = pt_dir or os.path.join(base_dir, "StateDicts")
    onnx_dir = onnx_dir or os.path.join(base_dir, "StateDicts/ONNX_FINAL_FP32")

    if synthetic_input:
        # latency does not depend on the image content; no VOC data needed
        img = torch.randn(1, 3, 320, 320, generator=torch.Generator().manual_seed(0))
    else:
        try:
            from Util.dataloader import VOCDataLoaderPerson
            loader = VOCDataLoaderPerson(train=False, batch_size=1, is_baseline=False)
            img, _ = next(iter(loader))
        except Exception as e:
            print(f"Error loading data: {e}")
            return
    img_np = img.numpy()

    results = []

    test_tasks = []
    
    if os.path.exists(pt_dir):
        for f in os.listdir(pt_dir):
            if f.endswith('.pt'):
                if "int8" in f.lower():
                    test_tasks.append({'folder': pt_dir, 'file': f, 'type': 'pt', 'dev': 'cpu'})
                else:
                    test_tasks.append({'folder': pt_dir, 'file': f, 'type': 'pt', 'dev': 'cpu'})
                    if cuda_available:
                        test_tasks.append({'folder': pt_dir, 'file': f, 'type': 'pt', 'dev': 'cuda'})

    if os.path.exists(onnx_dir):
        for f in os.listdir(onnx_dir):
            if f.endswith('.onnx'):
                test_tasks.append({'folder': onnx_dir, 'file': f, 'type': 'onnx', 'dev': 'cpu'})
                if cuda_available:
                    test_tasks.append({'folder': onnx_dir, 'file': f, 'type': 'onnx', 'dev': 'cuda'})

    for task in test_tasks:
        folder, file_name, m_type, dev_goal = task['folder'], task['file'], task['type'], task['dev']
        path = os.path.join(folder, file_name)
        print(f"\n>>> Running: {file_name} on {dev_goal.upper()} ({m_type.upper()})")
        
        try:
            params = "N/A"
            latencies = []

            if m_type == 'onnx':
                import onnxruntime as ort
                provider = ['CUDAExecutionProvider'] if dev_goal == 'cuda' else ['CPUExecutionProvider']
                session = ort.InferenceSession(path, providers=provider)
                input_name = session.get_inputs()[0].name
                
                for _ in range(warmup): _ = session.run(None, {input_name: img_np})
                for _ in range(num_runs):
                    start = time.perf_counter()
                    _ = session.run(None, {input_name: img_np})
                    latencies.append((time.perf_counter() - start) * 1000)
                del session

            else:
                checkpoint = torch.load(path, map_location='cpu')
                sd = state_dict_of(checkpoint)
                cfg = channels_of(checkpoint)

                if "voc_pretrained" in file_name.lower(): model = TinyYoloV2(num_classes=20)
                elif "voc_fused.pt" == file_name.lower(): model = TinyYoloV2Fused(num_classes=20)
                elif "int8" in file_name.lower():
                    model = load_int8_state_dict(QTinyYoloV2(channels=cfg), sd)
                else: model = TinyYoloV2FusedDynamic(num_classes=1, channels=cfg)

                if "int8" not in file_name.lower(): model.load_state_dict(sd)

                params = get_model_parameters(model)
                inf_device = torch.device(dev_goal)
                model.to(inf_device).eval()
                test_img = img.to(inf_device)

                with torch.no_grad():
                    for _ in range(warmup): _ = model(test_img)
                    for _ in range(num_runs):
                        if dev_goal == 'cuda': torch.cuda.synchronize()
                        start = time.perf_counter()
                        _ = model(test_img)
                        if dev_goal == 'cuda': torch.cuda.synchronize()
                        latencies.append((time.perf_counter() - start) * 1000)
                del model

            avg_lat = np.mean(latencies)
            jitter = np.std(latencies)
            fps = 1000.0 / avg_lat
            print(f"    FPS: {fps:.2f} | Jitter: {jitter:.4f}ms")

            results.append({
                "Model": file_name,
                "Format": m_type.upper(),
                "Device": dev_goal.upper(),
                "Size_MB": round(get_file_size_mb(path), 2),
                "Params": params,
                "Avg_Latency_ms": round(avg_lat, 2),
                "Jitter_ms": round(jitter, 4),
                "FPS": round(fps, 2)
            })
            gc.collect()
            if cuda_available: torch.cuda.empty_cache()

        except Exception as e:
            print(f"    Error: {e}")

    if results:
        df_path = output or default_output_path(base_dir)
        os.makedirs(os.path.dirname(os.path.abspath(df_path)), exist_ok=True)
        keys = results[0].keys()
        with open(df_path, 'w', newline='') as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(results)
        print(f"\nBenchmark finished: {df_path}")

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Latency benchmark of all PyTorch and ONNX checkpoints (Jetson Nano setup).")
    p.add_argument("--weights-dir", default=None, help="folder with .pt checkpoints (default: StateDicts/)")
    p.add_argument("--onnx-dir", default=None, help="folder with .onnx models (default: StateDicts/ONNX_FINAL_FP32/)")
    p.add_argument("--output", default=None, help="CSV path (default: a new dated file in Logs/jetson_runs/)")
    p.add_argument("--runs", type=int, default=100, help="timed runs per model (default: 100)")
    p.add_argument("--warmup", type=int, default=15, help="untimed warm-up runs (default: 15)")
    p.add_argument("--synthetic-input", action="store_true",
                   help="time a random 320x320 input instead of the first VOC validation image")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    benchmark_jetson_nano(pt_dir=a.weights_dir, onnx_dir=a.onnx_dir, output=a.output, num_runs=a.runs,
                          warmup=a.warmup, synthetic_input=a.synthetic_input)