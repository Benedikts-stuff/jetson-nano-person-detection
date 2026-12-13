import argparse
import inspect
import torch
import os

# Deine spezifischen Imports
from Networks.tinyyolov2_default import TinyYoloV2
from Networks.tinyyolov2_fused_weights import TinyYoloV2Fused
from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic
from Util.checkpoints import channels_of, state_dict_of

# torch >= 2.9 defaults to the dynamo-based exporter; this script is meant to use the
# TorchScript exporter with opset 11. Older torch versions have no such switch.
LEGACY_EXPORTER = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}

def run_simple_onnx_export(checkpoint_folder="./StateDicts/", output_folder="./StateDicts/ONNX_FINAL_FP32"):
    device = torch.device("cpu")
    os.makedirs(output_folder, exist_ok=True)

    # Wir nehmen alle .pt Dateien (außer die int8, da die eh nicht direkt gehen)
    checkpoints = [f for f in os.listdir(checkpoint_folder) 
                   if f.endswith('.pt') and "int8" not in f.lower()]

    dummy_input = torch.randn(1, 3, 320, 320)

    for ckpt in checkpoints:
        print(f"--- Exporting: {ckpt} ---")
        try:
            path = os.path.join(checkpoint_folder, ckpt)
            checkpoint = torch.load(path, map_location=device, weights_only=False)
            sd = state_dict_of(checkpoint)
            
            # Modell-Logik wie gehabt
            if "voc_pretrained" in ckpt:
                model = TinyYoloV2(num_classes=20)
            elif "voc_fused.pt" == ckpt:
                model = TinyYoloV2Fused(num_classes=20)
            else:
                model = TinyYoloV2FusedDynamic(num_classes=1, channels=channels_of(checkpoint))

            model.load_state_dict(sd)
            model.eval()

            onnx_path = os.path.join(output_folder, ckpt.replace(".pt", ".onnx"))

            # Der entscheidende Export: Opset 11 + Kein Dynamo
            torch.onnx.export(
                model, 
                dummy_input, 
                onnx_path,
                export_params=True,
                opset_version=11, 
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                **LEGACY_EXPORTER,
            )
            print(f"✅ Erstellt: {onnx_path}")

        except Exception as e:
            print(f"❌ Fehler bei {ckpt}: {e}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Export every FP32 checkpoint to ONNX (opset 11).")
    p.add_argument("--weights-dir", default="./StateDicts/", help="folder with .pt checkpoints")
    p.add_argument("--output-dir", default="./StateDicts/ONNX_FINAL_FP32", help="where the .onnx files go")
    a = p.parse_args()
    run_simple_onnx_export(a.weights_dir, a.output_dir)