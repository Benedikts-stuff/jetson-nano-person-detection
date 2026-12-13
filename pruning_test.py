import argparse
import torch
import os
import re
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Deine spezifischen Imports
from Networks.tinyyolov2_default import TinyYoloV2
from Networks.tinyyolov2_fused_weights import TinyYoloV2Fused
from Networks.tinyyolov2_pruned_person_only import TinyYoloV2FusedDynamic
from Networks.tinyyolov2_quantized_fused import QTinyYoloV2
from Util.evaluate import evaluate_person_accuracy
from Training.quantization import select_quantized_engine
from Util.checkpoints import channels_of, load_int8_state_dict, state_dict_of

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def describe_checkpoint(ckpt, is_quantized):
    """Model type and pruning percentage for the report, derived from the file name."""
    match = re.search(r'(\d+)pct', ckpt)
    pruning_val = int(match.group(1)) if match else 0
    if "ablation" in ckpt:
        model_type = "Ablation"
    elif is_quantized:
        model_type = "Quantized"
    elif "best_pruned" in ckpt:
        # copies of the best pruned model; the file name carries no percentage
        model_type = "Best pruned"
    elif "pruned" in ckpt or "pct" in ckpt:
        model_type = "Pruned"
    else:
        model_type = "Baseline"
    return model_type, pruning_val


def run_full_benchmark(checkpoint_folder="./StateDicts/", output_csv="Logs/final_evaluation_report.csv",
                       plot_path="pipeline_performance_summary.png"):
    import seaborn as sns
    from Util.dataloader import VOCDataLoaderPerson

    select_quantized_engine('fbgemm')
    set_seed()
    
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    
    # DataLoader (PC: is_baseline=True für saubere Validierung ohne Augmentierung)
    val_loader = VOCDataLoaderPerson(batch_size=1, train=False, is_baseline=True) 

    results = []
    checkpoints = [f for f in os.listdir(checkpoint_folder) if f.endswith('.pt')]

    for ckpt in checkpoints:
        print(f"\n--- Testing: {ckpt} ---")
        try:
            ckpt_path = os.path.join(checkpoint_folder, ckpt)
            is_quantized = "int8" in ckpt or "quantized" in ckpt
            current_device = "cpu" if is_quantized else ("cuda" if torch.cuda.is_available() else "cpu")

            checkpoint = torch.load(ckpt_path, map_location=current_device)
            sd = state_dict_of(checkpoint)
            
            if "voc_pretrained.pt" in ckpt:
                num_classes = 20
                model = TinyYoloV2(num_classes=20).to(current_device)
                model.load_state_dict(sd)
            elif "voc_fused.pt" in ckpt:
                num_classes = 20
                model = TinyYoloV2Fused(num_classes=num_classes).to(current_device)
                model.load_state_dict(torch.load("./StateDicts/voc_fused.pt", map_location=current_device, weights_only=False))

            elif is_quantized:
                num_classes = 1
                cfg = channels_of(checkpoint)
                model = QTinyYoloV2(channels=cfg, num_classes=1).to(current_device)
                load_int8_state_dict(model, sd)
            else:
                num_classes = 1
                cfg = channels_of(checkpoint)
                model = TinyYoloV2FusedDynamic(num_classes=1, channels=cfg).to(current_device)
                model.load_state_dict(sd)

            model.eval()

            # --- ACCURACY TEST ---
            num_test_images = len(val_loader.dataset)
            # Zum schnellen Testen num_samples=100, für finalen Report das ganze Set
            ap_val = evaluate_person_accuracy(
                model=model, 
                num_classes_model=num_classes, 
                device=current_device, 
                test_loader=val_loader, 
                num_samples=num_test_images
            )

            model_type, pruning_val = describe_checkpoint(ckpt, is_quantized)

            results.append({
                "Filename": ckpt,
                "Type": model_type,
                "Pruning_Pct": pruning_val,
                "AP_Person": ap_val,
                "Is_Quantized": is_quantized
            })
            
            print(f"-> Success: AP = {ap_val:.4f}")
            del model
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"!! Error evaluating {ckpt}: {e}")

    # --- CSV & PLOT ---
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    
    # --- VISUALISIERUNG ---
    plt.figure(figsize=(14, 8))
    sns.set_context("talk")
    
    # Plot 1: Pruning Progress (nur Float Modelle)
    prune_plot_data = df[(df['Type'] == "Pruned") & (df['Is_Quantized'] == False)].sort_values('Pruning_Pct')
    if not prune_plot_data.empty:
        plt.plot(prune_plot_data['Pruning_Pct'], prune_plot_data['AP_Person'], 
                 marker='o', markersize=10, label='Pruned (Float)', linewidth=3)

    # Plot 2: Quantized Points
    quant_data = df[df['Is_Quantized'] == True]
    if not quant_data.empty:
        plt.scatter(quant_data['Pruning_Pct'], quant_data['AP_Person'], 
                    color='red', s=150, label='INT8 Quantized', zorder=5)

    # Plot 3: Baseline (VOC Pretrained)
    baseline = df[df['Filename'] == "voc_pretrained.pt"]
    if not baseline.empty:
        plt.axhline(y=baseline['AP_Person'].values[0], color='gray', linestyle='--', label='VOC Baseline')

    # Plot 4: Ablation Study
    ablation_data = df[df['Type'] == "Ablation"]
    for i, row in ablation_data.iterrows():
        plt.scatter(0, row['AP_Person'], marker='x', s=100, label=f"Ablation: {row['Filename']}")

    plt.title("Summary: Person Detection Accuracy across Model Pipeline")
    plt.xlabel("Pruning Percentage (%)")
    plt.ylabel("Average Precision (AP) - Person Class")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.show()

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Person AP of every checkpoint on the full VOC 2012 validation split.")
    p.add_argument("--weights-dir", default="./StateDicts/", help="folder with .pt checkpoints")
    p.add_argument("--output-csv", default="Logs/final_evaluation_report.csv")
    p.add_argument("--plot", default="pipeline_performance_summary.png", help="summary plot path")
    a = p.parse_args()
    run_full_benchmark(a.weights_dir, a.output_csv, a.plot)
