<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
    <img src=".github/assets/banner-light.svg" alt="Jetson Nano Person Detection — Fine-tuning, pruning and INT8 for TinyYOLOv2" width="100%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.9-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.9">
  <img src="https://img.shields.io/badge/ONNX%20Runtime-GPU%20%26%20CPU-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime GPU and CPU">
  <img src="https://img.shields.io/badge/NVIDIA-Jetson%20Nano-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="NVIDIA Jetson Nano">
  <img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="License MIT">
</p>

<p align="center"><b>Pruning and ONNX Runtime take TinyYOLOv2 person detection on a Jetson Nano GPU from 94 ms to 21 ms per image (4.1–4.5× across three runs).</b></p>

TinyYOLOv2 trained on the 20 PASCAL VOC classes runs at about 10 FPS on a Jetson Nano, too slow for a live camera. This pipeline folds BatchNorm into the convolutions, fine-tunes a one-class person head with an ablation over how many layers to unfreeze, removes 10–80 % of the channels with iterative L1 structured pruning, and adds a hand-written static INT8 path and ONNX export. The chosen 40 %-pruned model in ONNX Runtime needs 21.0 ms per image on the Nano's GPU instead of 94.4 ms, at a person AP of 0.42.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/results-dark.png">
    <img src=".github/assets/results-light.png" alt="Left: Jetson Nano GPU latency per image, 94.35 ms for the PyTorch baseline, 41.28 ms baseline in ONNX Runtime, 43.82 ms for the 40 % pruned model in PyTorch and 21.00 ms for it in ONNX Runtime. Right: person AP falling from 0.57 unpruned to 0.26 at 70 % pruning, with 40 % at 0.42 marked as the chosen model" width="85%">
  </picture>
</p>
<p align="center"><i>Latest Jetson run (<code>Logs/final_hardware_benchmark.csv</code>) and the pruning study (<code>Logs/full_pipeline_run/history_pruning.csv</code>). Drawn by <code>tools/readme_figure.py</code>.</i></p>

## Highlights

- **Speed from two independent levers:** on the Nano's GPU, ONNX Runtime alone gives 2.3× (94.35 → 41.28 ms) and 40 % pruning alone 2.2× (→ 43.82 ms); together 4.5× (21.00 ms, 47.6 FPS). Three Jetson runs in `Logs/` give 4.1×, 4.3× and 4.5× for the same pair.
- **Physical, not masked, pruning:** channels with the smallest L1 norm are zeroed and then cut out of the weight tensors (`densify_yolo_state_dict`), so the 40 % model has 5.72 M instead of 15.76 M parameters and 784 M instead of 2,056 M MACs. Each step is fine-tuned with early stopping on validation AP.
- **Transfer learning by ablation:** after a 15-epoch head-only warm-up, nine scenarios unfreeze 0–8 backbone layers with differential learning rates (backbone 1e-6, head 1e-4). Unfreezing layers 2–8 wins with a peak AP of 0.488 against 0.426 for head-only training (`Logs/full_pipeline_run/`; peak over epochs, each epoch scored on a random 1000-image validation subset). The ranking is not stable across runs: the earlier runs in `Logs/` favoured full unfreezing (1–8, 0.630 vs 0.620 for 2–8, `unfreeze_w_dataaugmentation/`) and, in a first four-scenario try, head-only training (0.667 vs 0.651, `first_try_unfreeze/`).
- **INT8 without the torch.ao.quantization prepare/convert flow:** per-channel symmetric weights, asymmetric activations from a 12-batch calibration, and quantized Conv and LeakyReLU ops from `torch.ops.quantized` with separate output scales. It shrinks the 40 % model from 21.8 to 5.5 MB; the trade-offs are spelled out under [Results](#results).
- **Tested without data or GPU:** 27 unit tests cover BN fusion, the pruning schedule (channel widths, MACs and parameter counts against the logged run), the INT8 conversion, checkpoint loading and the AP metric. They run in a few seconds on a laptop CPU.

## Quickstart

```bash
git clone https://github.com/Benedikts-stuff/jetson-nano-person-detection.git
cd jetson-nano-person-detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# unit tests: no dataset, weights or GPU needed
python -m unittest discover -s tests -t .
```

The person-only fine-tune that the pruning starts from, `voc_fused_person_only.pt` (BatchNorm folded in, about 60 MB), is attached to the [latest release](https://github.com/Benedikts-stuff/jetson-nano-person-detection/releases/latest).

```bash
mkdir -p StateDicts
curl -L -o StateDicts/voc_fused_person_only.pt https://github.com/Benedikts-stuff/jetson-nano-person-detection/releases/latest/download/voc_fused_person_only.pt
shasum -a 256 -c weights.sha256

# latency of the checkpoint on this machine (CPU, plus CUDA if available)
python hybrid_benchmark.py --synthetic-input --runs 20 --output /tmp/benchmark.csv
```

On a Jetson Nano with a CSI camera, `python live_demo.py --checkpoint StateDicts/voc_fused_person_only.pt` shows live detections (needs OpenCV with GStreamer).

## How it works

```mermaid
flowchart LR
  A["VOC-pretrained<br/>TinyYOLOv2 (20 classes)"] --> B["Fold BatchNorm<br/>into conv"]
  B --> C["Person-only head<br/>+ unfreeze ablation"]
  C --> D["Iterative L1 pruning<br/>10–80 %, fine-tune"]
  D --> E["Static INT8<br/>(CPU)"]
  D --> F["ONNX export<br/>(opset 11)"]
  E --> G["Jetson Nano benchmark<br/>PyTorch vs ONNX Runtime"]
  F --> G
  G --> H["Live camera demo"]
```

`main.py` runs the whole chain on a CUDA PC: fusion (`Training/fusing_weights.py`), the person-only ablation with albumentations augmentation (`Training/person_only_training.py`, `Training/data_augmentation.py`), the pruning study (`Training/pruning.py`) and the INT8 sweep over all pruning levels (`Training/quantization.py`). `pruning_test.py` scores every checkpoint on the full validation split, `export_onnx.py` converts them, and on the Jetson `hybrid_benchmark.py` times every `.pt` and `.onnx` file on CPU and GPU.

Reproducing the training needs data that is not in this repository:

```bash
# PASCAL VOC 2012 trainval, extracted to data/VOCdevkit/VOC2012
python make_person_indices.py      # data/person_indices.json
# StateDicts/voc_pretrained.pt: the VOC-pretrained TinyYOLOv2 weights from the course (not redistributed)
python main.py
python pruning_test.py
python export_onnx.py
python hybrid_benchmark.py         # on the Jetson; writes a new dated CSV to Logs/jetson_runs/
```

These steps were run on the original setup (CUDA PC for training, Jetson Nano for the benchmarks), not as part of this repository's checks.

## Results

Jetson Nano, latest run (`Logs/final_hardware_benchmark.csv`, 100 timed runs after 15 warm-up runs, one 320×320 image):

| Model | Size | Parameters | PyTorch GPU | ONNX Runtime GPU | PyTorch CPU | Person AP |
|---|---:|---:|---:|---:|---:|---:|
| VOC baseline, 20 classes | 60.55 MB | 15,861,773 | 94.35 ms | 41.28 ms | 468.50 ms | 0.606 ¹ |
| Person-only fine-tune | 60.13 MB | 15,761,342 | 94.90 ms | 40.11 ms | 502.56 ms | 0.573 ² |
| 40 % pruned | 21.84 MB | 5,724,485 | 43.82 ms | **21.00 ms** | 221.64 ms | 0.423 ³ |
| 40 % pruned, INT8 | 5.52 MB | 5,724,533 | – | – | 247.79 ms | 0.375 ³ |

¹ all VOC 2012 validation images that contain a person, person class only, without ImageNet normalisation (`Logs/final_evaluation_report.csv`). ² pruning-study baseline on 1000 validation images (`Logs/full_pipeline_run/history_pruning.csv`). ³ 2000 validation images (`Logs/full_pipeline_run/final_optimization_sweep_results.csv`). AP is the 11-point interpolated AP at IoU 0.5. The three subsets differ, so the AP column is not comparable across rows.

What the numbers say:

- **The person-only head is not more accurate than the 20-class model.** In the one evaluation that scores both the same way (`Logs/final_evaluation_report.csv`) the 20-class model reaches 0.606 and the fine-tune 0.555. The one-class head matters as the starting point for pruning: a smaller output layer and only person predictions.
- **Fusion and the one-class head do not make the model faster** (94.90 vs 94.35 ms on the GPU). The speed-up comes from pruning and from ONNX Runtime.
- **TensorRT went further, but that script is lost.** For the final lab presentation the 40 %-pruned ONNX model also ran as a TensorRT FP16 engine on the Nano at 12.06 ms per image (≈83 FPS). The script for that run was not kept, so this number cannot be reproduced from this repository.
- **INT8 only pays off in size.** On the Nano's ARM CPU (qnnpack) the INT8 model is slower than the FP32 model with the same pruning (247.79 vs 221.64 ms) and loses AP (0.423 → 0.375). On the x86 training PC (fbgemm) it was 1.16× faster (7.60 → 6.55 ms, `final_optimization_sweep_results.csv`). The GPU path stays FP32.
- **Accuracy drops steadily with pruning:** 0.573 unpruned, 0.48 at 10–20 %, 0.42 at 40 %, 0.26 at 70 %. At 80 % the model finds nothing; its AP of 0.0909 is 1/11, the floor of the 11-point metric when there are no detections.
- `Logs/final_evaluation_report.csv` evaluates every checkpoint without the ImageNet normalisation the fine-tuned models were trained with, so it most likely understates their AP (0.372 instead of 0.423 for the 40 % model).

## Project structure

```text
main.py                     full pipeline: fusion, person-only ablation, pruning study, INT8 sweep
pruning_test.py             person AP of every checkpoint on the validation split
export_onnx.py              FP32 checkpoints -> ONNX (opset 11)
hybrid_benchmark.py         Jetson latency benchmark, PyTorch and ONNX Runtime, CPU and GPU
benchmark_jetson.py         earlier PyTorch-only Jetson benchmark
live_demo.py                CSI camera demo for the Jetson Nano
make_person_indices.py      builds data/person_indices.json from the VOC annotations
Networks/                   TinyYOLOv2 variants: reference, fused, prunable, INT8; shared YOLO decoding
Training/                   BN fusion, person-only fine-tuning, augmentation, pruning, quantization
Util/                       data loader, evaluation, checkpoint helpers, plots, loss/NMS/AP (course code)
Logs/                       CSV results of the runs (training histories, pruning study, Jetson benchmarks)
Plots/                      plots as written by the original runs (some labels still in German; the ablation
                            plots show the old fixed 0.67 baseline line)
tests/                      unit tests (no data or weights needed)
tools/readme_figure.py      draws the README figure from Logs/
```

## Background

Project for the Embedded Machine Learning Lab at the Karlsruhe Institute of Technology (KIT), winter term 2025/26. The challenge was to make TinyYOLOv2 ([YOLO9000, CVPR 2017](https://arxiv.org/abs/1612.08242)) detect people in real time on an NVIDIA Jetson Nano.

The course provided the starting point. Its code is kept here only as far as the pipeline uses it and is marked in each file header: the TinyYOLOv2 reference model (`Networks/tinyyolov2_default.py`), the YOLO loss, box filtering/NMS and AP code (`Util/loss.py`, `Util/yolo.py`, `Util/ap.py`), the skeleton of the VOC data loader (`Util/dataloader.py`) and the structure of the AP evaluation loop in `Util/evaluate.py`. The person index list and the VOC-pretrained weights also come from the course and are not included. The L1 pruning and densifying helpers in `Training/pruning.py` and the asymmetric scale in `Training/quantization.py` are adapted from my solutions to the lab's pruning and quantization exercises. The released checkpoint is fine-tuned from the course's pretrained weights and is not covered by the MIT license of the code. PASCAL VOC 2012 is available from the [official site](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) and is not redistributed here. The camera pipeline in `live_demo.py` is adapted from the JetsonHacks CSI-Camera examples (MIT, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## License

Released under the MIT license — see [LICENSE](LICENSE). This covers the project's own code, not the course-provided files named above.

<p align="center"><sub>Built by <a href="https://github.com/Benedikts-stuff">Benedikt Engel</a></sub></p>
