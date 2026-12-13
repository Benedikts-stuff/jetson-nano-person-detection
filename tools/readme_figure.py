"""Draw the README summary figure from the committed logs.

Left: Jetson Nano GPU latency of the baseline and the 40 % pruned model in
PyTorch and ONNX Runtime (Logs/final_hardware_benchmark.csv).
Right: person AP over the pruning steps (Logs/full_pipeline_run/history_pruning.csv;
the 80 % step is left out, its AP of 1/11 is the floor of the 11-point metric).

Usage: python tools/readme_figure.py [--out .github/assets]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACCENT = "#EA580C"
THEMES = {
    "light": dict(bg="#FFFFFF", text="#111827", muted="#6B7280", grid="#E5E7EB", bar="#9CA3AF"),
    "dark": dict(bg="#0D1117", text="#E6EDF3", muted="#8B949E", grid="#30363D", bar="#6E7681"),
}
VARIANTS = [  # (label, model file, format)
    ("Baseline, PyTorch", "voc_pretrained.pt", "PT"),
    ("Baseline, ONNX Runtime", "voc_pretrained.onnx", "ONNX"),
    ("40 % pruned, PyTorch", "pruned_checkpoint_40pct.pt", "PT"),
    ("40 % pruned, ONNX Runtime", "pruned_checkpoint_40pct.onnx", "ONNX"),
]


def load():
    bench = pd.read_csv(os.path.join(ROOT, "Logs", "final_hardware_benchmark.csv")).set_index(["Model", "Format", "Device"])
    lat = [float(bench.loc[(m, f, "CUDA"), "Avg_Latency_ms"]) for _, m, f in VARIANTS]
    hist = pd.read_csv(os.path.join(ROOT, "Logs", "full_pipeline_run", "history_pruning.csv"))
    return lat, hist


def draw(theme, lat, hist, path):
    t = THEMES[theme]
    plt.rcParams.update({"font.size": 11, "text.color": t["text"], "axes.labelcolor": t["muted"],
                         "xtick.color": t["muted"], "ytick.color": t["muted"]})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.patch.set_facecolor(t["bg"])
    for ax in (ax1, ax2):
        ax.set_facecolor(t["bg"])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])

    labels = [v[0] for v in VARIANTS]
    y = list(range(len(labels)))[::-1]
    colors = [t["bar"]] * (len(labels) - 1) + [ACCENT]
    ax1.barh(y, lat, color=colors, height=0.6)
    for yi, v in zip(y, lat):
        ax1.text(v + 1.5, yi, f"{v:.2f} ms", va="center", color=t["text"])
    ax1.set_yticks(y, labels)
    ax1.tick_params(axis="y", length=0, labelcolor=t["text"])
    ax1.set_xlim(0, max(lat) * 1.22)
    ax1.set_xlabel("latency per 320x320 image on the Jetson Nano GPU (ms)")
    ax1.grid(axis="x", color=t["grid"], linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.set_title(f"{lat[0] / lat[-1]:.1f}x lower latency (latest Jetson run)", loc="left", fontweight="bold", color=t["text"])

    h = hist[hist.ratio <= 0.7]
    pct = (h.ratio * 100).round().astype(int)
    ax2.plot(pct, h.ap, color=t["bar"], linewidth=2, marker="o", markersize=6)
    sel = h[(h.ratio - 0.4).abs() < 1e-9].iloc[0]
    ax2.plot([40], [sel.ap], marker="o", markersize=10, color=ACCENT, markeredgecolor=t["bg"], markeredgewidth=2)
    ax2.annotate(f"chosen: 40 %, AP {sel.ap:.2f}", (40, sel.ap), xytext=(46, sel.ap + 0.07), color=t["text"],
                 arrowprops=dict(arrowstyle="-", color=t["muted"]))
    ax2.set_xticks(list(pct))
    ax2.set_xlabel("channels pruned (%)")
    ax2.set_ylabel("person AP (VOC 2012 val)")
    ax2.set_ylim(0, 0.65)
    ax2.grid(axis="y", color=t["grid"], linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.set_title("accuracy over the pruning steps", loc="left", fontweight="bold", color=t["text"])

    fig.tight_layout(w_pad=3)
    fig.savefig(path, dpi=110, facecolor=t["bg"], metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.path.join(ROOT, ".github", "assets"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lat, hist = load()
    for theme in THEMES:
        draw(theme, lat, hist, os.path.join(a.out, f"results-{theme}.png"))
    print("latency (ms):", dict(zip([v[0] for v in VARIANTS], lat)))
