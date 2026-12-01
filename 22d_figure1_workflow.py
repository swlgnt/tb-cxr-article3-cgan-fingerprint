#!/usr/bin/env python
"""Langkah A3-8d (artikel 3, 1 Des 2026): Fig. 1 naskah (alur kerja studi), sama dengan gambar di naskah final.

File BARU; skrip lain tidak diubah. Tidak membaca data apa pun (hanya menggambar diagram), tanpa GPU.
Contoh:
  python 22d_figure1_workflow.py --config config_cgan.yaml
Keluaran: work_cgan/results/cgan/figures_artikel3_v3/fig1_workflow.png (200 dpi) dan .pdf
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from src.utils import get_dirs, load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config_cgan.yaml")
args = ap.parse_args()
out = get_dirs(load_config(args.config))["work"] / "results" / "cgan" / "figures_artikel3_v3"
out.mkdir(parents=True, exist_ok=True)
have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in have),
                                         "DejaVu Sans"), "font.size": 10.5})
BLUE = "#2a7fd4"
fig, ax = plt.subplots(figsize=(11.8, 6.3))
ax.set_xlim(0, 118); ax.set_ylim(0, 63); ax.axis("off")


def box(x, y, w, h, title, lines, ec="black", ls="-", lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=ec,
                                lw=lw, ls=ls))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontweight="bold", fontsize=11)
    ax.text(x + w / 2, y + h - 6.0, "\n".join(lines), ha="center", va="top", linespacing=1.35)


def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.3, color="black",
                                 shrinkA=0, shrinkB=0))


# baris atas
box(1, 30, 30, 32, "TBX11K, 3 classes",
    ["Normal / Non-TB abnormal", "/ TB (images per class)", "", "train 2,660 / 2,660 / 441",
     "val 380 / 380 / 63", "test 760 / 760 / 126", "", "split identical to", "the previous study"])
box(36, 30, 45, 32, "Generators (shared backbone)",
    ["DCGAN (TB only; previous study)", "cGAN", "cGAN+W", "cGAN+W+SSIM", "cGAN+W+Perc", "cGAN-opt",
     "256 px, 40,000 steps, EMA", "checkpoint: KID + memorization guard"], ec=BLUE)
# sub-box: extended training (added)
ax.add_patch(FancyBboxPatch((38.5, 31.3), 40, 5.0, boxstyle="round,pad=0,rounding_size=0.8", fc="white",
                            ec="0.35", lw=1.2, ls=(0, (4, 2))))
ax.text(58.5, 33.8, "added: cGAN-opt and cGAN+W, 60,000 steps", ha="center", va="center", fontsize=10)
box(87, 44, 30, 18, "Synthetic images", ["2,660 per class", "per generator", "(DCGAN: TB only)"])
arrow((31, 46), (36, 46))
arrow((81, 53), (87, 53))

# baris bawah
box(1, 1, 37, 21, "Image quality (vs. held-out validation)",
    ["FID; KID with 95% bootstrap CI", "precision, recall, density, coverage", "memorization, diversity"])
box(41, 1, 37, 21, "Training utility and fingerprint",
    ["(a) class consistency (20 classifiers)", "(b) TB replaced by synthetic TB", "(cas) all classes synthetic",
     "(c) real-vs-synthetic separability"])
box(82, 1, 35, 21, "Added analyses",
    ["(d) threshold-free TB metrics", "(AUC, sensitivity at fixed", "specificity)", "(e) fingerprint probe",
     "(check b classifiers)"], ec="0.35", ls=(0, (4, 2)), lw=1.4)

# panah: citra sintetis -> kualitas dan kegunaan
ax.plot([102, 102], [44, 27], color="black", lw=1.3)
ax.plot([19.5, 102], [27, 27], color="black", lw=1.3)
arrow((19.5, 27), (19.5, 22))
arrow((59.5, 27), (59.5, 22))
# kegunaan -> analisis tambahan
arrow((78, 11.5), (82, 11.5))

for ext in ("png", "pdf"):
    fig.savefig(out / f"fig1_workflow.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print(f"SELESAI: {out / 'fig1_workflow.png'}")
