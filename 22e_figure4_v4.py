#!/usr/bin/env python
"""Langkah A3-8e (artikel 3, 1 Des 2026): Fig. 4 versi 4 (Revisi 5, tanggapan review minor #4 dan bagian 5).

Perubahan dari Fig. 4 versi 3 (22c_figures_artikel3.py):
  * Penanda besar panel (b) "TB sensitivity at 95% specificity" = MEDIAN tiga seed (sama dengan Tabel 4 dan
    Bagian 2.7: metrik bebas ambang dilaporkan sebagai median). Panel (a) dan (c) tetap RATA-RATA seed, karena
    aturan pra-spesifikasi (Tabel 3) memakai rata-rata seed.
  * Garis putus-putus ambang pra-spesifikasi 0,80 x dan 0,50 x baseline di panel (a) (berlaku untuk uji b) dan
    panel (c) (berlaku untuk uji cas).
  * Garis baseline: statistik yang sama dengan panel (rata-rata di a/c, median di b).
Data dan semua angka lain tidak berubah. File BARU; 22, 22b, 22c tidak diubah. CPU, beberapa detik.

Sumber: <work_dir>/diagnostics/fingerprint_probe/tb_threshold_free_per_run.csv (keluaran 20b) dari
  work_cgan   (--config)   ablasi 40k, DCGAN, cgan_opt_60k
  work_cgan60 (--config60) cgan_w 60k
Hanya sumber "b" dan "cas" (run asli); run ulang probe (b_rerun) TIDAK dipakai, sama dengan versi 3.

Contoh (PC 1, folder D:\\Penelitian\\tb_imbalance_study):
  python 22e_figure4_v4.py --config config_cgan.yaml --config60 config_cgan_ablasi60k.yaml
Keluaran: work_cgan/results/cgan/figures_artikel3_v4/fig4_utility.png (+ .pdf, figures_sources.txt)

Tanpa config (mis. untuk uji): --per40 <csv> --per60 <csv> --out <folder>
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

GENS = [
    ("dcgan", "DCGAN", "40"),
    ("cgan", "cGAN", "40"),
    ("cgan_w", "cGAN+W", "40"),
    ("cgan_w_ssim", "cGAN+W+SSIM", "40"),
    ("cgan_w_perc", "cGAN+W+Perc", "40"),
    ("cgan_opt", "cGAN-opt", "40"),
    ("cgan_opt_60k", "cGAN-opt (60k)", "40"),
    ("cgan_w", "cGAN+W (60k)", "60"),
]
HIGHLIGHT = {"cGAN-opt", "cGAN-opt (60k)"}
FIRST_60K = "cGAN-opt (60k)"
BLUE = "#2a7fd4"
GOOD, POOR = 0.80, 0.50          # ambang relatif pra-spesifikasi (config_cgan.yaml: b_*_rel_recall, cas_*_rel_f1)
# (kolom, label sumbu, statistik penanda besar, ambang relatif berlaku untuk uji)
PANELS = (("sens_default", "TB sensitivity (argmax rule)", "mean", "b"),
          ("sens_at_spec95", "TB sensitivity at 95% specificity", "median", None),
          ("macro_f1", "Macro-F1", "mean", "cas"))


def set_style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in have), "DejaVu Sans")
    plt.rcParams.update({"font.family": fam, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "ytick.left": False, "savefig.dpi": 300})
    return fam


def color(lab):
    return BLUE if lab in HIGHLIGHT else "black"


def stat(v, how):
    return float(v.median()) if how == "median" else float(v.mean())


def load(per40, per60, src):
    files = {}
    for w, p in (("40", per40), ("60", per60)):
        if p is not None and Path(p).exists():
            files[w] = pd.read_csv(p); src.append(f"utilitas work {w}k: {p}")
        else:
            src.append(f"TIDAK ADA: utilitas work {w}k: {p}")
    out = []
    for key, lab, w in GENS:
        d = files.get(w)
        if d is None:
            continue
        g = d[(d["generator"] == key) & d["source"].isin(["b", "cas"])].copy()
        g["lab"] = lab
        out.append(g)
    base = files["40"][files["40"]["source"] == "baseline"] if "40" in files else None
    return pd.concat(out), base


def fig4(U, base, out, src):
    order = [g[1] for g in GENS if g[1] in set(U["lab"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 0.42 * len(order) + 1.45), sharey=True)
    for j, (m, title, how, rule_for) in enumerate(PANELS):
        ax = axes[j]
        for y, l in enumerate(order):
            c = color(l)
            g = U[U["lab"] == l]
            big = {}
            for s, mk, fill, dy in (("b", "s", "white", -0.22), ("cas", "o", c, 0.22)):
                v = g.loc[g["source"] == s, m].dropna()
                if v.empty:
                    continue
                big[s] = stat(v, how)
                ax.plot(v, np.full(len(v), y + dy), mk, ms=3.2, mfc=fill, mec=c, mew=0.7, ls="none")
                ax.plot(big[s], y, mk, ms=7, mfc=fill, mec=c, mew=1.1, ls="none", zorder=3)
            if len(big) == 2:
                ax.plot([big["b"], big["cas"]], [y, y], color=c, lw=0.8, zorder=2)
        if base is not None and m in base:
            b0 = stat(base[m].dropna(), how)
            ax.axvline(b0, color="0.3", lw=1.0)
            if rule_for:
                for f in (GOOD, POOR):
                    ax.axvline(f * b0, color="0.45", lw=0.8, ls=(0, (4, 2)))
                    ax.text(f * b0, -0.62, f"{f:.2f}×", ha="center", va="bottom", fontsize=7, color="0.35")
                src.append(f"panel {m}: baseline {how} {b0:.4f}; ambang {GOOD}x={GOOD * b0:.4f}, "
                           f"{POOR}x={POOR * b0:.4f} (uji {rule_for})")
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel(f"{title}\n({'abc'[j]})", fontsize=8.5, labelpad=4)
        if FIRST_60K in order:
            ax.axhline(order.index(FIRST_60K) - 0.5, color="0.75", lw=0.6, ls=(0, (1, 2)))
        if j == 0:
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels(order)
            for t in ax.get_yticklabels():
                if t.get_text() in HIGHLIGHT:
                    t.set_fontweight("bold")
        ax.set_ylim(len(order) - 0.5, -0.75)
    h = [plt.Line2D([], [], marker="s", ls="none", mfc="white", mec="black", ms=6, label="(b) synthetic TB only"),
         plt.Line2D([], [], marker="o", ls="none", color="black", ms=6, label="(cas) all classes synthetic"),
         plt.Line2D([], [], color="0.3", lw=1.0, label="real-data baseline"),
         plt.Line2D([], [], color="0.45", lw=0.8, ls=(0, (4, 2)), label="pre-specified thresholds")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 1.02), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig4_utility.{ext}", bbox_inches="tight")
    plt.close(fig)
    src.append(f"-> {out / 'fig4_utility.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--config60", default="config_cgan_ablasi60k.yaml")
    ap.add_argument("--per40", default=None)
    ap.add_argument("--per60", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    fam = set_style()
    src = [f"Sumber Fig. 4 versi 4 (22e_figure4_v4.py); huruf: {fam}", ""]
    if a.per40:
        per40, per60, out = a.per40, a.per60, Path(a.out or ".")
    else:
        from src.utils import get_dirs, load_config
        w40 = get_dirs(load_config(a.config))["work"]
        w60 = get_dirs(load_config(a.config60))["work"]
        rel = Path("diagnostics") / "fingerprint_probe" / "tb_threshold_free_per_run.csv"
        per40, per60 = w40 / rel, w60 / rel
        out = Path(a.out) if a.out else w40 / "results" / "cgan" / "figures_artikel3_v4"
    out.mkdir(parents=True, exist_ok=True)
    U, base = load(per40, per60, src)
    fig4(U, base, out, src)
    (out / "figures_sources.txt").write_text("\n".join(src), encoding="utf-8")
    print("\n".join(src))
    print(f"\nSELESAI: {out}")


if __name__ == "__main__":
    main()
