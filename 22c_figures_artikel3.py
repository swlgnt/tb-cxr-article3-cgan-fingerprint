#!/usr/bin/env python
"""Langkah A3-8c (artikel 3, 30 Nov 2026): versi 3 dari 22_figures_artikel3.py.

Perubahan dari versi 2: label panel (a) Fig. 4 "TB recall (default threshold)" -> "TB sensitivity (argmax rule)"
(konsistensi istilah dengan artikel 2). Gambar lain dan semua angka tidak berubah. Keluaran ke figures_artikel3_v3.

Versi 2 (22b):

Perubahan dari versi 1 (permintaan pengguna 30 Nov): huruf panel (a), (b), ... diletakkan DI BAWAH tiap grafik
(di bawah label sumbu x), juga untuk Fig. S1 (sebelumnya tanpa huruf). Isi dan angka gambar tidak berubah.
Keluaran ke folder baru figures_artikel3_v2 agar hasil versi 1 tetap ada.

File BARU; 22_figures_artikel3.py dan skrip lain tidak diubah. Hanya membaca hasil yang sudah ada (CPU, kurang dari satu menit).

Sumber (dua folder hasil):
  work_cgan   (--config)   ablasi 40k, DCGAN, cgan_opt_60k
  work_cgan60 (--config60) cgan_w 60k
Per gambar:
  Fig. 2  citra acak (3 per kelas): splits/train_*.csv (asli) dan synthetic/<g>/synthetic.csv
  Fig. 3  KID + IK 95%: results/cgan/bootstrap/ (ablasi 40k), results/cgan/bootstrap_60k/ (cgan_opt_60k),
          work_cgan60/results/cgan/bootstrap/ (cgan_w 60k) -> angka SAMA dengan Tabel 2;
          precision/recall + garis acuan validasi asli: synthetic/<g>/quality_per_class.csv
  Fig. 4  per seed: diagnostics/fingerprint_probe/tb_threshold_free_per_run.csv (keluaran 20b; sumber b dan cas):
          TB recall pada ambang bawaan, sensitivitas TB pada spesifisitas 0,95 (panel baru), macro-F1
  Fig. S1 diagnostics/synthetic_checks/<g>/c_fingerprint.csv: akurasi CV terbaik (semua ciri x model) per kelas,
          versi raw dan matched

Contoh:
  python 22c_figures_artikel3.py --config config_cgan.yaml --config60 config_cgan_ablasi60k.yaml
Keluaran: work_cgan/results/cgan/figures_artikel3_v3/
  fig3_quality.png, fig4_utility.png, figS1_fingerprint.png (300 dpi; juga .pdf); Fig. 2 hanya dengan --only fig2
  figures_sources.txt   file yang dibaca dan generator yang dilewati
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from PIL import Image

from src.utils import get_dirs, load_config

# (kunci generator, label di naskah, folder hasil "40"/"60", folder bootstrap untuk KID)
GENS = [
    ("dcgan", "DCGAN", "40", "bootstrap"),
    ("cgan", "cGAN", "40", "bootstrap"),
    ("cgan_w", "cGAN+W", "40", "bootstrap"),
    ("cgan_w_ssim", "cGAN+W+SSIM", "40", "bootstrap"),
    ("cgan_w_perc", "cGAN+W+Perc", "40", "bootstrap"),
    ("cgan_opt", "cGAN-opt", "40", "bootstrap"),
    ("cgan_opt_60k", "cGAN-opt (60k)", "40", "bootstrap_60k"),
    ("cgan_w", "cGAN+W (60k)", "60", "bootstrap"),
]
HIGHLIGHT = {"cGAN-opt", "cGAN-opt (60k)"}
FIRST_60K = "cGAN-opt (60k)"          # garis pemisah ablasi 40k | pelatihan 60k
CLS_LABEL = {"Normal": "Normal", "Abnormal_nonTB": "Non-TB abnormal", "Abnormal_TB": "TB"}
BLUE, GREY = "#2a7fd4", "0.45"
SEED_FIG2 = 2026


def set_style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in have), "DejaVu Sans")
    plt.rcParams.update({"font.family": fam, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "ytick.left": False, "savefig.dpi": 300})


def color(lab):
    return BLUE if lab in HIGHLIGHT else "black"


def ylabels(ax, labs):
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs)
    for t in ax.get_yticklabels():
        if t.get_text() in HIGHLIGHT:
            t.set_fontweight("bold")
    ax.set_ylim(len(labs) - 0.5, -0.5)


def separator(ax, labs):
    if FIRST_60K in labs:
        ax.axhline(labs.index(FIRST_60K) - 0.5, color="0.75", lw=0.6, ls=(0, (1, 2)))


def letter(ax, i, top=False):
    """Huruf panel di bawah grafik: baris terakhir label sumbu x (ruang diatur otomatis oleh tight_layout)."""
    lab = ax.get_xlabel()
    tag = f"({'abcdefghijkl'[i]})"
    ax.set_xlabel(f"{lab}\n{tag}" if lab else tag, fontsize=9, labelpad=4)


def save(fig, out, name, src):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    src.append(f"-> {out / (name + '.png')}")


# ----------------------------------------------------------------------------- data
class Ctx:
    def __init__(self, cfg40, cfg60):
        self.cfg = cfg40
        self.W = {"40": get_dirs(cfg40)["work"], "60": get_dirs(cfg60)["work"]}
        self.D40 = get_dirs(cfg40)
        self.names = cfg40["data"]["class_names"]
        self.src, self.skip = [], []

    def read(self, path, what):
        if not path.exists():
            self.skip.append(f"{what}: {path} tidak ada")
            return None
        self.src.append(f"{what}: {path}")
        return pd.read_csv(path)


def kid_table(cx):
    rows, cache = [], {}
    for key, lab, w, bdir in GENS:
        p = cx.W[w] / "results" / "cgan" / bdir / "bootstrap_ci.csv"
        if p not in cache:
            cache[p] = cx.read(p, "KID")
        d = cache[p]
        if d is None:
            continue
        d = d[(d["generator"] == key) & (d["metric"] == "kid_vs_val")]
        if d.empty:
            cx.skip.append(f"KID {lab}: tidak ada di {p}")
        for _, r in d.iterrows():
            rows.append({"lab": lab, "cls": r["cls"], "kid": r["value"], "lo": r["ci_lo"], "hi": r["ci_hi"]})
    return pd.DataFrame(rows)


def prdc_table(cx):
    rows = []
    for key, lab, w, _ in GENS:
        d = cx.read(cx.W[w] / "synthetic" / key / "quality_per_class.csv", f"P/R {lab}")
        if d is None:
            continue
        for _, r in d.iterrows():
            rows.append({"lab": lab, "cls": r["cls"], "precision": r["precision"], "recall": r["recall"],
                         "ref_precision": r["ref_val_precision"], "ref_recall": r["ref_val_recall"]})
    return pd.DataFrame(rows)


def utility_table(cx):
    out, base = [], None
    files = {w: cx.read(cx.W[w] / "diagnostics" / "fingerprint_probe" / "tb_threshold_free_per_run.csv",
                        f"utilitas work {w}k") for w in ("40", "60")}
    for key, lab, w, _ in GENS:
        d = files[w]
        if d is None:
            continue
        g = d[(d["generator"] == key) & d["source"].isin(["b", "cas"])].copy()
        if g.empty:
            cx.skip.append(f"utilitas {lab}: tidak ada di file work {w}k")
        g["lab"] = lab
        out.append(g)
    if files["40"] is not None:
        base = files["40"][files["40"]["source"] == "baseline"]
    return (pd.concat(out) if out else pd.DataFrame()), base


def fingerprint_table(cx):
    rows = []
    for key, lab, w, _ in GENS:
        d = cx.read(cx.W[w] / "diagnostics" / "synthetic_checks" / key / "c_fingerprint.csv", f"sidik jari {lab}")
        if d is None:
            continue
        for (cn, ver), g in d.groupby(["cls", "version"]):
            rows.append({"lab": lab, "cls": cn, "version": ver, "acc": g["cv_acc"].max()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Fig. 3
def fig3(cx, out):
    K, P = kid_table(cx), prdc_table(cx)
    if K.empty or P.empty:
        cx.skip.append("Fig. 3 dilewati (KID atau P/R tidak ada)")
        return
    order = [g[1] for g in GENS]
    lo, hi = max(0.0, K["lo"].min() - 0.005), K["hi"].max() + 0.005
    ticks = np.arange(np.ceil(lo / 0.02) * 0.02, hi, 0.02)
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.6), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    i = 0
    for r, cn in enumerate(cx.names):
        labs = [l for l in order if ((K["lab"] == l) & (K["cls"] == cn)).any()]
        k = K[K["cls"] == cn].set_index("lab")
        p = P[P["cls"] == cn].set_index("lab")
        ax = axes[r, 0]
        for y, l in enumerate(labs):
            c = color(l)
            ax.plot([k.at[l, "lo"], k.at[l, "hi"]], [y, y], color=c, lw=1.4)
            ax.plot(k.at[l, "kid"], y, "o", color=c, mec="white", ms=6)
        ax.set_xlim(lo, hi); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:.2f}" for t in ticks])
        ylabels(ax, labs); separator(ax, labs); letter(ax, i); i += 1
        ax.set_ylabel(CLS_LABEL.get(cn, cn), fontweight="bold", fontsize=10, labelpad=8)
        for j, (m, ref) in enumerate((("precision", "ref_precision"), ("recall", "ref_recall")), start=1):
            ax = axes[r, j]
            for y, l in enumerate(labs):
                if l in p.index:
                    ax.plot(p.at[l, m], y, "o", color=color(l), mec="white", ms=6)
            refv = p[ref].dropna()
            if len(refv):
                ax.axvline(refv.iloc[0], color=GREY, ls="--", lw=0.9)
            ax.set_xlim(-0.02, 1.02)
            ax.set_yticks(range(len(labs))); ax.set_yticklabels([]); ax.set_ylim(len(labs) - 0.5, -0.5)
            separator(ax, labs); letter(ax, i); i += 1
    for j, t in enumerate(("KID vs. validation\n(lower is better)", "Precision\n(fidelity)", "Recall\n(diversity)")):
        axes[0, j].set_title(t, fontsize=9)
    fig.tight_layout(h_pad=1.0)
    save(fig, out, "fig3_quality", cx.src)


# ----------------------------------------------------------------------------- Fig. 4
def fig4(cx, out):
    U, base = utility_table(cx)
    if U.empty:
        cx.skip.append("Fig. 4 dilewati (tb_threshold_free_per_run.csv tidak ada)")
        return
    order = [g[1] for g in GENS if g[1] in set(U["lab"])]
    panels = (("sens_default", "TB sensitivity (argmax rule)"),
              ("sens_at_spec95", "TB sensitivity at 95% specificity"),
              ("macro_f1", "Macro-F1"))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 0.42 * len(order) + 1.3), sharey=True)
    for j, (m, t) in enumerate(panels):
        ax = axes[j]
        for y, l in enumerate(order):
            c = color(l)
            g = U[U["lab"] == l]
            means = {}
            for s, mk, fill, dy in (("b", "s", "white", -0.22), ("cas", "o", c, 0.22)):
                v = g.loc[g["source"] == s, m].dropna()
                if v.empty:
                    continue
                means[s] = v.mean()
                ax.plot(v, np.full(len(v), y + dy), mk, ms=3.2, mfc=fill, mec=c, mew=0.7, ls="none")
                ax.plot(means[s], y, mk, ms=7, mfc=fill, mec=c, mew=1.1, ls="none", zorder=3)
            if len(means) == 2:
                ax.plot([means["b"], means["cas"]], [y, y], color=c, lw=0.8, zorder=2)
        if base is not None and m in base:
            ax.axvline(base[m].mean(), color="0.3", lw=1.0)
        ax.set_xlim(-0.02, 1.02); ax.set_xlabel(t, fontsize=8.5)
        separator(ax, order); letter(ax, j)
        if j == 0:
            ylabels(ax, order)
    h = [plt.Line2D([], [], marker="s", ls="none", mfc="white", mec="black", ms=6, label="(b) synthetic TB only"),
         plt.Line2D([], [], marker="o", ls="none", color="black", ms=6, label="(cas) all classes synthetic"),
         plt.Line2D([], [], color="0.3", lw=1.0, label="real-data baseline")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.02), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "fig4_utility", cx.src)


# ----------------------------------------------------------------------------- Fig. S1
def figs1(cx, out):
    F = fingerprint_table(cx)
    if F.empty:
        cx.skip.append("Fig. S1 dilewati (c_fingerprint.csv tidak ada)")
        return
    order = [g[1] for g in GENS if g[1] in set(F["lab"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 0.42 * len(order) + 1.3), sharey=True)
    for j, cn in enumerate(cx.names):
        ax = axes[j]
        f = F[F["cls"] == cn]
        for y, l in enumerate(order):
            for ver, mk, fill, dy in (("raw", "s", "white", -0.14), ("matched", "o", "black", 0.14)):
                v = f.loc[(f["lab"] == l) & (f["version"] == ver), "acc"]
                if len(v):
                    ax.plot(v.iloc[0], y + dy, mk, ms=6, mfc=fill, mec="black", mew=1.0)
        ax.axvline(0.5, color=GREY, ls=":", lw=0.9); ax.axvline(0.9, color=GREY, ls="--", lw=0.9)
        ax.set_xlim(0.45, 1.02); ax.set_xticks([0.6, 0.8, 1.0])
        ax.set_title(CLS_LABEL.get(cn, cn), fontweight="bold", fontsize=9)
        ax.set_xlabel("Real-vs-synthetic\nCV accuracy", fontsize=8.5)
        separator(ax, order); letter(ax, j)
        if j == 0:
            ylabels(ax, order)
    h = [plt.Line2D([], [], marker="s", ls="none", mfc="white", mec="black", ms=6, label="raw"),
         plt.Line2D([], [], marker="o", ls="none", color="black", ms=6, label="matched pipeline")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.03), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "figS1_fingerprint", cx.src)


# ----------------------------------------------------------------------------- Fig. 2
def fig2(cx, out, k=3):
    cfg = cx.cfg
    design, ratio = cfg["imbalance"]["design"], str(cfg["cgan_study"].get("ratio", "orig"))
    tr = cx.read(cx.D40["splits"] / f"train_{design}_r{ratio}.csv", "citra asli")
    if tr is None:
        cx.skip.append("Fig. 2 dilewati (split latih tidak ada)")
        return
    pcol = "path_cached" if "path_cached" in tr else "path"
    rows = [("Real", {c: tr.loc[tr["label"] == c, pcol].tolist() for c in range(len(cx.names))})]
    for key, lab, w, _ in GENS:
        sdir = cx.W[w] / "synthetic" / key
        s = cx.read(sdir / "synthetic.csv", f"citra {lab}")
        if s is None:
            continue
        paths = {}
        for c in range(len(cx.names)):
            ps = s.loc[s["label"] == c, "path"].tolist()
            paths[c] = [p if Path(p).is_absolute() else str(sdir / p) for p in ps]
        rows.append((lab, paths))
    nc = len(cx.names)
    fig, axes = plt.subplots(len(rows), nc * k, figsize=(1.0 * nc * k + 1.3, 1.05 * len(rows) + 0.3),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.08})
    for i, (lab, paths) in enumerate(rows):
        for c in range(nc):
            ps = paths.get(c, [])
            rng = np.random.default_rng(SEED_FIG2 + 10 * c + i)
            sel = rng.choice(len(ps), min(k, len(ps)), replace=False) if ps else []
            for j in range(k):
                ax = axes[i, c * k + j]
                ax.axis("off")
                if j < len(sel):
                    with Image.open(ps[sel[j]]) as im:
                        ax.imshow(im.convert("L").resize((256, 256)), cmap="gray", vmin=0, vmax=255)
                elif not ps and j == k // 2:
                    ax.text(0.5, 0.5, "n/a", ha="center", va="center", color=GREY, fontsize=11,
                            transform=ax.transAxes)
            if i == 0:
                axes[0, c * k + k // 2].set_title(CLS_LABEL.get(cx.names[c], cx.names[c]), fontweight="bold",
                                                  fontsize=10)
        axes[i, 0].text(-0.08, 0.5, lab, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=10,
                        fontweight="bold" if lab in HIGHLIGHT else "normal")
    save(fig, out, "fig2_samples", cx.src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--config60", default="config_cgan_ablasi60k.yaml")
    ap.add_argument("--only", default="", help="mis. fig3,fig4 (default fig4)")
    args = ap.parse_args()
    set_style()
    cx = Ctx(load_config(args.config), load_config(args.config60))
    out = cx.W["40"] / "results" / "cgan" / "figures_artikel3_v3"
    out.mkdir(parents=True, exist_ok=True)
    todo = {"fig2": fig2, "fig3": fig3, "fig4": fig4, "figS1": figs1}
    only = [x.strip() for x in args.only.split(",") if x.strip()] or ["fig4"]
    for name in only:
        todo[name](cx, out)
    txt = ["Sumber gambar artikel 3 (22c_figures_artikel3.py)", ""] + cx.src + ["", "Dilewati / tidak ada:"] + \
          (cx.skip or ["(tidak ada)"])
    (out / "figures_sources.txt").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt))
    print(f"\nSELESAI: {out}")


if __name__ == "__main__":
    main()
