#!/usr/bin/env python
"""Langkah A3-8: gambar naskah artikel 3 sesuai ketentuan Journal of Medical Imaging (SPIE).

Ketentuan JMI yang diterapkan:
  * lebar 6,75 in (satu kolom penuh) atau 3,3125 in (setengah halaman); teks >= 8 pt; garis >= 0,5 pt
  * latar putih, TANPA garis grid dan tanpa latar berarsir
  * identitas TIDAK bergantung pada warna: generator dibedakan oleh POSISI (sumbu y) dan bentuk penanda,
    sehingga gambar tetap terbaca dalam grayscale
  * setiap gambar disimpan sebagai PDF (vektor) dan PNG (600 ppi; diturunkan otomatis bila > 3 MB)
  * keterangan gambar TIDAK di dalam file gambar: draf keterangan ditulis ke figure_captions.md

Gambar:
  Fig1_workflow       alur penelitian (data -> generator -> pembangkitan -> evaluasi)
  Fig2_samples        contoh citra asli dan sintetis: kolom = kelas (3 citra/kelas), baris = sumber
  Fig3_quality        KID (IK 95% bootstrap), precision, recall per kelas x generator
  Fig4_utility        kontras uji (b) vs (cas): TB recall dan macro-F1 pada test set asli, per seed
  FigS1_fingerprint   (suplemen) akurasi pembeda asli vs sintetis, raw dan matched

Prasyarat: 16_quality_cgan.py, 17_synthetic_checks_cgan.py (a, b, cas, c), 19_bootstrap_quality_cgan.py.
Contoh:
  python 20_figures_artikel3.py --config config_cgan.yaml
Keluaran: work_cgan/results/cgan/figures_jmi/
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

from src.dataset import load_synthetic  # noqa: E402
from src.utils import get_dirs, get_logger, load_config  # noqa: E402

ORDER = ["dcgan", "cgan", "cgan_w", "cgan_w_ssim", "cgan_w_perc", "cgan_opt", "cgan_ssim_perc"]
LABEL = {"dcgan": "DCGAN", "cgan": "cGAN", "cgan_w": "cGAN+W", "cgan_w_ssim": "cGAN+W+SSIM",
         "cgan_w_perc": "cGAN+W+Perc", "cgan_opt": "cGAN-opt", "cgan_ssim_perc": "cGAN+SSIM+Perc"}
CLS_LABEL = {"Normal": "Normal", "Abnormal_nonTB": "Non-TB abnormal", "Abnormal_TB": "TB"}
INK, MUTED, ACCENT = "#0b0b0b", "#6b6a66", "#2a78d6"   # teks/garis, sekunder, penekanan cGAN-opt
FULL_W, HALF_W = 6.75, 3.3125
MAX_BYTES = 3 * 1024 * 1024


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.0, "axes.grid": False, "axes.facecolor": "white", "figure.facecolor": "white",
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    })


def save(fig, out, name, log):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    for dpi in (600, 450, 300):
        f = out / f"{name}.png"
        fig.savefig(f, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        if f.stat().st_size <= MAX_BYTES:
            break
    plt.close(fig)
    log.info(f"  {name}: PDF + PNG {dpi} ppi ({f.stat().st_size / 1e6:.1f} MB)")


def gen_order(gens):
    return [g for g in ORDER if g in gens] + sorted(g for g in gens if g not in ORDER)


def label_dot_axis(ax, gens, highlight="cgan_opt"):
    ax.set_yticks(range(len(gens)))
    ax.set_yticklabels([LABEL.get(g, g) for g in gens])
    for t, g in zip(ax.get_yticklabels(), gens):
        if g == highlight:
            t.set_fontweight("bold")
    ax.set_ylim(len(gens) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


# ----------------------------------------------------------------------------- Fig 1
def fig_workflow(cfg, D, gens, out, log):
    names = cfg["data"]["class_names"]
    summ = pd.read_csv(D["splits"] / "split_summary.csv", index_col=0)
    tr = summ.loc["train"]
    n_tr = " / ".join(f"{int(tr[c]):,}" for c in names)
    n_va = " / ".join(f"{int(summ.loc['val'][c]):,}" for c in names)
    n_te = " / ".join(f"{int(summ.loc['test'][c]):,}" for c in names)
    gc = cfg["gan"]
    n_gen = int(cfg.get("cgan_generate", {}).get("n_per_class", 2660))
    variants = [LABEL.get(g, g) for g in gens if g != "dcgan"]

    H = 3.35
    fig = plt.figure(figsize=(FULL_W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FULL_W); ax.set_ylim(0, H); ax.axis("off")

    def box(x, y, w, h, title, body, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", lw=0.8,
                                    ec=ACCENT if bold else INK, fc="white"))
        ax.text(x + w / 2, y + h - 0.08, title, ha="center", va="top", fontsize=8, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.33, body, ha="center", va="top", fontsize=8, linespacing=1.3)

    def arrow(x1, y1, x2, y2, head=True):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>" if head else "-", mutation_scale=8,
                                     lw=0.8, color=INK, shrinkA=0, shrinkB=0))

    top_y, top_h = 1.5, 1.8
    box(0.02, top_y, 1.75, top_h, "TBX11K, 3 classes",
        "Normal / Non-TB abnormal\n/ TB (images per class)\n\n"
        f"train {n_tr}\nval {n_va}\ntest {n_te}\n\nsplit identical to\nthe previous study")
    box(2.07, top_y, 2.55, top_h, "Generators (shared backbone)",
        "DCGAN (TB only; previous study)\n" + "\n".join(variants) +
        f"\n{gc['img_size']} px, {gc['steps']:,} steps, EMA\ncheckpoint: mean KID\n+ memorization guard", bold=True)
    box(4.92, top_y + 0.85, 1.81, top_h - 0.85, "Synthetic images",
        f"{n_gen:,} per class\nper generator\n(DCGAN: TB only)")
    bot_h = 1.0
    box(0.02, 0.02, 3.2, bot_h, "Image quality (vs. held-out validation)",
        "FID; KID with 95% bootstrap CI\nprecision, recall, density, coverage\nmemorization, diversity")
    box(3.52, 0.02, 3.21, bot_h, "Training utility and fingerprint",
        "(a) class consistency (20 classifiers)\n(b) TB replaced by synthetic TB\n"
        "(cas) all classes synthetic\n(c) real-vs-synthetic separability")
    mid = top_y + top_h / 2
    arrow(1.77, mid, 2.07, mid)
    arrow(4.62, top_y + 0.85 + (top_h - 0.85) / 2, 4.92, top_y + 0.85 + (top_h - 0.85) / 2)
    cx, cy = 4.92 + 1.81 / 2, (bot_h + 0.02 + top_y) / 2 + 0.05
    arrow(cx, top_y + 0.85, cx, cy, head=False)
    ax.plot([1.62, cx], [cy, cy], color=INK, lw=0.8)
    arrow(1.62, cy, 1.62, bot_h + 0.02)
    arrow(5.13, cy, 5.13, bot_h + 0.02)
    save(fig, out, "Fig1_workflow", log)


# ----------------------------------------------------------------------------- Fig 2
def fig_samples(cfg, D, gens, out, log, k=3, seed=7):
    names = cfg["data"]["class_names"]
    design, ratio = cfg["imbalance"]["design"], str(cfg["cgan_study"].get("ratio", "orig"))
    tr = pd.read_csv(D["splits"] / f"train_{design}_r{ratio}.csv")
    pcol = "path_cached" if "path_cached" in tr else "path"
    rows = ["real"] + gens
    syn = {g: load_synthetic(str(D["work"] / "synthetic" / g / "synthetic.csv"), names) for g in gens}
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(rows), k * len(names), figsize=(FULL_W, 0.78 * len(rows) + 0.3),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.06})
    for c, cn in enumerate(names):
        for r, src in enumerate(rows):
            if src == "real":
                paths = tr.loc[tr["label"] == c, pcol].tolist()
            else:
                s = syn[src][syn[src]["label"] == c]
                paths = s["path"].tolist()
            pick = rng.choice(len(paths), min(k, len(paths)), replace=False) if paths else []
            for j in range(k):
                ax = axes[r, c * k + j]
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if j < len(pick):
                    with Image.open(paths[pick[j]]) as im:
                        ax.imshow(im.convert("L").resize((256, 256), Image.BICUBIC), cmap="gray", vmin=0, vmax=255)
                elif j == 1:
                    ax.text(0.5, 0.5, "n/a", ha="center", va="center", fontsize=8, color=MUTED, transform=ax.transAxes)
                if r == 0 and j == 1:
                    ax.set_title(CLS_LABEL.get(cn, cn), fontsize=8, fontweight="bold", pad=3)
                if c == 0 and j == 0:
                    ax.set_ylabel("Real" if src == "real" else LABEL.get(src, src), fontsize=8, rotation=0,
                                  ha="right", va="center", labelpad=4,
                                  fontweight="bold" if src == "cgan_opt" else "normal")
    save(fig, out, "Fig2_samples", log)


# ----------------------------------------------------------------------------- Fig 3
def fig_quality(cfg, D, gens, out, log):
    names = cfg["data"]["class_names"]
    boot = pd.read_csv(D["work"] / "results" / "cgan" / "bootstrap" / "bootstrap_ci.csv")
    kid = boot[boot["metric"] == "kid_vs_val"]
    q = {g: json.loads((D["work"] / "synthetic" / g / "quality_report.json").read_text(encoding="utf-8"))["per_class"]
         for g in gens}
    cols = [("kid", "KID vs. validation\n(lower is better)"), ("precision", "Precision\n(fidelity)"),
            ("recall", "Recall\n(diversity)")]
    fig, axes = plt.subplots(len(names), 3, figsize=(FULL_W, 1.55 * len(names) + 0.5), sharey="row")
    kk = kid[kid["generator"].isin(gens)]
    lo_all, hi_all = float(np.nanmin(kk[["value", "ci_lo"]].min())), float(np.nanmax(kk[["value", "ci_hi"]].max()))
    pad = 0.05 * (hi_all - lo_all if hi_all > lo_all else 1e-3)
    kid_lim = (max(0.0, lo_all - pad), hi_all + pad)   # sumbu KID sama untuk semua kelas
    for r, cn in enumerate(names):
        gs = [g for g in gens if cn in q[g]]
        for cidx, (key, title) in enumerate(cols):
            ax = axes[r, cidx]
            for i, g in enumerate(gs):
                col = ACCENT if g == "cgan_opt" else INK
                if key == "kid":
                    row = kid[(kid["generator"] == g) & (kid["cls"] == cn)]
                    if row.empty:
                        continue
                    v, lo, hi = row.iloc[0][["value", "ci_lo", "ci_hi"]]
                    ax.plot([lo, hi], [i, i], color=col, lw=1.0, solid_capstyle="butt")
                    ax.plot(v, i, "o", ms=4.5, color=col, mec="white", mew=0.6)
                else:
                    ax.plot(q[g][cn][key], i, "o", ms=4.5, color=col, mec="white", mew=0.6)
            if key != "kid":
                refs = [q[g][cn].get(f"ref_val_{key}") for g in gs]
                refs = [v for v in refs if v is not None and np.isfinite(v)]
                ref = refs[0] if refs else None
                if ref is not None:
                    ax.axvline(ref, color=MUTED, lw=0.6, ls=(0, (3, 2)))
                ax.set_xlim(-0.02, 1.02)
            else:
                ax.set_xlim(*kid_lim)
            if cidx == 0:
                label_dot_axis(ax, gs)
                ax.text(-0.62, 0.5, CLS_LABEL.get(cn, cn), transform=ax.transAxes, rotation=90, ha="center",
                        va="center", fontsize=8, fontweight="bold")
            else:
                ax.tick_params(axis="y", length=0)
                ax.spines["left"].set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=8)
            ax.text(0.98, 0.02, f"({chr(97 + r * 3 + cidx)})", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=8, color=MUTED)
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    save(fig, out, "Fig3_quality", log)


# ----------------------------------------------------------------------------- Fig 4
def _checks(D, g, kind):
    f = D["work"] / "diagnostics" / "synthetic_checks" / g / ("b_tstr.csv" if kind == "b" else "cas.csv")
    return pd.read_csv(f) if f.exists() else None


def fig_utility(cfg, D, gens, out, log):
    gs = [g for g in gens if _checks(D, g, "b") is not None or _checks(D, g, "cas") is not None]
    if not gs:
        log.warning("  Fig4_utility dilewati: belum ada b_tstr.csv / cas.csv")
        return
    panels = [("tb_recall", "TB recall (real test set)"), ("macro_f1", "Macro-F1 (real test set)")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 0.42 * len(gs) + 1.0), sharey=True)
    for ax, (m, xlabel) in zip(axes, panels):
        base = []
        for i, g in enumerate(gs):
            col = ACCENT if g == "cgan_opt" else INK
            pts = {}
            for kind in ("b", "cas"):
                df = _checks(D, g, kind)
                if df is not None and f"syn_{m}" in df:
                    pts[kind] = df[f"syn_{m}"].to_numpy(dtype=float)
                    base.extend(df[f"real_{m}"].dropna().tolist())
            if "b" in pts and "cas" in pts:   # dumbbell: rata-rata seed (b) -> (cas)
                ax.plot([pts["b"].mean(), pts["cas"].mean()], [i, i], color=MUTED, lw=1.0, zorder=1)
            if "b" in pts:                    # seed individual di atas garis, rata-rata di garis
                ax.plot(pts["b"], np.full(len(pts["b"]), i - 0.24), "s", ms=3, mfc="white", mec=INK, mew=0.6)
                ax.plot(pts["b"].mean(), i, "s", ms=6, mfc="white", mec=INK, mew=1.0, zorder=3)
            if "cas" in pts:                  # seed individual di bawah garis
                ax.plot(pts["cas"], np.full(len(pts["cas"]), i + 0.24), "o", ms=3, mfc=col, mec=col)
                ax.plot(pts["cas"].mean(), i, "o", ms=6, mfc=col, mec="white", mew=0.7, zorder=3)
        if base:
            ax.axvline(float(np.mean(base)), color=INK, lw=0.8, zorder=0)
        ax.set_xlim(0, 1.02)
        ax.set_xlabel(xlabel)
    label_dot_axis(axes[0], gs)
    axes[1].tick_params(axis="y", length=0)
    axes[1].spines["left"].set_visible(False)
    hs = [plt.Line2D([], [], ls="", marker="s", ms=6, mfc="white", mec=INK, label="(b) synthetic TB only"),
          plt.Line2D([], [], ls="", marker="o", ms=6, mfc=INK, mec="white", label="(cas) all classes synthetic"),
          plt.Line2D([], [], color=INK, lw=0.8, marker="|", ms=0, label="real-data baseline")]
    fig.legend(handles=hs, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.05),
               handlelength=1.2, columnspacing=1.4)
    fig.tight_layout()
    save(fig, out, "Fig4_utility", log)


# ----------------------------------------------------------------------------- Fig S1
def fig_fingerprint(cfg, D, gens, out, log):
    names = cfg["data"]["class_names"]
    rows = []
    for g in gens:
        f = D["work"] / "diagnostics" / "synthetic_checks" / g / "synthetic_checks_report.json"
        if f.exists():
            c = json.loads(f.read_text(encoding="utf-8")).get("c") or {}
            for cn, d in c.items():
                for v in ("raw", "matched"):
                    if v in d:
                        rows.append({"generator": g, "cls": cn, "version": v, "acc": d[v]["max_cv_acc"]})
    if not rows:
        log.warning("  FigS1_fingerprint dilewati: belum ada hasil uji (c)")
        return
    df = pd.DataFrame(rows)
    thr = float(cfg.get("cgan_checks", {}).get("c_strong_acc", 0.90))
    fig, axes = plt.subplots(1, len(names), figsize=(FULL_W, 0.36 * len(gens) + 0.9), sharey=True)
    for ax, cn in zip(axes, names):
        for i, g in enumerate(gens):
            s = df[(df["generator"] == g) & (df["cls"] == cn)]
            for v, mk, dy in (("raw", "s", -0.14), ("matched", "o", 0.14)):
                x = s.loc[s["version"] == v, "acc"]
                if len(x):
                    ax.plot(x.iloc[0], i + dy, mk, ms=4.5, mfc="white" if v == "raw" else INK, mec=INK, mew=0.7)
        ax.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (1, 2)))
        ax.axvline(thr, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        ax.set_xlim(0.45, 1.02)
        ax.set_title(CLS_LABEL.get(cn, cn), fontsize=8, fontweight="bold")
        ax.set_xlabel("Real-vs-synthetic\nCV accuracy")
    label_dot_axis(axes[0], gens)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    h1 = plt.Line2D([], [], ls="", marker="s", ms=4.5, mfc="white", mec=INK, label="raw")
    h2 = plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc=INK, mec=INK, label="matched pipeline")
    fig.legend(handles=[h1, h2], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.07))
    fig.tight_layout()
    save(fig, out, "FigS1_fingerprint", log)


# ----------------------------------------------------------------------------- keterangan
def captions(cfg, D, gens, out):
    B = None
    info = D["work"] / "results" / "cgan" / "bootstrap" / "bootstrap_info.json"
    if info.exists():
        B = json.loads(info.read_text(encoding="utf-8")).get("B")
    seeds = cfg.get("cgan_checks", {}).get("tstr_seeds", [42, 43, 44])
    model = cfg.get("cgan_checks", {}).get("tstr_model", "resnet50")
    names = ", ".join(LABEL.get(g, g) for g in gens)
    txt = f"""# Draft figure captions (Journal of Medical Imaging: captions go in the manuscript, not in the image files)

**Fig. 1** Study workflow. All conditional generators share the DCGAN backbone of the previous study and differ only
in class conditioning and loss terms (W, Wasserstein loss with gradient penalty; SSIM, structural similarity loss;
Perc, perceptual loss). Synthetic images were evaluated against held-out validation images and by four
training-utility and fingerprint checks with thresholds fixed before the results were inspected.

**Fig. 2** Randomly selected real and synthetic chest radiographs (256 x 256 px) for each class. Rows: real
training images and each generator ({names}). DCGAN was trained on TB images only (n/a for the other classes).

**Fig. 3** Image quality per class. (a, d, g) Kernel inception distance (KID) against held-out validation images;
dots are point estimates and horizontal lines 95% bootstrap confidence intervals (common axis across classes) (B = {B or 'N'}, resampling both
synthetic and real images). (b, e, h) Precision and (c, f, i) recall (k = 5 nearest neighbors in Inception
feature space); dashed lines mark the value obtained when real validation images are scored as if they were
synthetic (reference; sample sizes differ). cGAN-opt (W + SSIM + Perc) is highlighted.

**Fig. 4** Training utility of synthetic images, evaluated on the real test set with {model} ({len(seeds)} seeds).
Open squares: real TB training images replaced by the same number of synthetic TB images, real images kept for
the other classes (check b). Filled circles: all classes replaced by synthetic images (check cas). Small markers
are individual seeds (squares above, circles below each row); large markers are seed means; the vertical line is
the real-data baseline (same architecture and seeds trained on real images only).

**Fig. S1** Real-versus-synthetic separability (check c): best five-fold cross-validated accuracy of simple
classifiers (intensity statistics, 16 x 16 and 32 x 32 thumbnails, image border) distinguishing real from
synthetic images of the same class. Open squares: real images from the 320-px cache (raw); filled circles: real
images re-rendered to 256-px PNG with the generator's own preprocessing (matched). Dotted line: chance (0.5);
dashed line: pre-specified threshold for a strong fingerprint ({cfg.get('cgan_checks', {}).get('c_strong_acc', 0.90)}).
"""
    (out / "figure_captions.md").write_text(txt, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--only", default="", help="subset: fig1,fig2,fig3,fig4,figs1")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    out = D["work"] / "results" / "cgan" / "figures_jmi"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("cfig", str(D["logs"] / "20_figures_artikel3.log"))
    setup_style()
    gens = gen_order([p.parent.name for p in (D["work"] / "synthetic").glob("*/quality_per_class.csv")])
    if not gens:
        raise SystemExit("Belum ada generator dengan quality_per_class.csv (jalankan 16_quality_cgan.py).")
    only = {s.strip().lower() for s in args.only.split(",") if s.strip()}
    log.info(f"Generator: {', '.join(gens)} -> {out}")
    jobs = [("fig1", fig_workflow), ("fig2", fig_samples), ("fig3", fig_quality), ("fig4", fig_utility),
            ("figs1", fig_fingerprint)]
    for key, fn in jobs:
        if only and key not in only:
            continue
        if key == "fig3" and not (D["work"] / "results" / "cgan" / "bootstrap" / "bootstrap_ci.csv").exists():
            log.warning("  Fig3_quality dilewati: jalankan 19_bootstrap_quality_cgan.py dulu")
            continue
        fn(cfg, D, gens, out, log)
    captions(cfg, D, gens, out)
    log.info(f"SELESAI. Draf keterangan gambar: {out / 'figure_captions.md'}")


if __name__ == "__main__":
    main()
