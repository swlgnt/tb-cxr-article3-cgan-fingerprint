#!/usr/bin/env python
"""Langkah A3-4: laporan kualitas citra sintetis PER KELAS, untuk SEMUA generator dengan protokol sama
(termasuk DCGAN artikel 1 = generator "dcgan", kelas TB saja).

Per kelas (lihat src/cgan_eval.py):
  FID, KID terhadap citra LATIH dan VALIDASI kelas itu (+ acuan FID asli-vs-asli latih-vs-validasi)
  precision, recall, density, coverage (+ acuan: citra validasi asli diperlakukan sebagai "sintetis")
  memorisasi (fraksi lebih dekat dari p1/p5 jarak validasi asli), SSIM ke citra latih terdekat
  diversitas (SSIM antarpasangan: sintetis vs asli)
Jumlah citra sintetis per kelas = cgan_quality.n_fake_per_class (sampel acak tetap), sama untuk semua
generator.

Keluaran (work_cgan/synthetic/<generator>/):
  quality_report.json, quality_per_class.csv, nearest_neighbors_<kelas>.csv
  fig_real_vs_synthetic.png, fig_nearest_pairs_<kelas>.png, fig_nn_distance.png
Contoh:
  python 16_quality_cgan.py --config config_cgan.yaml --generator cgan_opt
  python 16_quality_cgan.py --config config_cgan.yaml --generator dcgan
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.cgan_eval import class_quality_report  # noqa: E402
from src.dataset import load_synthetic  # noqa: E402
from src.gan_eval import load_uint8  # noqa: E402
from src.tbx11k import restore_cache  # noqa: E402
from src.utils import get_dirs, get_logger, git_info, load_config, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--generator", required=True, help="nama folder di work_cgan/synthetic/ (mis. cgan_opt, dcgan)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    qc = cfg.get("cgan_quality", {})
    name = args.generator
    sdir = D["work"] / "synthetic" / name
    log = get_logger("cqual", str(D["logs"] / f"16_quality_{name}.log"))
    if not (sdir / "synthetic.csv").exists():
        raise SystemExit(f"Tidak ditemukan {sdir / 'synthetic.csv'}. Jalankan 15_generate_cgan.py dulu.")
    restore_cache(cfg, D, log)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = cfg["data"]["class_names"]
    short = cfg["data"]["short_names"]
    S = cfg["gan"]["img_size"]
    design, ratio = cfg["imbalance"]["design"], str(cfg["cgan_study"].get("ratio", "orig"))
    tr = pd.read_csv(D["splits"] / f"train_{design}_r{ratio}.csv")
    va = pd.read_csv(D["splits"] / "val.csv")
    pcol = "path_cached" if "path_cached" in tr else "path"
    syn = load_synthetic(str(sdir / "synthetic.csv"), names).sort_values("image_id").reset_index(drop=True)
    n_fake = int(qc.get("n_fake_per_class", 2000))
    seed = int(cfg["gan"]["seed"])

    reps, rows, figs = {}, [], {}
    nn_all = {}
    for c, cn in enumerate(names):
        pool = syn[syn["label"] == c]
        if pool.empty:
            continue
        pick = pool.iloc[np.sort(np.random.default_rng(seed + c).choice(len(pool), min(n_fake, len(pool)), replace=False))]
        fake = load_uint8(pick["path"], S)
        rtr = tr[tr["label"] == c].sort_values("image_id")
        rva = va[va["label"] == c].sort_values("image_id")
        real_tr = load_uint8(rtr[pcol], S)
        real_va = load_uint8(rva[pcol if pcol in rva else "path"], S) if len(rva) else None
        log.info(f"{cn}: {len(fake)} sintetis vs {len(real_tr)} latih & {0 if real_va is None else len(real_va)} validasi")
        rep, ex = class_quality_report(fake, real_tr, real_va, dev, seed=seed, k=int(qc.get("prdc_k", 5)))
        reps[cn] = rep
        rows.append({"generator": name, "cls": cn, **rep})
        nn = pd.DataFrame({"synthetic_id": pick["image_id"].values,
                           "nearest_train_id": rtr["image_id"].values[ex["nn_idx_fake"]],
                           "feature_dist": ex["nn_dist_fake"], "ssim": ex["ssim_nn"]}).sort_values("feature_dist")
        nn.to_csv(sdir / f"nearest_neighbors_{short[cn]}.csv", index=False)
        nn_all[cn] = ex
        figs[cn] = (real_tr, fake, pick, rtr, nn, rep)
        log.info(f"  FID val {rep.get('fid_vs_val', np.nan):.1f} (acuan asli {rep.get('fid_train_vs_val_reference', np.nan):.1f})"
                 f" | KID val {rep.get('kid_vs_val', np.nan):.4f} | P {rep['precision']:.3f} R {rep['recall']:.3f}"
                 f" D {rep['density']:.3f} C {rep['coverage']:.3f} | dekat-p5 "
                 f"{100 * rep.get('frac_fake_closer_than_real_p5', np.nan):.1f}% | diversitas SSIM "
                 f"{rep['diversity_pairwise_ssim_fake']:.3f} (asli {rep['diversity_pairwise_ssim_real']:.3f})")
    save_json({"generator": name, "n_fake_per_class": n_fake, "img_size": S, "per_class": reps, **git_info()},
              sdir / "quality_report.json")
    pd.DataFrame(rows).to_csv(sdir / "quality_per_class.csv", index=False)

    # ---------------- gambar
    rng = np.random.default_rng(0)
    k = 8
    fig, axes = plt.subplots(2 * len(figs), k, figsize=(1.6 * k, 1.75 * 2 * len(figs)), squeeze=False)
    for r, (cn, (real_tr, fake, *_rest)) in enumerate(figs.items()):
        for row, (imgs, lab) in enumerate(((real_tr, f"{cn}: asli"), (fake, f"{cn}: {name}"))):
            ax = axes[2 * r + row]
            sel = rng.choice(len(imgs), min(k, len(imgs)), replace=False)
            for j, ax_ in enumerate(ax):
                ax_.axis("off")
                if j < len(sel):
                    ax_.imshow(imgs[sel[j], 0].numpy(), cmap="gray", vmin=0, vmax=255)
            ax[0].set_title(lab, loc="left", fontsize=8)
    fig.tight_layout(); fig.savefig(sdir / "fig_real_vs_synthetic.png", dpi=200); plt.close(fig)

    for cn, (real_tr, fake, pick, rtr, nn, rep) in figs.items():
        top = nn.head(k)
        pos_f = {iid: j for j, iid in enumerate(pick["image_id"])}
        pos_r = {iid: j for j, iid in enumerate(rtr["image_id"])}
        fig, axes = plt.subplots(2, len(top), figsize=(1.6 * len(top), 3.8), squeeze=False)
        for j, (_, t) in enumerate(top.iterrows()):
            axes[0, j].imshow(fake[pos_f[t["synthetic_id"]], 0].numpy(), cmap="gray", vmin=0, vmax=255)
            axes[1, j].imshow(real_tr[pos_r[t["nearest_train_id"]], 0].numpy(), cmap="gray", vmin=0, vmax=255)
            axes[1, j].text(0.5, -0.08, f"SSIM {t['ssim']:.2f}", transform=axes[1, j].transAxes, ha="center",
                            va="top", fontsize=7)
            axes[0, j].axis("off"); axes[1, j].axis("off")
        axes[0, 0].set_title(f"{cn}: sintetis terdekat ke citra latih", loc="left", fontsize=8)
        axes[1, 0].set_title("citra latih asli terdekat", loc="left", fontsize=8)
        fig.tight_layout(); fig.savefig(sdir / f"fig_nearest_pairs_{short[cn]}.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, len(nn_all), figsize=(4.2 * len(nn_all), 3), squeeze=False)
    for ax, (cn, ex) in zip(axes[0], nn_all.items()):
        ax.hist(ex["nn_dist_fake"], bins=40, alpha=.6, density=True, label="sintetis → latih")
        if "nn_dist_real_val" in ex:
            ax.hist(ex["nn_dist_real_val"], bins=20, alpha=.6, density=True, label="validasi asli → latih")
            ax.axvline(reps[cn]["memorization_threshold_p5"], color="k", ls="--", lw=1, label="persentil-5 asli")
        ax.set(title=cn, xlabel="jarak tetangga terdekat (fitur Inception)")
        ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(sdir / "fig_nn_distance.png", dpi=200); plt.close(fig)
    log.info(f"SELESAI: {sdir / 'quality_report.json'}. WAJIB periksa visual fig_real_vs_synthetic.png dan "
             "fig_nearest_pairs_<kelas>.png (pasangan kembar = memorisasi).")


if __name__ == "__main__":
    main()
