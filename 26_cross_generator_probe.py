#!/usr/bin/env python
"""Langkah A3-11 (artikel 3, 1 Des 2026; Revisi 5, tanggapan review M2.2): probe sidik jari SILANG GENERATOR.

Pertanyaan: classifier uji (b) yang dilatih dengan TB sintetis generator A memakai penanda yang KHAS generator A,
atau penanda "sintetis" secara umum? Model probe yang sudah tersimpan (keluaran 20_fingerprint_probe_cgan.py,
<work>/diagnostics/fingerprint_probe/<A>/b_runs_ckpt/<run>/best.pt) memprediksi citra Normal dan non-TB SINTETIS
dari SETIAP generator kondisional B (500 + 500 citra, pengambilan sampel identik dengan 20: PROBE_SEED 3031),
ditambah citra Normal + non-TB ASLI test sebagai kontrol. Diagonal (A = B) harus mereproduksi Tabel 5.

Tanpa pelatihan; hanya inferensi (GPU disarankan, +-10-20 menit di RTX 3050). File BARU; skrip lain tidak diubah.
Analisis deskriptif (tidak ada aturan yang ditetapkan sebelumnya; ditulis sebagai analisis tambahan di naskah).

Model probe (A):   work_cgan: cgan_w, cgan_opt, cgan_opt_60k | work_cgan60: cgan_w (= cGAN+W (60k))
Citra sintetis (B): work_cgan: cgan, cgan_w, cgan_w_ssim, cgan_w_perc, cgan_opt, cgan_opt_60k |
                    work_cgan60: cgan_w (= cGAN+W (60k)).  DCGAN tidak punya Normal/non-TB.

Contoh (PC 1, Anaconda Prompt, conda activate tbstudy):
  python 26_cross_generator_probe.py --config config_cgan.yaml --config60 config_cgan_ablasi60k.yaml
Keluaran: work_cgan/diagnostics/fingerprint_probe/cross_generator/
  cross_probe_per_run.csv, cross_probe_matrix.csv, cross_probe_report.txt
"""
import argparse
import importlib

import numpy as np
import pandas as pd

from src.dataset import load_synthetic
from src.tbx11k import restore_cache
from src.utils import get_dirs, get_logger, load_config, load_json

PROBE = [("cgan_w", "cGAN+W", "40"), ("cgan_opt", "cGAN-opt", "40"), ("cgan_opt_60k", "cGAN-opt (60k)", "40"),
         ("cgan_w", "cGAN+W (60k)", "60")]
SOURCES = [("cgan", "cGAN", "40"), ("cgan_w", "cGAN+W", "40"), ("cgan_w_ssim", "cGAN+W+SSIM", "40"),
           ("cgan_w_perc", "cGAN+W+Perc", "40"), ("cgan_opt", "cGAN-opt", "40"),
           ("cgan_opt_60k", "cGAN-opt (60k)", "40"), ("cgan_w", "cGAN+W (60k)", "60")]
N_PER_CLASS = 500
PROBE_SEED = 3031     # sama dengan 20_fingerprint_probe_cgan.py


def sample_groups(syn, others, names):
    """Pengambilan sampel IDENTIK dengan part_probe di 20_fingerprint_probe_cgan.py (Normal lalu non-TB)."""
    rng = np.random.default_rng(PROBE_SEED)
    g = {}
    for i in others:
        pool = syn[syn["label"] == i].reset_index(drop=True)
        k = min(N_PER_CLASS, len(pool))
        s = pool.iloc[np.sort(rng.choice(len(pool), k, replace=False))]
        g[names[i]] = s.assign(p=s["path"])[["image_id", "p", "label"]]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--config60", default="config_cgan_ablasi60k.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    W = {"40": get_dirs(cfg), "60": get_dirs(load_config(a.config60))}
    D = W["40"]
    out = D["work"] / "diagnostics" / "fingerprint_probe" / "cross_generator"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("xprobe", str(D["logs"] / "26_cross_generator_probe.log"))
    fp = importlib.import_module("20_fingerprint_probe_cgan")
    names, tbn = cfg["data"]["class_names"], cfg["data"]["minority_class"]
    t = names.index(tbn)
    others = [i for i in range(len(names)) if i != t]
    restore_cache(cfg, D, log)

    groups, skipped = {}, []
    for key, lab, w in SOURCES:
        f = W[w]["work"] / "synthetic" / key / "synthetic.csv"
        if not f.exists():
            skipped.append(f"sintetis {lab}: {f}"); continue
        syn = load_synthetic(str(f), names).sort_values("image_id").reset_index(drop=True)
        for cls, gdf in sample_groups(syn, others, names).items():
            groups[(lab, cls)] = gdf
    te = pd.read_csv(D["splits"] / "test.csv")
    tcol = "path_cached" if "path_cached" in te else "path"
    for i in others:
        r_ = te[te["label"] == i]
        groups[("real test", names[i])] = r_.assign(p=r_[tcol])[["image_id", "p", "label"]]

    rows = []
    for key, lab, w in PROBE:
        ck_dir = W[w]["work"] / "diagnostics" / "fingerprint_probe" / key / "b_runs_ckpt"
        cks = sorted(ck_dir.glob("*/best.pt"))
        if not cks:
            skipped.append(f"model probe {lab}: tidak ada best.pt di {ck_dir}"); continue
        for ck in cks:
            mj = ck.parent / "metrics.json"
            seed = int(load_json(mj)["meta"].get("seed", -1)) if mj.exists() else -1
            preds = fp.predict_groups(cfg, ck, groups, log)
            for (src, cls), pred in preds.items():
                rows.append({"probe_generator": lab, "seed": seed, "source": src, "cls": cls, "n": len(pred),
                             "n_pred_TB": int((pred == t).sum()), "frac_pred_TB": float((pred == t).mean())})
            log.info(f"{lab} s{seed}: " + ", ".join(f"{s}/{c} {np.mean(p == t):.2f}" for (s, c), p in preds.items()))
    if not rows:
        raise SystemExit("Tidak ada model probe / citra. Lihat log.")
    per = pd.DataFrame(rows)
    per.to_csv(out / "cross_probe_per_run.csv", index=False)
    # gabungan Normal + non-TB per seed, lalu rata-rata seed (sama dengan Tabel 5)
    agg = per.groupby(["probe_generator", "source", "seed"])[["n_pred_TB", "n"]].sum()
    agg["rate"] = agg["n_pred_TB"] / agg["n"]
    seedtab = agg["rate"].unstack("seed")
    m = agg.groupby(["probe_generator", "source"])["rate"].agg(["mean", "min", "max"]).reset_index()
    order_p = [p[1] for p in PROBE]
    order_s = [s[1] for s in SOURCES] + ["real test"]
    mat = m.pivot(index="probe_generator", columns="source", values="mean").reindex(index=order_p, columns=order_s)
    mat.to_csv(out / "cross_probe_matrix.csv")
    m.to_csv(out / "cross_probe_summary.csv", index=False)

    L = ["=" * 100, "PROBE SILANG GENERATOR (Revisi 5, analisis tambahan, deskriptif)", "=" * 100, "",
         "Fraksi citra Normal + non-TB (gabungan) yang diprediksi TB; rata-rata 3 seed.",
         "Baris = generator yang TB sintetisnya dipakai melatih classifier (uji b, run probe).",
         "Kolom = sumber citra yang diprediksi. Diagonal = Tabel 5 (harus sama).", "",
         mat.round(3).to_string(), "", "Rentang antar seed (min-maks):"]
    for _, r in m.iterrows():
        L.append(f"  {r['probe_generator']:<16} <- {r['source']:<16} {r['mean']:.3f} [{r['min']:.3f}-{r['max']:.3f}]")
    off = [(p, s, mat.loc[p, s]) for p in mat.index for s in mat.columns if s not in (p, "real test")]
    if off:
        v = np.array([x[2] for x in off], float)
        L += ["", f"Di luar diagonal (generator lain, tanpa citra asli): median {np.nanmedian(v):.3f}, "
                  f"rentang {np.nanmin(v):.3f}-{np.nanmax(v):.3f}",
              f"Diagonal: " + ", ".join(f"{p} {mat.loc[p, p]:.3f}" for p in mat.index if p in mat.columns),
              f"Citra asli: " + ", ".join(f"{p} {mat.loc[p, 'real test']:.3f}" for p in mat.index)]
    L += ["", "Per seed:", seedtab.round(3).to_string(), "", "Dilewati:"] + ([f"  {s}" for s in skipped] or ["  (tidak ada)"])
    txt = "\n".join(L)
    (out / "cross_probe_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
