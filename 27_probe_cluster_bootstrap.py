#!/usr/bin/env python
"""Langkah A3-12 (artikel 3, 1 Des 2026; Revisi 7): interval Tabel 5 dengan bootstrap PER CITRA.

Tabel 5 (20_fingerprint_probe_cgan.py) memakai interval Wilson pada jumlah prediksi TB yang dirata-rata atas tiga
seed, dengan n = jumlah citra. Karena jumlah itu bisa pecahan, intervalnya hanya pendekatan. Skrip ini:
  1. menjalankan ulang (INFERENSI saja, tanpa pelatihan) 12 model probe yang tersimpan
     (<work>/diagnostics/fingerprint_probe/<g>/b_runs_ckpt/<run>/best.pt; 4 generator x 3 seed) pada citra yang
     SAMA dengan probe: 500 Normal + 500 non-TB sintetis (pengambilan sampel identik dengan skrip 20,
     PROBE_SEED 3031) dan 760 + 760 citra Normal + non-TB asli test;
  2. menyimpan prediksi per citra (hanya image_id, tanpa path);
  3. bootstrap per citra (B = 10.000; ketiga prediksi seed untuk satu citra tetap bersama; berstrata per kelas,
     sehingga komposisi 500/500 dan 760/760 tetap): IK 95% persentil untuk laju sintetis, laju asli dan rasio;
  4. batas atas konservatif laju asli (Clopper-Pearson 95%, dua sisi) dari jumlah citra asli yang dilabeli TB
     oleh SETIDAKNYA SATU seed; rasio batas bawah = laju sintetis (titik) / batas atas itu. Dipakai bila citra
     asli berlabel TB sangat sedikit (bootstrap persentil tidak andal untuk kejadian langka).
Titik estimasi harus sama persis dengan Tabel 5 (dicek di laporan).

GPU disarankan (+-5-10 menit di RTX 3050), lalu CPU beberapa detik. File BARU; skrip lain tidak diubah.
Contoh (PC 1, Anaconda Prompt, conda activate tbstudy):
  python 27_probe_cluster_bootstrap.py --config config_cgan.yaml --config60 config_cgan_ablasi60k.yaml
Keluaran: work_cgan/diagnostics/fingerprint_probe/cluster_bootstrap/
  probe_per_image.csv, probe_cluster_ci.csv, probe_cluster_report.txt
"""
import argparse
import importlib

import numpy as np
import pandas as pd
from scipy.stats import beta

from src.dataset import load_synthetic
from src.tbx11k import restore_cache
from src.utils import get_dirs, get_logger, load_config, load_json

PROBE = [("cgan_w", "cGAN+W", "40"), ("cgan_opt", "cGAN-opt", "40"), ("cgan_opt_60k", "cGAN-opt (60k)", "40"),
         ("cgan_w", "cGAN+W (60k)", "60")]
N_PER_CLASS = 500
PROBE_SEED = 3031      # sama dengan 20_fingerprint_probe_cgan.py
B = 10000
BOOT_SEED = 2026


def sample_synthetic(syn, others, names):
    """Identik dengan part_probe di skrip 20: untuk tiap kelas bukan-TB, ambil 500 citra berurutan rng."""
    rng = np.random.default_rng(PROBE_SEED)
    g = {}
    for i in others:
        pool = syn[syn["label"] == i].reset_index(drop=True)
        k = min(N_PER_CLASS, len(pool))
        s = pool.iloc[np.sort(rng.choice(len(pool), k, replace=False))]
        g[("synthetic", names[i])] = s.assign(p=s["path"])[["image_id", "p", "label"]]
    return g


def cp_upper(k, n, conf=0.95):
    return 1.0 if k >= n else float(beta.ppf(1 - (1 - conf) / 2, k + 1, n - k))


def boot_rate(strata, rng):
    """strata: list of 1D arrays (laju per citra, rata-rata seed). Rata-rata atas semua citra, berstrata."""
    n_tot = sum(len(a) for a in strata)
    acc = np.zeros(B)
    for a in strata:
        idx = rng.integers(0, len(a), size=(B, len(a)))
        acc += a[idx].sum(axis=1)
    return acc / n_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--config60", default="config_cgan_ablasi60k.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    W = {"40": get_dirs(cfg), "60": get_dirs(load_config(a.config60))}
    D = W["40"]
    out = D["work"] / "diagnostics" / "fingerprint_probe" / "cluster_bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("probeboot", str(D["logs"] / "27_probe_cluster_bootstrap.log"))
    fp = importlib.import_module("20_fingerprint_probe_cgan")
    names, tbn = cfg["data"]["class_names"], cfg["data"]["minority_class"]
    t = names.index(tbn)
    others = [i for i in range(len(names)) if i != t]
    restore_cache(cfg, D, log)
    te = pd.read_csv(D["splits"] / "test.csv")
    tcol = "path_cached" if "path_cached" in te else "path"
    real = {}
    for i in others:
        r_ = te[te["label"] == i]
        real[("real_test", names[i])] = r_.assign(p=r_[tcol])[["image_id", "p", "label"]]

    rows, skipped = [], []
    for key, lab, w in PROBE:
        f = W[w]["work"] / "synthetic" / key / "synthetic.csv"
        cks = sorted((W[w]["work"] / "diagnostics" / "fingerprint_probe" / key / "b_runs_ckpt").glob("*/best.pt"))
        if not f.exists() or not cks:
            skipped.append(f"{lab}: synthetic.csv ada={f.exists()}, model probe={len(cks)}"); continue
        syn = load_synthetic(str(f), names).sort_values("image_id").reset_index(drop=True)
        groups = {**sample_synthetic(syn, others, names), **real}
        for ck in cks:
            mj = ck.parent / "metrics.json"
            seed = int(load_json(mj)["meta"].get("seed", -1)) if mj.exists() else -1
            preds = fp.predict_groups(cfg, ck, groups, log)
            for (src, cls), pr in preds.items():
                g = groups[(src, cls)]
                rows.append(pd.DataFrame({"probe_generator": lab, "seed": seed, "source": src, "cls": cls,
                                          "image_id": g["image_id"].to_numpy(), "pred_TB": (pr == t).astype(int)}))
            log.info(f"{lab} s{seed}: selesai")
    if not rows:
        raise SystemExit("Tidak ada model probe. Lihat log.\n" + "\n".join(skipped))
    per = pd.concat(rows, ignore_index=True)
    per.to_csv(out / "probe_per_image.csv", index=False)

    rng = np.random.default_rng(BOOT_SEED)
    summ, L = [], ["=" * 100, "TABEL 5 DENGAN BOOTSTRAP PER CITRA (Revisi 7)", "=" * 100, "",
                   f"B = {B}, berstrata per kelas; laju per citra = rata-rata 3 seed; IK 95% persentil.",
                   "Batas Clopper-Pearson: citra asli yang dilabeli TB oleh >= 1 seed.", ""]
    for _, lab, _ in PROBE:
        x = per[per["probe_generator"] == lab]
        if x.empty:
            continue
        img = x.groupby(["source", "cls", "image_id"])["pred_TB"].agg(["mean", "max", "count"]).reset_index()
        n_seed = int(img["count"].max())
        st = {s: [img.loc[(img["source"] == s) & (img["cls"] == c), "mean"].to_numpy() for c in
                  [names[i] for i in others]] for s in ("synthetic", "real_test")}
        syn_pt = float(np.concatenate(st["synthetic"]).mean())
        real_pt = float(np.concatenate(st["real_test"]).mean())
        bs, br = boot_rate(st["synthetic"], rng), boot_rate(st["real_test"], rng)
        with np.errstate(divide="ignore"):
            ratio_b = np.where(br > 0, bs / np.where(br > 0, br, 1), np.inf)
        real_img = img[img["source"] == "real_test"]
        k_any, n_img = int((real_img["max"] > 0).sum()), len(real_img)
        n_pred_tb = int(x.loc[x["source"] == "real_test", "pred_TB"].sum())
        up_cp = cp_upper(k_any, n_img)
        r = {"probe_generator": lab, "n_seeds": n_seed,
             "synthetic_rate": syn_pt, "synthetic_lo": float(np.percentile(bs, 2.5)),
             "synthetic_hi": float(np.percentile(bs, 97.5)),
             "real_rate": real_pt, "real_lo": float(np.percentile(br, 2.5)), "real_hi": float(np.percentile(br, 97.5)),
             "real_TB_predictions": n_pred_tb, "real_images_any_seed_TB": k_any, "real_images": n_img,
             "real_cp_upper_any_seed": up_cp,
             "ratio": syn_pt / real_pt if real_pt > 0 else np.inf,
             "ratio_boot_lo": float(np.percentile(ratio_b, 2.5)),
             "ratio_lower_bound_cp": syn_pt / up_cp,
             "rule_supported": bool(syn_pt >= 0.50 and (real_pt == 0 or syn_pt / real_pt >= 5))}
        for c in [names[i] for i in others]:
            r[f"synthetic_{c}"] = float(img.loc[(img["source"] == "synthetic") & (img["cls"] == c), "mean"].mean())
        summ.append(r)
        L += [f"{lab}  (seed per citra: {n_seed})",
              f"  sintetis Normal + non-TB: {syn_pt:.3f} [{r['synthetic_lo']:.3f}, {r['synthetic_hi']:.3f}]",
              f"  asli Normal + non-TB:     {real_pt:.4f} [{r['real_lo']:.4f}, {r['real_hi']:.4f}]  "
              f"({n_pred_tb} prediksi TB dari {n_img * n_seed}; {k_any} dari {n_img} citra oleh >= 1 seed)",
              f"  rasio: {r['ratio']:.1f}; batas bawah bootstrap {r['ratio_boot_lo']:.1f}; "
              f"batas bawah Clopper-Pearson {r['ratio_lower_bound_cp']:.1f} (batas atas laju asli {up_cp:.4f})",
              f"  aturan (>= 0,50 dan >= 5x): {'DIDUKUNG' if r['rule_supported'] else 'tidak'}", ""]
    s = pd.DataFrame(summ)
    s.to_csv(out / "probe_cluster_ci.csv", index=False)
    L += ["Cek titik estimasi terhadap probe_summary.csv (Tabel 5; kolom laju gabungan Normal + non-TB):"]
    for w in ("40", "60"):
        old = W[w]["work"] / "diagnostics" / "fingerprint_probe" / "probe_summary.csv"
        if old.exists():
            o = pd.read_csv(old)
            cols = [c for c in o.columns if c == "generator" or c.endswith("_nonTBclasses_pred_TB")]
            L.append(f"  work {w}k:\n" + o[cols].round(4).to_string(index=False))
        else:
            L.append(f"  work {w}k: probe_summary.csv tidak ditemukan")
    L += ["", "Dilewati:"] + ([f"  {x}" for x in skipped] or ["  (tidak ada)"])
    txt = "\n".join(L)
    (out / "probe_cluster_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
