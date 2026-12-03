#!/usr/bin/env python
"""Langkah A3-12b (artikel 3, 3 Des 2026): hitung ulang interval Tabel 5 dari probe_per_image.csv saja.

Bagian bootstrap dari 27_probe_cluster_bootstrap.py, tanpa GPU, tanpa data citra, tanpa model: cukup file
prediksi per citra yang ikut dirilis (results/fingerprint_probe/cluster_bootstrap/probe_per_image.csv).
Urutan generator, urutan strata, B dan BOOT_SEED sama dengan skrip 27, sehingga hasilnya identik dengan
probe_cluster_ci.csv. Hanya butuh numpy, pandas dan scipy. File BARU; skrip 27 tidak diubah.

Recompute the Table 5 intervals from the released per-image probe predictions (no GPU, images or weights).
Example (from the repository root):
  python 27b_probe_bootstrap_from_csv.py
  python 27b_probe_bootstrap_from_csv.py --csv results/fingerprint_probe/cluster_bootstrap/probe_per_image.csv
Output: probe_cluster_ci_recomputed.csv in the folder of --csv (or --out), and a summary on screen.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

GENERATORS = ["cGAN+W", "cGAN-opt", "cGAN-opt (60k)", "cGAN+W (60k)"]   # urutan sama dengan PROBE di skrip 27
CLASSES = ["Normal", "Abnormal_nonTB"]                                # kelas bukan-TB, urutan class_names
B = 10000
BOOT_SEED = 2026


def cp_upper(k, n, conf=0.95):
    return 1.0 if k >= n else float(beta.ppf(1 - (1 - conf) / 2, k + 1, n - k))


def boot_rate(strata, rng):
    n_tot = sum(len(a) for a in strata)
    acc = np.zeros(B)
    for a in strata:
        idx = rng.integers(0, len(a), size=(B, len(a)))
        acc += a[idx].sum(axis=1)
    return acc / n_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/fingerprint_probe/cluster_bootstrap/probe_per_image.csv")
    ap.add_argument("--out", default=None, help="folder keluaran (bawaan: folder --csv)")
    a = ap.parse_args()
    f = Path(a.csv)
    if not f.exists():
        raise SystemExit(f"{f} tidak ditemukan / not found")
    per = pd.read_csv(f)
    rng = np.random.default_rng(BOOT_SEED)
    summ = []
    for lab in GENERATORS:
        x = per[per["probe_generator"] == lab]
        if x.empty:
            continue
        img = x.groupby(["source", "cls", "image_id"])["pred_TB"].agg(["mean", "max", "count"]).reset_index()
        st = {s: [img.loc[(img["source"] == s) & (img["cls"] == c), "mean"].to_numpy() for c in CLASSES]
              for s in ("synthetic", "real_test")}
        syn_pt = float(np.concatenate(st["synthetic"]).mean())
        real_pt = float(np.concatenate(st["real_test"]).mean())
        bs, br = boot_rate(st["synthetic"], rng), boot_rate(st["real_test"], rng)
        with np.errstate(divide="ignore"):
            ratio_b = np.where(br > 0, bs / np.where(br > 0, br, 1), np.inf)
        real_img = img[img["source"] == "real_test"]
        k_any, n_img = int((real_img["max"] > 0).sum()), len(real_img)
        up_cp = cp_upper(k_any, n_img)
        r = {"probe_generator": lab, "n_seeds": int(img["count"].max()),
             "synthetic_rate": syn_pt, "synthetic_lo": float(np.percentile(bs, 2.5)),
             "synthetic_hi": float(np.percentile(bs, 97.5)),
             "real_rate": real_pt, "real_lo": float(np.percentile(br, 2.5)), "real_hi": float(np.percentile(br, 97.5)),
             "real_TB_predictions": int(x.loc[x["source"] == "real_test", "pred_TB"].sum()),
             "real_images_any_seed_TB": k_any, "real_images": n_img, "real_cp_upper_any_seed": up_cp,
             "ratio": syn_pt / real_pt if real_pt > 0 else np.inf,
             "ratio_boot_lo": float(np.percentile(ratio_b, 2.5)),
             "ratio_lower_bound_cp": syn_pt / up_cp,
             "rule_supported": bool(syn_pt >= 0.50 and (real_pt == 0 or syn_pt / real_pt >= 5))}
        for c in CLASSES:
            r[f"synthetic_{c}"] = float(img.loc[(img["source"] == "synthetic") & (img["cls"] == c), "mean"].mean())
        summ.append(r)
        print(f"{lab:16s} synthetic {syn_pt:.3f} [{r['synthetic_lo']:.3f}, {r['synthetic_hi']:.3f}]  "
              f"real {real_pt:.4f} [{r['real_lo']:.4f}, {r['real_hi']:.4f}]  ratio {r['ratio']:.1f} "
              f"(CP lower bound {r['ratio_lower_bound_cp']:.1f})  rule {'supported' if r['rule_supported'] else 'not'}")
    out = Path(a.out) if a.out else f.parent
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summ).to_csv(out / "probe_cluster_ci_recomputed.csv", index=False)
    print(f"-> {out / 'probe_cluster_ci_recomputed.csv'}")


if __name__ == "__main__":
    main()
