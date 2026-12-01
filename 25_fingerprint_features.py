#!/usr/bin/env python
"""Langkah A3-10 (artikel 3, 1 Des 2026; Revisi 5, tanggapan review M2.3): rincian sidik jari per jenis ciri.

Uji (c) di 17_synthetic_checks_cgan.py sudah menyimpan akurasi setiap kombinasi ciri x model di
diagnostics/synthetic_checks/<g>/c_fingerprint.csv, tetapi naskah hanya melaporkan akurasi TERBAIK. Skrip ini
merinci: untuk setiap generator x kelas x versi (raw/matched) x jenis ciri, akurasi CV terbaik (dari logistic dan
gradient boosting) beserta AUC-nya. Tujuannya: apakah sidik jari terutama ada di TEPI citra (mis. artefak tepi bawah
yang terlihat di Fig. 2), di statistik intensitas global, atau di struktur kasar (thumbnail 16x16/32x32).

Hanya membaca hasil (CPU, beberapa detik). File BARU; skrip lain tidak diubah.
Contoh:
  python 25_fingerprint_features.py --config config_cgan.yaml
  python 25_fingerprint_features.py --config config_cgan_ablasi60k.yaml
Keluaran: <work_dir>/diagnostics/synthetic_checks/c_features_by_set.csv, c_features_report.txt
"""
import argparse

import pandas as pd

from src.utils import get_dirs, load_config

FEAT_EN = {"statistik intensitas global": "intensity statistics", "citra 16x16": "16 x 16 thumbnail",
           "citra 32x32": "32 x 32 thumbnail", "tepi citra saja (tengah ditutup)": "border only"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    D = get_dirs(cfg)
    root = D["work"] / "diagnostics" / "synthetic_checks"
    rows, miss = [], []
    for gdir in sorted(p for p in root.iterdir() if p.is_dir()):
        f = gdir / "c_fingerprint.csv"
        if not f.exists():
            miss.append(str(f)); continue
        d = pd.read_csv(f)
        d["generator"] = gdir.name
        rows.append(d)
    if not rows:
        raise SystemExit("Tidak ada c_fingerprint.csv.")
    d = pd.concat(rows, ignore_index=True)
    d["feature_set"] = d["features"].map(FEAT_EN).fillna(d["features"])
    best = d.loc[d.groupby(["generator", "cls", "version", "feature_set"])["cv_acc"].idxmax()]
    best = best[["generator", "cls", "version", "feature_set", "model", "n_per_group", "cv_acc", "cv_auc"]]
    best = best.sort_values(["generator", "cls", "version", "cv_acc"], ascending=[True, True, True, False])
    best.to_csv(root / "c_features_by_set.csv", index=False)

    L = ["=" * 96, "UJI (c) PER JENIS CIRI: akurasi CV terbaik (model terbaik dari logistic/gboost)", "=" * 96, ""]
    for ver in ("raw", "matched"):
        x = best[best["version"] == ver]
        piv = x.pivot_table(index=["generator", "cls"], columns="feature_set", values="cv_acc")
        piv["best_set"] = piv.idxmax(axis=1)
        L += [f"-- versi {ver} --", piv.round(3).to_string(), ""]
        top = piv["best_set"].value_counts()
        L += [f"   jenis ciri terbaik (jumlah generator x kelas): {top.to_dict()}", ""]
        rng = x.groupby("feature_set")["cv_acc"].agg(["min", "median", "max"]).round(3)
        L += ["   rentang akurasi per jenis ciri (semua generator x kelas):", rng.to_string(), ""]
    L += ["c_fingerprint.csv tidak ada:"] + ([f"  {m}" for m in miss] or ["  (tidak ada)"])
    txt = "\n".join(L)
    (root / "c_features_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
