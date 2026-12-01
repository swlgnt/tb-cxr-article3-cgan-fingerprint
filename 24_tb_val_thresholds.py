#!/usr/bin/env python
"""Langkah A3-9 (artikel 3, 1 Des 2026; Revisi 5, tanggapan review minor #6): ambang spesifisitas dari VALIDASI.

Di 20b_tb_threshold_free.py, sensitivitas TB pada spesifisitas 95%/99% memakai ambang dari citra bukan-TB TEST set
(= titik operasi kurva ROC test; bebas ambang, tetapi bukan ambang yang bisa ditetapkan sebelumnya). Skrip ini
menetapkan ambang yang sama dari citra Normal + non-TB VALIDASI (760 citra) setiap run, lalu menerapkannya ke test:

  thr_s      = kuantil probabilitas TB citra bukan-TB validasi pada s (s = 0,95; 0,99; method "higher",
               sama dengan 20b)
  sens_val_s = fraksi TB test dengan p(TB) > thr_s
  spec_val_s = fraksi bukan-TB test dengan p(TB) <= thr_s  (spesifisitas yang BENAR-BENAR tercapai di test)
Kolom pembanding dari 20b (ambang test) ikut dihitung ulang dengan fungsi yang sama: sens_test_s.

Sumber run sama dengan 20b: baseline artikel 1 (results/runs), b, b_rerun (probe), cas.
Butuh val_predictions.csv dan test_predictions.csv di folder run (ditulis src/trainer.py). Run tanpa
val_predictions.csv dicatat di laporan dan dilewati.

Hanya membaca hasil (CPU, beberapa detik). File BARU; skrip lain tidak diubah.
Contoh:
  python 24_tb_val_thresholds.py --config config_cgan.yaml
  python 24_tb_val_thresholds.py --config config_cgan_ablasi60k.yaml
Keluaran: <work_dir>/diagnostics/fingerprint_probe/tb_val_threshold_per_run.csv, tb_val_threshold.csv,
          tb_val_threshold_report.txt
"""
import argparse

import numpy as np
import pandas as pd

from src.utils import get_dirs, get_logger, load_config, load_json, make_run_id

SPECS = (0.95, 0.99)
DEFAULTS = {"tstr_model": "resnet50", "tstr_seeds": [42, 43, 44]}


def _tb(d, names, tbn):
    t = names.index(tbn)
    return (d["label"] == t).to_numpy(), d[f"prob_{tbn}"].to_numpy(dtype=float)


def run_metrics(run_dir, names, tbn):
    te, va = run_dir / "test_predictions.csv", run_dir / "val_predictions.csv"
    if not te.exists() or not va.exists():
        return None
    yt, pt = _tb(pd.read_csv(te), names, tbn)
    yv, pv = _tb(pd.read_csv(va), names, tbn)
    r = {"n_val_non_tb": int((~yv).sum()), "n_test_tb": int(yt.sum()), "n_test_non_tb": int((~yt).sum())}
    for s in SPECS:
        k = int(s * 100)
        thr_v = np.quantile(pv[~yv], s, method="higher")
        thr_t = np.quantile(pt[~yt], s, method="higher")
        r.update({f"thr_val{k}": float(thr_v), f"thr_test{k}": float(thr_t),
                  f"sens_val{k}": float((pt[yt] > thr_v).mean()), f"spec_val{k}": float((pt[~yt] <= thr_v).mean()),
                  f"sens_test{k}": float((pt[yt] > thr_t).mean())})
    return r


def collect(cfg, D, gens, sc, log):
    names, tbn = cfg["data"]["class_names"], cfg["data"]["minority_class"]
    design, ref = cfg["imbalance"]["design"], cfg["analysis"]["reference_strategy"]
    ratio = str(cfg["cgan_study"].get("ratio", "orig"))
    rows, missing = [], []
    dirs = [("real (baseline)", "baseline", D["runs"] / make_run_id(design, ratio, ref, sc["tstr_model"], int(s)))
            for s in sc["tstr_seeds"]]
    for g in gens:
        for src, base in (("b", D["work"] / "diagnostics" / "synthetic_checks" / g / "b_runs"),
                          ("b_rerun", D["work"] / "diagnostics" / "fingerprint_probe" / g / "b_runs_ckpt"),
                          ("cas", D["work"] / "diagnostics" / "synthetic_checks" / g / "cas_runs")):
            dirs += [(g, src, f.parent) for f in sorted(base.glob("*/test_predictions.csv"))]
    for g, src, rd in dirs:
        m = run_metrics(rd, names, tbn)
        if m is None:
            missing.append(f"{g} {src}: {rd}")
            log.warning(f"val/test_predictions.csv tidak lengkap: {rd}")
            continue
        mj = rd / "metrics.json"
        seed = int(load_json(mj)["meta"].get("seed", -1)) if mj.exists() else -1
        rows.append({"generator": g, "source": src, "seed": seed, "run": rd.name, **m})
    return pd.DataFrame(rows), missing


def summarise(per):
    both = per[per["source"].isin(["b", "b_rerun"])].copy()
    both["source"] = "b_all"
    allp = pd.concat([per, both[both["generator"].isin(per.loc[per["source"] == "b_rerun", "generator"].unique())]],
                     ignore_index=True)
    keys = [f"{a}{int(s * 100)}" for s in SPECS for a in ("sens_val", "spec_val", "sens_test")]
    out = []
    for (g, s), x in allp.groupby(["generator", "source"], sort=False):
        r = {"generator": g, "source": s, "n_runs": len(x)}
        for k in keys:
            r.update({f"{k}_median": x[k].median(), f"{k}_min": x[k].min(), f"{k}_max": x[k].max(),
                      f"{k}_mean": x[k].mean()})
        out.append(r)
    return pd.DataFrame(out)


def report(per, summ, missing):
    f = lambda r, k: f"{r[k + '_median']:.2f} [{r[k + '_min']:.2f}-{r[k + '_max']:.2f}]".ljust(19)
    L = ["=" * 110, "SENSITIVITAS TB DENGAN AMBANG DARI VALIDASI (Revisi 5, analisis tambahan artikel 3)", "=" * 110, "",
         "median [min-maks] per generator x sumber",
         f"  {'generator':<16}{'sumber':<9}{'n':>3}  {'sens@95 (val)':<19}{'spes test':<19}{'sens@95 (test)':<19}"
         f"{'sens@99 (val)':<19}{'spes test':<19}{'sens@99 (test)':<19}"]
    for _, r in summ.iterrows():
        L.append(f"  {r['generator']:<16}{r['source']:<9}{r['n_runs']:>3}  " + f(r, "sens_val95") + f(r, "spec_val95")
                 + f(r, "sens_test95") + f(r, "sens_val99") + f(r, "spec_val99") + f(r, "sens_test99"))
    L += ["", "  (val)  = ambang dari citra Normal + non-TB validasi, diterapkan ke test.",
          "  spes test = spesifisitas yang tercapai di test dengan ambang validasi.",
          "  (test) = ambang dari citra bukan-TB test (= angka Tabel 4 sekarang, dihitung ulang sebagai pembanding).",
          "", "Per run"]
    for _, r in per.iterrows():
        L.append(f"  {r['generator']:<16}{r['source']:<9}s{r['seed']:<4} sens@95 val {r['sens_val95']:.3f} "
                 f"(spes {r['spec_val95']:.3f}) test {r['sens_test95']:.3f} | sens@99 val {r['sens_val99']:.3f} "
                 f"(spes {r['spec_val99']:.3f}) test {r['sens_test99']:.3f}")
    L += ["", "Run tanpa val_predictions.csv / test_predictions.csv:"] + ([f"  {m}" for m in missing] or ["  (tidak ada)"])
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--generators", default="")
    a = ap.parse_args()
    cfg = load_config(a.config)
    D = get_dirs(cfg)
    sc = {**DEFAULTS, **(cfg.get("cgan_checks") or {})}
    out = D["work"] / "diagnostics" / "fingerprint_probe"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("tbval", str(D["logs"] / "24_tb_val_thresholds.log"))
    root = D["work"] / "diagnostics" / "synthetic_checks"
    gens = ([g.strip() for g in a.generators.split(",") if g.strip()] if a.generators
            else sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else [])
    per, missing = collect(cfg, D, gens, sc, log)
    if per.empty:
        raise SystemExit("Tidak ada run dengan val_predictions.csv dan test_predictions.csv.")
    per.to_csv(out / "tb_val_threshold_per_run.csv", index=False)
    summ = summarise(per)
    summ.to_csv(out / "tb_val_threshold.csv", index=False)
    txt = report(per, summ, missing)
    (out / "tb_val_threshold_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
