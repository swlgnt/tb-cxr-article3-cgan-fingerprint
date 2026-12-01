#!/usr/bin/env python
"""Langkah A3-7b (analisis tambahan artikel 3, 25 Nov 2026): metrik TB bebas ambang untuk semua run uji.

Alasan: TB recall uji (b) pada ambang bawaan (argmax) sangat tidak stabil antar-run (run ulang dengan data, model
dan seed yang sama berbeda sampai 0,60; satu run cgan_opt_60k gagal total, AUC 0,72). Metrik yang tidak
bergantung pada ambang lebih tepat untuk membandingkan generator.

Per run (dari test_predictions.csv; test set asli, TB vs bukan-TB):
  * AUC TB (satu-lawan-sisanya, dari probabilitas kelas TB)
  * sensitivitas TB pada spesifisitas 0,95 dan 0,99 (ambang = kuantil probabilitas TB pada citra bukan-TB)
  * pada ambang bawaan (argmax): sensitivitas, spesifisitas, PPV TB, macro-F1
Sumber run:
  baseline   : run baseline artikel 1 (results/runs/, model & seed sama dengan uji b/cas)
  b          : uji (b) asli           (diagnostics/synthetic_checks/<g>/b_runs/)
  b_rerun    : uji (b) dilatih ulang  (diagnostics/fingerprint_probe/<g>/b_runs_ckpt/), bila ada
  cas        : uji (cas)              (diagnostics/synthetic_checks/<g>/cas_runs/)
Ringkasan per generator x sumber: rata-rata, median, min, maks; plus gabungan b + b_rerun ("b_all").
Run dengan AUC < 0,85 ditandai "gagal?" (deskriptif saja; TIDAK dikeluarkan dari ringkasan).

Hanya membaca hasil yang ada (tanpa pelatihan, CPU, beberapa detik). File baru; skrip 14-20 tidak diubah.

Contoh:
  python 20b_tb_threshold_free.py --config config_cgan.yaml
  python 20b_tb_threshold_free.py --config config_cgan_ablasi60k.yaml
Keluaran: <work_dir>/diagnostics/fingerprint_probe/tb_threshold_free_per_run.csv, tb_threshold_free.csv,
          tb_threshold_free_report.txt
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src.utils import get_dirs, get_logger, load_config, load_json, make_run_id

SPECS = (0.95, 0.99)
FAIL_AUC = 0.85
DEFAULTS = {"tstr_model": "resnet50", "tstr_seeds": [42, 43, 44]}


def run_metrics(pred_csv, names, tbn):
    d = pd.read_csv(pred_csv)
    col = f"prob_{tbn}"
    if col not in d:
        raise SystemExit(f"Kolom {col} tidak ada di {pred_csv}")
    t = names.index(tbn)
    y = (d["label"] == t).to_numpy()
    p = d[col].to_numpy(dtype=float)
    pred = d["pred"].to_numpy() if "pred" in d else d[[f"prob_{n}" for n in names]].to_numpy().argmax(1)
    neg, pos = p[~y], p[y]
    r = {"n_tb": int(y.sum()), "n_non_tb": int((~y).sum()), "tb_auc": roc_auc_score(y, p)}
    for s in SPECS:
        thr = np.quantile(neg, s, method="higher")
        r[f"sens_at_spec{int(s * 100)}"] = float((pos > thr).mean())
        r[f"spec_achieved{int(s * 100)}"] = float((neg <= thr).mean())
    tp = int(((pred == t) & y).sum())
    fp = int(((pred == t) & ~y).sum())
    r.update({"sens_default": tp / max(1, y.sum()), "spec_default": 1 - fp / max(1, (~y).sum()),
              "ppv_default": tp / (tp + fp) if tp + fp else np.nan,
              "macro_f1": f1_score(d["label"], pred, average="macro")})
    return r


def collect(cfg, D, gens, sc, log):
    names, tbn = cfg["data"]["class_names"], cfg["data"]["minority_class"]
    design, ref = cfg["imbalance"]["design"], cfg["analysis"]["reference_strategy"]
    ratio = str(cfg["cgan_study"].get("ratio", "orig"))
    rows = []
    for seed in sc["tstr_seeds"]:
        f = D["runs"] / make_run_id(design, ratio, ref, sc["tstr_model"], int(seed)) / "test_predictions.csv"
        if f.exists():
            rows.append({"generator": "real (baseline)", "source": "baseline", "seed": int(seed), "run": f.parent.name,
                         **run_metrics(f, names, tbn)})
        else:
            log.warning(f"Baseline tidak ditemukan: {f}")
    for g in gens:
        srcs = {"b": D["work"] / "diagnostics" / "synthetic_checks" / g / "b_runs",
                "b_rerun": D["work"] / "diagnostics" / "fingerprint_probe" / g / "b_runs_ckpt",
                "cas": D["work"] / "diagnostics" / "synthetic_checks" / g / "cas_runs"}
        for src, base in srcs.items():
            for f in sorted(base.glob("*/test_predictions.csv")):
                mj = f.parent / "metrics.json"
                seed = int(load_json(mj)["meta"].get("seed", -1)) if mj.exists() else -1
                rows.append({"generator": g, "source": src, "seed": seed, "run": f.parent.name,
                             **run_metrics(f, names, tbn)})
    return pd.DataFrame(rows)


def summarise(per):
    keys = ["tb_auc", "sens_at_spec95", "sens_at_spec99", "sens_default", "spec_default", "ppv_default", "macro_f1"]
    both = per[per["source"].isin(["b", "b_rerun"])].copy()
    both["source"] = "b_all"
    allp = pd.concat([per, both[both["generator"].isin(
        per.loc[per["source"] == "b_rerun", "generator"].unique())]], ignore_index=True)
    out = []
    for (g, s), x in allp.groupby(["generator", "source"], sort=False):
        r = {"generator": g, "source": s, "n_runs": len(x), "n_auc_below_085": int((x["tb_auc"] < FAIL_AUC).sum())}
        for k in keys:
            r.update({f"{k}_mean": x[k].mean(), f"{k}_median": x[k].median(),
                      f"{k}_min": x[k].min(), f"{k}_max": x[k].max()})
        out.append(r)
    return pd.DataFrame(out)


def report(per, summ):
    L = ["=" * 92, "METRIK TB BEBAS AMBANG (analisis tambahan artikel 3)", "=" * 92, "",
         "(1) Ringkasan per generator x sumber: median [min-maks]",
         f"  {'generator':<16}{'sumber':<9}{'n':>3}{'gagal?':>7}  {'AUC TB':<20}{'sens@spes95':<20}"
         f"{'sens@spes99':<20}{'sens bawaan':<20}"]

    def f(r, k):
        return f"{r[k + '_median']:.3f} [{r[k + '_min']:.2f}-{r[k + '_max']:.2f}]".ljust(20)

    for _, r in summ.iterrows():
        L.append(f"  {r['generator']:<16}{r['source']:<9}{r['n_runs']:>3}{r['n_auc_below_085']:>7}  "
                 + f(r, "tb_auc") + f(r, "sens_at_spec95") + f(r, "sens_at_spec99") + f(r, "sens_default"))
    L += ["", f"  gagal? = jumlah run dengan AUC TB < {FAIL_AUC} (deskriptif; tidak dikeluarkan).",
          "  b_all = gabungan uji (b) asli + run ulang probe (seed sama, realisasi pelatihan berbeda).", "",
          "(2) Per run"]
    for _, r in per.iterrows():
        flag = "  <- AUC < 0,85" if r["tb_auc"] < FAIL_AUC else ""
        L.append(f"  {r['generator']:<16}{r['source']:<9}s{r['seed']:<4} AUC {r['tb_auc']:.3f} | "
                 f"sens@95 {r['sens_at_spec95']:.3f} sens@99 {r['sens_at_spec99']:.3f} | bawaan sens "
                 f"{r['sens_default']:.3f} spes {r['spec_default']:.3f} | mF1 {r['macro_f1']:.3f}{flag}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--generators", default="", help="pisahkan dengan koma; default semua di synthetic_checks/")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    sc = {**DEFAULTS, **(cfg.get("cgan_checks") or {})}
    out = D["work"] / "diagnostics" / "fingerprint_probe"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("tbfree", str(D["logs"] / "20b_tb_threshold_free.log"))
    root = D["work"] / "diagnostics" / "synthetic_checks"
    gens = ([g.strip() for g in args.generators.split(",") if g.strip()] if args.generators
            else sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else [])
    per = collect(cfg, D, gens, sc, log)
    if per.empty:
        raise SystemExit("Tidak ada test_predictions.csv yang ditemukan.")
    per.to_csv(out / "tb_threshold_free_per_run.csv", index=False)
    summ = summarise(per)
    summ.to_csv(out / "tb_threshold_free.csv", index=False)
    txt = report(per, summ)
    (out / "tb_threshold_free_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
