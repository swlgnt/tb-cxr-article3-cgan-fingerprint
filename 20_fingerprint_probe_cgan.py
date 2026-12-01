#!/usr/bin/env python
"""Langkah A3-7 (analisis tambahan artikel 3, 17 Nov 2026): titik operasi TB dan probe sidik jari generator.

Dua bagian, keduanya FILE BARU (skrip 14-19 tidak diubah):

  --part metrics  (tanpa pelatihan, CPU, beberapa detik)
      Dari confusion matrix di metrics.json setiap run uji (b), uji (cas), dan baseline artikel 1 (model & seed
      sama): sensitivitas, spesifisitas, PPV, dan F1 kelas TB; recall Normal & non-TB; ke mana TB yang terlewat
      diklasifikasikan; dan berapa citra Normal/non-TB ASLI yang diprediksi TB. Menjawab pertanyaan: apakah TB
      recall tinggi di uji (cas) dibayar dengan banyak TB palsu (seperti CGAN standar: TB recall 0,94, macro-F1 0,50)?

  --part probe    (PELATIHAN ULANG uji b dengan checkpoint disimpan; GPU)
      Uji (b) di 17_synthetic_checks_cgan.py tidak menyimpan bobot model, jadi run (b) dilatih ulang dengan data,
      model, dan seed IDENTIK (pemilihan citra sintetis TB memakai fungsi yang sama), lalu bobotnya disimpan.
      Model itu kemudian memprediksi citra yang TIDAK pernah dilihat saat latih:
        * Normal & non-TB SINTETIS dari generator yang sama   (punya sidik jari, isi bukan TB)
        * Normal & non-TB ASLI dari test set                 (tanpa sidik jari, isi bukan TB) -> kontrol
        * TB sintetis yang tidak terpakai saat latih          (punya sidik jari, isi TB)
        * TB asli dari test set                               (tanpa sidik jari, isi TB) = sensitivitas uji b
      Hipotesis sidik jari memprediksi: citra Normal/non-TB SINTETIS sering diprediksi TB, padahal citra
      Normal/non-TB ASLI jarang. Aturan tafsir DITETAPKAN SEBELUM probe dijalankan (17 Nov 2026):
        DIDUKUNG         : P(TB | Normal/non-TB sintetis) >= 0,50 DAN >= 5 x P(TB | Normal/non-TB asli)
        DIDUKUNG SEBAGIAN: >= 5 x P(TB | asli) tetapi < 0,50
        TIDAK DIDUKUNG   : selain itu
      (rata-rata 3 seed; Normal dan non-TB digabung; juga dilaporkan per kelas dan per seed, dengan CI Wilson
       95% dari jumlah citra per seed; citra yang sama dinilai oleh tiap seed, jadi CI tidak dikali jumlah seed)
      Kontrol reproduksibilitas: metrik test run ulang dibandingkan dengan b_tstr.csv asli (selisih dilaporkan;
      GPU tidak sepenuhnya deterministik sehingga selisih kecil wajar).
      DCGAN dilewati di probe (tidak menghasilkan Normal/non-TB).

Contoh:
  python 20_fingerprint_probe_cgan.py --config config_cgan.yaml --part metrics
  python 20_fingerprint_probe_cgan.py --config config_cgan.yaml --part probe --generators cgan_opt,cgan_w
  python 20_fingerprint_probe_cgan.py --config config_cgan_60k.yaml --part all --generators cgan_opt,cgan_w,cgan_opt_60k

Keluaran: work_cgan/diagnostics/fingerprint_probe/
  tb_operating_points_per_run.csv, tb_operating_points.csv     (bagian metrics)
  probe_per_run.csv, probe_summary.csv, probe_repro.csv         (bagian probe)
  <generator>/b_runs_ckpt/<run>/best.pt, ...                    (model uji b dengan bobot)
  fingerprint_probe_report.txt
"""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import load_synthetic
from src.tbx11k import restore_cache
from src.utils import get_dirs, get_logger, load_config, load_json, make_run_id, save_json

DEFAULTS = {"tstr_model": "resnet50", "tstr_seeds": [42, 43, 44], "sample_seed": 2026}
PROBE_N_PER_CLASS = 500          # citra sintetis Normal / non-TB per kelas untuk probe
PROBE_SEED = 3031                # pengambilan sampel probe (beda dari sample_seed uji a/c)
RULE_ABS, RULE_FOLD = 0.50, 5.0  # aturan tafsir (lihat docstring)


# ----------------------------------------------------------------------------- util
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def op_from_cm(cm, names, tbn):
    """Titik operasi kelas TB dari confusion matrix (baris = kelas sebenarnya, kolom = prediksi)."""
    cm = np.asarray(cm, dtype=float)
    t = names.index(tbn)
    tp = cm[t, t]
    fn = cm[t].sum() - tp
    fp = cm[:, t].sum() - tp
    tn = cm.sum() - tp - fn - fp
    r = {"tb_sensitivity": tp / (tp + fn) if tp + fn else np.nan,
         "tb_specificity": tn / (tn + fp) if tn + fp else np.nan,
         "tb_ppv": tp / (tp + fp) if tp + fp else np.nan}
    r["tb_f1"] = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else np.nan
    for i, n in enumerate(names):
        r[f"recall_{n}"] = cm[i, i] / cm[i].sum() if cm[i].sum() else np.nan
        if i != t:
            r[f"frac_{n}_pred_TB"] = cm[i, t] / cm[i].sum() if cm[i].sum() else np.nan
            r[f"frac_TB_missed_as_{n}"] = cm[t, i] / cm[t].sum() if cm[t].sum() else np.nan
    f1s = []
    for i in range(len(names)):
        tp_i, fp_i, fn_i = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum() - cm[i, i]
        f1s.append(2 * tp_i / (2 * tp_i + fp_i + fn_i) if (2 * tp_i + fp_i + fn_i) else 0.0)
    r["macro_f1"] = float(np.mean(f1s))
    return r


def generators_from_args(args, D):
    root = D["work"] / "diagnostics" / "synthetic_checks"
    if args.generators:
        return [g.strip() for g in args.generators.split(",") if g.strip()]
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []


# ----------------------------------------------------------------------------- bagian 1: metrics
def part_metrics(cfg, D, gens, sc, out, log):
    names, tbn = cfg["data"]["class_names"], cfg["data"]["minority_class"]
    design, ref = cfg["imbalance"]["design"], cfg["analysis"]["reference_strategy"]
    ratio = str(cfg["cgan_study"].get("ratio", "orig"))
    model = sc["tstr_model"]
    rows = []
    for seed in sc["tstr_seeds"]:
        f = D["runs"] / make_run_id(design, ratio, ref, model, int(seed)) / "metrics.json"
        if f.exists():
            rows.append({"generator": "real (baseline)", "check": "baseline", "seed": int(seed),
                         **op_from_cm(load_json(f)["test"]["confusion_matrix"], names, tbn)})
        else:
            log.warning(f"Baseline tidak ditemukan: {f}")
    for g in gens:
        base = D["work"] / "diagnostics" / "synthetic_checks" / g
        for mode in ("b", "cas"):
            for f in sorted((base / f"{mode}_runs").glob("*/metrics.json")):
                m = load_json(f)
                rows.append({"generator": g, "check": mode, "seed": int(m["meta"].get("seed", -1)),
                             "run": f.parent.name, **op_from_cm(m["test"]["confusion_matrix"], names, tbn)})
    if not rows:
        log.warning("(metrics) Tidak ada run yang ditemukan.")
        return None
    per = pd.DataFrame(rows)
    per.to_csv(out / "tb_operating_points_per_run.csv", index=False)
    num = [c for c in per.columns if c not in ("generator", "check", "seed", "run")]
    summ = per.groupby(["generator", "check"], sort=False)[num].mean().reset_index()
    summ.insert(2, "n_seeds", per.groupby(["generator", "check"], sort=False).size().values)
    summ.to_csv(out / "tb_operating_points.csv", index=False)
    log.info(f"(metrics) {len(per)} run -> tb_operating_points.csv")
    return summ


# ----------------------------------------------------------------------------- bagian 2: probe
def select_b_train(cfg, D, ratio, syn, sc):
    """Data latih uji (b), IDENTIK dengan check_b(mode='b') di 17_synthetic_checks_cgan.py."""
    names, tbn = cfg["data"]["class_names"], cfg["data"]["minority_class"]
    design = cfg["imbalance"]["design"]
    tr = pd.read_csv(D["splits"] / f"train_{design}_r{ratio}.csv")
    c = names.index(tbn)
    need = int((tr["label"] == c).sum())
    pool = syn[syn["label"] == c].sort_values("image_id").reset_index(drop=True)
    if need > len(pool):
        return None, None
    pick = pool.iloc[np.random.default_rng(int(sc["sample_seed"]) + 1 + c).permutation(len(pool))[:need]]
    syn_tb = pd.DataFrame({"image_id": pick["image_id"].values, "path": pick["path"].values,
                           "path_cached": pick["path"].values, "label": c, "cls": names[c]})
    train = pd.concat([tr[tr["label"] != c], syn_tb], ignore_index=True)
    return train, set(pick["image_id"])


def predict_groups(cfg, ckpt, groups, log):
    import torch
    from torch.utils.data import DataLoader

    from src.dataset import CXRDataset, build_transforms
    from src.models import build_model
    from src.trainer import predict

    names = cfg["data"]["class_names"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = torch.float16 if (dev.type == "cuda" and cfg["train"].get("amp", True)) else None
    nw = int(cfg["train"].get("num_workers", 4))
    c_ = torch.load(ckpt, map_location="cpu", weights_only=False)
    model, _ = build_model(c_["timm_name"], len(names), pretrained=False, drop_rate=0.0)
    model.load_state_dict(c_["model"])
    model.to(dev)
    tf = build_transforms(c_["img_size"], False, False, cfg["augmentation"], c_["mean"], c_["std"],
                          cfg["data"].get("clahe"), cfg["data"])
    res = {}
    for key, gdf in groups.items():
        dl = DataLoader(CXRDataset(gdf, tf, "p"), batch_size=64, shuffle=False, num_workers=nw)
        prob, _, _, _ = predict(model, dl, dev, amp)
        res[key] = prob.argmax(1)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def part_probe(cfg, D, gens, sc, out, log):
    from src.trainer import run_one

    names, tbn = cfg["data"]["class_names"], cfg["data"]["minority_class"]
    t = names.index(tbn)
    others = [i for i in range(len(names)) if i != t]
    ratio = str(cfg["cgan_study"].get("ratio", "orig"))
    va, te = pd.read_csv(D["splits"] / "val.csv"), pd.read_csv(D["splits"] / "test.csv")
    tcol = "path_cached" if "path_cached" in te else "path"
    rows, repro = [], []
    for g in gens:
        syn_csv = D["work"] / "synthetic" / g / "synthetic.csv"
        if not syn_csv.exists():
            log.warning(f"(probe) {g}: synthetic.csv tidak ada, dilewati.")
            continue
        syn = load_synthetic(str(syn_csv), names).sort_values("image_id").reset_index(drop=True)
        if not all((syn["label"] == i).any() for i in others):
            log.info(f"(probe) {g}: tidak menghasilkan Normal/non-TB (mis. DCGAN), dilewati.")
            continue
        train, used_tb = select_b_train(cfg, D, ratio, syn, sc)
        if train is None:
            log.warning(f"(probe) {g}: citra TB sintetis kurang, dilewati.")
            continue
        rng = np.random.default_rng(PROBE_SEED)
        groups = {}
        for i in others:
            pool = syn[syn["label"] == i].reset_index(drop=True)
            k = min(PROBE_N_PER_CLASS, len(pool))
            s = pool.iloc[np.sort(rng.choice(len(pool), k, replace=False))]
            groups[("synthetic", names[i])] = s.assign(p=s["path"])[["image_id", "p", "label"]]
            r_ = te[te["label"] == i]
            groups[("real_test", names[i])] = r_.assign(p=r_[tcol])[["image_id", "p", "label"]]
        unused = syn[(syn["label"] == t) & (~syn["image_id"].isin(used_tb))].reset_index(drop=True)
        if len(unused):
            k = min(PROBE_N_PER_CLASS, len(unused))
            s = unused.iloc[np.sort(rng.choice(len(unused), k, replace=False))]
            groups[("synthetic_unused", tbn)] = s.assign(p=s["path"])[["image_id", "p", "label"]]
        r_ = te[te["label"] == t]
        groups[("real_test", tbn)] = r_.assign(p=r_[tcol])[["image_id", "p", "label"]]

        c = copy.deepcopy(cfg)
        strat = "tstr_synthetic_tb"
        c["strategies"][strat] = {"augment": False, "balance": "none", "loss": "ce"}
        c["train"]["keep_checkpoint"] = True
        model = sc["tstr_model"]
        old = D["work"] / "diagnostics" / "synthetic_checks" / g / "b_tstr.csv"
        old_df = pd.read_csv(old) if old.exists() else None
        for seed in sc["tstr_seeds"]:
            rdir = out / g / "b_runs_ckpt"
            res = run_one(c, "tstr", ratio, strat, model, int(seed), train, va, te, rdir, log)
            run_dir = rdir / res["run_id"]
            ck = run_dir / "best.pt"
            if not ck.exists():
                log.warning(f"(probe) {g} s{seed}: best.pt tidak ada di {run_dir} (run lama tanpa checkpoint?).")
                continue
            m = load_json(run_dir / "metrics.json")["test"]
            if old_df is not None and (old_df["seed"] == int(seed)).any():
                o = old_df[old_df["seed"] == int(seed)].iloc[0]
                repro.append({"generator": g, "seed": int(seed),
                              "tb_recall_original": o["syn_tb_recall"], "tb_recall_rerun": m.get("tb_recall"),
                              "macro_f1_original": o["syn_macro_f1"], "macro_f1_rerun": m.get("macro_f1")})
            preds = predict_groups(cfg, ck, groups, log)
            for (src_, cls), pred in preds.items():
                rows.append({"generator": g, "seed": int(seed), "source": src_, "cls": cls, "n": len(pred),
                             "n_pred_TB": int((pred == t).sum()), "frac_pred_TB": float((pred == t).mean()),
                             **{f"frac_pred_{n}": float((pred == j).mean()) for j, n in enumerate(names)}})
            log.info(f"(probe) {g} s{seed}: " + ", ".join(
                f"{s_}/{c_} TB {np.mean(p_ == t):.3f}" for (s_, c_), p_ in preds.items()))
    if not rows:
        return None
    per = pd.DataFrame(rows)
    per.to_csv(out / "probe_per_run.csv", index=False)
    if repro:
        pd.DataFrame(repro).to_csv(out / "probe_repro.csv", index=False)
    summ = []
    non_tb = [names[i] for i in others]
    for g, d in per.groupby("generator", sort=False):
        r = {"generator": g, "n_seeds": d["seed"].nunique()}
        for src_ in ("synthetic", "real_test"):
            x = d[(d["source"] == src_) & (d["cls"].isin(non_tb))]
            agg = x.groupby("seed")[["n_pred_TB", "n"]].sum()
            seed_rate = agg["n_pred_TB"] / agg["n"]
            ns_ = max(1, x["seed"].nunique())   # citra yang sama dinilai tiap seed -> CI per jumlah citra, bukan x seed
            lo, hi = wilson(x["n_pred_TB"].sum() / ns_, x["n"].sum() / ns_)
            r.update({f"{src_}_nonTBclasses_pred_TB": float(seed_rate.mean()),
                      f"{src_}_nonTBclasses_ci_lo": lo, f"{src_}_nonTBclasses_ci_hi": hi})
            for n in non_tb:
                y = d[(d["source"] == src_) & (d["cls"] == n)]
                r[f"{src_}_{n}_pred_TB"] = float(y["frac_pred_TB"].mean())
        for src_ in ("synthetic_unused", "real_test"):
            y = d[(d["source"] == src_) & (d["cls"] == tbn)]
            r[f"{src_}_TB_pred_TB"] = float(y["frac_pred_TB"].mean()) if len(y) else np.nan
        syn_r, real_r = r["synthetic_nonTBclasses_pred_TB"], r["real_test_nonTBclasses_pred_TB"]
        fold = syn_r / real_r if real_r > 0 else float("inf")
        r["fold_synthetic_vs_real"] = fold
        r["verdict"] = ("DIDUKUNG" if (syn_r >= RULE_ABS and fold >= RULE_FOLD)
                        else "DIDUKUNG SEBAGIAN" if fold >= RULE_FOLD else "TIDAK DIDUKUNG")
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "probe_summary.csv", index=False)
    return summ


# ----------------------------------------------------------------------------- laporan
def report(op, pr, out):
    L = ["=" * 78, "TITIK OPERASI TB DAN PROBE SIDIK JARI (analisis tambahan artikel 3)", "=" * 78]
    if op is not None:
        L += ["", "(1) Titik operasi kelas TB pada test set asli (rata-rata seed)",
              f"  {'generator':<16}{'uji':<9}{'sens':>7}{'spes':>7}{'PPV':>7}{'F1 TB':>7}{'mF1':>7}"
              f"{'Nor->TB':>9}{'nTB->TB':>9}"]
        for _, r in op.iterrows():
            nor = [c for c in op.columns if c.startswith("frac_") and c.endswith("_pred_TB")]
            L.append(f"  {r['generator']:<16}{r['check']:<9}{r['tb_sensitivity']:7.3f}{r['tb_specificity']:7.3f}"
                     f"{r['tb_ppv']:7.3f}{r['tb_f1']:7.3f}{r['macro_f1']:7.3f}"
                     + "".join(f"{r[c]:9.3f}" for c in nor))
        L.append("  Nor->TB / nTB->TB = fraksi citra Normal / non-TB ASLI yang diprediksi TB.")
    if pr is not None:
        L += ["", "(2) Probe sidik jari: model uji (b) (TB latih = sintetis) memprediksi citra yang tidak dilatihkan",
              f"  Aturan (ditetapkan 17 Nov 2026): DIDUKUNG bila P(TB | Normal/non-TB sintetis) >= {RULE_ABS:.2f} "
              f"dan >= {RULE_FOLD:.0f} x P(TB | Normal/non-TB asli)"]
        for _, r in pr.iterrows():
            L += [f"  {r['generator']} ({r['n_seeds']} seed): Normal/non-TB SINTETIS -> TB "
                  f"{r['synthetic_nonTBclasses_pred_TB']:.3f} [{r['synthetic_nonTBclasses_ci_lo']:.3f}, "
                  f"{r['synthetic_nonTBclasses_ci_hi']:.3f}] | ASLI -> TB {r['real_test_nonTBclasses_pred_TB']:.3f} "
                  f"[{r['real_test_nonTBclasses_ci_lo']:.3f}, {r['real_test_nonTBclasses_ci_hi']:.3f}] | "
                  f"rasio {r['fold_synthetic_vs_real']:.1f}x -> {r['verdict']}",
                  f"      TB sintetis tak terpakai -> TB {r['synthetic_unused_TB_pred_TB']:.3f} | "
                  f"TB asli -> TB {r['real_test_TB_pred_TB']:.3f}"]
        rp = out / "probe_repro.csv"
        if rp.exists():
            d = pd.read_csv(rp)
            L += ["", "  Reproduksibilitas run ulang vs b_tstr.csv asli (selisih maksimum): "
                  f"TB recall {np.nanmax(np.abs(d['tb_recall_rerun'] - d['tb_recall_original'])):.3f}, "
                  f"macro-F1 {np.nanmax(np.abs(d['macro_f1_rerun'] - d['macro_f1_original'])):.3f}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--part", default="metrics", choices=["metrics", "probe", "all"])
    ap.add_argument("--generators", default="", help="pisahkan dengan koma; default semua di synthetic_checks/")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    sc = {**DEFAULTS, **(cfg.get("cgan_checks") or {})}
    out = D["work"] / "diagnostics" / "fingerprint_probe"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("fprobe", str(D["logs"] / "20_fingerprint_probe_cgan.log"))
    gens = generators_from_args(args, D)
    log.info(f"Bagian: {args.part} | generator: {', '.join(gens)}")
    op = pr = None
    if args.part in ("metrics", "all"):
        op = part_metrics(cfg, D, gens, sc, out, log)
    if args.part in ("probe", "all"):
        restore_cache(cfg, D, log)
        pr = part_probe(cfg, D, gens, sc, out, log)
    if op is None and (out / "tb_operating_points.csv").exists():
        op = pd.read_csv(out / "tb_operating_points.csv")
    if pr is None and (out / "probe_summary.csv").exists():
        pr = pd.read_csv(out / "probe_summary.csv")
    txt = report(op, pr, out)
    (out / "fingerprint_probe_report.txt").write_text(txt, encoding="utf-8")
    save_json({"part": args.part, "generators": gens, "rule_abs": RULE_ABS, "rule_fold": RULE_FOLD,
               "probe_n_per_class": PROBE_N_PER_CLASS, "probe_seed": PROBE_SEED}, out / "fingerprint_probe_meta.json")
    print(txt)


if __name__ == "__main__":
    main()
