#!/usr/bin/env python
"""Langkah A3-5: pemeriksaan objektif citra sintetis, PROTOKOL SAMA untuk DCGAN artikel 1 dan semua varian
CGAN. Ambang di config_cgan.yaml (cgan_checks), ditetapkan sebelum hasil dilihat.

  (a)   juri   : 20 model baseline artikel 1 (data asli saja; 4 arsitektur x 5 seed) memprediksi citra
                 sintetis tiap kelas. Untuk CGAN = "akurasi kondisi": apakah citra yang dikondisikan sebagai
                 kelas y memang dikenali sebagai kelas y? Juri sah untuk kelas y bila mengenali >= 80% citra
                 VALIDASI asli kelas y. (Untuk TB identik dengan uji a artikel 2.)
  (b)   tstr   : TB asli di data latih diganti TB sintetis (jumlah sama); Normal & non-TB tetap asli. Uji pada
                 test set asli; dibandingkan dengan run baseline artikel 1 (model & seed sama).
                 IDENTIK dengan uji b artikel 2 -> DCGAN dan CGAN langsung sebanding.
  (cas) cas    : SEMUA kelas diganti citra sintetis (jumlah per kelas = data latih asli). Classification
                 Accuracy Score penuh (Ravuri & Vinyals, 2019); hanya untuk generator kondisional.
  (c)   sidik  : model sederhana membedakan citra ASLI vs SINTETIS per kelas dari histogram, thumbnail, dan
                 tepi (validasi silang 5 lipatan), dalam dua versi:
                   raw     = citra asli dari cache 320 px (identik dengan uji c artikel 2)
                   matched = citra asli dirender ulang ke 256 px PNG dengan fungsi yang sama yang dipakai
                             saat melatih GAN (src.gan_eval.load_uint8). Sintetis dan asli kini menempuh
                             jalur pemrosesan yang sama, sehingga sidik jari yang tersisa berasal dari
                             generator, bukan dari beda resize/kompresi.

Contoh:
  python 17_synthetic_checks_cgan.py --config config_cgan.yaml --generator cgan_opt
  python 17_synthetic_checks_cgan.py --config config_cgan.yaml --generator dcgan --checks a,c,b
  python 17_synthetic_checks_cgan.py --config config_cgan.yaml --generator cgan --checks a,c   # tanpa pelatihan
Keluaran: work_cgan/diagnostics/synthetic_checks/<generator>/
  synthetic_checks_report.txt/.json, a_per_run.csv, a_matrix.csv, a_per_image.csv, fig_a_<kelas>.png,
  b_tstr.csv, cas.csv, c_fingerprint.csv, b_runs/, cas_runs/, real256/
"""
import argparse
import copy
import importlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.dataset import load_synthetic  # noqa: E402
from src.tbx11k import restore_cache  # noqa: E402
from src.utils import get_dirs, get_logger, load_config, load_json, make_run_id, save_json  # noqa: E402

ALL_CHECKS = ["a", "c", "b", "cas"]
DEFAULTS = {"n_synthetic_per_class": 500, "sample_seed": 2026, "judge_ratio": "orig", "a_good": 0.70,
            "a_bad": 0.50, "a_min_real_recall": 0.80, "tstr_model": "resnet50", "tstr_seeds": [42, 43, 44],
            "b_good_rel_recall": 0.80, "b_bad_rel_recall": 0.50, "cas_good_rel_f1": 0.80, "cas_bad_rel_f1": 0.50,
            "c_strong_acc": 0.90}


def grade(value, good, bad):
    if value is None or not np.isfinite(value):
        return "TIDAK DIHITUNG"
    return "BAIK" if value >= good else ("BURUK" if value < bad else "MERAGUKAN")


# ----------------------------------------------------------------------------- (a)
def check_a(cfg, D, syn_s, out, log, sc):
    import torch
    from torch.utils.data import DataLoader

    from src.dataset import CXRDataset, build_transforms
    from src.models import build_model
    from src.trainer import predict

    names = cfg["data"]["class_names"]
    design, ref = cfg["imbalance"]["design"], cfg["analysis"]["reference_strategy"]
    ckpts = sorted(D["runs"].glob(f"{design}__r{sc['judge_ratio']}__{ref}__*__s*/best.pt"))
    if not ckpts:
        log.warning("(a) Tidak ada best.pt baseline artikel 1 di results/runs. Lewati (lihat 13_setup_cgan_study.py).")
        return None
    val = pd.read_csv(D["splits"] / "val.csv")
    vcol = "path_cached" if "path_cached" in val else "path"
    groups = {}
    for c, n in enumerate(names):
        s = syn_s[syn_s["label"] == c]
        if len(s):
            groups[("synthetic", c)] = s.assign(p=s["path"])[["image_id", "p", "label"]]
        g = val[val["label"] == c]
        groups[("real_val", c)] = g.assign(p=g[vcol])[["image_id", "p", "label"]]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = torch.float16 if (dev.type == "cuda" and cfg["train"].get("amp", True)) else None
    nw = int(cfg["train"].get("num_workers", 4))
    rows, per_img = [], []
    for ck in ckpts:
        c_ = torch.load(ck, map_location="cpu", weights_only=False)
        model, _ = build_model(c_["timm_name"], len(names), pretrained=False, drop_rate=0.0)
        model.load_state_dict(c_["model"])
        model.to(dev)
        tf = build_transforms(c_["img_size"], False, False, cfg["augmentation"], c_["mean"], c_["std"],
                              cfg["data"].get("clahe"), cfg["data"])
        meta = c_.get("meta", {})
        for (kind, c), gdf in groups.items():
            dl = DataLoader(CXRDataset(gdf, tf, "p"), batch_size=64, shuffle=False, num_workers=nw)
            prob, _, idx, _ = predict(model, dl, dev, amp)
            pred = prob.argmax(1)
            r = {"run": ck.parent.name, "model": meta.get("model"), "seed": meta.get("seed"), "group": kind,
                 "cls": names[c], "n": len(gdf), "mean_prob_own": float(prob[:, c].mean())}
            r.update({f"frac_pred_{n}": float((pred == j).mean()) for j, n in enumerate(names)})
            rows.append(r)
            if kind == "synthetic":
                per_img.append(pd.DataFrame({"image_id": gdf["image_id"].values[idx], "path": gdf["p"].values[idx],
                                             "cls": names[c], "run": ck.parent.name, "prob_own": prob[:, c],
                                             "pred_own": (pred == c).astype(int)}))
        own = [(x["cls"], x["frac_pred_" + x["cls"]]) for x in rows
               if x["run"] == ck.parent.name and x["group"] == "synthetic"]
        log.info(f"(a) juri {ck.parent.name}: sintetis dikenali sebagai kelasnya: "
                 + ", ".join(f"{cn} {v:.3f}" for cn, v in own))
        del model
    pr = pd.DataFrame(rows)
    # sah per (juri, kelas): juri mengenali >= a_min_real_recall citra validasi ASLI kelas itu
    rv = pr[pr["group"] == "real_val"].copy()
    rv["own"] = [r[f"frac_pred_{r['cls']}"] for _, r in rv.iterrows()]
    valid = {(r["run"], r["cls"]) for _, r in rv.iterrows() if r["own"] >= sc["a_min_real_recall"]}
    pr["valid"] = [(r["run"], r["cls"]) in valid for _, r in pr.iterrows()]
    pr.to_csv(out / "a_per_run.csv", index=False)
    res = {"n_judges": len(ckpts), "per_class": {}}
    mat = []
    for c, n in enumerate(names):
        sub = pr[(pr["cls"] == n) & pr["valid"]]
        ns = sub[sub["group"] == "synthetic"]
        nr = sub[sub["group"] == "real_val"]
        if ns.empty:
            continue
        for kind, d in (("synthetic", ns), ("real_val", nr)):
            mat.append({"group": kind, "cls": n, "n_valid_judges": len(d),
                        **{f"pred_{m}": float(d[f"frac_pred_{m}"].mean()) for m in names}})
        own = float(ns[f"frac_pred_{n}"].mean())
        res["per_class"][n] = {"n_valid_judges": int(len(ns)), "synthetic_frac_pred_own": own,
                               "real_val_frac_pred_own": float(nr[f"frac_pred_{n}"].mean()),
                               "synthetic_frac_pred": {m: float(ns[f"frac_pred_{m}"].mean()) for m in names},
                               "status": grade(own, sc["a_good"], sc["a_bad"])}
        if len(ns) < pr[(pr["cls"] == n) & (pr["group"] == "synthetic")].shape[0]:
            log.warning(f"(a) {n}: {len(ns)} dari {len(ckpts)} juri sah (sisanya < {sc['a_min_real_recall']:.2f} "
                        "pada validasi asli)")
    for n in names:
        if n in res["per_class"] and res["per_class"][n]["n_valid_judges"] == 0:
            res["per_class"][n]["status"] = "TIDAK VALID"
    pd.DataFrame(mat).to_csv(out / "a_matrix.csv", index=False)
    if per_img:
        pi = pd.concat(per_img)
        pi = pi[[(r, c) in valid for r, c in zip(pi["run"], pi["cls"])]]
        pi = (pi.groupby(["cls", "image_id", "path"], as_index=False)
              .agg(mean_prob_own=("prob_own", "mean"), frac_runs_pred_own=("pred_own", "mean"))
              .sort_values(["cls", "mean_prob_own"], ascending=[True, False]))
        pi.to_csv(out / "a_per_image.csv", index=False)
        short = cfg["data"]["short_names"]
        for n, g in pi.groupby("cls"):
            k = min(8, len(g))
            fig, axes = plt.subplots(2, k, figsize=(1.7 * k, 3.9), squeeze=False)
            for rr, (sub, title) in enumerate(((g.head(k), "paling dikenali"), (g.tail(k)[::-1], "paling TIDAK dikenali"))):
                for j, (_, row) in enumerate(sub.iterrows()):
                    with Image.open(row["path"]) as im:
                        axes[rr, j].imshow(im.convert("L"), cmap="gray")
                    axes[rr, j].set_title(f"P({short[n]}) {row['mean_prob_own']:.2f}", fontsize=7)
                    axes[rr, j].axis("off")
                axes[rr, 0].text(-0.08, 0.5, title, transform=axes[rr, 0].transAxes, rotation=90, ha="right",
                                 va="center", fontsize=7)
            fig.suptitle(f"Sintetis {n}", fontsize=8)
            fig.tight_layout(); fig.savefig(out / f"fig_a_{short[n]}.png", dpi=200); plt.close(fig)
    return res


# ----------------------------------------------------------------------------- (b) & (cas)
def _baseline_metrics(D, design, ratio, ref, model, seed):
    f = D["runs"] / make_run_id(design, ratio, ref, model, int(seed)) / "metrics.json"
    return load_json(f)["test"] if f.exists() else {}


def _syn_rows(pick, c, cn):
    return pd.DataFrame({"image_id": pick["image_id"].values, "path": pick["path"].values,
                         "path_cached": pick["path"].values, "label": c, "cls": cn})


def check_b(cfg, D, ratio, syn, out, log, sc, mode):
    """mode 'b': hanya TB diganti sintetis; mode 'cas': semua kelas diganti sintetis."""
    from src.trainer import run_one

    names = cfg["data"]["class_names"]
    tbn = cfg["data"]["minority_class"]
    design, ref = cfg["imbalance"]["design"], cfg["analysis"]["reference_strategy"]
    tr = pd.read_csv(D["splits"] / f"train_{design}_r{ratio}.csv")
    va, te = pd.read_csv(D["splits"] / "val.csv"), pd.read_csv(D["splits"] / "test.csv")
    targets = [names.index(tbn)] if mode == "b" else list(range(len(names)))
    parts = [tr[~tr["label"].isin(targets)]]
    for c in targets:
        need = int((tr["label"] == c).sum())
        pool = syn[syn["label"] == c].sort_values("image_id").reset_index(drop=True)
        if need > len(pool):
            log.warning(f"({mode}) Butuh {need} citra sintetis {names[c]}, tersedia {len(pool)}. Lewati.")
            return None
        pick = pool.iloc[np.random.default_rng(int(sc["sample_seed"]) + 1 + c).permutation(len(pool))[:need]]
        parts.append(_syn_rows(pick, c, names[c]))
    train = pd.concat(parts, ignore_index=True)
    log.info(f"({mode}) Data latih: {train['cls'].value_counts().to_dict()} (sintetis: "
             f"{', '.join(names[c] for c in targets)})")
    c = copy.deepcopy(cfg)
    strat = "tstr_synthetic_tb" if mode == "b" else "cas_all_synthetic"
    c["strategies"][strat] = {"augment": False, "balance": "none", "loss": "ce"}
    c["train"]["keep_checkpoint"] = False
    model = sc["tstr_model"]
    rows = []
    for seed in sc["tstr_seeds"]:
        res = run_one(c, "tstr" if mode == "b" else "cas", ratio, strat, model, int(seed), train, va, te,
                      out / f"{mode}_runs", log)
        m = load_json(out / f"{mode}_runs" / res["run_id"] / "metrics.json")["test"]
        r0 = _baseline_metrics(D, design, ratio, ref, model, seed)
        if not r0:
            log.warning(f"({mode}) Run pembanding artikel 1 tidak ada: {make_run_id(design, ratio, ref, model, int(seed))}")
        keys = ["macro_f1", "tb_recall", "tb_precision", "tb_auc", "macro_auc", "normal_recall", "nontb_recall"]
        rows.append({"model": model, "seed": int(seed), **{f"syn_{k}": m.get(k) for k in keys},
                     **{f"real_{k}": r0.get(k, np.nan) for k in keys}})
    df = pd.DataFrame(rows)
    df.to_csv(out / ("b_tstr.csv" if mode == "b" else "cas.csv"), index=False)
    key = "tb_recall" if mode == "b" else "macro_f1"
    real_mean = df[f"real_{key}"].mean()
    rel = float(df[f"syn_{key}"].mean() / real_mean) if (df[f"real_{key}"].notna().all() and real_mean > 0) else float("nan")
    res = {"model": model, "seeds": list(map(int, sc["tstr_seeds"])), "replaced_classes": [names[c] for c in targets],
           "key_metric": key, "relative": rel,
           **{f"syn_{k}_mean": float(df[f"syn_{k}"].mean()) for k in ("macro_f1", "tb_recall", "tb_auc", "macro_auc")},
           **{f"real_{k}_mean": float(df[f"real_{k}"].mean()) for k in ("macro_f1", "tb_recall", "tb_auc", "macro_auc")}}
    good, bad = (sc["b_good_rel_recall"], sc["b_bad_rel_recall"]) if mode == "b" else (sc["cas_good_rel_f1"], sc["cas_bad_rel_f1"])
    res["status"] = grade(rel, good, bad)
    return res


# ----------------------------------------------------------------------------- (c)
def render_real256(paths, ids, dst, size):
    """Render citra asli dengan fungsi yang SAMA seperti saat melatih GAN (load_uint8: bicubic ke 256 px)."""
    from src.gan_eval import load_uint8
    dst.mkdir(parents=True, exist_ok=True)
    out = []
    for p, i in zip(paths, ids):
        f = dst / f"{str(i).replace('/', '__')}.png"
        if not f.exists():
            Image.fromarray(load_uint8([p], size)[0, 0].numpy()).save(f)
        out.append(str(f))
    return out


def check_c(cfg, D, ratio, syn_s, out, log, sc):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    diag = importlib.import_module("08_leakage_diagnostics")  # ekstraksi ciri yang SAMA dengan langkah 8 & artikel 2
    names = cfg["data"]["class_names"]
    short = cfg["data"]["short_names"]
    design = cfg["imbalance"]["design"]
    tr = pd.read_csv(D["splits"] / f"train_{design}_r{ratio}.csv")
    pcol = "path_cached" if "path_cached" in tr else "path"
    prep = {k: cfg["data"].get(k) for k in ("border_crop", "intensity_norm")}
    S = cfg["gan"]["img_size"]
    rows = []
    for c, cn in enumerate(names):
        syn_c = syn_s[syn_s["label"] == c]
        if syn_c.empty:
            continue
        real = tr[tr["label"] == c].sort_values("image_id")
        n = min(len(real), len(syn_c))
        rng = np.random.default_rng(int(sc["sample_seed"]) + 2 + c)
        real = real.iloc[rng.permutation(len(real))[:n]]
        synp = syn_c.iloc[rng.permutation(len(syn_c))[:n]]
        real_m = render_real256(real[pcol], real["image_id"], D["work"] / "diagnostics" / "real256" / short[cn], S)
        f_syn = [diag._features(p, prep) for p in synp["path"]]
        y = np.r_[np.zeros(n, int), np.ones(n, int)]
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        for version, real_paths in (("raw", list(real[pcol])), ("matched", real_m)):
            feats = [diag._features(p, prep) for p in real_paths] + f_syn
            for label, key in (("statistik intensitas global", "low"), ("citra 16x16", "t16"),
                               ("citra 32x32", "t32"), ("tepi citra saja (tengah ditutup)", "border")):
                X = np.nan_to_num(np.stack([f[key] for f in feats]))
                for mname, m in (("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
                                 ("gboost", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0))):
                    p = cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]
                    rows.append({"cls": cn, "version": version, "features": label, "model": mname, "n_per_group": n,
                                 "cv_acc": accuracy_score(y, p > 0.5), "cv_auc": roc_auc_score(y, p)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "c_fingerprint.csv", index=False)
    res = {}
    for (cn, version), g in df.groupby(["cls", "version"]):
        best = g.loc[g.groupby("features")["cv_acc"].idxmax()].sort_values("cv_acc", ascending=False)
        mx = float(best["cv_acc"].max())
        st = "KUAT" if mx >= sc["c_strong_acc"] else ("SEDANG" if mx >= 0.5 + 0.5 * (sc["c_strong_acc"] - 0.5) else "LEMAH")
        res.setdefault(cn, {})[version] = {"max_cv_acc": mx, "status": st, "n_per_group": int(g["n_per_group"].iloc[0]),
                                           "per_features": best.drop(columns=["cls", "version"]).to_dict("records")}
        log.info(f"(c) {cn:<16} {version:<8} akurasi maks {mx:.3f} -> {st}")
    return res


# ----------------------------------------------------------------------------- laporan
def report(R, sc, names, tbn):
    L = [f"PEMERIKSAAN CITRA SINTETIS (artikel 3)  generator={R['generator']}  rasio={R['ratio']}", ""]
    a, c = R.get("a"), R.get("c")
    L += ["=" * 78, f"(a) 20 juri baseline artikel 1 memprediksi citra sintetis per kelas  [BAIK >= {sc['a_good']:.2f}, "
          f"BURUK < {sc['a_bad']:.2f}; juri sah bila mengenali >= {sc['a_min_real_recall']:.2f} validasi asli]", "=" * 78]
    if a:
        for n, v in a["per_class"].items():
            L.append(f"  {n:<16} dikenali sebagai kelasnya: {v['synthetic_frac_pred_own']:.3f} "
                     f"(validasi asli {v['real_val_frac_pred_own']:.3f}; {v['n_valid_judges']} juri sah)  -> {v['status']}")
            L.append("  " + " " * 17 + "diprediksi: " + ", ".join(f"{m} {x:.3f}" for m, x in v["synthetic_frac_pred"].items()))
        L.append("  Rincian: a_matrix.csv; visual: fig_a_<kelas>.png")
    else:
        L.append("  (tidak dijalankan)")
    for key, title in (("b", f"(b) TB asli diganti TB sintetis, uji pada data asli  [BAIK >= {sc['b_good_rel_recall']:.2f}, "
                             f"BURUK < {sc['b_bad_rel_recall']:.2f} x TB recall baseline]"),
                       ("cas", f"(cas) SEMUA kelas diganti sintetis, uji pada data asli  [BAIK >= {sc['cas_good_rel_f1']:.2f}, "
                               f"BURUK < {sc['cas_bad_rel_f1']:.2f} x macro-F1 baseline]")):
        L += ["", "=" * 78, title, "=" * 78]
        b = R.get(key)
        if b:
            L.append(f"  {b['model']}, seed {b['seeds']}")
            L.append(f"  macro-F1 {b['syn_macro_f1_mean']:.3f} vs asli {b['real_macro_f1_mean']:.3f} | TB recall "
                     f"{b['syn_tb_recall_mean']:.3f} vs {b['real_tb_recall_mean']:.3f} | TB AUC {b['syn_tb_auc_mean']:.3f} "
                     f"vs {b['real_tb_auc_mean']:.3f}")
            L.append(f"  relatif ({b['key_metric']}): {b['relative']:.2f}  -> {b['status']}")
        else:
            L.append("  (tidak dijalankan / tidak berlaku)")
    L += ["", "=" * 78, f"(c) Sidik jari asli vs sintetis (5-fold CV)  [KUAT >= {sc['c_strong_acc']:.2f}; tebakan = 0.50]",
          "    raw = asli dari cache (= artikel 2); matched = asli dirender 256 px seperti input GAN", "=" * 78]
    if c:
        for n, d in c.items():
            for version in ("raw", "matched"):
                if version in d:
                    v = d[version]
                    feats = ", ".join(f"{r['features'].split(' ')[0]} {r['cv_acc']:.2f}" for r in v["per_features"])
                    L.append(f"  {n:<16} {version:<8} maks {v['max_cv_acc']:.3f} -> {v['status']}   ({feats})")
    else:
        L.append("  (tidak dijalankan)")

    L += ["", "=" * 78, "KEPUTUSAN untuk kelas TB (aturan artikel 2, disepakati sebelum hasil)", "=" * 78]
    sa = ((a or {}).get("per_class", {}).get(tbn) or {}).get("status")
    sb = (R.get("b") or {}).get("status")
    if sa == "BAIK" and sb == "BAIK":
        dec = "LAYAK: citra TB sintetis memuat ciri yang dikenali sebagai TB dan berguna sebagai data latih."
    elif sa == "BURUK" and sb == "BURUK":
        dec = "TIDAK LAYAK: citra TB sintetis tidak memuat ciri TB yang dapat dikenali (setara label noise)."
    elif sa not in ("BAIK", "BURUK", "MERAGUKAN") or sb not in ("BAIK", "BURUK", "MERAGUKAN"):
        dec = f"BELUM LENGKAP: butuh hasil (a) dan (b) yang valid (sekarang a={sa or '-'}, b={sb or '-'})."
    else:
        dec = "TIDAK KONKLUSIF: (a) dan (b) tidak sejalan / di zona meragukan."
    L.append("  " + dec)
    if c and any(d.get("matched", {}).get("status") == "KUAT" for d in c.values()):
        L.append("  [!] Sidik jari KUAT bahkan setelah jalur pemrosesan disamakan (matched): generator meninggalkan ciri")
        L.append("      teknis; model bisa belajar 'sintetis = kelas tertentu'. Tulis sebagai keterbatasan.")
    if c and any(d.get("raw", {}).get("status") == "KUAT" and d.get("matched", {}).get("status") != "KUAT"
                 for d in c.values()):
        L.append("  [i] Sidik jari KUAT pada versi raw tetapi tidak pada matched: sebagian besar 'sidik jari' berasal dari")
        L.append("      beda jalur resize/penyimpanan citra, bukan dari generator. Relevan untuk tafsiran uji c artikel 2.")
    L.append("  Catatan: juri (a) bisa saja memakai shortcut (lihat 08_leakage_diagnostics.py); (a) adalah indikator,")
    L.append("  bukan bukti klinis, dan tidak menggantikan penilaian radiolog (Visual Turing test, tahap berikutnya).")
    R["decision_tb"] = dec
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--generator", required=True, help="nama folder di work_cgan/synthetic/ (mis. cgan_opt, dcgan)")
    ap.add_argument("--checks", default=",".join(ALL_CHECKS), help="subset dari a,c,b,cas")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    sc = {**DEFAULTS, **(cfg.get("cgan_checks") or {})}
    sc["judge_ratio"] = str(sc["judge_ratio"])
    name = args.generator
    ratio = str(cfg["cgan_study"].get("ratio", "orig"))
    out = D["work"] / "diagnostics" / "synthetic_checks" / name
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("ccheck", str(D["logs"] / f"17_synthetic_checks_{name}.log"))
    checks = [c.strip() for c in args.checks.split(",") if c.strip()]
    names, tbn = cfg["data"]["class_names"], cfg["data"]["minority_class"]
    syn_csv = D["work"] / "synthetic" / name / "synthetic.csv"
    if not syn_csv.exists():
        raise SystemExit(f"Tidak ditemukan: {syn_csv}. Jalankan 15_generate_cgan.py (atau 13_setup untuk dcgan).")
    restore_cache(cfg, D, log)
    syn = load_synthetic(str(syn_csv), names).sort_values("image_id").reset_index(drop=True)
    n = int(sc["n_synthetic_per_class"])
    parts = []
    for c in sorted(syn["label"].unique()):
        pool = syn[syn["label"] == c].reset_index(drop=True)
        k = min(n, len(pool))
        parts.append(pool.iloc[np.sort(np.random.default_rng(int(sc["sample_seed"]) + int(c)).choice(len(pool), k, replace=False))])
    syn_s = pd.concat(parts, ignore_index=True)
    log.info(f"Generator {name}: {len(syn)} citra sintetis ({syn['cls'].value_counts().to_dict()}); sampel uji a/c: "
             f"{syn_s['cls'].value_counts().to_dict()}")

    prev = out / "synthetic_checks_report.json"
    R = load_json(prev) if prev.exists() else {}
    R.update({"generator": name, "ratio": ratio, "config": args.config, "thresholds": sc})
    if "a" in checks:
        R["a"] = check_a(cfg, D, syn_s, out, log, sc)
    if "c" in checks:
        R["c"] = check_c(cfg, D, ratio, syn_s, out, log, sc)
    if "b" in checks:
        R["b"] = check_b(cfg, D, ratio, syn, out, log, sc, "b") if (syn["cls"] == tbn).any() else None
    if "cas" in checks:
        if syn["label"].nunique() == len(names):
            R["cas"] = check_b(cfg, D, ratio, syn, out, log, sc, "cas")
        else:
            log.info("(cas) dilewati: generator tidak menghasilkan semua kelas (mis. DCGAN artikel 1 = TB saja).")
            R["cas"] = None
    txt = report(R, sc, names, tbn)
    save_json(R, out / "synthetic_checks_report.json")
    (out / "synthetic_checks_report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    log.info(f"Laporan: {out / 'synthetic_checks_report.txt'}")


if __name__ == "__main__":
    main()
