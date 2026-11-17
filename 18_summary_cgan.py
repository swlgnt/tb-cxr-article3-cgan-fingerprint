#!/usr/bin/env python
"""Langkah A3-6: rekap tahap 1 untuk SEMUA generator (DCGAN artikel 1 + varian CGAN) dalam satu tabel.

Boleh dijalankan kapan saja; generator yang belum selesai dilewati.
Keluaran (work_cgan/results/cgan/):
  summary_report.txt          ringkasan untuk dibaca/dikirim (tanpa citra pasien; aman dibagikan)
  quality_summary.csv/.xlsx   kualitas per generator x kelas, pemeriksaan a/b/cas/c, data pelatihan
  fig_samples_<kelas>.png     baris = generator, 6 citra sintetis acak per generator (+ baris citra asli)
  fig_quality_<metrik>.png    KID/FID vs validasi, precision, recall, coverage per kelas & generator
Contoh:
  python 18_summary_cgan.py --config config_cgan.yaml
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.utils import get_dirs, get_logger, load_config, load_json  # noqa: E402

ORDER = ["dcgan", "cgan", "cgan_w", "cgan_w_ssim", "cgan_w_perc", "cgan_opt", "cgan_ssim_perc"]
QCOLS = ["fid_vs_val", "fid_train_vs_val_reference", "kid_vs_val", "kid_vs_val_std", "fid_vs_train", "kid_vs_train",
         "precision", "recall", "density", "coverage", "ref_val_precision", "ref_val_recall", "ref_val_density",
         "ref_val_coverage", "frac_fake_closer_than_real_p1", "frac_fake_closer_than_real_p5",
         "ssim_to_nearest_train_mean", "ssim_to_nearest_train_max", "diversity_pairwise_ssim_fake",
         "diversity_pairwise_ssim_real", "n_fake", "n_real_train", "n_real_val"]


def gen_order(gens):
    return [g for g in ORDER if g in gens] + sorted(g for g in gens if g not in ORDER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    out = D["work"] / "results" / "cgan"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("csum", str(D["logs"] / "18_summary_cgan.log"))
    names = cfg["data"]["class_names"]
    short = cfg["data"]["short_names"]

    gens = []
    for p in sorted((D["work"] / "synthetic").glob("*/quality_report.json")):
        if "per_class" in load_json(p):
            gens.append(p.parent.name)
        else:  # mis. laporan versi artikel 1 yang ikut tersalin bersama DCGAN
            log.warning(f"{p.parent.name}: quality_report.json bukan format artikel 3 -> jalankan "
                        f"python 16_quality_cgan.py --config {args.config} --generator {p.parent.name}")
    gens = gen_order(gens)
    if not gens:
        raise SystemExit("Belum ada quality_report.json format artikel 3. Jalankan 16_quality_cgan.py dulu.")
    q_rows, chk_rows, tr_rows = [], [], []
    for gname in gens:
        q = load_json(D["work"] / "synthetic" / gname / "quality_report.json")
        for cn, rep in q["per_class"].items():
            q_rows.append({"generator": gname, "cls": cn, **{k: rep.get(k, np.nan) for k in QCOLS}})
        cf = D["work"] / "diagnostics" / "synthetic_checks" / gname / "synthetic_checks_report.json"
        if cf.exists():
            R = load_json(cf)
            for cn in names:
                r = {"generator": gname, "cls": cn}
                a = ((R.get("a") or {}).get("per_class") or {}).get(cn)
                if a:
                    r.update({"a_frac_pred_own": a["synthetic_frac_pred_own"], "a_real_val_frac_pred_own":
                              a["real_val_frac_pred_own"], "a_status": a["status"]})
                c = (R.get("c") or {}).get(cn)
                if c:
                    for v in ("raw", "matched"):
                        if v in c:
                            r.update({f"c_{v}_max_acc": c[v]["max_cv_acc"], f"c_{v}_status": c[v]["status"]})
                if len(r) > 2:
                    chk_rows.append(r)
            for key in ("b", "cas"):
                b = R.get(key)
                if b:
                    chk_rows.append({"generator": gname, "cls": "(" + key + ")", f"{key}_relative": b["relative"],
                                     f"{key}_status": b["status"], f"{key}_syn_macro_f1": b["syn_macro_f1_mean"],
                                     f"{key}_real_macro_f1": b["real_macro_f1_mean"], f"{key}_syn_tb_recall":
                                     b["syn_tb_recall_mean"], f"{key}_real_tb_recall": b["real_tb_recall_mean"]})
        df_ = D["work"] / "gan" / gname / "done.json"
        if df_.exists():
            d = load_json(df_)
            tr_rows.append({"generator": gname, **{k: d.get(k) for k in (
                "best_step", "best_kid_mean", "best_fid_mean", "best_fid", "best_kid", "n_evals",
                "n_evals_passing_guard", "guard_failed", "train_minutes", "G_params_M", "D_params_M",
                "w_ssim_median", "w_perc_median", "git_commit")}})
    Q, C, T = pd.DataFrame(q_rows), pd.DataFrame(chk_rows), pd.DataFrame(tr_rows)
    Q.to_csv(out / "quality_summary.csv", index=False)
    with pd.ExcelWriter(out / "quality_summary.xlsx") as xw:
        Q.to_excel(xw, sheet_name="kualitas_per_kelas", index=False)
        if len(C):
            C.to_excel(xw, sheet_name="pemeriksaan_abcas_c", index=False)
        if len(T):
            T.to_excel(xw, sheet_name="pelatihan_generator", index=False)
        bench = D["work"] / "gan" / "benchmark.csv"
        if bench.exists():
            pd.read_csv(bench).to_excel(xw, sheet_name="benchmark", index=False)

    # ---------------- teks ringkas
    L = ["RINGKASAN TAHAP 1 ARTIKEL 3 (CGAN)", f"generator: {', '.join(gens)}", ""]
    for cn in names:
        sub = Q[Q["cls"] == cn]
        if sub.empty:
            continue
        L.append(f"== {cn} ==")
        L.append(f"  {'generator':<15}{'FIDval':>8}{'(ref)':>8}{'KIDval':>9}{'P':>7}{'R':>7}{'D':>7}{'C':>7}"
                 f"{'dekat-p5':>10}{'divSSIM':>9}{'(asli)':>8}")
        for _, r in sub.iterrows():
            L.append(f"  {r['generator']:<15}{r['fid_vs_val']:>8.1f}{r['fid_train_vs_val_reference']:>8.1f}"
                     f"{r['kid_vs_val']:>9.4f}{r['precision']:>7.3f}{r['recall']:>7.3f}{r['density']:>7.3f}"
                     f"{r['coverage']:>7.3f}{100 * r['frac_fake_closer_than_real_p5']:>9.1f}%"
                     f"{r['diversity_pairwise_ssim_fake']:>9.3f}{r['diversity_pairwise_ssim_real']:>8.3f}")
        ref = sub.iloc[0]
        L.append(f"  acuan validasi asli: P {ref['ref_val_precision']:.3f} R {ref['ref_val_recall']:.3f} "
                 f"D {ref['ref_val_density']:.3f} C {ref['ref_val_coverage']:.3f} (ukuran sampel berbeda; lihat panduan)")
        if len(C) and "a_status" in C:
            ca = C[(C["cls"] == cn) & C["a_status"].notna()] if "a_status" in C else C.iloc[0:0]
            for _, r in ca.iterrows():
                cr = f" | sidik jari raw {r.get('c_raw_max_acc', np.nan):.2f} matched {r.get('c_matched_max_acc', np.nan):.2f}" \
                    if "c_raw_max_acc" in r and pd.notna(r.get("c_raw_max_acc")) else ""
                L.append(f"  (a) {r['generator']:<13} dikenali {r['a_frac_pred_own']:.3f} -> {r['a_status']}{cr}")
        L.append("")
    for key in ("b", "cas"):
        if len(C) and f"{key}_status" in C:
            L.append(f"== ({key}) {'TB diganti sintetis' if key == 'b' else 'semua kelas diganti sintetis'} ==")
            for _, r in C[C[f"{key}_status"].notna()].iterrows():
                L.append(f"  {r['generator']:<15} relatif {r[f'{key}_relative']:.2f} -> {r[f'{key}_status']} | macro-F1 "
                         f"{r[f'{key}_syn_macro_f1']:.3f} (asli {r[f'{key}_real_macro_f1']:.3f}) | TB recall "
                         f"{r[f'{key}_syn_tb_recall']:.3f} (asli {r[f'{key}_real_tb_recall']:.3f})")
            L.append("")
    if len(T):
        L.append("== pelatihan generator ==")
        L.append(T.to_string(index=False))
    (out / "summary_report.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

    # ---------------- gambar: sampel per kelas
    design, ratio = cfg["imbalance"]["design"], str(cfg["cgan_study"].get("ratio", "orig"))
    tr = pd.read_csv(D["splits"] / f"train_{design}_r{ratio}.csv")
    pcol = "path_cached" if "path_cached" in tr else "path"
    k = 6
    for c, cn in enumerate(names):
        rows = [("asli", tr[tr["label"] == c][pcol].tolist())]
        for gname in gens:
            s = pd.read_csv(D["work"] / "synthetic" / gname / "synthetic.csv")
            s = s[s["label"] == c]
            if len(s):
                rows.append((gname, [str(D["work"] / "synthetic" / gname / p) for p in s["path"]]))
        if len(rows) < 2:
            continue
        rng = np.random.default_rng(c)
        fig, axes = plt.subplots(len(rows), k, figsize=(1.5 * k, 1.6 * len(rows)), squeeze=False)
        for i, (lab, paths) in enumerate(rows):
            sel = rng.choice(len(paths), min(k, len(paths)), replace=False)
            for j in range(k):
                axes[i, j].axis("off")
                if j < len(sel):
                    with Image.open(paths[sel[j]]) as im:
                        axes[i, j].imshow(im.convert("L").resize((256, 256)), cmap="gray", vmin=0, vmax=255)
            axes[i, 0].text(-0.05, 0.5, lab, transform=axes[i, 0].transAxes, rotation=90, ha="right", va="center",
                            fontsize=7)
        fig.suptitle(cn, fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"fig_samples_{short[cn]}.png", dpi=200); plt.close(fig)

    # ---------------- gambar: metrik kualitas
    for metric, lab in (("kid_vs_val", "KID vs validasi (makin kecil makin baik)"),
                        ("fid_vs_val", "FID vs validasi (makin kecil makin baik)"),
                        ("precision", "precision (realisme)"), ("recall", "recall (keragaman)"),
                        ("coverage", "coverage")):
        piv = Q.pivot(index="generator", columns="cls", values=metric).reindex(gens)
        piv = piv[[n for n in names if n in piv.columns]]
        fig, ax = plt.subplots(figsize=(1.2 + 1.0 * len(gens), 3.2))
        w = 0.8 / max(1, piv.shape[1])
        for j, cn in enumerate(piv.columns):
            ax.bar(np.arange(len(gens)) + j * w - 0.4 + w / 2, piv[cn].values, w, label=cn)
        if metric == "fid_vs_val":
            for j, cn in enumerate(piv.columns):
                ref = Q.loc[Q["cls"] == cn, "fid_train_vs_val_reference"].dropna()
                if len(ref):
                    ax.axhline(ref.iloc[0], color=f"C{j}", ls=":", lw=1)
        ax.set_xticks(range(len(gens))); ax.set_xticklabels(gens, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(lab, fontsize=8); ax.legend(fontsize=6); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(out / f"fig_quality_{metric}.png", dpi=200); plt.close(fig)
    log.info(f"SELESAI: {out / 'summary_report.txt'} dan {out / 'quality_summary.xlsx'}")


if __name__ == "__main__":
    main()
