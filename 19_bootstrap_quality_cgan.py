#!/usr/bin/env python
"""Langkah A3-7: interval kepercayaan (IK) 95% bootstrap untuk FID dan KID per kelas, serta perbandingan
BERPASANGAN antar-generator. Tanpa pelatihan; memakai citra sintetis yang sudah ada.

Apa yang dihitung (terhadap citra VALIDASI asli, metrik utama naskah):
  * KID per generator x kelas, dengan IK 95% persentil dari B ulangan bootstrap; FID hanya nilai titik.
    v1.4: FID TIDAK di-bootstrap. Pengambilan ulang dengan pengembalian menghasilkan duplikat yang
    menurunkan ukuran sampel efektif, padahal FID bias ke atas untuk sampel kecil; IK persentil FID
    menjadi bergeser (nilai titik bisa jatuh di luar IK). KID tak bias, sehingga sah untuk IK & uji.
    Setiap ulangan: citra sintetis DAN citra validasi asli diambil ulang dengan pengembalian.
  * Selisih berpasangan (generator A - generator B) per kelas: dalam setiap ulangan, sampel ulang citra
    ASLI-nya SAMA untuk semua generator (paired bootstrap), sehingga ketidakpastian dari himpunan
    validasi yang kecil (TB: 63 citra) tidak dihitung dua kali. Dilaporkan IK 95% selisih, p bootstrap
    dua sisi, dan p terkoreksi Holm per kelas x metrik.

Yang TIDAK tercakup (tulis di naskah): variasi antar-PELATIHAN generator (satu seed per varian). IK ini
hanya mengukur ketidakpastian karena sampel citra yang terbatas.

Catatan teknis:
  * Sampel sintetis = sampel yang SAMA dengan 16_quality_cgan.py (n_fake_per_class, seed yang sama).
  * FID dihitung tepat (bukan aproksimasi) memakai identitas tr sqrt(S1 S2) = ||A1 A2^T||_* / sqrt((n1-1)(n2-1)),
    A = matriks fitur tersentral; diverifikasi sama dengan src.gan_eval.fid_from_features.
  * KID = MMD^2 tak bias (kernel polinom derajat 3) pada SELURUH sampel; pasangan dengan citra asal yang
    sama (akibat pengambilan ulang) dikeluarkan dari suku dalam-himpunan. Nilai titiknya bisa sedikit
    berbeda dari KID di 16_quality_cgan.py (rata-rata 50 subset); pakai kolom di file ini bila melaporkan IK.

Contoh:
  python 19_bootstrap_quality_cgan.py --config config_cgan.yaml
  python 19_bootstrap_quality_cgan.py --config config_cgan.yaml --B 2000 --generators dcgan,cgan,cgan_opt
Keluaran (work_cgan/results/cgan/bootstrap/):
  bootstrap_ci.csv        generator, kelas, metrik, nilai, IK 95%
  bootstrap_pairs.csv     semua pasangan generator per kelas: selisih, IK 95%, p, p_holm
  bootstrap_report.txt    ringkasan siap dibaca
  features/*.npz          fitur Inception (cache; dipakai ulang bila dijalankan lagi)
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd
import torch

from src.dataset import load_synthetic
from src.gan_eval import fid_from_features, inception_features, load_uint8
from src.tbx11k import restore_cache
from src.utils import get_dirs, get_logger, git_info, load_config, save_json

ORDER = ["dcgan", "cgan", "cgan_w", "cgan_w_ssim", "cgan_w_perc", "cgan_opt", "cgan_ssim_perc"]


# ----------------------------------------------------------------------------- FID & KID berbobot
def _centered(f, c):
    """Fitur dengan bobot hitungan c (dari bootstrap): mean, matriks tersentral berbobot, n efektif."""
    m = c.sum()
    keep = c > 0
    x, w = f[keep], c[keep].astype(np.float64)
    mu = (w[:, None] * x).sum(0) / m
    a = np.sqrt(w)[:, None] * (x - mu)
    return mu, a, m


def fid_weighted(f1, c1, f2, c2):
    mu1, a1, n1 = _centered(f1, c1)
    mu2, a2, n2 = _centered(f2, c2)
    tr1 = (a1 ** 2).sum() / (n1 - 1)
    tr2 = (a2 ** 2).sum() / (n2 - 1)
    s = np.linalg.svd(a1 @ a2.T, compute_uv=False).sum() / np.sqrt((n1 - 1) * (n2 - 1))
    return float(max(((mu1 - mu2) ** 2).sum() + tr1 + tr2 - 2 * s, 0.0))


def _kernel(x, y):
    return (x @ y.T / x.shape[1] + 1) ** 3


class KID:
    """MMD^2 tak bias; matriks kernel dihitung sekali, tiap ulangan bootstrap hanya penjumlahan berbobot."""

    def __init__(self, fake, real):
        self.kff, self.krr, self.kfr = _kernel(fake, fake), _kernel(real, real), _kernel(fake, real)
        self.dff, self.drr = np.diag(self.kff).copy(), np.diag(self.krr).copy()

    @staticmethod
    def _within(k, d, c):
        m = c.sum()
        num = c @ k @ c - (c ** 2 * d).sum()       # buang pasangan dengan citra asal yang sama
        den = m * m - (c ** 2).sum()
        return num / den if den > 0 else np.nan   # hanya terjadi bila semua sampel ulang identik

    def __call__(self, cf, cr):
        return float(self._within(self.kff, self.dff, cf) + self._within(self.krr, self.drr, cr)
                     - 2 * (cf @ self.kfr @ cr) / (cf.sum() * cr.sum()))


# ----------------------------------------------------------------------------- fitur
def features_cached(path, make):
    if path.exists():
        return np.load(path)["f"]
    f = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, f=f)
    return f


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        out[i] = running
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--generators", default="", help="pisahkan dengan koma; default semua yang punya quality_per_class.csv")
    ap.add_argument("--B", type=int, default=1000, help="jumlah ulangan bootstrap")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    out = D["work"] / "results" / "cgan" / "bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("cboot", str(D["logs"] / "19_bootstrap_quality_cgan.log"))
    restore_cache(cfg, D, log)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = cfg["data"]["class_names"]
    S = cfg["gan"]["img_size"]
    qc = cfg.get("cgan_quality", {})
    n_fake = int(qc.get("n_fake_per_class", 2000))
    gseed = int(cfg["gan"]["seed"])
    va = pd.read_csv(D["splits"] / "val.csv")
    vcol = "path_cached" if "path_cached" in va else "path"

    if args.generators:
        gens = [g.strip() for g in args.generators.split(",") if g.strip()]
    else:
        gens = [p.parent.name for p in (D["work"] / "synthetic").glob("*/quality_per_class.csv")]
    gens = [g for g in ORDER if g in gens] + sorted(g for g in gens if g not in ORDER)
    if not gens:
        raise SystemExit("Tidak ada generator dengan quality_per_class.csv. Jalankan 16_quality_cgan.py dulu.")
    log.info(f"Generator: {', '.join(gens)} | B = {args.B} | acuan = citra validasi asli")

    # ---------------- fitur (sampel sintetis identik dengan 16_quality_cgan.py)
    feats_real, feats_fake = {}, {}
    for c, cn in enumerate(names):
        rv = va[va["label"] == c].sort_values("image_id")
        feats_real[cn] = features_cached(out / "features" / f"real_val_{cn}.npz",
                                         lambda rv=rv: inception_features(load_uint8(rv[vcol], S), dev))
        for g in gens:
            sdir = D["work"] / "synthetic" / g
            syn = load_synthetic(str(sdir / "synthetic.csv"), names).sort_values("image_id").reset_index(drop=True)
            pool = syn[syn["label"] == c]
            if pool.empty:
                continue
            pick = pool.iloc[np.sort(np.random.default_rng(gseed + c).choice(len(pool), min(n_fake, len(pool)),
                                                                             replace=False))]
            feats_fake[(g, cn)] = features_cached(out / "features" / f"fake_{g}_{cn}.npz",
                                                  lambda pick=pick: inception_features(load_uint8(pick["path"], S), dev))
        log.info(f"  fitur {cn}: validasi {len(feats_real[cn])}, sintetis "
                 + ", ".join(f"{g} {len(feats_fake[(g, cn)])}" for g in gens if (g, cn) in feats_fake))

    # verifikasi rumus FID cepat == implementasi artikel 1-2
    k0 = next(iter(feats_fake))
    f_ref = fid_from_features(feats_fake[k0], feats_real[k0[1]])
    f_new = fid_weighted(feats_fake[k0], np.ones(len(feats_fake[k0])), feats_real[k0[1]], np.ones(len(feats_real[k0[1]])))
    log.info(f"Cek rumus FID ({k0[0]}, {k0[1]}): gan_eval {f_ref:.4f} vs cepat {f_new:.4f}")
    if abs(f_ref - f_new) > 1e-3 * max(1.0, f_ref):
        raise SystemExit("Rumus FID cepat tidak cocok dengan src.gan_eval; hentikan dan laporkan.")

    # ---------------- bootstrap
    rng = np.random.default_rng(args.seed)
    ci_rows, pair_rows = [], []
    t0 = time.time()
    for cn in names:
        gs = [g for g in gens if (g, cn) in feats_fake]
        if not gs:
            continue
        fr = feats_real[cn]
        nr = len(fr)
        kid_obj = {g: KID(feats_fake[(g, cn)], fr) for g in gs}
        point = {g: {"fid": fid_weighted(feats_fake[(g, cn)], np.ones(len(feats_fake[(g, cn)])), fr, np.ones(nr)),
                     "kid": kid_obj[g](np.ones(len(feats_fake[(g, cn)])), np.ones(nr))} for g in gs}
        boot = {g: {"fid": np.empty(args.B), "kid": np.empty(args.B)} for g in gs}
        for b in range(args.B):
            cr = np.bincount(rng.integers(0, nr, nr), minlength=nr).astype(np.float64)  # sama untuk semua generator
            for g in gs:
                nf = len(feats_fake[(g, cn)])
                cf = np.bincount(rng.integers(0, nf, nf), minlength=nf).astype(np.float64)
                boot[g]["kid"][b] = kid_obj[g](cf, cr)  # FID tidak di-bootstrap (lihat catatan v1.4)
        for g in gs:
            ci_rows.append({"generator": g, "cls": cn, "metric": "fid_vs_val", "value": point[g]["fid"],
                            "ci_lo": np.nan, "ci_hi": np.nan, "boot_sd": np.nan, "n_fake": len(feats_fake[(g, cn)]),
                            "n_real_val": nr, "B": 0})
            for m in ("kid",):
                lo, hi = np.nanpercentile(boot[g][m], [2.5, 97.5])
                ci_rows.append({"generator": g, "cls": cn, "metric": f"{m}_vs_val", "value": point[g][m],
                                "ci_lo": lo, "ci_hi": hi, "boot_sd": float(np.nanstd(boot[g][m], ddof=1)),
                                "n_fake": len(feats_fake[(g, cn)]), "n_real_val": nr, "B": args.B})
        for ga, gb in itertools.combinations(gs, 2):
            for m in ("kid",):
                d = boot[ga][m] - boot[gb][m]
                d = d[np.isfinite(d)]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
                pair_rows.append({"cls": cn, "metric": f"{m}_vs_val", "gen_a": ga, "gen_b": gb,
                                  "diff_a_minus_b": point[ga][m] - point[gb][m], "ci_lo": lo, "ci_hi": hi,
                                  "p_boot": max(p, 1.0 / len(d))})
        log.info(f"  {cn}: selesai ({(time.time() - t0) / 60:.1f} menit berjalan)")

    ci = pd.DataFrame(ci_rows)
    pr = pd.DataFrame(pair_rows)
    if len(pr):
        pr["p_holm"] = np.nan
        for (cn, m), idx in pr.groupby(["cls", "metric"]).groups.items():
            pr.loc[idx, "p_holm"] = holm(pr.loc[idx, "p_boot"].values)
        pr["ci_excludes_0"] = (pr["ci_lo"] > 0) | (pr["ci_hi"] < 0)
    ci.to_csv(out / "bootstrap_ci.csv", index=False)
    pr.to_csv(out / "bootstrap_pairs.csv", index=False)

    # ---------------- laporan
    L = [f"IK 95% BOOTSTRAP KID (B = {args.B}), acuan = citra VALIDASI asli",
         "FID hanya nilai titik: FID bias ke atas bila sampel diambil ulang (duplikat menurunkan n efektif),",
         "sehingga IK persentil FID tidak sah (Chong & Forsyth, 2020). KID tak bias -> dipakai untuk inferensi.",
         "Hanya ketidakpastian sampel citra; variasi antar-pelatihan generator (1 seed) TIDAK tercakup.", ""]
    for cn in names:
        sub = ci[ci["cls"] == cn]
        if sub.empty:
            continue
        L.append(f"== {cn} (n validasi = {int(sub['n_real_val'].iloc[0])}) ==")
        L.append(f"  {'generator':<15}{'FID':>8}{'KID':>11}  {'IK 95%':<19}")
        for g in [x for x in gens if x in set(sub["generator"])]:
            f = sub[(sub["generator"] == g) & (sub["metric"] == "fid_vs_val")].iloc[0]
            k = sub[(sub["generator"] == g) & (sub["metric"] == "kid_vs_val")].iloc[0]
            L.append(f"  {g:<15}{f['value']:>8.1f}{k['value']:>11.4f}  [{k['ci_lo']:.4f}, {k['ci_hi']:.4f}]")
        ref = "cgan_opt" if "cgan_opt" in set(sub["generator"]) else None
        if ref and len(pr):
            L.append(f"  Selisih vs {ref} (negatif = {ref} lebih baik; * = IK tidak memuat 0 dan p_holm < 0,05):")
            for m in ("kid_vs_val",):
                rows = pr[(pr["cls"] == cn) & (pr["metric"] == m) & ((pr["gen_a"] == ref) | (pr["gen_b"] == ref))]
                parts = []
                for _, r in rows.iterrows():
                    sign = 1 if r["gen_a"] == ref else -1
                    other = r["gen_b"] if r["gen_a"] == ref else r["gen_a"]
                    dv, lo, hi = sign * r["diff_a_minus_b"], *sorted((sign * r["ci_lo"], sign * r["ci_hi"]))
                    star = "*" if (r["ci_excludes_0"] and r["p_holm"] < 0.05) else ""
                    fmt = "{:+.1f} [{:+.1f}, {:+.1f}]" if m.startswith("fid") else "{:+.4f} [{:+.4f}, {:+.4f}]"
                    parts.append(f"vs {other} " + fmt.format(dv, lo, hi) + star)
                L.append(f"    {m.split('_')[0].upper()}: " + "; ".join(parts))
        L.append("")
    txt = "\n".join(L)
    (out / "bootstrap_report.txt").write_text(txt, encoding="utf-8")
    save_json({"B": args.B, "seed": args.seed, "generators": gens, "n_fake_per_class": n_fake,
               "minutes": round((time.time() - t0) / 60, 1), **git_info()}, out / "bootstrap_info.json")
    print(txt)
    log.info(f"SELESAI: {out / 'bootstrap_report.txt'}")


if __name__ == "__main__":
    main()
