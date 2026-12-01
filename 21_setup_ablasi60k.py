#!/usr/bin/env python
"""Langkah A3-8 (24 Nov 2026): siapkan folder kerja TERPISAH untuk ablasi 60k (work_cgan60/).

Ablasi ulang dengan anggaran langkah yang sama dengan model final cgan_opt_60k: cgan, cgan_w, cgan_w_ssim,
cgan_w_perc dilatih 60.000 step dengan 14b_train_cgan_v12.py dan aturan pemilihan v1.2 (config_cgan_ablasi60k.yaml).
Semua keluaran ablasi 60k (generator, citra sintetis, kualitas, uji a/b/cas/c, rekap, bootstrap, probe) berada di
work_cgan60/, sehingga hasil ablasi 40k di work_cgan/ tidak tersentuh dan tidak tercampur.

Yang disalin dari work_cgan/ (sumber hanya DIBACA; file yang sudah ada di tujuan tidak ditimpa):
  * data/*.csv, *.json (indeks; BUKAN cache citra) dan splits/ (verifikasi: identik byte per byte)
  * setup_report.json (ditambah catatan asal)
  * results/runs/: hanya run baseline artikel 1 rasio yang dipakai (juri uji a + pembanding uji b/cas)
  * pembanding: gan/, synthetic/, diagnostics/synthetic_checks/ untuk dcgan dan cgan_opt_60k
    (gan/cgan_opt_60k tanpa ckpts/ dan last.pt), serta diagnostics/fingerprint_probe/cgan_opt_60k/ bila ada
Cache citra TIDAK disalin: path_cached di indeks & split tetap menunjuk ke cache work_cgan/ (dipakai bersama,
hanya dibaca).

Contoh:
  python 21_setup_ablasi60k.py --config config_cgan_ablasi60k.yaml
Keluaran: work_cgan60/setup_ablasi60k_report.json, work_cgan60/logs/21_setup_ablasi60k.log
"""
import argparse
import filecmp
import shutil
from pathlib import Path

from src.utils import get_dirs, get_logger, load_config, load_json, save_json


def copy_tree(src: Path, dst: Path, skip=lambda p: False) -> dict:
    """Salin isi folder; file yang sudah ada di tujuan dilewati (tidak ditimpa)."""
    n_new = n_skip = 0
    for f in sorted(src.rglob("*")):
        if not f.is_file() or skip(f.relative_to(src)):
            continue
        d = dst / f.relative_to(src)
        if d.exists():
            n_skip += 1
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, d)
        n_new += 1
    return {"copied": n_new, "already_present": n_skip}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan_ablasi60k.yaml")
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    A = cfg.get("ablasi60k") or {}
    src = Path(A.get("source_work", "./work_cgan"))
    src = (src if src.is_absolute() else cfg_path.parent / src).resolve()
    D = get_dirs(cfg)
    log = get_logger("setup60", str(D["logs"] / "21_setup_ablasi60k.log"))
    if src == D["work"].resolve():
        raise SystemExit("Folder sumber dan tujuan sama. Periksa paths.work_dir dan ablasi60k.source_work.")
    if not (src / "setup_report.json").exists():
        raise SystemExit(f"Sumber belum disiapkan: {src / 'setup_report.json'} tidak ada.")
    log.info(f"Sumber (hanya dibaca): {src}\nTujuan: {D['work']}")
    rep = {"source_work": str(src), "work_dir": str(D["work"])}

    # [1] indeks + split (tanpa cache)
    rep["data"] = copy_tree(src / "data", D["data"], skip=lambda r: len(r.parts) > 1)
    rep["splits"] = copy_tree(src / "splits", D["splits"])
    bad = [f.name for f in (src / "splits").iterdir()
           if f.is_file() and not filecmp.cmp(f, D["splits"] / f.name, shallow=False)]
    if bad:
        raise SystemExit(f"[1] GAGAL: split di tujuan berbeda dari sumber: {bad}")
    log.info(f"[1] Indeks {rep['data']} | split {rep['splits']} (identik dengan sumber)")

    # [2] setup_report
    sr = load_json(src / "setup_report.json")
    sr["ablasi60k_note"] = f"Disalin dari {src} oleh 21_setup_ablasi60k.py; cache citra dipakai bersama."
    if not (D["work"] / "setup_report.json").exists():
        save_json(sr, D["work"] / "setup_report.json")

    # [3] run baseline artikel 1 (juri uji a + pembanding b/cas)
    design, ref = cfg["imbalance"]["design"], cfg["analysis"]["reference_strategy"]
    sc = cfg.get("cgan_checks") or {}
    ratios = {str(cfg["cgan_study"].get("ratio", "orig")), str(sc.get("judge_ratio", "orig"))}
    runs = sorted(p for r in ratios for p in (src / "results" / "runs").glob(f"{design}__r{r}__{ref}__*") if p.is_dir())
    if not runs:
        raise SystemExit("[3] GAGAL: tidak ada run baseline artikel 1 di sumber.")
    for r in runs:
        copy_tree(r, D["runs"] / r.name)
    n_pt = sum((D["runs"] / r.name / "best.pt").exists() for r in runs)
    rep["baseline_runs"] = {"n_runs": len(runs), "n_best_pt": n_pt, "ratios": sorted(ratios)}
    log.info(f"[3] Run baseline artikel 1: {len(runs)} (best.pt: {n_pt})")

    # [4] pembanding: dcgan dan model final cgan_opt_60k
    rep["references"] = {}
    for g in A.get("reference_generators", ["dcgan", "cgan_opt_60k"]):
        r = {}
        for kind in ("gan", "synthetic", "diagnostics/synthetic_checks", "diagnostics/fingerprint_probe"):
            s = src / kind / g
            if s.exists():
                r[kind] = copy_tree(s, D["work"] / kind / g,
                                    skip=lambda p: p.parts[0] == "ckpts" or p.name == "last.pt")
            else:
                r[kind] = "tidak ada"
        rep["references"][g] = r
        if r["gan"] == "tidak ada" or r["synthetic"] == "tidak ada":
            log.warning(f"[4] {g}: gan/ atau synthetic/ tidak ada di sumber -> {r}")
        else:
            log.info(f"[4] {g}: {r}")
    save_json(rep, D["work"] / "setup_ablasi60k_report.json")
    log.info("SELESAI. Langkah berikutnya: run_cgan_ablasi60k.bat (lanjutan otomatis).")


if __name__ == "__main__":
    main()
