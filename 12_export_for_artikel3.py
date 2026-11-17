#!/usr/bin/env python
"""Langkah A3-0 (DIJALANKAN DI PC ARTIKEL 1-2): kumpulkan semua yang dibutuhkan artikel 3 ke SATU folder
yang tinggal disalin ke PC baru. Folder hasil artikel 1 (work/) HANYA DIBACA, tidak diubah.

Yang dikumpulkan (dari paths.work_dir di config, biasanya work/):
  data/                 index.csv, index_all.csv, label_counts.csv, duplicates.csv, embedding*, data_report.json
  data/cache/           citra cache 320 px (bisa dilewati dengan --no-cache; akan dibuat ulang di PC baru)
  splits/               semua file split (train/val/test + subset rasio)
  gan/<gan.name>/       generator DCGAN artikel 1 (best_G.pt, gan_data.json, fid_log.csv, done.json, samples/)
  synthetic/<gan.name>/ citra sintetis DCGAN artikel 1 + quality_report.json
  results/runs/<run>/   SEMUA run artikel 1 tanpa bobot, KECUALI best.pt run baseline (juri uji a, ±1,5 GB)
  diagnostics/          hasil 08_leakage_diagnostics.py bila ada (tanpa *.pt)
  config.yaml           salinan config artikel 1 (dicek identik di PC baru)
  manifest.json         daftar file + MD5 (untuk memastikan salinan tidak rusak)

Aman dijalankan saat pelatihan artikel 2 sedang berjalan (artikel 2 menulis ke work_ratio/, bukan work/).

Contoh (Anaconda Prompt, folder proyek artikel 1-2):
  python 12_export_for_artikel3.py
  python 12_export_for_artikel3.py --out E:/transfer_artikel3          # langsung ke hard disk eksternal
  python 12_export_for_artikel3.py --no-cache                          # lebih kecil; cache dibuat ulang di PC baru
"""
import argparse
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import pandas as pd

from src.utils import get_logger, git_info, load_config

HERE = Path(__file__).resolve().parent


def md5(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def copy_file(src: Path, dst: Path, manifest: dict, root: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not (dst.exists() and dst.stat().st_size == src.stat().st_size and md5(dst) == md5(src)):
        shutil.copy2(src, dst)
    manifest[dst.relative_to(root).as_posix()] = {"md5": md5(dst), "bytes": dst.stat().st_size}


def copy_tree(src: Path, dst: Path, manifest: dict, root: Path, skip=lambda p: False) -> int:
    n = 0
    for f in sorted(src.rglob("*")):
        if f.is_file() and not skip(f):
            copy_file(f, dst / f.relative_to(src), manifest, root)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml", help="config ARTIKEL 1 (default config.yaml)")
    ap.add_argument("--out", default="transfer_artikel3", help="folder tujuan (boleh di hard disk eksternal)")
    ap.add_argument("--no-cache", action="store_true", help="jangan salin data/cache (dibuat ulang di PC baru)")
    ap.add_argument("--all-checkpoints", action="store_true", help="salin best.pt SEMUA run (besar, ±15 GB)")
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    work = Path(cfg["paths"]["work_dir"])
    out_root = Path(args.out)
    out_root = (out_root if out_root.is_absolute() else HERE / out_root).resolve()
    dst = out_root / "work_a1"
    dst.mkdir(parents=True, exist_ok=True)
    log = get_logger("export", str(out_root / "12_export_for_artikel3.log"))
    log.info(f"Sumber (hanya dibaca): {work}\nTujuan: {out_root}")
    for need in ("data/index.csv", "splits/val.csv", "splits/test.csv", "splits/train_full.csv"):
        if not (work / need).exists():
            raise SystemExit(f"Tidak ditemukan: {work / need}. Apakah --config menunjuk config artikel 1?")

    man: dict = {}
    t0 = time.time()
    # 1. data (tanpa cache) + cache
    n = 0
    for f in sorted(p for p in (work / "data").iterdir() if p.is_file()):
        copy_file(f, dst / "data" / f.name, man, out_root)
        n += 1
    log.info(f"[1] data/: {n} file")
    cache_dir = Path(cfg["paths"]["cache_dir"]) if cfg["paths"].get("cache_dir") else work / "data" / "cache"
    cache_md5 = {}
    if args.no_cache:  # cache tidak disalin, tetapi MD5-nya dicatat agar cache buatan ulang di PC baru bisa dicek
        idx = pd.read_csv(work / "data" / "index.csv")
        if "path_cached" in idx:
            cache_md5 = {Path(p).name: md5(Path(p)) for p in idx["path_cached"] if Path(p).exists()}
            log.info(f"[1] data/cache/: tidak disalin (--no-cache); MD5 {len(cache_md5)} citra dicatat")
    else:
        idx = pd.read_csv(work / "data" / "index.csv")
        if "path_cached" in idx:
            miss = [p for p in idx["path_cached"] if not Path(p).exists()]
            if miss:
                raise SystemExit(f"{len(miss)} file cache tidak ada (contoh {miss[0]}). Jalankan dengan --no-cache.")
            for p in idx["path_cached"]:
                copy_file(Path(p), dst / "data" / "cache" / Path(p).name, man, out_root)
            log.info(f"[1] data/cache/: {len(idx)} citra")
    # 2. splits
    n = copy_tree(work / "splits", dst / "splits", man, out_root)
    log.info(f"[2] splits/: {n} file")
    # 3. DCGAN artikel 1
    gname = cfg["gan"]["name"]
    for kind in ("gan", "synthetic"):
        s = work / kind / gname
        if s.exists():
            n = copy_tree(s, dst / kind / gname, man, out_root, skip=lambda p: p.name == "last.pt")
            log.info(f"[3] {kind}/{gname}/: {n} file")
        else:
            log.warning(f"[3] Tidak ada {s} (DCGAN artikel 1 tidak ikut; pembanding DCGAN tidak tersedia)")
    # 4. run artikel 1
    ref = cfg["analysis"]["reference_strategy"]
    runs = sorted(p for p in (work / "results" / "runs").iterdir() if p.is_dir()) \
        if (work / "results" / "runs").exists() else []
    n_pt = 0
    for r in runs:
        is_ref = f"__{ref}__" in r.name
        keep_pt = args.all_checkpoints or is_ref
        copy_tree(r, dst / "results" / "runs" / r.name, man, out_root,
                  skip=lambda p, k=keep_pt: (p.suffix == ".pt" and not (k and p.name == "best.pt")))
        n_pt += int(keep_pt and (r / "best.pt").exists())
    log.info(f"[4] results/runs/: {len(runs)} run (best.pt disalin: {n_pt}, yaitu run '{ref}')")
    if not n_pt:
        log.warning("[4] Tidak ada best.pt baseline. Uji (a) di artikel 3 butuh best.pt baseline artikel 1.")
    # 5. diagnostik artikel 1 (opsional)
    if (work / "diagnostics").exists():
        n = copy_tree(work / "diagnostics", dst / "diagnostics", man, out_root, skip=lambda p: p.suffix == ".pt")
        log.info(f"[5] diagnostics/: {n} file")
    # 6. config + manifest
    copy_file(cfg_path, dst / "config.yaml", man, out_root)
    total = sum(v["bytes"] for v in man.values())
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "source_work_dir": str(work),
            "source_data_root": cfg["paths"]["data_root"], "source_cache_dir": str(cache_dir),
            "source_platform": platform.platform(), "config_file": str(cfg_path), "gan_name": gname,
            "reference_strategy": ref, "cache_included": not args.no_cache, "n_files": len(man),
            "total_bytes": total, **git_info()}
    (out_root / "manifest.json").write_text(json.dumps({"meta": meta, "files": man, "cache_md5": cache_md5}, indent=1),
                                            encoding="utf-8")
    log.info("=" * 70)
    log.info(f"SELESAI dalam {(time.time() - t0) / 60:.1f} menit: {len(man)} file, {total / 1e9:.2f} GB di {out_root}")
    log.info("Salin SELURUH folder itu ke folder proyek di PC baru (lihat PANDUAN_CGAN_TAHAP1.md bagian 2).")


if __name__ == "__main__":
    main()
