#!/usr/bin/env python
"""Uji cepat tahap 1 artikel 3 (±5-15 menit). TIDAK butuh TBX11K maupun folder transfer asli.

Mensimulasikan seluruh alur dengan data tiruan kecil:
  "PC lama" : langkah 1, 2, 2b, 2c, 3 (baseline) artikel 1  ->  12_export_for_artikel3.py
  pindah    : dataset tiruan DIPINDAH ke folder lain (path absolut berubah, seperti PC baru)
  "PC baru" : 13 setup -> 14 benchmark & latih 2 varian (cgan, cgan_opt) -> 15 -> 16 -> 17 (a, c, b, cas) -> 18
Jika semua [LULUS], kode tahap 1 berjalan benar di PC ini. Angka hasilnya TIDAK bermakna.

Cara pakai:
  python quick_test_cgan.py          # hapus folder uji bila lulus
  python quick_test_cgan.py --keep   # simpan _quick_test_cgan/ untuk dilihat
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
QT = HERE / "_quick_test_cgan"
sys.path.insert(0, str(HERE))
from quick_test import make_fake_tbx11k  # noqa: E402


def write_yaml(p: Path, d: dict):
    p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")


def base_cfg(data_root: Path, work: Path, workers: int) -> dict:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    cfg["paths"] = {"data_root": str(data_root), "work_dir": str(work)}
    cfg["data"]["cache_size"] = 64
    cfg["models"] = {"resnet18": {"timm_name": "resnet18", "img_size": 64, "batch_size": 16}}
    cfg["experiment"] = {"models": ["resnet18"], "strategies": ["baseline", "gan_gap100"], "seeds": [42, 43]}
    cfg["gan"].update(img_size=64, batch_size=16, steps=40, log_every=20, sample_every=20, eval_every=20,
                      n_eval_samples=48, ckpt_every=20)
    cfg["train"].update(pretrained=False, epochs=2, min_epochs=1, num_workers=workers, patience=3, lr=1e-3,
                        keep_checkpoint=True)
    cfg["evaluation"]["n_bootstrap"] = 30
    return cfg


def run(step_name, args, log, env=None):
    t0 = time.time()
    print(f"  {step_name:<46}", end="", flush=True)
    r = subprocess.run([sys.executable] + args, cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    log.write(f"\n\n##### {step_name}\n{r.stdout}\n{r.stderr}")
    ok = r.returncode == 0
    print(f"{'[LULUS]' if ok else '[GAGAL]'}  ({time.time() - t0:.0f} dtk)")
    if not ok:
        for line in (r.stderr or r.stdout).strip().splitlines()[-15:]:
            print("    " + line)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    print("UJI CEPAT TAHAP 1 ARTIKEL 3\n")
    if QT.exists():
        shutil.rmtree(QT)
    (QT / "pc_lama").mkdir(parents=True)
    make_fake_tbx11k(QT / "pc_lama" / "TBX11K")
    old_cfg = base_cfg(QT / "pc_lama" / "TBX11K", QT / "pc_lama" / "work", args.workers)
    write_yaml(QT / "pc_lama" / "config.yaml", old_cfg)
    c_old = str(QT / "pc_lama" / "config.yaml")

    # config "PC baru": isi sama, hanya path berbeda
    (QT / "pc_baru").mkdir()
    new_cfg = base_cfg(QT / "pc_baru" / "data" / "TBX11K", QT / "pc_baru" / "work", args.workers)
    write_yaml(QT / "pc_baru" / "config.yaml", new_cfg)
    cg = yaml.safe_load((HERE / "config_cgan.yaml").read_text(encoding="utf-8"))
    cg["_base_"] = "config.yaml"
    cg["paths"] = {"work_dir": str(QT / "pc_baru" / "work_cgan")}
    cg["cgan_study"]["source_dir"] = str(QT / "transfer" / "work_a1")
    cg["cgan"].update(n_eval_per_class=24, run_variants=["cgan", "cgan_opt"], max_frac_closer_p5=1.0)
    cg["cgan_generate"]["n_per_class"] = 120
    cg["cgan_quality"]["n_fake_per_class"] = 60
    cg["cgan_checks"].update(n_synthetic_per_class=30, tstr_model="resnet18", tstr_seeds=[42],
                             a_min_real_recall=0.0)
    write_yaml(QT / "pc_baru" / "config_cgan.yaml", cg)
    c_new = str(QT / "pc_baru" / "config_cgan.yaml")

    log = open(QT / "quick_test_cgan_log.txt", "w", encoding="utf-8")
    steps = [
        ("PC lama 1  prepare_data", ["01_prepare_data.py", "--config", c_old, "--workers", "2"]),
        ("PC lama 2  make_splits", ["02_make_splits.py", "--config", c_old]),
        ("PC lama 2b train_gan", ["02b_train_gan.py", "--config", c_old]),
        ("PC lama 2c generate_synthetic", ["02c_generate_synthetic.py", "--config", c_old]),
        ("PC lama 3  baseline (2 run)", ["03_run_experiments.py", "--config", c_old, "--strategies", "baseline"]),
        ("PC lama 12 export", ["12_export_for_artikel3.py", "--config", c_old, "--out", str(QT / "transfer")]),
        ("pindah dataset (path berubah)", None),
        ("PC baru 13 setup", ["13_setup_cgan_study.py", "--config", c_new]),
        ("PC baru 14 benchmark cgan_opt", ["14_train_cgan.py", "--config", c_new, "--variant", "cgan_opt", "--benchmark", "3"]),
        ("PC baru 14 latih cgan", ["14_train_cgan.py", "--config", c_new, "--variant", "cgan"]),
        ("PC baru 14 latih cgan_opt", ["14_train_cgan.py", "--config", c_new, "--variant", "cgan_opt"]),
        ("PC baru 15 generate cgan_opt", ["15_generate_cgan.py", "--config", c_new, "--variant", "cgan_opt"]),
        ("PC baru 16 kualitas cgan_opt", ["16_quality_cgan.py", "--config", c_new, "--generator", "cgan_opt"]),
        ("PC baru 16 kualitas dcgan", ["16_quality_cgan.py", "--config", c_new, "--generator", "dcgan"]),
        ("PC baru 17 uji a,c cgan_opt", ["17_synthetic_checks_cgan.py", "--config", c_new, "--generator", "cgan_opt",
                                         "--checks", "a,c"]),
        ("PC baru 17 uji b,cas cgan_opt", ["17_synthetic_checks_cgan.py", "--config", c_new, "--generator", "cgan_opt",
                                           "--checks", "b,cas"]),
        ("PC baru 17 uji a,c,b dcgan", ["17_synthetic_checks_cgan.py", "--config", c_new, "--generator", "dcgan",
                                        "--checks", "a,c,b"]),
        ("PC baru 18 rekap", ["18_summary_cgan.py", "--config", c_new]),
    ]
    t0, ok = time.time(), True
    for name, a in steps:
        if a is None:
            print(f"  {name:<46}", end="", flush=True)
            (QT / "pc_baru" / "data").mkdir(parents=True, exist_ok=True)
            shutil.move(str(QT / "pc_lama" / "TBX11K"), str(QT / "pc_baru" / "data" / "TBX11K"))
            shutil.rmtree(QT / "pc_lama" / "work" / "data" / "cache")  # cache lama tidak ada lagi di PC baru
            print("[OK]")
            continue
        if not run(name, a, log):
            ok = False
            break
    log.close()
    expected = ["pc_baru/work_cgan/setup_report.json", "pc_baru/work_cgan/gan/cgan_opt/best_G.pt",
                "pc_baru/work_cgan/gan/benchmark.csv", "pc_baru/work_cgan/synthetic/cgan_opt/quality_report.json",
                "pc_baru/work_cgan/diagnostics/synthetic_checks/cgan_opt/synthetic_checks_report.txt",
                "pc_baru/work_cgan/results/cgan/quality_summary.xlsx"]
    if ok:
        miss = [e for e in expected if not (QT / e).exists()]
        if miss:
            ok = False
            print(f"\n  File keluaran tidak ditemukan: {miss}")
    print(f"\nTotal waktu: {(time.time() - t0) / 60:.1f} menit")
    if ok:
        print("\n>>> SEMUA LANGKAH LULUS. Kode tahap 1 artikel 3 siap dipakai. <<<")
        if not args.keep:
            shutil.rmtree(QT, ignore_errors=True)
    else:
        print(f"\n>>> ADA LANGKAH YANG GAGAL. <<<\nLog lengkap: {QT / 'quick_test_cgan_log.txt'}")
        sys.exit(1)


if __name__ == "__main__":
    main()
