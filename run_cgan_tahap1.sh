#!/usr/bin/env bash
# ======================================================================
#  ARTIKEL 3 - TAHAP 1 (Linux). Sama dengan run_cgan_tahap1.bat. Lihat PANDUAN_CGAN_TAHAP1.md.
#  Jalankan setelah: conda activate tbstudy
# ======================================================================
set -e
cd "$(dirname "$0")"
CFG=config_cgan.yaml
WD=work_cgan
python -c "import torch, torchvision, timm, yaml, sklearn, torch_fidelity"

[ -f "$WD/setup_report.json" ] || python 13_setup_cgan_study.py --config $CFG
VARIANTS=$(python -c "from src.utils import load_config; print(' '.join(load_config('$CFG')['cgan']['run_variants']))")
echo "Varian: $VARIANTS"

if [ ! -f "$WD/gan/benchmark.csv" ]; then
  for V in $VARIANTS; do python 14_train_cgan.py --config $CFG --variant "$V" --benchmark 100; done
  python -c "import pandas as pd; b=pd.read_csv('$WD/gan/benchmark.csv'); print(b[['variant','steps_per_sec','train_hours_est','peak_gpu_gb']].to_string(index=False)); print('TOTAL ~', round(b['train_hours_est'].sum()*1.1,1), 'jam')"
  read -r -p "Tekan Enter untuk mulai melatih (Ctrl+C untuk batal) " _
fi

if [ -f "$WD/synthetic/dcgan/synthetic.csv" ]; then
  [ -f "$WD/synthetic/dcgan/quality_per_class.csv" ] || python 16_quality_cgan.py --config $CFG --generator dcgan
  [ -f "$WD/diagnostics/synthetic_checks/dcgan/synthetic_checks_report.txt" ] || \
    python 17_synthetic_checks_cgan.py --config $CFG --generator dcgan --checks a,c
fi

for V in $VARIANTS; do
  python 14_train_cgan.py --config $CFG --variant "$V"
  if [ -f "$WD/gan/$V/best_G.pt" ]; then
    [ -f "$WD/synthetic/$V/synthetic.csv" ] || python 15_generate_cgan.py --config $CFG --variant "$V"
    [ -f "$WD/synthetic/$V/quality_per_class.csv" ] || python 16_quality_cgan.py --config $CFG --generator "$V"
    [ -f "$WD/diagnostics/synthetic_checks/$V/synthetic_checks_report.txt" ] || \
      python 17_synthetic_checks_cgan.py --config $CFG --generator "$V" --checks a,c
  else
    echo "[PERINGATAN] $V tidak lolos penjaga memorisasi (lihat $WD/gan/$V/done.json)"
  fi
  python 18_summary_cgan.py --config $CFG >/dev/null 2>&1 || true
done

for V in dcgan $VARIANTS; do
  if [ -f "$WD/synthetic/$V/synthetic.csv" ]; then
    if ! python -c "import json,sys; r=json.load(open('$WD/diagnostics/synthetic_checks/$V/synthetic_checks_report.json')); sys.exit(0 if ('b' in r and 'cas' in r) else 1)" 2>/dev/null; then
      python 17_synthetic_checks_cgan.py --config $CFG --generator "$V" --checks b,cas
    fi
  fi
done
python 18_summary_cgan.py --config $CFG
echo "TAHAP 1 SELESAI: $WD/results/cgan/summary_report.txt"
