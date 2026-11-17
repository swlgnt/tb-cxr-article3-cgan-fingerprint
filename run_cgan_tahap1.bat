@echo off
REM ======================================================================
REM  ARTIKEL 3 - TAHAP 1: CGAN teroptimasi  (lihat PANDUAN_CGAN_TAHAP1.md)
REM    A3-1  setup work_cgan dari folder transfer (13_setup_cgan_study.py)
REM    A3-B  ukur kecepatan tiap varian (benchmark, sekali)
REM    A3-R  DCGAN artikel 1 sebagai pembanding: kualitas + uji a, c
REM    A3-2..5 per varian: latih CGAN -> citra sintetis -> kualitas -> uji a, c
REM    A3-5b uji b dan cas (melatih CNN; semua generator)
REM    A3-6  rekap (18_summary_cgan.py)
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy
REM  Aman diulang: langkah yang sudah selesai dilewati, yang terputus dilanjutkan.
REM  JANGAN dijalankan bersamaan dengan .bat lain pada GPU yang sama.
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set CFG=config_cgan.yaml
set WD=work_cgan

python -c "import torch, torchvision, timm, yaml, sklearn, torch_fidelity" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)

if not exist "%WD%\setup_report.json" (
    echo ===== A3-1: setup dari folder transfer =====
    python 13_setup_cgan_study.py --config %CFG% || goto :error
)

python -c "from src.utils import load_config; print(' '.join(load_config('%CFG%')['cgan']['run_variants']))" > "%WD%\logs\variants.txt" || goto :error
set /p VARIANTS=<"%WD%\logs\variants.txt"
echo Varian yang dijalankan: %VARIANTS%

if not exist "%WD%\gan\benchmark.csv" (
    echo.
    echo ===== A3-B: ukur kecepatan tiap varian ^(beberapa menit^) =====
    for %%V in (%VARIANTS%) do (
        python 14_train_cgan.py --config %CFG% --variant %%V --benchmark 100 || goto :error
    )
    python -c "import pandas as pd; b=pd.read_csv(r'%WD%/gan/benchmark.csv'); print(b[['variant','steps_per_sec','train_hours_est','peak_gpu_gb']].to_string(index=False)); print('TOTAL pelatihan generator ~', round(b['train_hours_est'].sum()*1.1,1), 'jam (termasuk +-10%% evaluasi berkala)')"
    echo.
    echo [INFO] Kirim angka di atas ^(atau file %WD%\gan\benchmark.csv^) bila ingin dibahas dulu.
    echo        Tekan tombol apa saja untuk MULAI melatih, atau tutup jendela ini untuk batal.
    pause
)

if exist "%WD%\synthetic\dcgan\synthetic.csv" (
    if not exist "%WD%\synthetic\dcgan\quality_per_class.csv" (
        echo ===== A3-R: kualitas DCGAN artikel 1 =====
        python 16_quality_cgan.py --config %CFG% --generator dcgan || goto :error
    )
    if not exist "%WD%\diagnostics\synthetic_checks\dcgan\synthetic_checks_report.txt" (
        echo ===== A3-R: uji a, c DCGAN artikel 1 =====
        python 17_synthetic_checks_cgan.py --config %CFG% --generator dcgan --checks a,c || goto :error
    )
)

for %%V in (%VARIANTS%) do (
    echo.
    echo ===== A3-2: latih %%V =====
    python 14_train_cgan.py --config %CFG% --variant %%V || goto :error
    if exist "%WD%\gan\%%V\best_G.pt" (
        if not exist "%WD%\synthetic\%%V\synthetic.csv" (
            echo ===== A3-3: citra sintetis %%V =====
            python 15_generate_cgan.py --config %CFG% --variant %%V || goto :error
        )
        if not exist "%WD%\synthetic\%%V\quality_per_class.csv" (
            echo ===== A3-4: kualitas %%V =====
            python 16_quality_cgan.py --config %CFG% --generator %%V || goto :error
        )
        if not exist "%WD%\diagnostics\synthetic_checks\%%V\synthetic_checks_report.txt" (
            echo ===== A3-5: uji a, c %%V =====
            python 17_synthetic_checks_cgan.py --config %CFG% --generator %%V --checks a,c || goto :error
        )
    ) else (
        echo [PERINGATAN] %%V tidak lolos penjaga memorisasi: tidak ada citra sintetis. Lihat %WD%\gan\%%V\done.json
    )
    python 18_summary_cgan.py --config %CFG% >nul 2>nul
)

echo.
echo ===== A3-5b: uji b dan cas ^(melatih CNN resnet50 x 3 seed per uji^) =====
for %%V in (dcgan %VARIANTS%) do (
    if exist "%WD%\synthetic\%%V\synthetic.csv" (
        python -c "import json,sys; r=json.load(open(r'%WD%/diagnostics/synthetic_checks/%%V/synthetic_checks_report.json', encoding='utf-8')); sys.exit(0 if ('b' in r and 'cas' in r) else 1)" >nul 2>nul
        if errorlevel 1 (
            echo ----- uji b, cas: %%V -----
            python 17_synthetic_checks_cgan.py --config %CFG% --generator %%V --checks b,cas || goto :error
        )
    )
)

echo.
echo ===== A3-6: rekap =====
python 18_summary_cgan.py --config %CFG% || goto :error
echo.
echo ======================================================
echo  TAHAP 1 SELESAI. Kirimkan untuk dibahas ^(tanpa citra pasien^):
echo    %WD%\results\cgan\summary_report.txt
echo    %WD%\results\cgan\quality_summary.xlsx
echo    %WD%\results\cgan\fig_samples_*.png
echo ======================================================
pause
exit /b 0

:error
echo.
echo [GAGAL] Ada langkah yang error. Baca pesan di atas dan file di folder %WD%\logs
pause
exit /b 1
