@echo off
REM ======================================================================
REM  ARTIKEL 3 - MODEL FINAL cgan_opt_60k  (lihat PANDUAN_CGAN_60K.md)
REM    latih 60.000 step (aturan pemilihan v1.2) -> citra sintetis -> kualitas
REM    -> uji a, c -> uji b, cas -> rekap -> bootstrap
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy
REM  JANGAN dijalankan bersamaan dengan bootstrap atau .bat lain pada GPU yang sama.
REM  Aman diulang: bila terputus, jalankan lagi; pelatihan dilanjutkan dari last.pt.
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set CFG=config_cgan_60k.yaml
set WD=work_cgan
set V=cgan_opt_60k

python -c "import torch, torchvision, timm, yaml, sklearn, torch_fidelity" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)
if not exist "%WD%\setup_report.json" (
    echo [GAGAL] Folder %WD% belum disiapkan. Jalankan ini di folder proyek yang sama dengan tahap 1.
    pause
    exit /b 1
)

echo ===== latih %V% ^(60.000 step, perkiraan +-70 jam^) =====
python 14b_train_cgan_v12.py --config %CFG% --variant %V% || goto :error
if not exist "%WD%\gan\%V%\best_G.pt" (
    echo [PERINGATAN] %V% tidak lolos penjaga memorisasi. Lihat %WD%\gan\%V%\done.json
    pause
    exit /b 1
)
if not exist "%WD%\synthetic\%V%\synthetic.csv" (
    echo ===== citra sintetis %V% =====
    python 15_generate_cgan.py --config %CFG% --variant %V% || goto :error
)
if not exist "%WD%\synthetic\%V%\quality_per_class.csv" (
    echo ===== kualitas %V% =====
    python 16_quality_cgan.py --config %CFG% --generator %V% || goto :error
)
if not exist "%WD%\diagnostics\synthetic_checks\%V%\synthetic_checks_report.txt" (
    echo ===== uji a, c %V% =====
    python 17_synthetic_checks_cgan.py --config %CFG% --generator %V% --checks a,c || goto :error
)
python -c "import json,sys; r=json.load(open(r'%WD%/diagnostics/synthetic_checks/%V%/synthetic_checks_report.json', encoding='utf-8')); sys.exit(0 if ('b' in r and 'cas' in r) else 1)" >nul 2>nul
if errorlevel 1 (
    echo ===== uji b, cas %V% =====
    python 17_synthetic_checks_cgan.py --config %CFG% --generator %V% --checks b,cas || goto :error
)
echo ===== rekap =====
python 18_summary_cgan.py --config %CFG% || goto :error
echo ===== bootstrap kualitas ^(semua generator, menimpa hasil bootstrap sebelumnya^) =====
python 19_bootstrap_quality_cgan.py --config %CFG% || goto :error

echo.
echo ======================================================
echo  SELESAI. Kirimkan untuk dibahas:
echo    %WD%\gan\%V%\fid_log.csv  dan  done.json
echo    %WD%\results\cgan\summary_report.txt
echo    %WD%\results\cgan\bootstrap\bootstrap_ci.csv
echo ======================================================
pause
exit /b 0

:error
echo.
echo [GAGAL] Ada langkah yang error. Baca pesan di atas dan file di folder %WD%\logs
pause
exit /b 1
