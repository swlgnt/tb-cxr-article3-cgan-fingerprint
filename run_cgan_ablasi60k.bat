@echo off
REM ======================================================================
REM  ARTIKEL 3 - cgan_w 60.000 STEP (opsi B'; lihat PANDUAN_ABLASI60K.md)
REM   folder hasil TERPISAH: work_cgan60\   (work_cgan\ tidak diubah)
REM   0. siapkan work_cgan60 (salin indeks, split, run baseline, dcgan & cgan_opt_60k sebagai pembanding)
REM   1. cgan_w: latih 60k (+-5 hari) -> citra sintetis -> kualitas -> uji a,c -> uji b,cas
REM   2. rekap + bootstrap (dcgan, cgan_w, cgan_opt_60k) + titik operasi TB + probe (cgan_w, cgan_opt_60k)
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy
REM  Jalankan SETELAH run_cgan_60k_pasca.bat selesai (GPU yang sama). Aman diulang: langkah selesai dilewati.
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set CFG=config_cgan_ablasi60k.yaml
set WD=work_cgan60

python -c "import torch, torchvision, timm, yaml, sklearn, torch_fidelity" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)
if not exist "work_cgan\diagnostics\fingerprint_probe\probe_summary.csv" (
    echo [GAGAL] run_cgan_60k_pasca.bat belum selesai ^(probe_summary.csv belum ada^). Tunggu sampai selesai.
    pause
    exit /b 1
)

echo ===== 0. siapkan %WD% =====
python 21_setup_ablasi60k.py --config %CFG% || goto :error

for %%V in (cgan_w) do (
    call :variant %%V || goto :error
)

echo ===== rekap =====
python 18_summary_cgan.py --config %CFG% || goto :error
echo ===== bootstrap kualitas ^(semua generator di %WD%^) =====
python 19_bootstrap_quality_cgan.py --config %CFG% || goto :error
echo ===== titik operasi TB =====
python 20_fingerprint_probe_cgan.py --config %CFG% --part metrics || goto :error
echo ===== probe sidik jari ^(cgan_w baru; cgan_opt_60k memakai run yang disalin^) =====
python 20_fingerprint_probe_cgan.py --config %CFG% --part probe --generators cgan_w,cgan_opt_60k || goto :error

echo.
echo ======================================================
echo  SELESAI. Kirimkan untuk dibahas:
echo    %WD%\results\cgan\summary_report.txt
echo    %WD%\results\cgan\bootstrap\bootstrap_ci.csv
echo    %WD%\diagnostics\fingerprint_probe\fingerprint_probe_report.txt
echo    %WD%\gan\cgan_w\done.json dan fid_log.csv, serta %WD%\logs\14b_train_cgan_v12_cgan_w.log
echo ======================================================
pause
exit /b 0

:variant
set V=%~1
echo ===== latih %V% ^(60.000 step^) =====
python 14b_train_cgan_v12.py --config %CFG% --variant %V% || exit /b 1
if not exist "%WD%\gan\%V%\best_G.pt" (
    echo [PERINGATAN] %V% tidak lolos penjaga memorisasi; dilewati. Lihat %WD%\gan\%V%\done.json
    exit /b 0
)
if not exist "%WD%\synthetic\%V%\synthetic.csv" (
    python 15_generate_cgan.py --config %CFG% --variant %V% || exit /b 1
)
if not exist "%WD%\synthetic\%V%\quality_per_class.csv" (
    python 16_quality_cgan.py --config %CFG% --generator %V% || exit /b 1
)
if not exist "%WD%\diagnostics\synthetic_checks\%V%\synthetic_checks_report.txt" (
    python 17_synthetic_checks_cgan.py --config %CFG% --generator %V% --checks a,c || exit /b 1
)
python -c "import json,sys; r=json.load(open(r'%WD%/diagnostics/synthetic_checks/%V%/synthetic_checks_report.json', encoding='utf-8')); sys.exit(0 if ('b' in r and 'cas' in r) else 1)" >nul 2>nul
if errorlevel 1 (
    python 17_synthetic_checks_cgan.py --config %CFG% --generator %V% --checks b,cas || exit /b 1
)
exit /b 0

:error
echo.
echo [GAGAL] Ada langkah yang error. Baca pesan di atas dan file di folder %WD%\logs
pause
exit /b 1
