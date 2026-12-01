@echo off
REM ======================================================================
REM  ARTIKEL 3 - LANGKAH SETELAH run_cgan_60k.bat SELESAI  (17 Nov 2026)
REM   1. Bootstrap TERPISAH untuk cgan_opt_60k (dcgan, cgan_opt, cgan_opt_60k) -> bootstrap_60k\
REM   2. Bootstrap UTAMA artikel (6 generator ablasi) dihitung ulang ke bootstrap\ (seed sama,
REM      sehingga kelompok Holm di naskah tidak berubah; run_cgan_60k.bat menimpanya dengan 7 generator)
REM   3. Titik operasi TB (spesifisitas, PPV) semua generator, tanpa pelatihan
REM   4. Probe sidik jari: latih ulang uji (b) dengan checkpoint untuk cgan_opt, cgan_w, cgan_opt_60k
REM      (9 run ResNet-50), lalu prediksi citra Normal/non-TB sintetis vs asli
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy. Aman diulang (run selesai dilewati).
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set CFG=config_cgan_60k.yaml
set WD=work_cgan
set B=%WD%\results\cgan\bootstrap

python -c "import torch, torchvision, timm, yaml, sklearn, torch_fidelity" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)
if not exist "%WD%\synthetic\cgan_opt_60k\quality_per_class.csv" (
    echo [GAGAL] cgan_opt_60k belum selesai. Jalankan dulu run_cgan_60k.bat sampai tuntas.
    pause
    exit /b 1
)

if not exist "%B%_60k\bootstrap_ci.csv" (
    echo ===== 1. bootstrap cgan_opt_60k ^(dcgan, cgan_opt, cgan_opt_60k^) =====
    python 19_bootstrap_quality_cgan.py --config %CFG% --generators dcgan,cgan_opt,cgan_opt_60k || goto :error
    if exist "%B%_60k" rmdir /s /q "%B%_60k"
    move "%B%" "%B%_60k" >nul || goto :error
)
echo ===== 2. bootstrap utama artikel ^(6 generator ablasi^) =====
python 19_bootstrap_quality_cgan.py --config %CFG% --generators dcgan,cgan,cgan_w,cgan_w_ssim,cgan_w_perc,cgan_opt || goto :error

echo ===== 3. titik operasi TB semua generator =====
python 20_fingerprint_probe_cgan.py --config %CFG% --part metrics --generators dcgan,cgan,cgan_w,cgan_w_ssim,cgan_w_perc,cgan_opt,cgan_opt_60k || goto :error
echo ===== 4. probe sidik jari ^(9 run ResNet-50^) =====
python 20_fingerprint_probe_cgan.py --config %CFG% --part probe --generators cgan_opt,cgan_w,cgan_opt_60k || goto :error

echo.
echo ======================================================
echo  SELESAI. Kirimkan untuk dibahas:
echo    %B%\bootstrap_ci.csv           ^(utama, 6 generator^)
echo    %B%_60k\bootstrap_ci.csv       ^(cgan_opt_60k^)
echo    %WD%\diagnostics\fingerprint_probe\fingerprint_probe_report.txt
echo    %WD%\diagnostics\fingerprint_probe\tb_operating_points.csv dan probe_summary.csv
echo  Bila Anda sempat menyalin bootstrap lama ke bootstrap_ablasi_40k, bandingkan isinya
echo  dengan %B%\bootstrap_ci.csv ^(seharusnya sama^).
echo ======================================================
pause
exit /b 0

:error
echo.
echo [GAGAL] Ada langkah yang error. Baca pesan di atas dan file di folder %WD%\logs
pause
exit /b 1
