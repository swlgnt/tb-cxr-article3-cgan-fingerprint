@echo off
REM ======================================================================
REM  ARTIKEL 3 - REVISI 7 (1 Des 2026). Lihat PANDUAN_REVISI7_ARTIKEL3.md
REM   1. 27  Tabel 5: bootstrap per citra (inferensi ulang 12 model probe, GPU +-5-10 menit)
REM   2. 22f Gambar 1 versi 2 (CPU, detik)
REM   3. kumpulkan keluaran ke revisi7_kirim.zip
REM  Tidak ada pelatihan; tidak ada file lama yang diubah atau dihapus.
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set C40=config_cgan.yaml
set C60=config_cgan_ablasi60k.yaml
set OUT=revisi7_kirim

python -c "import torch, timm, yaml, scipy" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)
for %%F in (27_probe_cluster_bootstrap.py 22f_figure1_workflow_v2.py) do (
    if not exist "%%F" (
        echo [GAGAL] %%F belum disalin ke folder ini.
        pause
        exit /b 1
    )
)

echo ===== 1. Tabel 5: bootstrap per citra =====
python 27_probe_cluster_bootstrap.py --config %C40% --config60 %C60% || goto :error
echo ===== 2. Gambar 1 versi 2 =====
python 22f_figure1_workflow_v2.py --config %C40% || goto :error

echo ===== 3. kumpulkan keluaran ke %OUT% =====
if not exist "%OUT%" mkdir "%OUT%"
copy /y "work_cgan\diagnostics\fingerprint_probe\cluster_bootstrap\probe_cluster_ci.csv"     "%OUT%\" >nul
copy /y "work_cgan\diagnostics\fingerprint_probe\cluster_bootstrap\probe_cluster_report.txt" "%OUT%\" >nul
copy /y "work_cgan\diagnostics\fingerprint_probe\cluster_bootstrap\probe_per_image.csv"      "%OUT%\" >nul
copy /y "work_cgan\results\cgan\figures_artikel3_v5\fig1_workflow.png" "%OUT%\" >nul
copy /y "work_cgan\results\cgan\figures_artikel3_v5\fig1_workflow.pdf" "%OUT%\" >nul
powershell -NoProfile -Command "Compress-Archive -Path '%OUT%\*' -DestinationPath 'revisi7_kirim.zip' -Force"
echo.
echo ======================================================
echo  SELESAI. Kirimkan file revisi7_kirim.zip (di folder ini).
echo  Isinya hanya ringkasan angka, ID citra TBX11K dan Gambar 1 (tanpa data pasien RS).
echo ======================================================
pause
exit /b 0

:error
echo.
echo [GAGAL] Langkah terakhir berhenti dengan error. Kirimkan tampilan layar ini dan work_cgan\logs\27_probe_cluster_bootstrap.log.
pause
exit /b 1
