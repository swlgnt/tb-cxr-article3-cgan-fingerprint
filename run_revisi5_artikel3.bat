@echo off
REM ======================================================================
REM  ARTIKEL 3 - REVISI 5 (tanggapan review, 1 Des 2026). Lihat PANDUAN_REVISI5_ARTIKEL3.md
REM   1. 24  ambang spesifisitas dari VALIDASI (CPU, detik)          -> work_cgan & work_cgan60
REM   2. 25  rincian sidik jari uji (c) per jenis ciri (CPU, detik)  -> work_cgan & work_cgan60
REM   3. 26  probe silang generator (GPU, inferensi saja, +-10-20 menit)
REM   4. 22e Fig. 4 versi 4 (median panel b + garis ambang; CPU)
REM   5. kumpulkan semua keluaran + bootstrap_pairs 60k + versi PyTorch ke revisi5_kirim.zip
REM  Tidak ada pelatihan; tidak ada file lama yang diubah atau dihapus.
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set C40=config_cgan.yaml
set C60=config_cgan_ablasi60k.yaml
set OUT=revisi5_kirim

python -c "import torch, torchvision, timm, yaml, sklearn" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)
for %%F in (24_tb_val_thresholds.py 25_fingerprint_features.py 26_cross_generator_probe.py 22e_figure4_v4.py) do (
    if not exist "%%F" (
        echo [GAGAL] %%F belum disalin ke folder ini.
        pause
        exit /b 1
    )
)

echo ===== 1. ambang dari validasi =====
python 24_tb_val_thresholds.py --config %C40% || goto :error
python 24_tb_val_thresholds.py --config %C60% || goto :error
echo ===== 2. sidik jari per jenis ciri =====
python 25_fingerprint_features.py --config %C40% || goto :error
python 25_fingerprint_features.py --config %C60% || goto :error
echo ===== 3. probe silang generator (GPU) =====
python 26_cross_generator_probe.py --config %C40% --config60 %C60% || goto :error
echo ===== 4. Fig. 4 versi 4 =====
python 22e_figure4_v4.py --config %C40% --config60 %C60% || goto :error

echo ===== 5. kumpulkan keluaran ke %OUT% =====
if not exist "%OUT%" mkdir "%OUT%"
copy /y "work_cgan\diagnostics\fingerprint_probe\tb_val_threshold_report.txt"   "%OUT%\tb_val_threshold_report_40k.txt" >nul
copy /y "work_cgan\diagnostics\fingerprint_probe\tb_val_threshold_per_run.csv"  "%OUT%\tb_val_threshold_per_run_40k.csv" >nul
copy /y "work_cgan\diagnostics\fingerprint_probe\tb_val_threshold.csv"          "%OUT%\tb_val_threshold_40k.csv" >nul
copy /y "work_cgan60\diagnostics\fingerprint_probe\tb_val_threshold_report.txt" "%OUT%\tb_val_threshold_report_60k.txt" >nul
copy /y "work_cgan60\diagnostics\fingerprint_probe\tb_val_threshold_per_run.csv" "%OUT%\tb_val_threshold_per_run_60k.csv" >nul
copy /y "work_cgan60\diagnostics\fingerprint_probe\tb_val_threshold.csv"        "%OUT%\tb_val_threshold_60k.csv" >nul
copy /y "work_cgan\diagnostics\synthetic_checks\c_features_by_set.csv"          "%OUT%\c_features_by_set_40k.csv" >nul
copy /y "work_cgan\diagnostics\synthetic_checks\c_features_report.txt"          "%OUT%\c_features_report_40k.txt" >nul
copy /y "work_cgan60\diagnostics\synthetic_checks\c_features_by_set.csv"        "%OUT%\c_features_by_set_60k.csv" >nul
copy /y "work_cgan60\diagnostics\synthetic_checks\c_features_report.txt"        "%OUT%\c_features_report_60k.txt" >nul
copy /y "work_cgan\diagnostics\fingerprint_probe\cross_generator\cross_probe_report.txt"  "%OUT%\" >nul
copy /y "work_cgan\diagnostics\fingerprint_probe\cross_generator\cross_probe_matrix.csv"  "%OUT%\" >nul
copy /y "work_cgan\diagnostics\fingerprint_probe\cross_generator\cross_probe_summary.csv" "%OUT%\" >nul
copy /y "work_cgan\diagnostics\fingerprint_probe\cross_generator\cross_probe_per_run.csv" "%OUT%\" >nul
copy /y "work_cgan\results\cgan\figures_artikel3_v4\fig4_utility.png"           "%OUT%\" >nul
copy /y "work_cgan\results\cgan\figures_artikel3_v4\fig4_utility.pdf"           "%OUT%\" >nul
copy /y "work_cgan\results\cgan\figures_artikel3_v4\figures_sources.txt"        "%OUT%\figures_sources_v4.txt" >nul
REM selisih berpasangan 40k vs 60k (bootstrap kedua: dcgan, cgan_opt, cgan_opt_60k) - minor #5
if exist "work_cgan\results\cgan\bootstrap_60k\bootstrap_pairs.csv" (
    copy /y "work_cgan\results\cgan\bootstrap_60k\bootstrap_pairs.csv" "%OUT%\bootstrap_pairs_60k.csv" >nul
) else (
    echo [PERHATIAN] work_cgan\results\cgan\bootstrap_60k\bootstrap_pairs.csv tidak ditemukan. Cari file bootstrap_pairs.csv
    echo             di folder bootstrap_60k dan kirimkan terpisah.
)
REM nilai diversitas tepat cGAN-opt (60k) untuk Tabel 2
copy /y "work_cgan\synthetic\cgan_opt_60k\quality_per_class.csv" "%OUT%\quality_per_class_cgan_opt_60k.csv" >nul
REM versi PyTorch yang terpasang dan riwayat instalasi (cek versi saat pelatihan 40k) - review #4.6
python -c "import torch, torchvision; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| CUDA', torch.version.cuda, '| cuDNN', torch.backends.cudnn.version())" > "%OUT%\versi_torch_sekarang.txt"
call conda list --revisions > "%OUT%\conda_revisions.txt" 2>&1
dir /tc /od work_cgan\gan > "%OUT%\tanggal_folder_gan.txt" 2>&1

powershell -NoProfile -Command "Compress-Archive -Path '%OUT%\*' -DestinationPath 'revisi5_kirim.zip' -Force"
echo.
echo ======================================================
echo  SELESAI. Kirimkan file revisi5_kirim.zip (di folder ini) untuk dibahas.
echo  Isinya hanya ringkasan angka (tanpa citra, tanpa data pasien).
echo ======================================================
pause
exit /b 0

:error
echo.
echo [GAGAL] Langkah terakhir berhenti dengan error. Kirimkan tampilan layar ini dan folder work_cgan\logs.
pause
exit /b 1
