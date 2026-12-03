# Synthetic chest radiographs for CNN-based tuberculosis classification retain generator fingerprints after class-conditional GAN optimization

Code, data splits, per-generator results and manuscript figures for the study of the same title
(Swalaganata, Astuti & Hendradi; manuscript in preparation for journal submission).
Version 1.2.2 (2026-12-03); see `CHANGELOG.md`.

The study trains five class-conditional GAN variants on one DCGAN backbone for three-class chest radiograph
synthesis (Normal, non-TB abnormal, TB) on TBX11K, adding one loss term at a time (Wasserstein loss with
gradient penalty, unpaired SSIM loss, perceptual Gram loss), and compares them with the TB-only DCGAN of our
previous study. The full model (cGAN-opt) and, as a control for training length, the Wasserstein-only variant
(cGAN+W) were also trained for 60,000 instead of 40,000 steps. Synthetic images are evaluated against held-out
validation images (FID, KID with bootstrap confidence intervals, precision/recall/density/coverage,
memorization, diversity) and by four checks with thresholds fixed in advance: (a) class consistency judged by
20 real-trained classifiers, (b) real TB images replaced by synthetic TB images, (cas) all classes synthetic,
and (c) real-versus-synthetic separability. Analyses added after the first results: threshold-free TB
metrics (TB AUC, TB sensitivity at fixed specificity, with thresholds set on the test or on the validation
images), a fingerprint probe (do classifiers trained with synthetic TB images label synthetic Normal and non-TB
abnormal images as TB?), a cross-generator version of the probe, a breakdown of check (c) by feature set, and bootstrap intervals over
images for the probe (Table 5).

## Contents

| Folder / file | What it holds |
|---|---|
| `*.py`, `src/` | Pipeline: data indexing and splits, DCGAN reference and baseline classifiers (previous study), cGAN training (40,000 and 60,000 steps), generation, quality, checks, bootstrap, fingerprint probe, threshold-free metrics, figures |
| `config.yaml`, `config_cgan.yaml` | Base settings and the cGAN study settings (variants, losses, thresholds, seeds) |
| `config_cgan_60k.yaml`, `config_cgan_ablasi60k.yaml` | 60,000-step training of cGAN-opt, and of cGAN+W in a separate work folder |
| `run_*.bat`, `run_*.sh` | Batch files that run the steps in order |
| `splits/` | TBX11K image IDs with class and split (identical to the previous study) |
| `results/summary/` | Quality summary and `summary_report.txt` for the 40,000-step ablation, DCGAN and cGAN-opt (60k) |
| `results/summary_ablation60k/` | The same for cGAN+W (60k) |
| `results/bootstrap/` | KID 95% bootstrap intervals and Holm-corrected paired comparisons, 40,000-step ablation |
| `results/bootstrap_60k/` | Same, DCGAN vs cGAN-opt vs cGAN-opt (60k) |
| `results/bootstrap_ablation60k/` | Same, DCGAN vs cGAN+W (60k) vs cGAN-opt (60k) |
| `results/gan/` | Training logs per generator (`fid_log.csv`, `losses.csv`, `done.json`); `cgan_w_60k/` = cGAN+W (60k) |
| `results/quality/` | Per-class image-quality reports per generator |
| `results/synthetic_checks/` | Checks (a), (b), (cas) and (c) per generator, with the pre-specified decision |
| `results/fingerprint_probe/` | Fingerprint probe, TB operating points, threshold-free TB metrics and TB sensitivity with validation thresholds (`tb_val_threshold*`), per run and summary |
| `results/fingerprint_probe/cross_generator/` | Cross-generator probe: probe classifiers of each generator labeling synthetic Normal and non-TB abnormal images of every conditional generator |
| `results/fingerprint_probe/cluster_bootstrap/` | Table 5 intervals from a bootstrap over images (`probe_cluster_ci.csv`, report, caption in `table5_caption.md`) and the per-image probe predictions they come from (`probe_per_image.csv`: TBX11K image ID or synthetic image name, probe classifier, seed, predicted TB yes/no). Predictions come from a second inference run; one real image of cGAN-opt (60k), seed 43, differs from `probe_summary.csv` (GPU non-determinism), so the manuscript uses these files |
| `results/fingerprint_features*/` | Check (c) broken down by feature set (intensity statistics, 16 × 16 and 32 × 32 thumbnails, border) |
| `results/fingerprint_probe_ablation60k/` | Same for cGAN+W (60k) (`cgan_w` in these files is the 60,000-step model) |
| `results/setup/` | Setup reports of the two work folders |
| `figures/manuscript/` | Figures 1-5 as in the manuscript (PDF and PNG) with captions (`figure_captions.md`) |
| `figures/` (other) | Diagnostic figures produced by the scripts |

Code comments and console messages are partly in Indonesian.

## Data

TBX11K is publicly available from its authors (Liu et al., CVPR 2020) and is not redistributed here;
`splits/` lists the image IDs used. Synthetic images, trained generator weights and per-image classifier
predictions (except those of the fingerprint probe, see above) are not included because of their size and are
available from the corresponding author upon
reasonable request.

## Reproducing

1. Python 3.12, PyTorch 2.15.0 with CUDA 13.4 (one NVIDIA GeForce RTX 3050, 6 GB); the real-data baseline and judge classifiers from the previous study were trained with PyTorch 2.14.1 (CUDA 13.2); install PyTorch for your CUDA version, then `pip install -r requirements.txt`.
2. Place TBX11K under `data/TBX11K` (see `paths` in `config.yaml`).
3. Previous-study components (splits, TB-only DCGAN, 20 baseline classifiers used as judges in check a):
   `01_prepare_data.py`, `02_make_splits.py`, `02b_train_gan.py`, `02c_generate_synthetic.py`,
   `03_run_experiments.py`; then `12_export_for_artikel3.py` collects them for the cGAN study.
4. 40,000-step ablation: `13_setup_cgan_study.py --config config_cgan.yaml`, then per variant `14_train_cgan.py`,
   `15_generate_cgan.py`, `16_quality_cgan.py`, `17_synthetic_checks_cgan.py`
   (or `run_cgan_tahap1.bat` / `run_cgan_tahap1.sh` for all variants).
5. 60,000-step training with checkpoint rule v1.2 (`14b_train_cgan_v12.py`): cGAN-opt with
   `config_cgan_60k.yaml` (`run_cgan_60k.bat`, then `run_cgan_60k_pasca.bat`); cGAN+W in a separate work folder
   prepared by `21_setup_ablasi60k.py` with `config_cgan_ablasi60k.yaml` (`run_cgan_ablasi60k.bat`).
6. Summary and statistics: `18_summary_cgan.py`, `19_bootstrap_quality_cgan.py`.
7. Added analyses: `20_fingerprint_probe_cgan.py --part metrics` and `--part probe` (TB operating points and the
   fingerprint probe), `20b_tb_threshold_free.py` (threshold-free TB metrics); run each with both configurations.
   Then `24_tb_val_thresholds.py` (thresholds set on validation images) and `25_fingerprint_features.py` (check c
   by feature set), each with both configurations, and
   `26_cross_generator_probe.py --config config_cgan.yaml --config60 config_cgan_ablasi60k.yaml` (needs the probe
   classifier weights; inference only). `run_revisi5_artikel3.bat` runs these steps and Fig. 4.
   Table 5 intervals: `27_probe_cluster_bootstrap.py --config config_cgan.yaml --config60
   config_cgan_ablasi60k.yaml` (re-runs inference of the 12 saved probe classifiers and writes the per-image
   predictions), or, without GPU, images or weights, `27b_probe_bootstrap_from_csv.py` on the released
   `probe_per_image.csv` (same bootstrap, identical results). `run_revisi7_artikel3.bat` runs script 27 and Fig. 1.
8. Figures: `22f_figure1_workflow_v2.py` (Fig. 1),
   `22c_figures_artikel3.py --config config_cgan.yaml --config60 config_cgan_ablasi60k.yaml --only fig2,fig3,figS1`
   (Figs. 2, 3 and 5; `figS1_fingerprint` is Fig. 5 of the manuscript) and
   `22e_figure4_v4.py --config config_cgan.yaml --config60 config_cgan_ablasi60k.yaml` (Fig. 4).

`quick_test_cgan.py` runs the 40,000-step pipeline on a tiny synthetic dataset as a smoke test.

## Citation

See `CITATION.cff`. Please also cite TBX11K (Liu et al., 2020) when using the splits.

## License

Code: MIT (see `LICENSE`). Tables and figures in `results/` and `figures/`: CC BY 4.0.

## Contact

Corresponding author: Suryani Dyah Astuti, Universitas Airlangga, suryanidyah@fst.unair.ac.id. Questions about the code: Galandaru Swalaganata, galandaru.swalaganata@gmail.com
