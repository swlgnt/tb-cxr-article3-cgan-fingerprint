# Wasserstein and perceptual losses in a class-conditional generative adversarial network for three-class chest radiograph synthesis: image quality, training utility, and generator fingerprints

Code, data splits, per-generator results and manuscript figures for the study of the same title
(Swalaganata, Astuti & Hendradi; manuscript submitted to the *Journal of Medical Imaging*).

The study trains five class-conditional GAN variants on one DCGAN backbone for three-class chest radiograph
synthesis (Normal, non-TB abnormal, TB) on TBX11K, adding one loss term at a time (Wasserstein loss with
gradient penalty, unpaired SSIM loss, perceptual Gram loss), and compares them with the TB-only DCGAN of our
previous study. Synthetic images are evaluated against held-out validation images (FID, KID with bootstrap
confidence intervals, precision/recall/density/coverage, memorization, diversity) and by four checks with
thresholds fixed in advance: (a) class consistency judged by 20 real-trained classifiers, (b) real TB images
replaced by synthetic TB images, (cas) all classes synthetic, and (c) real-versus-synthetic separability.

## Contents

| Folder / file | What it holds |
|---|---|
| `*.py`, `src/` | Pipeline: data indexing and splits, DCGAN reference and baseline classifiers (previous study), cGAN training, generation, quality, checks, bootstrap, figures |
| `config.yaml`, `config_cgan.yaml` | Base settings and the cGAN study settings (variants, losses, thresholds, seeds) |
| `splits/` | TBX11K image IDs with class and split (identical to the previous study) |
| `results/summary/` | `quality_summary.xlsx` / `.csv` and `summary_report.txt` |
| `results/bootstrap/` | KID 95% bootstrap intervals (`bootstrap_ci.csv`) and Holm-adjusted paired comparisons (`bootstrap_pairs.csv`) |
| `results/gan/` | Training logs per generator (`fid_log.csv`, `losses.csv`, `done.json`) and the GPU benchmark |
| `results/quality/` | Per-class image-quality reports per generator |
| `results/synthetic_checks/` | Checks (a), (b), (cas) and (c) per generator, with the pre-specified decision |
| `figures/manuscript/` | Figures 1-4 and S1 as submitted (PDF and PNG) with draft captions |
| `figures/` (other) | Diagnostic figures produced by the scripts |

Code comments and console messages are partly in Indonesian.

## Data

TBX11K is publicly available from its authors (Liu et al., CVPR 2020) and is not redistributed here;
`splits/` lists the image IDs used. Synthetic images and trained generator weights are not included because
of their size and are available from the corresponding author upon reasonable request.

## Reproducing

1. Python 3.12, PyTorch 2.15.0 with CUDA 13.4 (one NVIDIA GeForce RTX 3050, 8 GB); install PyTorch for your CUDA version, then `pip install -r requirements.txt`.
2. Place TBX11K under `data/TBX11K` (see `paths` in `config.yaml`).
3. Previous-study components (splits, TB-only DCGAN, 20 baseline classifiers used as judges in check a):
   `01_prepare_data.py`, `02_make_splits.py`, `02b_train_gan.py`, `02c_generate_synthetic.py`,
   `03_run_experiments.py`; then `12_export_for_artikel3.py` collects them for the cGAN study.
4. cGAN study: `13_setup_cgan_study.py --config config_cgan.yaml`, then per variant `14_train_cgan.py`,
   `15_generate_cgan.py`, `16_quality_cgan.py`, `17_synthetic_checks_cgan.py`
   (or `run_cgan_tahap1.bat` / `run_cgan_tahap1.sh` for all variants).
5. Summary, statistics and figures: `18_summary_cgan.py`, `19_bootstrap_quality_cgan.py`, `20_figures_artikel3.py`.

`quick_test_cgan.py` runs the whole pipeline on a tiny synthetic dataset in about 15 minutes as a smoke test.

## Citation

See `CITATION.cff`. Please also cite TBX11K (Liu et al., 2020) when using the splits.

## License

Code: MIT (see `LICENSE`). Tables and figures in `results/` and `figures/`: CC BY 4.0.

## Contact

Galandaru Swalaganata (corresponding author), Universitas Airlangga, galandaru.swalaganata@gmail.com
