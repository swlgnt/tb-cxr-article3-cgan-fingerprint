# Changelog

## 1.2.3 (2026-12-03)

- Correction to the 1.2.2 notes: for cGAN-opt (60k) the second inference run differed from the original probe run
  by one image in each seed, not only in seed 43 (seed 42: 574 instead of 575 synthetic images labeled TB;
  seed 43: 58 instead of 57 real images; seed 44: 561 instead of 560 synthetic images; GPU non-determinism at the
  decision boundary). The pooled synthetic rate (0.564) and the ratio are unchanged; the real rate is 0.017
  instead of 0.016. Table 5 and Supplementary Table S4 use the second run, Supplementary Tables S1 and S2 the
  original run. The other three probed generators gave identical counts in both runs.
- Table 5 caption (`results/fingerprint_probe/cluster_bootstrap/table5_caption.md`) updated to the revised
  manuscript; README note on `cluster_bootstrap/` updated accordingly.
- No change to code, results or figures.

## 1.2.2 (2026-12-03)

- Table 5 (fingerprint probe): 95% intervals now from a bootstrap over images (B = 10,000; the three seed
  predictions for an image resampled together, stratified by class) instead of a Wilson approximation; for
  cGAN+W (60k), with one TB prediction among the real images, the ratio is a Clopper-Pearson lower bound.
  New scripts `27_probe_cluster_bootstrap.py` (re-runs inference of the 12 saved probe classifiers) and
  `27b_probe_bootstrap_from_csv.py` (recomputes the intervals from the released predictions, no GPU); results
  in `results/fingerprint_probe/cluster_bootstrap/`, including the per-image probe predictions
  (`probe_per_image.csv`) and the Table 5 caption.
- The second inference run labeled one more real image as TB for cGAN-opt (60k), seed 43 (58 instead of 57;
  GPU non-determinism at the decision boundary): real rate 0.017 instead of 0.016, ratio unchanged at 34.
  `probe_summary.csv` is kept as produced; the manuscript uses the new files.
- Fig. 1 updated (`22f_figure1_workflow_v2.py`): checkpoint criterion of the DCGAN (lowest FID against its
  training images) and the extensions of the fingerprint probe in the box of added analyses; caption updated.
- `run_revisi7_artikel3.bat` runs script 27 and Fig. 1.

## 1.2.1 (2026-12-01)

- Title in README and `CITATION.cff` updated to the revised manuscript title.
- GPU memory corrected to 6 GB (RTX 3050); earlier tagged releases stated 8 GB.
- No change to code, results or figures.

## 1.2.0 (2026-12-01)

- Added analyses from the manuscript revision: TB sensitivity at 95% and 99% specificity with thresholds set on the
  validation images (`24_tb_val_thresholds.py`), check (c) broken down by feature set
  (`25_fingerprint_features.py`) and a cross-generator fingerprint probe (`26_cross_generator_probe.py`), with
  results in `results/fingerprint_probe/`, `results/fingerprint_probe/cross_generator/` and
  `results/fingerprint_features*/`; `run_revisi5_artikel3.bat` runs them.
- Fig. 4 updated (`22e_figure4_v4.py`): seed medians in panel (b), as in Table 4; dashed lines for the
  pre-specified thresholds (0.80 and 0.50 times the baseline) in panels (a) and (c). Caption updated.
- README: software versions now state that the baseline and judge classifiers of the previous study were trained
  with PyTorch 2.14.1.

## 1.1.0 (2026-12-01)

- Added 60,000-step training of cGAN-opt and, as a control for training length, of cGAN+W
  (`14b_train_cgan_v12.py`, checkpoint rule v1.2; `config_cgan_60k.yaml`, `config_cgan_ablasi60k.yaml`,
  `21_setup_ablasi60k.py`, batch files) with their quality, checks and bootstrap results.
- Added the fingerprint probe and TB operating points (`20_fingerprint_probe_cgan.py`) and threshold-free TB
  metrics (`20b_tb_threshold_free.py`), with results in `results/fingerprint_probe*/`.
- Manuscript figures replaced by the final Figures 1-5 (`22d_figure1_workflow.py`, `22c_figures_artikel3.py`);
  the former Fig. S1 is now Fig. 5. `20_figures_artikel3.py` and the old `figures/manuscript/` files were removed.
- Terminology follows the manuscript: TB sensitivity (instead of TB recall), argmax rule, Holm correction.
- README, `CITATION.cff` and contact updated (corresponding author as in the manuscript).

## 1.0.0

- First release: 40,000-step ablation of five cGAN variants, TB-only DCGAN reference, quality metrics and
  pre-specified checks (a), (b), (cas) and (c).
