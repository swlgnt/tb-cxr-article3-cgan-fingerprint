# Changelog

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
