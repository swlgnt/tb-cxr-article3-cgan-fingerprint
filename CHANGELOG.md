# Changelog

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
