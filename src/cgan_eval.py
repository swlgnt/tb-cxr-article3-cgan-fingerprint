"""Evaluasi kualitas citra sintetis PER KELAS (artikel 3).

Memakai fungsi yang SAMA dengan artikel 1-2 (src/gan_eval.py: FID, KID, memorisasi, SSIM, diversitas)
dan menambah:
  Precision / Recall    (Kynkaanniemi dkk., 2019): realisme (precision) dan cakupan ragam (recall)
                        dipisahkan, sesuatu yang tidak bisa dibedakan oleh FID.
  Density / Coverage    (Naeem dkk., 2020): versi yang lebih tahan pencilan dari precision/recall.
Semua dihitung pada fitur Inception-v3 (sama dengan FID), k = 5 tetangga terdekat.
"""
from __future__ import annotations

import numpy as np

from .gan_eval import full_quality_report, inception_features


def _pairwise(a: np.ndarray, b: np.ndarray, chunk: int = 1024) -> np.ndarray:
    an, bn = (a ** 2).sum(1), (b ** 2).sum(1)
    out = np.empty((len(a), len(b)), dtype=np.float64)
    for i in range(0, len(a), chunk):
        d = an[i:i + chunk, None] + bn[None] - 2 * a[i:i + chunk] @ b.T
        out[i:i + chunk] = np.sqrt(np.maximum(d, 0))
    return out


def _kth_radius(x: np.ndarray, k: int) -> np.ndarray:
    d = _pairwise(x, x)
    np.fill_diagonal(d, np.inf)
    return np.partition(d, k - 1, axis=1)[:, k - 1]


def prdc(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict:
    """Precision, recall, density, coverage (Naeem dkk., 2020). real, fake: fitur (N, D)."""
    k = int(min(k, len(real) - 1, len(fake) - 1))
    if k < 1:
        return {"precision": np.nan, "recall": np.nan, "density": np.nan, "coverage": np.nan, "prdc_k": k}
    r_real, r_fake = _kth_radius(real, k), _kth_radius(fake, k)
    d = _pairwise(real, fake)  # (n_real, n_fake)
    inside_real = d <= r_real[:, None]
    return {"precision": float(inside_real.any(axis=0).mean()),
            "recall": float((d <= r_fake[None, :]).any(axis=1).mean()),
            "density": float(inside_real.sum(axis=0).mean() / k),
            "coverage": float((d.min(axis=1) <= r_real).mean()),
            "prdc_k": k, "prdc_n_real": len(real), "prdc_n_fake": len(fake)}


def class_quality_report(fake_u8, real_train_u8, real_val_u8, device, seed: int = 0, k: int = 5) -> tuple[dict, dict]:
    """Laporan lengkap satu kelas: full_quality_report (artikel 1-2) + PRDC.
    PRDC dihitung dengan jumlah sintetis = jumlah citra latih asli kelas itu (sampel acak tetap),
    supaya sebanding antar-kelas dan antar-generator."""
    rep, extra = full_quality_report(fake_u8, real_train_u8, real_val_u8, device, seed=seed)
    f_fake = inception_features(fake_u8, device)
    f_tr = inception_features(real_train_u8, device)
    rng = np.random.default_rng(seed)
    m = min(len(f_fake), len(f_tr))
    sel = np.sort(rng.choice(len(f_fake), m, replace=False))
    rep.update(prdc(f_tr, f_fake[sel], k))
    if real_val_u8 is not None and len(real_val_u8) > k + 1:
        # acuan: citra asli VALIDASI diperlakukan seperti "sintetis" -> nilai yang dicapai generator sempurna
        f_va = inception_features(real_val_u8, device)
        ref = prdc(f_tr, f_va, k)
        rep.update({f"ref_val_{key}": v for key, v in ref.items() if key in ("precision", "recall", "density", "coverage")})
    return rep, extra
