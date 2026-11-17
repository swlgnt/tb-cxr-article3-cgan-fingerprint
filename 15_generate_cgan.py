#!/usr/bin/env python
"""Langkah A3-3: bangkitkan citra sintetis PER KELAS dari generator CGAN terpilih (best_G.pt).

Jumlah per kelas = cgan_generate.n_per_class (default 2.660 = kelas terbesar data latih), cukup untuk dosis
100% kelas TB (+2.219) dan untuk uji cas (semua kelas diganti citra sintetis).

Keluaran (work_cgan/synthetic/<varian>/):
  images/<kelas>/*.png       citra sintetis 256 x 256, grayscale
  synthetic.csv              path, cls, label, generator, image_id  (format sama dengan artikel 1-2,
                             langsung bisa dipakai strategi dosis lewat synthetic_csv + dose_classes)
Contoh:
  python 15_generate_cgan.py --config config_cgan.yaml --variant cgan_opt
"""
import argparse

import pandas as pd
import torch
from PIL import Image

from src.cgan import load_generator
from src.gan import gen_batch_size
from src.gan_eval import to_uint8
from src.utils import get_dirs, get_logger, git_info, load_config, save_json, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--variant", required=True, help="nama folder di work_cgan/gan/ (mis. cgan_opt)")
    ap.add_argument("--n", type=int, default=None, help="jumlah per kelas (default cgan_generate.n_per_class)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    gc = cfg.get("cgan_generate", {})
    name = args.variant
    gdir, out = D["work"] / "gan" / name, D["work"] / "synthetic" / name
    log = get_logger("cgen", str(D["logs"] / f"15_generate_{name}.log"))
    if not (gdir / "best_G.pt").exists():
        done = gdir / "done.json"
        raise SystemExit(f"Generator belum ada: {gdir / 'best_G.pt'}."
                         + (" done.json mencatat guard_failed (tidak ada checkpoint lolos penjaga memorisasi)."
                            if done.exists() else " Jalankan dulu 14_train_cgan.py."))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(gdir / "best_G.pt", map_location=dev, weights_only=False)
    G = load_generator(ck, dev)
    names = ck["class_names"]
    short = [cfg["data"]["short_names"][n] for n in names]
    n = int(args.n or gc.get("n_per_class", 2660))
    S = ck["gan_cfg"]["img_size"]
    gbs = gen_batch_size(S, cfg["gan"].get("gen_batch_size"))
    log.info(f"Generator '{name}' (step {ck['step']}, rata-rata KID {ck['eval']['kid_mean']:.4f}) -> {n} citra per kelas")
    set_seed(int(gc.get("seed", 2027)))
    rows = []
    for c, (cn, sn) in enumerate(zip(names, short)):
        d = out / "images" / sn
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.png"):
            old.unlink()
        with torch.no_grad():
            for i in range(0, n, gbs):
                m = min(gbs, n - i)
                u8 = to_uint8(G(torch.randn(m, G.z_dim, device=dev),
                                torch.full((m,), c, device=dev, dtype=torch.long))).cpu()
                for k in range(m):
                    iid = f"{name}_{sn}_{i + k:06d}"
                    Image.fromarray(u8[k, 0].numpy()).save(d / f"{iid}.png")
                    rows.append({"path": f"images/{sn}/{iid}.png", "cls": cn, "label": c, "generator": name,
                                 "image_id": iid})
        log.info(f"  {cn}: {n} citra -> {d}")
    pd.DataFrame(rows).to_csv(out / "synthetic.csv", index=False)
    save_json({"generator": name, "best_step": ck["step"], "n_per_class": n, "img_size": S,
               "seed": int(gc.get("seed", 2027)), **git_info()}, out / "generate_info.json")
    log.info(f"SELESAI: {len(rows)} citra, daftar di {out / 'synthetic.csv'}. "
             f"Berikutnya: python 16_quality_cgan.py --config {args.config} --generator {name}")


if __name__ == "__main__":
    main()
