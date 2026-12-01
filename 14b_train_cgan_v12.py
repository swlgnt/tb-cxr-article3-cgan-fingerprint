#!/usr/bin/env python
"""Langkah A3-2 (v1.2): versi 14_train_cgan.py untuk model final cgan_opt_60k (16 Nov 2026).

ASAL: salinan 14_train_cgan.py (yang menghasilkan ablasi 40k; file itu TIDAK diubah), ditambah tiga hal:
  1. cgan.select_rule (mean | minority_constrained) + fungsi select_row(); best_G.pt disalin dari ckpts/;
  2. cgan.save_eval_ckpts (+ save_eval_ckpts_from): bobot EMA disimpan tiap evaluasi di ckpts/;
  3. cgan.keep_last: last.pt tidak dihapus setelah selesai.
Bagian pelatihan inti (loss, model, sampling kelas, DiffAugment, EMA) identik baris per baris.
Tanpa ketiga kunci tersebut di config, hasilnya sama dengan 14_train_cgan.py.
Bedanya dengan file asli: lihat perubahan_v1.2.diff.

Deskripsi asli 14_train_cgan.py:
Latih SATU varian CGAN pada citra latih SEMUA kelas (Normal, Abnormal non-TB, Abnormal TB).

Varian ditentukan di config_cgan.yaml (cgan.variants): loss adversarial (bce | wgan_gp) dan regularisasi
(SSIM, perceptual). Backbone, DiffAugment, EMA, jumlah step, dan jadwal evaluasi SAMA dengan DCGAN
artikel 1 (bagian `gan` di config.yaml). Lihat penjelasan desain di src/cgan.py.

Pemilihan checkpoint (sama dengan desain rasio artikel 2, diperluas per kelas):
  * setiap gan.eval_every step: generator EMA membangkitkan cgan.n_eval_per_class citra per kelas;
  * KID & FID tiap kelas dihitung terhadap citra latih kelas itu;
  * penjaga memorisasi PER KELAS: fraksi citra sintetis yang lebih dekat ke citra latih daripada
    persentil-5 jarak citra VALIDASI asli kelas itu ke citra latih harus <= cgan.max_frac_closer_p5;
  * checkpoint terbaik = rata-rata KID 3 kelas terkecil di antara yang lolos penjaga di SEMUA kelas.

v1.2 (16 Nov 2026, ditetapkan SEBELUM pelatihan cgan_opt_60k; lihat config_cgan_60k.yaml):
  * cgan.select_rule: mean (bawaan, perilaku lama) | minority_constrained (v1.2):
    checkpoint = KID kelas minoritas (TB) terkecil di antara checkpoint yang lolos penjaga di semua kelas,
    dengan syarat rata-rata KID <= (1 + cgan.select_tol) x rata-rata KID terkecil di antara kandidat.
    Kandidat = langkah evaluasi yang bobot EMA-nya tersimpan (ckpts/G_step_XXXXXX.pt).
  * cgan.save_eval_ckpts (+ save_eval_ckpts_from): simpan bobot EMA setiap evaluasi.
  * cgan.keep_last: jangan hapus last.pt setelah selesai (agar pelatihan bisa diperpanjang).
  Tanpa kunci-kunci ini perilakunya identik dengan versi sebelumnya.

Contoh:
  python 14b_train_cgan_v12.py --config config_cgan_60k.yaml --variant cgan_opt_60k
Keluaran: work_cgan/gan/<varian>/ (best_G.pt, done.json, fid_log.csv, losses.csv, samples/, fig_*.png)
Aman diulang: bila terputus, jalankan perintah yang sama untuk melanjutkan.
"""
import argparse
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torchvision.utils import save_image  # noqa: E402

from src.cgan import (VGGFeatures, adaptive_weight, build_models, d_loss_bce, diff_augment,  # noqa: E402
                      g_loss_bce, gradient_penalty, perceptual_loss, ssim_loss)
from src.gan import EMA, gen_batch_size  # noqa: E402
from src.gan_eval import (fid_from_features, inception_features, kid_from_features, load_uint8,  # noqa: E402
                          nearest_neighbors, to_uint8)
from src.tbx11k import restore_cache  # noqa: E402
from src.utils import get_dirs, get_logger, git_info, keep_awake, load_config, save_json, set_seed  # noqa: E402


def variant_settings(cfg: dict, variant: str) -> dict:
    cc = cfg["cgan"]
    if variant not in cc["variants"]:
        raise SystemExit(f"Varian '{variant}' tidak ada di cgan.variants: {list(cc['variants'])}")
    v = dict(cc["variants"][variant])
    v.update({f"loss_{k}": val for k, val in cc["losses"][v["loss"]].items()})
    return v


def read_csv_or_empty(f):
    try:
        return pd.read_csv(f) if f.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def training_set(D, cfg, log):
    design, ratio = cfg["imbalance"]["design"], str(cfg["cgan_study"].get("ratio", "orig"))
    f = D["splits"] / f"train_{design}_r{ratio}.csv"
    if not f.exists():
        raise SystemExit(f"Tidak ditemukan {f}. Jalankan dulu 13_setup_cgan_study.py.")
    tr = pd.read_csv(f)
    held = set(pd.read_csv(D["splits"] / "val.csv")["image_id"]) | set(pd.read_csv(D["splits"] / "test.csv")["image_id"])
    leak = set(tr["image_id"]) & held
    assert not leak, f"KEBOCORAN: {len(leak)} citra latih juga ada di val/test!"
    return tr.sort_values(["label", "image_id"]).reset_index(drop=True), ratio


def ckpt_path(out, step):
    return out / "ckpts" / f"G_step_{int(step):06d}.pt"


def select_row(fids, out, rule, tol, target):
    """Baris fid_log terpilih menurut aturan, atau None bila tidak ada yang lolos penjaga.
    mean: rata-rata KID terkecil (perilaku lama).
    minority_constrained (v1.2): KID kelas `target` terkecil di antara kandidat yang lolos penjaga, punya
    bobot EMA tersimpan, dan rata-rata KID-nya <= (1 + tol) x rata-rata KID terkecil di antara kandidat."""
    if not len(fids):
        return None
    c = fids[fids["passes_guard"].astype(bool)]
    if rule == "mean":
        return c.loc[c["kid_mean"].idxmin()] if len(c) else None
    c = c[[ckpt_path(out, s).exists() for s in c["step"]]]
    if not len(c):
        return None
    c = c[c["kid_mean"] <= (1.0 + tol) * c["kid_mean"].min() + 1e-12]
    return c.loc[c[f"kid_{target}"].idxmin()]


def plot_logs(out, losses, fids, names, chosen_step=None):
    if len(losses):
        l = losses.copy()
        cols = [c for c in l.columns if c != "step"]
        l[cols] = l[cols].rolling(10, min_periods=1).mean()
        fig, ax = plt.subplots(1, 3, figsize=(13, 3))
        ax[0].plot(l["step"], l["d_loss"], label="D loss"); ax[0].plot(l["step"], l["g_adv"], label="G adv")
        ax[0].set_xlabel("step"); ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].plot(l["step"], l["d_real"], label="D(real)"); ax[1].plot(l["step"], l["d_fake"], label="D(fake)")
        ax[1].set_xlabel("step"); ax[1].legend(); ax[1].grid(alpha=.3)
        for c, lab in (("ssim_loss", "SSIM loss"), ("perc_loss", "perceptual loss")):
            if c in l and l[c].notna().any():
                ax[2].plot(l["step"], l[c], label=lab)
        ax[2].set_xlabel("step"); ax[2].grid(alpha=.3)
        if ax[2].lines:
            ax[2].legend()
        fig.tight_layout(); fig.savefig(out / "fig_losses.png", dpi=150); plt.close(fig)
    if len(fids):
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for n in names:
            ax.plot(fids["step"], fids[f"kid_{n}"], marker="o", ms=2, label=n)
        ok = fids[fids["passes_guard"].astype(bool)]
        if chosen_step is not None:
            ax.axvline(chosen_step, color="k", ls="--", lw=1, label=f"terpilih @ {int(chosen_step)}")
        elif len(ok):
            b = ok.loc[ok["kid_mean"].idxmin()]
            ax.axvline(b["step"], color="k", ls="--", lw=1, label=f"terpilih @ {int(b['step'])}")
        ax.set(xlabel="step", ylabel="KID vs citra latih (makin kecil makin baik)", yscale="log")
        ax.legend(fontsize=7); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / "fig_kid.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, default=None, help="seed lain (nama keluaran <varian>_s<seed>)")
    ap.add_argument("--restart", action="store_true", help="mulai dari awal (hapus progres sebelumnya)")
    ap.add_argument("--benchmark", type=int, default=0, help="ukur kecepatan N step lalu berhenti (tanpa menyimpan)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    D = get_dirs(cfg)
    g, cc = cfg["gan"], cfg["cgan"]
    V = variant_settings(cfg, args.variant)
    seed = int(args.seed if args.seed is not None else cc.get("seed", g["seed"]))
    name = args.variant + (f"_s{seed}" if args.seed is not None else "")
    out = D["work"] / "gan" / name
    log = get_logger("cgan", str(D["logs"] / f"14b_train_cgan_v12_{name}.log"))
    if not args.benchmark:
        (out / "samples").mkdir(parents=True, exist_ok=True)
        if args.restart:
            for f in ("last.pt", "best_G.pt", "losses.csv", "fid_log.csv", "done.json"):
                (out / f).unlink(missing_ok=True)
            shutil.rmtree(out / "ckpts", ignore_errors=True)
        if (out / "done.json").exists():
            log.info(f"CGAN '{name}' sudah selesai dilatih (pakai --restart untuk mengulang).")
            return

    restore_cache(cfg, D, log)
    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = cfg["data"]["class_names"]
    short = [cfg["data"]["short_names"][n] for n in names]
    K = len(names)
    tr, ratio = training_set(D, cfg, log)
    pcol = "path_cached" if "path_cached" in tr else "path"
    S = g["img_size"]
    log.info(f"Memuat {len(tr)} citra latih ({S}x{S}) ...")
    real_u8 = load_uint8(tr[pcol], S).to(dev)  # uint8 di GPU (±0,4 GB untuk 5.761 citra 256 px)
    labels = torch.as_tensor(tr["label"].to_numpy(), device=dev)
    cls_idx = [torch.nonzero(labels == c).flatten() for c in range(K)]
    counts = [len(i) for i in cls_idx]
    val = pd.read_csv(D["splits"] / "val.csv")
    vcol = pcol if pcol in val else "path"
    log.info(f"Varian {name}: loss {V['loss']} | SSIM {V['ssim']} | perceptual {V['perc']} | D {cc.get('d_condition')}"
             f"/{V['loss_d_norm']} | n_critic {V['loss_n_critic']} | rasio {ratio} | per kelas {dict(zip(short, counts))}"
             f" | sampling {cc.get('class_sampling', 'balanced')} | device {dev}")

    G, Dn = build_models(g, cc, V, K)
    G, Dn = G.to(dev), Dn.to(dev)
    betas = tuple(V["loss_betas"])
    opt_g = torch.optim.Adam(G.parameters(), lr=V["loss_lr_g"], betas=betas)
    opt_d = torch.optim.Adam(Dn.parameters(), lr=V["loss_lr_d"], betas=betas)
    ema = EMA(G, g["ema_decay"])
    aux = cc.get("aux", {})
    vgg = VGGFeatures(tuple(aux.get("perc_layers", ["relu1_2", "relu2_2", "relu3_3"])),
                      cc.get("perc_weights", "imagenet")).to(dev) if V["perc"] else None
    params = {"G_params_M": sum(p.numel() for p in G.parameters()) / 1e6,
              "D_params_M": sum(p.numel() for p in Dn.parameters()) / 1e6}
    log.info(f"Parameter G {params['G_params_M']:.2f} M | D {params['D_params_M']:.2f} M")

    bs, pol = g["batch_size"], g.get("diffaugment", "")
    probs = torch.full((K,), 1.0 / K, device=dev) if cc.get("class_sampling", "balanced") == "balanced" \
        else torch.as_tensor(counts, dtype=torch.float, device=dev) / sum(counts)

    def sample_real(n):
        y = torch.multinomial(probs, n, replacement=True)
        idx = torch.empty(n, dtype=torch.long, device=dev)
        for c in range(K):
            m = y == c
            if m.any():
                idx[m] = cls_idx[c][torch.randint(0, counts[c], (int(m.sum()),), device=dev)]
        return real_u8[idx].float() / 127.5 - 1, y

    n_crit, is_w = int(V["loss_n_critic"]), V["loss"] == "wgan_gp"
    gp_l, smooth = float(V.get("loss_gp_lambda", 10.0)), g.get("real_label", 1.0)
    weighting = aux.get("weighting", "adaptive")
    every = max(1, int(aux.get("adaptive_every", 1)))
    w_cache, n_step = {}, [0]

    def train_step():
        G.train(); Dn.train()
        for _ in range(n_crit):
            xr, y = sample_real(bs)
            with torch.no_grad():
                xf = G(torch.randn(bs, g["z_dim"], device=dev), y)
            ar, af = diff_augment(xr, pol), diff_augment(xf, pol)
            dr, df = Dn(ar, y), Dn(af, y)
            if is_w:
                gp = gradient_penalty(Dn, ar, af, y)
                d_loss = df.mean() - dr.mean() + gp_l * gp
            else:
                gp = torch.zeros((), device=dev)
                d_loss = d_loss_bce(dr, df, smooth)
            opt_d.zero_grad(set_to_none=True); d_loss.backward(); opt_d.step()
        xr, y = sample_real(bs)  # citra asli sekelas = acuan SSIM/perceptual (pasangan acak)
        xf = G(torch.randn(bs, g["z_dim"], device=dev), y)
        dg = Dn(diff_augment(xf, pol), y)
        adv = -dg.mean() if is_w else g_loss_bce(dg)
        total, rec = adv, {}
        for key, on, fn in (("ssim", V["ssim"], lambda: ssim_loss(xf, xr, int(aux.get("ssim_size", 64)))),
                            ("perc", V["perc"], lambda: perceptual_loss(vgg, xf, xr, y, aux.get("perc_mode", "gram"),
                                                                     aux.get("perc_size"), aux.get("perc_amp", False)))):
            if not on:
                continue
            lv = fn()
            if weighting == "adaptive":
                if key not in w_cache or n_step[0] % every == 0:
                    w_cache[key] = adaptive_weight(adv, lv, G.last_layer_weight, float(aux.get(f"{key}_ratio", 0.2)))
                w = w_cache[key]
            else:
                w = torch.tensor(float(aux.get(f"lambda_{key}", 1.0)), device=dev)
            total = total + w * lv
            rec[f"{key}_loss"], rec[f"w_{key}"] = lv.item(), float(w)
        opt_g.zero_grad(set_to_none=True); total.backward(); opt_g.step()
        ema.update(G)
        n_step[0] += 1
        dreal = dr.mean().item() if is_w else torch.sigmoid(dr).mean().item()
        dfake = df.mean().item() if is_w else torch.sigmoid(df).mean().item()
        return {"d_loss": d_loss.item(), "g_adv": adv.item(), "d_real": dreal, "d_fake": dfake,
                "gp": float(gp), **rec}

    # ---------------- mode benchmark: ukur kecepatan, tidak menyimpan apa pun
    if args.benchmark:
        warm = min(10, args.benchmark)
        for _ in range(warm):
            train_step()
        if dev.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _ in range(args.benchmark):
            train_step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        sps = args.benchmark / (time.time() - t0)
        hours = g["steps"] / sps / 3600
        mem = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")
        row = {"variant": name, "steps_per_sec": round(sps, 3), "train_hours_est": round(hours, 1),
               "steps": g["steps"], "n_critic": n_crit, "peak_gpu_gb": round(mem, 2),
               "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
               "time": time.strftime("%Y-%m-%d %H:%M")}
        f = D["work"] / "gan" / "benchmark.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        b = pd.read_csv(f) if f.exists() else pd.DataFrame()
        if len(b) and "variant" in b:
            b = b[b["variant"] != name]
        b = pd.concat([b, pd.DataFrame([row])], ignore_index=True)
        b.to_csv(f, index=False)
        log.info(f"[BENCHMARK] {name}: {sps:.2f} step/dtk -> {g['steps']} step ~ {hours:.1f} jam "
                 f"(+ evaluasi berkala) | memori GPU puncak {mem:.2f} GB | ringkasan: {f}")
        return

    # ---------------- acuan evaluasi (dihitung sekali)
    log.info("Menghitung fitur Inception citra latih & validasi per kelas (acuan KID/FID & penjaga memorisasi) ...")
    feats_tr, thr5 = [], []
    for c in range(K):
        ft = inception_features(real_u8[cls_idx[c]].cpu(), dev)
        fv = inception_features(load_uint8(val.loc[val["label"] == c, vcol], S), dev)
        feats_tr.append(ft)
        thr5.append(float(np.percentile(nearest_neighbors(fv, ft)[0], 5)))
    log.info("Ambang memorisasi p5 per kelas: " + ", ".join(f"{s} {t:.3f}" for s, t in zip(short, thr5)))
    save_json({"variant": name, "variant_cfg": V, "ratio": ratio, "n_train_per_class": dict(zip(names, counts)),
               "train_image_ids": tr["image_id"].tolist(), "memorization_threshold_p5": dict(zip(names, thr5)),
               "gan_cfg": g, "cgan_cfg": cc, "seed": seed}, out / "gan_data.json")

    gbs = gen_batch_size(S, g.get("gen_batch_size"))
    n_grid = 8
    gz = torch.Generator().manual_seed(0)
    z_fixed = torch.randn(n_grid * K, g["z_dim"], generator=gz).to(dev)
    y_fixed = torch.arange(K, device=dev).repeat_interleave(n_grid)
    start, best_score = 0, float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        G.load_state_dict(ck["G"]); Dn.load_state_dict(ck["D"]); ema.shadow.load_state_dict(ck["EMA"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        start, best_score = ck["step"], ck["best_score"]
        torch.set_rng_state(ck["rng_cpu"])
        if dev.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"])
        log.info(f"[RESUME] dari step {start} (rata-rata KID terbaik yang lolos penjaga: {best_score:.4f})")
    losses, fids = read_csv_or_empty(out / "losses.csv"), read_csv_or_empty(out / "fid_log.csv")
    rows, t0 = [], time.time()
    n_eval = int(cc.get("n_eval_per_class", 500))
    max_frac = float(cc.get("max_frac_closer_p5", 0.10))
    sel = cc.get("select_metric", "kid").lower()
    rule = str(cc.get("select_rule", "mean")).lower()
    if rule not in ("mean", "minority_constrained"):
        raise SystemExit(f"cgan.select_rule tidak dikenal: {rule} (mean | minority_constrained)")
    if rule == "minority_constrained" and sel != "kid":
        raise SystemExit("select_rule minority_constrained hanya untuk select_metric: kid")
    tol = float(cc.get("select_tol", 0.10))
    target = cfg["data"]["short_names"][cfg["data"]["minority_class"]]
    save_ck = bool(cc.get("save_eval_ckpts", False)) or rule == "minority_constrained"
    save_from = int(cc.get("save_eval_ckpts_from", 0))
    if save_ck:
        (out / "ckpts").mkdir(parents=True, exist_ok=True)
    log.info(f"Aturan pemilihan checkpoint: {rule}"
             + (f" (KID {target} terkecil, rata-rata KID <= {1 + tol:.2f} x terkecil)" if rule != "mean" else "")
             + (f" | simpan EMA tiap evaluasi mulai step {save_from}" if save_ck else ""))
    chosen = {"step": None}
    if rule != "mean" and len(fids):
        b0 = select_row(fids, out, rule, tol, target)
        chosen["step"] = None if b0 is None else int(b0["step"])

    def evaluate(step):
        nonlocal best_score, fids
        ema.shadow.eval()
        r = {"step": step}
        ok_all, scores = True, []
        for c in range(K):
            fake = []
            with torch.no_grad():
                for i in range(0, n_eval, gbs):
                    m = min(gbs, n_eval - i)
                    fake.append(to_uint8(ema.shadow(torch.randn(m, g["z_dim"], device=dev),
                                                    torch.full((m,), c, device=dev, dtype=torch.long))).cpu())
            ff = inception_features(torch.cat(fake), dev)
            fid = fid_from_features(ff, feats_tr[c])
            kid, _ = kid_from_features(ff, feats_tr[c])
            frac = float((nearest_neighbors(ff, feats_tr[c])[0] < thr5[c]).mean())
            r.update({f"fid_{short[c]}": fid, f"kid_{short[c]}": kid, f"frac_closer_p5_{short[c]}": frac})
            ok_all &= frac <= max_frac
            scores.append(kid if sel == "kid" else fid)
        r["kid_mean"] = float(np.mean([r[f"kid_{s}"] for s in short]))
        r["fid_mean"] = float(np.mean([r[f"fid_{s}"] for s in short]))
        score = float(np.mean(scores))
        r["passes_guard"] = ok_all
        payload = {"G_ema": ema.shadow.state_dict(), "step": step, "variant": name, "variant_cfg": V,
                   "gan_cfg": g, "cgan_cfg": cc, "class_names": names, "eval": dict(r), "seed": seed}
        if save_ck and step >= save_from:
            torch.save(payload, ckpt_path(out, step))
        if rule == "mean":
            r["best"] = bool(ok_all and score < best_score)
            if r["best"]:
                best_score = score
                torch.save(payload, out / "best_G.pt")
            fids = pd.concat([fids, pd.DataFrame([r])], ignore_index=True)
        else:
            fids = pd.concat([fids, pd.DataFrame([r])], ignore_index=True)
            b = select_row(fids, out, rule, tol, target)
            new = None if b is None else int(b["step"])
            r["best"] = bool(new == step)
            fids.loc[fids.index[-1], "best"] = r["best"]
            fids.loc[fids.index[-1], "selected_step"] = new if new is not None else np.nan
            if new is not None and (new != chosen["step"] or not (out / "best_G.pt").exists()):
                shutil.copyfile(ckpt_path(out, new), out / "best_G.pt")
                best_score = float(b[f"kid_{target}"])
            chosen["step"] = new
        fids.to_csv(out / "fid_log.csv", index=False)
        log.info(f"  [EVAL] step {step} | KID " + " ".join(f"{s} {r[f'kid_{s}']:.4f}" for s in short)
                 + " | dekat-p5 " + " ".join(f"{s} {100 * r[f'frac_closer_p5_{s}']:.1f}%" for s in short)
                 + ("" if ok_all else " (GAGAL penjaga)") + (" | TERBAIK" if r["best"] else "")
                 + (f" | terpilih saat ini: step {chosen['step']}" if rule != "mean" else ""))

    with keep_awake():
        for step in range(start + 1, g["steps"] + 1):
            rec = train_step()
            if step % 25 == 0:
                rows.append({"step": step, **rec})
            if step % g["log_every"] == 0:
                spd = (step - start) / (time.time() - t0)
                eta = (g["steps"] - step) / max(spd, 1e-9) / 60
                extra = "".join(f" | {k} {rec[k]:.3f} (w {rec['w_' + k.split('_')[0]]:.2g})"
                                for k in ("ssim_loss", "perc_loss") if k in rec)
                log.info(f"step {step}/{g['steps']} | D {rec['d_loss']:.3f} G {rec['g_adv']:.3f} | "
                         f"D(real) {rec['d_real']:.2f} D(fake) {rec['d_fake']:.2f}{extra} | "
                         f"{spd:.2f} step/dtk | sisa ~{eta:.0f} menit")
            if step % g["sample_every"] == 0 or step == g["steps"]:
                with torch.no_grad():
                    ema.shadow.eval()
                    grid = torch.cat([ema.shadow(z_fixed[i:i + gbs], y_fixed[i:i + gbs])
                                      for i in range(0, len(z_fixed), gbs)])
                    save_image(grid * 0.5 + 0.5, out / "samples" / f"step_{step:06d}.png", nrow=n_grid)
            if step % g["eval_every"] == 0 or step == g["steps"]:
                evaluate(step)
            if step % g["ckpt_every"] == 0 or step == g["steps"]:
                losses = pd.concat([losses, pd.DataFrame(rows)], ignore_index=True); rows = []
                losses.to_csv(out / "losses.csv", index=False)
                torch.save({"G": G.state_dict(), "D": Dn.state_dict(), "EMA": ema.shadow.state_dict(),
                            "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "step": step,
                            "best_score": best_score, "rng_cpu": torch.get_rng_state(),
                            "rng_cuda": torch.cuda.get_rng_state() if dev.type == "cuda" else None}, out / "last.pt")
                plot_logs(out, losses, fids, short, chosen["step"])

    passed = fids[fids["passes_guard"].astype(bool)]
    summary = {"name": name, "variant_cfg": V, "ratio": ratio, "seed": seed, "select_metric": sel,
               "max_frac_closer_p5": max_frac, "n_evals": len(fids), "n_evals_passing_guard": len(passed),
               "steps": g["steps"], "train_minutes": round((time.time() - t0) / 60, 1),
               "n_train_per_class": dict(zip(names, counts)), **params, **git_info()}
    if len(losses):
        for k in ("w_ssim", "w_perc"):
            if k in losses:
                summary[f"{k}_median"] = float(losses[k].median())
    summary.update({"select_rule": rule, **({"select_tol": tol, "select_target": target} if rule != "mean" else {})})
    b = select_row(fids, out, rule, tol, target) if rule != "mean" else \
        (passed.loc[passed[f"{sel}_mean"].idxmin()] if len(passed) else None)
    if b is not None and rule != "mean":
        shutil.copyfile(ckpt_path(out, b["step"]), out / "best_G.pt")   # pastikan best_G.pt = langkah terpilih
    if b is not None:
        summary.update({"best_step": int(b["step"]), "best_kid_mean": float(b["kid_mean"]),
                        "best_fid_mean": float(b["fid_mean"]), "guard_failed": False,
                        **{f"best_kid_{s}": float(b[f"kid_{s}"]) for s in short},
                        **{f"best_frac_closer_p5_{s}": float(b[f"frac_closer_p5_{s}"]) for s in short}})
        msg = (f"SELESAI. Generator terpilih: step {int(b['step'])}, rata-rata KID {b['kid_mean']:.4f}"
               + (f", KID {target} {b[f'kid_{target}']:.4f}" if rule != "mean" else "") + ".")
    else:
        summary["guard_failed"] = True
        msg = ("[!] TIDAK ADA checkpoint yang lolos penjaga memorisasi di semua kelas; best_G.pt TIDAK dibuat. "
               "Laporkan sebagai temuan; varian ini tidak dipakai untuk citra sintetis.")
    save_json(summary, out / "done.json")
    if not cc.get("keep_last", False):
        (out / "last.pt").unlink(missing_ok=True)
    plot_logs(out, losses, fids, short, None if b is None else int(b["step"]))
    (log.warning if summary["guard_failed"] else log.info)(
        msg + f" Periksa visual: {out / 'samples'} (baris = kelas {', '.join(short)}).")


if __name__ == "__main__":
    main()
