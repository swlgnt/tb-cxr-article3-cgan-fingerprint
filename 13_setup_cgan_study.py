#!/usr/bin/env python
"""Langkah A3-1 (DI PC BARU): siapkan folder kerja artikel 3 (work_cgan/) dari folder transfer hasil
12_export_for_artikel3.py, TANPA mengubah apa pun di folder transfer.

Yang dilakukan:
  0. Periksa salinan: semua file di manifest.json ada, ukurannya sama, dan MD5-nya cocok.
  1. Periksa config: bagian data, dedup, split, imbalance, augmentation, models, train, gan, dose_design di
     config.yaml PC ini HARUS identik dengan config artikel 1. Bila berbeda, proses berhenti (hasil artikel 1
     tidak boleh dibandingkan dengan pengaturan lain).
  2. Sesuaikan path citra: index.csv berisi path absolut PC lama (mis. C:/penelitian/.../imgs/tb/x.png).
     Path dipetakan ulang ke paths.data_root PC ini (bagian setelah folder 'imgs' dipertahankan), dan cache
     diarahkan ke work_cgan/data/cache/.
  3. Cache citra: disalin dari folder transfer; bila tidak ikut disalin, dibuat ulang dari citra asli dan
     dibandingkan MD5-nya dengan cache artikel 1.
  4. Split: disalin dengan path baru, lalu DIVERIFIKASI identik (image_id dan label) dengan artikel 1.
  5. Run artikel 1 (metrik, prediksi, best.pt baseline) disalin ke work_cgan/results/runs/.
  6. DCGAN artikel 1 disalin sebagai generator "dcgan" (+ citra sintetisnya), dengan verifikasi bahwa ia
     dilatih tepat dari citra TB data latih yang sama.

Contoh:
  python 13_setup_cgan_study.py --config config_cgan.yaml
  python 13_setup_cgan_study.py --config config_cgan.yaml --skip-md5     # lebih cepat (tanpa cek MD5)
Aman diulang: file yang sudah ada dan sama dilewati.
Keluaran: work_cgan/setup_report.json, work_cgan/logs/13_setup_cgan_study.log
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath

import pandas as pd
import yaml

from src.tbx11k import _cache_one, _find_imgs_dir
from src.utils import get_dirs, get_logger, load_config, load_json, save_json

MUST_MATCH = ["data", "dedup", "split", "imbalance", "augmentation", "models", "train", "gan", "dose_design"]


def md5(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def same_file(a: Path, b: Path) -> bool:
    return b.exists() and a.stat().st_size == b.stat().st_size


def copy_tree(src: Path, dst: Path, skip=lambda p: False) -> int:
    n = 0
    for f in sorted(src.rglob("*")):
        if f.is_file() and not skip(f):
            d = dst / f.relative_to(src)
            if not same_file(f, d):
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, d)
            n += 1
    return n


def _norm(x):
    """Bandingkan nilai config tanpa terpengaruh beda list/tuple atau int/float (1 vs 1.0)."""
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        return float(x)
    return x


def _diff(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _diff(a.get(k, "<tidak ada>"), b.get(k, "<tidak ada>"), f"{prefix}.{k}" if prefix else k)
        return out
    return [] if a == b else [f"{prefix}: artikel 1 = {a!r} | PC ini = {b!r}"]


def step_verify_copy(root: Path, skip_md5: bool, log) -> dict:
    mf = root / "manifest.json"
    if not mf.exists():
        raise SystemExit(f"Tidak ditemukan {mf}.\nSalin folder hasil 12_export_for_artikel3.py dan periksa "
                         "cgan_study.source_dir di config_cgan.yaml.")
    man = json.loads(mf.read_text(encoding="utf-8"))
    bad, missing = [], []
    for rel, info in man["files"].items():
        p = root / rel
        if not p.exists():
            missing.append(rel)
        elif p.stat().st_size != info["bytes"] or (not skip_md5 and md5(p) != info["md5"]):
            bad.append(rel)
    if missing or bad:
        raise SystemExit(f"[0] GAGAL: salinan tidak lengkap/rusak. Hilang {len(missing)} (contoh {missing[:3]}), "
                         f"berbeda {len(bad)} (contoh {bad[:3]}). Salin ulang folder transfer.")
    log.info(f"[0] Salinan utuh: {len(man['files'])} file cocok dengan manifest"
             + (" (ukuran saja, MD5 dilewati)" if skip_md5 else " (ukuran + MD5)"))
    return man


def step_config(src: Path, cfg: dict, cfg_path: Path, allow: bool, log) -> list:
    """Bandingkan config artikel 1 dengan config INDUK di PC ini (config.yaml), bukan dengan hasil gabungan:
    penggantian yang disengaja di config_cgan.yaml dicatat terpisah sebagai bagian desain artikel 3."""
    a1 = yaml.safe_load((src / "config.yaml").read_text(encoding="utf-8")) or {}
    if a1.get("_base_"):
        log.warning("[1] config artikel 1 memakai _base_; hanya isi file itu yang dibandingkan.")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    base = load_config(cfg_path.parent / raw["_base_"]) if raw.get("_base_") else cfg
    diffs = []
    for k in MUST_MATCH:
        diffs += _diff(_norm(a1.get(k, {})), _norm(base.get(k, {})), k)
    over = [f"{k}: {raw[k]}" for k in MUST_MATCH if k in raw]
    if over:
        log.warning("[1] config_cgan sengaja mengganti (dicatat sebagai desain artikel 3): " + "; ".join(over))
    if diffs:
        msg = "[1] config.yaml PC ini BERBEDA dari config artikel 1:\n  " + "\n  ".join(diffs)
        if not allow:
            raise SystemExit(msg + "\nSamakan config.yaml dengan salinan di folder transfer (work_a1/config.yaml), "
                             "kecuali bagian paths. (--allow-config-diff hanya untuk uji coba.)")
        log.warning(msg)
    else:
        log.info(f"[1] Config identik dengan artikel 1 untuk bagian: {', '.join(MUST_MATCH)}")
    return diffs


def _rel_after_imgs(old: str):
    parts = (PureWindowsPath(old) if ("\\" in old or ":" in old[:3]) else PurePosixPath(old)).parts
    low = [p.lower() for p in parts]
    if "imgs" not in low:
        return None
    i = len(low) - 1 - low[::-1].index("imgs")
    return parts[i + 1:]


def step_index(src: Path, cfg: dict, D: dict, man: dict, log) -> tuple[dict, dict]:
    new_root = Path(cfg["paths"]["data_root"])
    imgs_dir = _find_imgs_dir(new_root) if new_root.exists() else None
    idx = pd.read_csv(src / "data" / "index.csv")

    def new_raw(old):
        rel = _rel_after_imgs(str(old))
        return str(imgs_dir.joinpath(*rel)) if (rel is not None and imgs_dir is not None) else str(old)

    idx["path"] = [new_raw(p) for p in idx["path"]]
    raw_ok = idx["path"].map(lambda p: Path(p).exists())
    log.info(f"[2] Citra asli TBX11K di PC ini: {int(raw_ok.sum())}/{len(idx)} ditemukan"
             + (f" (data_root: {new_root})" if imgs_dir else f" (folder imgs TIDAK ditemukan di {new_root})"))

    info = {"n_index": len(idx), "n_raw_found": int(raw_ok.sum()), "data_root": str(new_root)}
    if cfg["data"].get("cache_size"):
        idx["path_cached"] = [str(D["cache"] / f"{str(i).replace('/', '__')}.png") for i in idx["image_id"]]
        s_cache = src / "data" / "cache"
        n_copy = 0
        if s_cache.exists():
            for p in idx["path_cached"]:
                f = s_cache / Path(p).name
                if f.exists() and not same_file(f, Path(p)):
                    shutil.copy2(f, p)
                    n_copy += 1
        miss = idx[~idx["path_cached"].map(lambda p: Path(p).exists())]
        regen = 0
        if len(miss):
            no_raw = miss[~miss["path"].map(lambda p: Path(p).exists())]
            if len(no_raw):
                raise SystemExit(f"[3] GAGAL: {len(no_raw)} citra tidak punya cache MAUPUN citra asli "
                                 f"(contoh {no_raw['image_id'].iloc[0]}).\nSalin data/TBX11K ke {new_root} "
                                 "(atau ekspor ulang tanpa --no-cache).")
            log.info(f"[3] Membuat ulang cache {len(miss)} citra dari citra asli ...")
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(8) as ex:
                list(ex.map(_cache_one, [(p, c, cfg["data"]["cache_size"]) for p, c in zip(miss["path"], miss["path_cached"])]))
            regen = len(miss)
        # bandingkan dengan cache artikel 1 (MD5 di manifest) bila cache dibuat ulang
        same = diff = 0
        if regen:
            ref = {k.rsplit("/", 1)[-1]: v["md5"] for k, v in man["files"].items() if k.startswith("work_a1/data/cache/")}
            ref.update(man.get("cache_md5") or {})
            for p in miss["path_cached"]:
                key = Path(p).name
                if key in ref:
                    if md5(Path(p)) == ref[key]:
                        same += 1
                    else:
                        diff += 1
            if same + diff:
                (log.info if diff == 0 else log.warning)(
                    f"[3] Cache baru vs cache artikel 1: identik {same}, berbeda {diff}"
                    + ("" if diff == 0 else " (beda versi Pillow; perbedaan piksel kecil, catat di laporan)"))
        log.info(f"[3] Cache siap: {len(idx)} citra di {D['cache']} (disalin {n_copy}, dibuat ulang {regen})")
        info.update({"cache_copied": n_copy, "cache_regenerated": regen, "regen_identical_md5": same,
                     "regen_different_md5": diff})
    id2 = idx.set_index("image_id")[["path"] + (["path_cached"] if "path_cached" in idx else [])].to_dict("index")
    return id2, info


def remap_csv(f: Path, dst: Path, id2: dict, imgs_fn):
    df = pd.read_csv(f)
    if "image_id" in df.columns:
        if "path" in df.columns:
            df["path"] = [id2[i]["path"] if i in id2 else imgs_fn(p) for i, p in zip(df["image_id"], df["path"])]
        if "path_cached" in df.columns:
            df["path_cached"] = [id2[i].get("path_cached", p) if i in id2 else p
                                 for i, p in zip(df["image_id"], df["path_cached"])]
    df.to_csv(dst, index=False)


def id_label_set(csv: Path) -> set:
    d = pd.read_csv(csv, usecols=["image_id", "label"])
    return set(zip(d["image_id"].astype(str), d["label"].astype(int)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_cgan.yaml")
    ap.add_argument("--skip-md5", action="store_true", help="periksa ukuran file saja (lebih cepat)")
    ap.add_argument("--allow-config-diff", action="store_true", help="HANYA untuk uji coba")
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    cs = cfg["cgan_study"]
    src = Path(cs["source_dir"])
    src = (src if src.is_absolute() else cfg_path.parent / src).resolve()
    D = get_dirs(cfg)
    log = get_logger("setupc", str(D["logs"] / "13_setup_cgan_study.log"))
    if not src.exists():
        raise SystemExit(f"Folder sumber tidak ada: {src}\nPeriksa cgan_study.source_dir di {cfg_path.name}.")
    if src.resolve() == D["work"].resolve():
        raise SystemExit("Folder sumber dan tujuan sama.")
    log.info(f"Sumber (hanya dibaca): {src}\nTujuan: {D['work']}")
    rep = {"source_dir": str(src), "work_dir": str(D["work"])}

    man = step_verify_copy(src.parent, args.skip_md5, log)
    rep["source_meta"] = man["meta"]
    rep["config_diffs"] = step_config(src, cfg, cfg_path, args.allow_config_diff, log)
    id2, rep["index"] = step_index(src, cfg, D, man, log)

    new_root = Path(cfg["paths"]["data_root"])
    imgs_dir = _find_imgs_dir(new_root) if new_root.exists() else None

    def imgs_fn(p):
        rel = _rel_after_imgs(str(p))
        return str(imgs_dir.joinpath(*rel)) if (rel is not None and imgs_dir is not None) else p

    # [4] data + split dengan path baru
    for f in sorted(p for p in (src / "data").iterdir() if p.is_file()):
        if f.suffix == ".csv":
            remap_csv(f, D["data"] / f.name, id2, imgs_fn)
        else:
            shutil.copy2(f, D["data"] / f.name)
    for f in sorted(p for p in (src / "splits").iterdir() if p.is_file()):
        if f.suffix == ".csv" and "image_id" in pd.read_csv(f, nrows=0).columns:
            remap_csv(f, D["splits"] / f.name, id2, imgs_fn)
        else:
            shutil.copy2(f, D["splits"] / f.name)
    ver = {}
    design, ratio = cfg["imbalance"]["design"], str(cs.get("ratio", "orig"))
    for f in ("train_full.csv", "val.csv", "test.csv", f"train_{design}_r{ratio}.csv"):
        a, b = id_label_set(src / "splits" / f), id_label_set(D["splits"] / f)
        ver[f] = {"n": len(b), "identical": a == b}
        if a != b:
            raise SystemExit(f"[4] GAGAL: {f} berbeda dari artikel 1.")
    for f in ("val.csv", "test.csv", f"train_{design}_r{ratio}.csv"):
        d = pd.read_csv(D["splits"] / f)
        col = "path_cached" if "path_cached" in d else "path"
        lost = d[~d[col].map(lambda p: Path(p).exists())]
        if len(lost):
            raise SystemExit(f"[4] GAGAL: {len(lost)} citra di {f} tidak ditemukan (contoh {lost[col].iloc[0]}).")
    rep["split_verification"] = ver
    log.info("[4] Split LULUS verifikasi (identik dengan artikel 1, semua citra ditemukan):\n"
             + pd.read_csv(D["splits"] / "split_summary.csv").to_string(index=False))

    # [5] run artikel 1
    s_runs = src / "results" / "runs"
    n_runs = n_pt = 0
    if s_runs.exists():
        for r in sorted(p for p in s_runs.iterdir() if p.is_dir()):
            copy_tree(r, D["runs"] / r.name)
            n_runs += 1
            n_pt += int((r / "best.pt").exists())
    rep["runs"] = {"n_runs": n_runs, "n_best_pt": n_pt}
    log.info(f"[5] Run artikel 1: {n_runs} disalin (dengan best.pt: {n_pt})")
    if not n_pt:
        log.warning("[5] Tidak ada best.pt: uji (a) tidak bisa dijalankan.")

    # [6] DCGAN artikel 1 -> "dcgan"
    gname = cs.get("dcgan_reference", "gan")
    rep["dcgan"] = {}
    for kind in ("gan", "synthetic"):
        s = src / kind / gname
        if s.exists():
            rep["dcgan"][kind] = copy_tree(s, D["work"] / kind / "dcgan", skip=lambda p: p.name == "last.pt")
        else:
            rep["dcgan"][kind] = "missing"
            log.warning(f"[6] Tidak ada {s}: DCGAN artikel 1 tidak tersedia sebagai pembanding.")
    gd = D["work"] / "gan" / "dcgan" / "gan_data.json"
    if gd.exists():
        tbn = cfg["data"]["minority_class"]
        tr = pd.read_csv(D["splits"] / f"train_{design}_r{ratio}.csv")
        ok = set(map(str, load_json(gd)["train_image_ids"])) == set(tr.loc[tr["cls"] == tbn, "image_id"].astype(str))
        rep["dcgan"]["trained_on_same_tb_set"] = ok
        if not ok:
            raise SystemExit("[6] GAGAL: DCGAN artikel 1 tidak dilatih dari himpunan TB data latih yang sama.")
        syn = D["work"] / "synthetic" / "dcgan" / "synthetic.csv"
        n_syn = len(pd.read_csv(syn)) if syn.exists() else 0
        rep["dcgan"]["n_synthetic"] = n_syn
        log.info(f"[6] DCGAN artikel 1 -> 'dcgan': dilatih dari {len(load_json(gd)['train_image_ids'])} TB latih "
                 f"yang sama (LULUS); {n_syn} citra sintetis")
    if (src / "diagnostics").exists():
        copy_tree(src / "diagnostics", D["work"] / "diagnostics" / "artikel1")
    save_json(rep, D["work"] / "setup_report.json")
    cn = cfg_path.name
    log.info("=" * 70 + "\nSELESAI. Langkah berikutnya (PANDUAN_CGAN_TAHAP1.md bagian 4):\n"
             f"  python 14_train_cgan.py --config {cn} --variant cgan --benchmark 200\n"
             f"  run_cgan_tahap1.bat")


if __name__ == "__main__":
    main()
