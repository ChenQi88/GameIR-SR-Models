"""Decode the GameIR train/validation PNG pairs once into uint8 memmaps.

Uses the same manifest (and order) as the RSI GameIR experiments and the sr_ceiling HAT study:
train 13440 / validation 1500. The Town05 test split is never read.
"""
import argparse
import hashlib
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

MANIFEST = Path("/public/sunliang/GameIR/prepared-val1500-v1/dataset_manifest.json")


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _work(args):
    out_dir, split, index, lr_path, hr_path = args
    lr, hr = read_rgb(lr_path), read_rgb(hr_path)
    lr_mm = np.load(os.path.join(out_dir, f"{split}_lr.npy"), mmap_mode="r+")
    hr_mm = np.load(os.path.join(out_dir, f"{split}_hr.npy"), mmap_mode="r+")
    if lr.shape != lr_mm.shape[1:] or hr.shape != hr_mm.shape[1:]:
        raise ValueError(f"shape mismatch at {lr_path}: {lr.shape} {hr.shape}")
    lr_mm[index] = lr
    hr_mm[index] = hr
    lr_mm.flush()
    hr_mm.flush()
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    manifest_bytes = MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    root = Path(manifest["data_root"])
    info = {"manifest": str(MANIFEST), "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "profile": manifest.get("profile"), "counts": manifest.get("counts"), "splits": {}}
    for split in ("train", "validation"):
        rows = [r for r in manifest["pairs"] if r["split"] == split]
        lr0, hr0 = read_rgb(root / rows[0]["lr"]), read_rgb(root / rows[0]["hr"])
        np.lib.format.open_memmap(os.path.join(args.out, f"{split}_lr.npy"), mode="w+", dtype=np.uint8,
                                  shape=(len(rows),) + lr0.shape).flush()
        np.lib.format.open_memmap(os.path.join(args.out, f"{split}_hr.npy"), mode="w+", dtype=np.uint8,
                                  shape=(len(rows),) + hr0.shape).flush()
        jobs = [(args.out, split, i, str(root / r["lr"]), str(root / r["hr"])) for i, r in enumerate(rows)]
        with Pool(args.workers) as pool:
            for k, _ in enumerate(pool.imap_unordered(_work, jobs, chunksize=8), 1):
                if k % 1000 == 0:
                    print(split, k, "/", len(jobs), flush=True)
        info["splits"][split] = {"count": len(rows), "lr_shape": list(lr0.shape), "hr_shape": list(hr0.shape),
                                 "ids": [r["id"] for r in rows]}
        print(split, "done", len(rows), lr0.shape, hr0.shape, flush=True)
    Path(args.out, "cache_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
