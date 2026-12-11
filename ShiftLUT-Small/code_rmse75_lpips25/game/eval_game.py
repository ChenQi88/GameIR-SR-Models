"""Full 1500-frame GameIR validation for ShiftLUT (network or converted LUT).

Adds RMSE mean, J = 0.75*RMSE/0.03 + 0.25*LPIPS_full_alex/0.10, and Q = -20*log10(J)
while preserving the exact original ShiftLUT / RSI GameIR evaluation protocol.
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.utils import PSNR, _rgb2ycbcr


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    spec.loader.exec_module(module)
    return module


def gaussian_ssim(x, y):
    coords = torch.arange(11, dtype=torch.float64, device=x.device) - 5
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous()
    x, y = x.clamp(0, 1).double(), y.double()
    blur = lambda t: F.conv2d(t, kernel, groups=3)
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return float(ssim.mean())


def center_crop(t, size=256):
    h, w = t.shape[-2:]
    top, left = (h - size) // 2, (w - size) // 2
    return t[..., top:top + size, left:left + size]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["net", "lut"], required=True)
    ap.add_argument("--model_py", default=str(ROOT / "Net_train/sr/model_2.py"))
    ap.add_argument("--weights")
    ap.add_argument("--lut_dir")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--stacks", type=int, default=0)
    ap.add_argument("--msb_base", type=int, default=6)
    ap.add_argument("--cnum", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_ids", default="", help="comma separated frame indices whose SR png is saved")
    ap.add_argument("--cache", default=os.environ.get("GAME_CACHE", "/tmp/shiftlut_cache"))
    args = ap.parse_args()

    distributed = "RANK" in os.environ
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if distributed:
        from datetime import timedelta
        dist.init_process_group("nccl", timeout=timedelta(hours=3), device_id=device)
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.mode == "net":
        Model = load_module("shiftlut_net", args.model_py)
        model = Model.TinyLUTRE(scale=args.scale, stacks=args.stacks, use_shift=True, msb_base=args.msb_base, cnum=args.cnum)
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
        model = model.to(device).eval()
        forward = lambda x: model(x, 'valid') + 128.0
    else:
        L = load_module("shiftlut_lut", str(ROOT / "LUT_test/sr/model_LUT.py"))
        model = L.LUT(args.lut_dir, args.stacks, args.scale, 1).to(device)
        forward = lambda x: L.inference(model, x)

    lr_all = np.load(os.path.join(args.cache, "validation_lr.npy"), mmap_mode="r")
    hr_all = np.load(os.path.join(args.cache, "validation_hr.npy"), mmap_mode="r")
    ids = json.loads(Path(args.cache, "cache_info.json").read_text(encoding="utf-8"))["splits"]["validation"]["ids"]
    count = args.limit or len(ids)
    save_ids = {int(s) for s in args.save_ids.split(",") if s.strip()}

    import lpips
    lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.perf_counter()

    def to_input(index):
        x = np.asarray(lr_all[index]).astype(np.float32) - 128.0
        return torch.from_numpy(np.transpose(x, [2, 0, 1])[np.newaxis].copy()).to(device)

    with torch.inference_mode():
        for _ in range(5):
            forward(to_input(rank))
        torch.cuda.synchronize(device)
        for index in range(rank, count, world):
            x = to_input(index)
            hr_u8 = np.asarray(hr_all[index])
            hr = torch.from_numpy(np.transpose(hr_u8, [2, 0, 1])[np.newaxis].copy()).to(device).double() / 255.0
            torch.cuda.synchronize(device)
            tic = time.perf_counter()
            event_start, event_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            event_start.record()
            sr255 = forward(x)
            event_end.record()
            torch.cuda.synchronize(device)
            latency_ms = (time.perf_counter() - tic) * 1000
            cuda_ms = event_start.elapsed_time(event_end)
            sr = (torch.clamp(sr255, 0, 255) / 255.0).double()
            if sr.shape != hr.shape:
                raise ValueError(f"shape mismatch {tuple(sr.shape)} vs {tuple(hr.shape)} at {index}")
            mse = float(torch.mean((sr - hr) ** 2))
            rmse_val = math.sqrt(mse + 1e-8)
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            sr_u8 = (sr[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            y_psnr = float(PSNR(_rgb2ycbcr(hr_u8)[:, :, 0], _rgb2ycbcr(sr_u8)[:, :, 0], args.scale))
            ssim = gaussian_ssim(sr, hr)
            lp = float(lpips_net((2 * center_crop(sr) - 1).float(), (2 * center_crop(hr) - 1).float()).mean())
            lp_full = float(lpips_net((2 * sr - 1).float(), (2 * hr - 1).float()).mean())
            rows.append({
                "frame": index, "id": ids[index], "psnr_db": psnr, "y_psnr_db": y_psnr, "ssim": ssim,
                "rmse": rmse_val,
                "lpips": lp, "lpips_center256_alex": lp, "lpips_full_frame_alex": lp_full,
                "mse": mse, "latency_ms": latency_ms, "gpu_forward_cuda_ms": cuda_ms,
                "rank": rank, "physical_gpu": os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[rank]
            })
            if index in save_ids:
                from PIL import Image
                Image.fromarray(sr_u8).save(out / f"frame{index:04d}_sr.png")
            if rank == 0 and len(rows) % 50 == 0:
                print(
                    f"rank0 {len(rows)} frames, {time.perf_counter() - started:.0f}s, "
                    f"mean RGB {sum(r['psnr_db'] for r in rows) / len(rows):.4f}, "
                    f"LPIPS_full {sum(r['lpips_full_frame_alex'] for r in rows) / len(rows):.5f}",
                    flush=True,
                )

    (out / f"part_rank{rank}.json").write_text(json.dumps(rows), encoding="utf-8")
    if distributed:
        dist.barrier()
        rows = [row for r in range(world) for row in json.loads((out / f"part_rank{r}.json").read_text(encoding="utf-8"))]
    if rank == 0:
        rows.sort(key=lambda row: row["frame"])
        if len(rows) != count:
            raise RuntimeError(f"evaluated {len(rows)} of {count} frames")
        if [row['frame'] for row in rows] != list(range(count)) or len({row['id'] for row in rows}) != count:
            raise RuntimeError('Validation frame IDs are missing or duplicated')
        with (out / "per_frame.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        lat = sorted(r["latency_ms"] for r in rows)
        mean = lambda k: sum(r[k] for r in rows) / len(rows)
        rmse_mean = mean("rmse")
        lp_full_mean = mean("lpips_full_frame_alex")
        j_score = 0.75 * rmse_mean / 0.03 + 0.25 * lp_full_mean / 0.10
        q_db = -20.0 * math.log10(max(j_score, 1e-12))
        summary = {
            "mode": args.mode, "weights": args.weights, "lut_dir": args.lut_dir, "frames": len(rows),
            "psnr_db": mean("psnr_db"), "y_psnr_db": mean("y_psnr_db"), "ssim": mean("ssim"),
            "rmse_mean": rmse_mean,
            "lpips": mean("lpips"), "gpu_mean_ms": sum(lat) / len(lat),
            "lpips_center256_alex": mean("lpips_center256_alex"),
            "lpips_full_frame_alex": lp_full_mean,
            "J": j_score, "Q_db": q_db,
            "gpu_forward_cuda_mean_ms": mean("gpu_forward_cuda_ms"),
            "gpu_p95_ms": lat[math.ceil(0.95 * len(lat)) - 1], "gpu_max_ms": lat[-1],
            "gpu_name": torch.cuda.get_device_name(device),
            "protocol": "full-frame RGB clamp[0,1] PSNR mean (no shave); Y PSNR BT.601 uint8 shave=scale; "
                        "SSIM gaussian11 RGB; lpips=alex center256 (legacy); lpips_full_frame_alex=full RGB; "
                        "J=0.75*RMSE/0.03+0.25*LPIPS_full_alex/0.10; Q_db=-20*log10(J); GPU latency = synchronized single "
                        "whole-frame forward incl. 4-rotation ensemble, 3 colour channels batched",
            "elapsed_seconds": time.perf_counter() - started
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("SUMMARY", json.dumps(summary), flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
