"""Full 1500-frame GameIR validation + synchronized GPU latency evaluator for R48.

Matches the official evaluation protocol:
- FP32, eval mode, inference_mode, cudnn TF32 on, matmul TF32 off, cudnn benchmark off
- 5 warmup forwards on frame 0, then 3 synchronized forwards per frame (mean per frame)
- Prediction clamped to [0, 1], no border shave
- PSNR, local SSIM (11x11 Gaussian sigma=1.5), full-frame Alex LPIPS v0.1, RMSE = sqrt(mse + 1e-8)
- J = 0.75 * RMSE / 0.03 + 0.25 * LPIPS / 0.10, Q = -20 * log10(J)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch

from data import GameIRPairedDataset
from loss import combined_loss, load_alex_lpips, lpips_per_image, objective_db, rmse_from_mse
from metrics import local_ssim
from model import build_r48, count_parameters


def configure_torch() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate R48 checkpoint on GameIR 1500-frame validation split.")
    parser.add_argument("--manifest", required=True, help="Path to prepared-val1500-v1/dataset_manifest.json")
    parser.add_argument("--data-root", default=None, help="Root directory containing original/ frames (optional)")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint.pt")
    parser.add_argument("--output-dir", required=True, help="Directory to write metrics.json and validation_frames.jsonl")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup forwards on frame 0")
    parser.add_argument("--repeats", type=int, default=3, help="Synchronized timed forwards per frame")
    parser.add_argument("--allow-lpips-download", action="store_true", help="Download AlexNet weights if not cached")
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for R48 evaluation and latency measurement.")
    device = torch.device("cuda:0")
    configure_torch()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    model = build_r48().to(device).eval()
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(sd, strict=True)
    del state

    metric = load_alex_lpips(device, allow_download=args.allow_lpips_download)
    data = GameIRPairedDataset(args.manifest, "validation", data_root=args.data_root, auxiliary=("depth", "seg"))

    _, first_lr, _ = data.pair(0)
    first_lr = first_lr.unsqueeze(0).to(device)
    for _ in range(args.warmup):
        model(first_lr)
    torch.cuda.synchronize(device)

    rows = []
    with (output / "validation_frames.jsonl").open("w", encoding="utf-8") as stream:
        for idx in range(len(data)):
            ident, lr, hr = data.pair(idx)
            lr_gpu = lr.unsqueeze(0).to(device)
            hr_gpu = hr.unsqueeze(0).to(device)
            times = []
            for _ in range(args.repeats):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                pred = model(lr_gpu)
                torch.cuda.synchronize(device)
                times.append((time.perf_counter() - t0) * 1000.0)

            pred = pred.clamp(0.0, 1.0)
            mse = float(torch.nn.functional.mse_loss(pred, hr_gpu).item())
            psnr = 10.0 * math.log10(1.0 / mse) if mse > 0 else float("inf")
            rmse = rmse_from_mse(mse)
            ssim = local_ssim(pred, hr_gpu)
            lpips_val = float(lpips_per_image(metric, pred, hr_gpu).item())
            j_val = combined_loss(rmse, lpips_val)
            row = {
                "id": ident,
                "mse": mse,
                "rmse": rmse,
                "psnr": psnr,
                "ssim": ssim,
                "lpips": lpips_val,
                "combined_loss": j_val,
                "gpu_repeats_ms": times,
                "forward_mean_ms": sum(times) / len(times),
            }
            stream.write(json.dumps(row) + "\n")
            rows.append(row)
            if (idx + 1) % 100 == 0 or idx + 1 == len(data):
                print(f"[{idx + 1:4d}/{len(data)}] running PSNR={sum(r['psnr'] for r in rows)/len(rows):.4f}")

    frame_times = sorted(r["forward_mean_ms"] for r in rows)
    mean_rmse = math.fsum(r["rmse"] for r in rows) / len(rows)
    mean_lpips = math.fsum(r["lpips"] for r in rows) / len(rows)
    mean_j = math.fsum(r["combined_loss"] for r in rows) / len(rows)
    summary = {
        "gpu_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "parameters": count_parameters(model),
        "frames": len(rows),
        "psnr": math.fsum(r["psnr"] for r in rows) / len(rows),
        "ssim": math.fsum(r["ssim"] for r in rows) / len(rows),
        "lpips": mean_lpips,
        "rmse": mean_rmse,
        "combined_loss_J": mean_j,
        "objective_db_Q": objective_db(mean_j),
        "gpu_mean_ms": sum(frame_times) / len(frame_times),
        "gpu_p95_ms": frame_times[math.ceil(0.95 * len(frame_times)) - 1],
        "gpu_max_ms": frame_times[-1],
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
