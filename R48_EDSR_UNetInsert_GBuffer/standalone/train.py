"""Standalone scratch trainer for R48 (single-GPU or torchrun DDP).

Default behavior reproduces the official R48 recipe:
- Seed 17, FP32, cudnn TF32 on, matmul TF32 off, cudnn benchmark off
- Adam (lr=5e-4, betas=(0.9, 0.99), weight_decay=0), grad_clip=10
- Global batch 4, 256x256 LR crops (512x512 HR), no augmentation
- FixedTrainingProbeStopper (fixed-train-loss-plateau-v2)
- Optional --fixed-schedule: 39,000 steps at 5e-4 + 2,000 steps at 1.25e-4 (41,000 total)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from convergence import FixedTrainingProbeStopper
from data import DeterministicDrawDataset, GameIRPairedDataset
from loss import load_alex_lpips, reconstruction_loss
from model import build_r48, count_parameters


def configure_torch() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


def evaluate_probe(
    model: torch.nn.Module,
    samples: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    perceptual: torch.nn.Module,
) -> tuple[float, list[float]]:
    was_training = model.training
    model.eval()
    values = []
    try:
        with torch.no_grad():
            for lr, hr in samples:
                pred = model(lr.unsqueeze(0).to(device))
                val = reconstruction_loss(pred, hr.unsqueeze(0).to(device), perceptual)
                values.append(float(val.item()))
        return math.fsum(values) / len(values), values
    finally:
        model.train(was_training)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train R48 EDSR+UNetInsert+GBuffer from scratch.")
    parser.add_argument("--manifest", required=True, help="Path to prepared-val1500-v1/dataset_manifest.json")
    parser.add_argument("--data-root", default=None, help="Root directory containing original/ frames (optional)")
    parser.add_argument("--output-dir", required=True, help="Directory to save checkpoint.pt and logs")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config_r48.json")), help="Path to config_r48.json")
    parser.add_argument("--fixed-schedule", action="store_true", help="Run exact R48 schedule: 39000@5e-4 + 2000@1.25e-4")
    parser.add_argument("--max-updates", type=int, default=None, help="Override max_updates (e.g. 200 for smoke test)")
    parser.add_argument("--allow-lpips-download", action="store_true", help="Download AlexNet weights if not cached")
    parser.add_argument("--workers", type=int, default=None, help="Override DataLoader workers per rank")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    recipe = cfg["training"]
    conv_cfg = dict(recipe["convergence"])
    if args.max_updates is not None:
        conv_cfg["max_updates"] = args.max_updates
        conv_cfg["initial_updates"] = min(conv_cfg["initial_updates"], args.max_updates)
        conv_cfg["min_updates"] = min(conv_cfg["min_updates"], args.max_updates)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for R48 training (do not train on CPU).")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")

    configure_torch()
    seed = int(recipe["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    output = Path(args.output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)

    model = build_r48().to(device)
    n_params = count_parameters(model)
    assert n_params == 1_930_595, f"Unexpected parameter count: {n_params}"
    initial_sha = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()

    perceptual = load_alex_lpips(device, allow_download=args.allow_lpips_download)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(recipe["lr"]),
        betas=tuple(recipe["betas"]),
        weight_decay=float(recipe["weight_decay"]),
    )
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank])

    train_data = GameIRPairedDataset(args.manifest, "train", data_root=args.data_root, auxiliary=("depth", "seg"))
    probe_samples, probe_prov = train_data.fixed_training_probe(num_samples=8, seed=seed, patch=int(recipe["patch_size"]))
    if rank == 0:
        (output / "training_probe.json").write_text(json.dumps(probe_prov, indent=2), encoding="utf-8")

    global_batch = int(recipe["global_batch"])
    if global_batch % world != 0:
        raise ValueError(f"global_batch={global_batch} must be divisible by world_size={world}")
    local_batch = global_batch // world

    total_updates = 41000 if (args.fixed_schedule and args.max_updates is None) else int(conv_cfg["max_updates"])
    draws = DeterministicDrawDataset(
        train_data,
        total_draws=total_updates * global_batch,
        seed=seed,
        patch=int(recipe["patch_size"]),
        augment=bool(recipe["augment"]),
    )
    sampler = DistributedSampler(draws, num_replicas=world, rank=rank, shuffle=False) if world > 1 else None
    workers = int(recipe.get("loader_workers_per_rank", 2)) if args.workers is None else args.workers
    loader = DataLoader(
        draws,
        batch_size=local_batch,
        sampler=sampler,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )

    stopper = FixedTrainingProbeStopper(conv_cfg)
    start = time.monotonic()
    loss_stream = (output / "loss.jsonl").open("w", encoding="utf-8") if rank == 0 else None
    decision = {"action": "continue", "reason": "running"}
    final_step = 0

    try:
        model.train()
        for step, (lr_img, hr_img) in enumerate(loader, start=1):
            if args.fixed_schedule and step == 39001:
                for g in optimizer.param_groups:
                    g["lr"] = float(recipe["lr"]) * 0.25

            optimizer.zero_grad(set_to_none=True)
            pred = model(lr_img.to(device, non_blocking=True))
            loss = reconstruction_loss(pred, hr_img.to(device, non_blocking=True), perceptual)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe["grad_clip"]))
            if not bool(torch.isfinite(grad_norm)):
                loss = loss * float("nan")

            finite = torch.tensor(float(torch.isfinite(loss)), device=device)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if finite.item() == 1.0:
                optimizer.step()

            mean_loss = loss.detach().clone()
            if world > 1:
                dist.all_reduce(mean_loss)
                mean_loss /= world
            loss_val = float(mean_loss.item())
            current_lr = optimizer.param_groups[0]["lr"]
            elapsed = time.monotonic() - start

            probe_mean = None
            if step % stopper.interval == 0:
                if rank == 0:
                    unwrapped = model.module if world > 1 else model
                    probe_mean, _ = evaluate_probe(unwrapped, probe_samples, device, perceptual)
                if world > 1:
                    t = torch.tensor(0.0 if probe_mean is None else probe_mean, device=device, dtype=torch.float64)
                    dist.broadcast(t, src=0)
                    probe_mean = float(t.item())

            if args.fixed_schedule:
                decision = {"action": "stop" if step >= total_updates else "continue", "reason": "fixed_schedule"}
            else:
                decision = stopper.update(
                    step, loss_val, current_lr, elapsed_seconds=elapsed,
                    probe_loss=probe_mean, stage=f"rmse_lpips_75_25_crop{recipe['patch_size']}",
                )
                if decision["action"] == "reduce_lr":
                    for g in optimizer.param_groups:
                        g["lr"] = decision["suggested_lr"]

            final_step = step
            if rank == 0 and (step % 200 == 0 or decision["action"] in ("reduce_lr", "stop")):
                rec = {
                    "update": step,
                    "draws": step * global_batch,
                    "loss": loss_val if math.isfinite(loss_val) else None,
                    "lr": current_lr,
                    "probe_loss": probe_mean,
                    "elapsed_seconds": round(elapsed, 2),
                    "decision": decision,
                }
                loss_stream.write(json.dumps(rec) + "\n")
                loss_stream.flush()
                print(f"[step {step:5d}] loss={loss_val:.4f} probe={probe_mean} lr={current_lr:.2e} action={decision['action']}")

            if rank == 0 and (step % 500 == 0 or decision["action"] == "stop"):
                unwrapped = model.module if world > 1 else model
                tmp = output / "checkpoint.tmp.pt"
                torch.save({
                    "model": unwrapped.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "stopper": stopper.state_dict(),
                    "update": step,
                    "draws": step * global_batch,
                }, tmp)
                os.replace(tmp, output / "checkpoint.pt")

            if decision["action"] == "stop":
                break

        if rank == 0:
            summary = {
                "candidate_id": cfg["candidate_id"],
                "parameters": n_params,
                "initial_parameter_sha256": initial_sha,
                "updates": final_step,
                "draws": final_step * global_batch,
                "world_size": world,
                "fixed_schedule": args.fixed_schedule,
                "elapsed_seconds": time.monotonic() - start,
                "final_decision": decision,
            }
            (output / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print("Training finished:", json.dumps(summary, indent=2))
    finally:
        if loss_stream is not None:
            loss_stream.close()
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
