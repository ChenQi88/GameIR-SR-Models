"""Pure inference benchmark, separate from PSNR/SSIM/LPIPS computation."""
import argparse
import csv
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from eval_game import ROOT, load_module
from gpu_metrics import Nvml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['net', 'lut'], required=True)
    ap.add_argument('--model_py', default=str(ROOT / 'Net_train/sr/model_2.py'))
    ap.add_argument('--weights')
    ap.add_argument('--lut_dir')
    ap.add_argument('--scale', type=int, default=2)
    ap.add_argument('--stacks', type=int, default=0)
    ap.add_argument('--cache', default=os.environ.get('GAME_CACHE', str(ROOT.parent / 'cache')))
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, default=32)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--min-seconds', type=float, default=10)
    args = ap.parse_args()
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    distributed = 'RANK' in os.environ
    if distributed:
        dist.init_process_group('nccl', timeout=timedelta(hours=3), device_id=device)
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    physical_gpu = int(os.environ['CUDA_VISIBLE_DEVICES'].split(',')[local_rank])
    nvml = Nvml([physical_gpu])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.mode == 'net':
        module = load_module('benchmark_net', args.model_py)
        model = module.TinyLUTRE(scale=args.scale, stacks=args.stacks, use_shift=True, msb_base=6, cnum=16)
        model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True), strict=True)
        model = model.to(device).eval()
        forward = lambda x: model(x, 'valid') + 128.0
    else:
        module = load_module('benchmark_lut', str(ROOT / 'LUT_test/sr/model_LUT.py'))
        model = module.LUT(args.lut_dir, args.stacks, args.scale, 1).to(device).eval()
        forward = lambda x: module.inference(model, x)
    lr = np.load(Path(args.cache, 'validation_lr.npy'), mmap_mode='r')
    indices = np.linspace(0, len(lr) - 1, min(args.frames, len(lr))).round().astype(int).tolist()
    local_indices = indices[rank::world]
    if not local_indices:
        raise ValueError('Benchmark needs at least one frame per rank')
    inputs = {}
    for index in local_indices:
        array = np.asarray(lr[index]).astype(np.float32) - 128
        inputs[index] = torch.from_numpy(array.transpose(2, 0, 1)[None].copy()).to(device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for i in range(args.warmup):
            forward(inputs[local_indices[i % len(local_indices)]])
        torch.cuda.synchronize(device)
        if distributed:
            dist.barrier()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = nvml.snapshot(physical_gpu)
        started = time.perf_counter()
        power = [(started, before['power_w'])]
        rows = []
        repeat = 0
        while repeat < args.repeats or time.perf_counter() - started < args.min_seconds:
            for index in local_indices:
                event_start, event_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                tic = time.perf_counter()
                event_start.record()
                result = forward(inputs[index])
                event_end.record()
                event_end.synchronize()
                elapsed = (time.perf_counter() - tic) * 1000
                rows.append({'frame': index, 'repeat': repeat, 'rank': rank, 'physical_gpu': physical_gpu,
                             'forward_wall_ms': elapsed, 'gpu_forward_cuda_ms': event_start.elapsed_time(event_end)})
                del result
                power.append((time.perf_counter(), nvml.snapshot(physical_gpu)['power_w']))
            repeat += 1
        torch.cuda.synchronize(device)
        after = nvml.snapshot(physical_gpu)
        stopped = time.perf_counter()
        power.append((stopped, after['power_w']))
    counter_supported = before['total_energy_j'] is not None and after['total_energy_j'] is not None
    integrated = sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in zip(power, power[1:]))
    energy = after['total_energy_j'] - before['total_energy_j'] if counter_supported else integrated
    if energy <= 0:
        raise RuntimeError('Invalid inference energy measurement')
    part = {'rank': rank, 'physical_gpu': physical_gpu, 'images': len(rows), 'actual_repeats': repeat, 'wall_seconds': stopped - started,
            'gpu_device_energy_j': energy, 'energy_source': 'nvml_total_energy_counter' if counter_supported else 'power_trapezoid_integral',
            'energy_counter_supported': counter_supported, 'gpu_device_mean_power_w': energy / (stopped - started),
            'power_sample_mean_w': sum(p for _, p in power) / len(power), 'power_peak_w': max(p for _, p in power),
            'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 1048576, 'rows': rows}
    (out / f'benchmark_rank{rank}.json').write_text(json.dumps(part, indent=2))
    if distributed:
        dist.barrier()
    if rank == 0:
        parts = [json.loads((out / f'benchmark_rank{r}.json').read_text()) for r in range(world)]
        all_rows = [row for part in parts for row in part['rows']]
        with (out / 'per_forward.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        latencies = sorted(row['gpu_forward_cuda_ms'] for row in all_rows)
        images = len(all_rows)
        energy = sum(part['gpu_device_energy_j'] for part in parts)
        summary = {'mode': args.mode, 'weights': args.weights, 'lut_dir': args.lut_dir,
                   'scale': args.scale, 'stacks': args.stacks,
                   'unique_validation_frames': len(indices), 'repeats': args.repeats, 'total_forward_images': images,
                   'minimum_window_seconds_per_gpu': args.min_seconds, 'sampled_frame_indices': indices,
                   'input_resolution_hwc': list(lr.shape[1:]),
                   'warmup_per_gpu': args.warmup, 'physical_gpus': [p['physical_gpu'] for p in parts],
                   'gpu_forward_cuda_mean_ms': sum(latencies) / images,
                   'gpu_forward_cuda_p50_ms': latencies[(images - 1) // 2],
                   'gpu_forward_cuda_p95_ms': latencies[math.ceil(images * .95) - 1],
                   'forward_wall_mean_ms': sum(row['forward_wall_ms'] for row in all_rows) / images,
                   'two_gpu_throughput_images_s': images / max(p['wall_seconds'] for p in parts),
                   'gpu_device_energy_j_per_image': energy / images, 'gpu_device_energy_j_total': energy,
                   'per_gpu': [{k: v for k, v in p.items() if k != 'rows'} for p in parts],
                   'protocol': 'Pure inference only; 32 evenly spaced validation frames, at least 3 repeats and 10 seconds per GPU by default; input tensors resident on GPU; excludes H2D/D2H and quality metrics; includes 4-rotation ensemble and RGB channels; energy is whole-device gross energy including idle baseline during the measured window.'}
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        print('BENCHMARK_SUMMARY', json.dumps(summary), flush=True)
    nvml.close()
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
