import math
import csv
import os
import sys

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, "../../")
from common.utils import PSNR, _rgb2ycbcr

best_rgb_psnr = -1.0


def rgb_psnr(sr_uint8_float, hr_uint8):
    """Full-frame RGB PSNR on [0,1] (RSI GameIR protocol, no border shave)."""
    mse = np.mean((sr_uint8_float.astype(np.float64) / 255.0 - hr_uint8.astype(np.float64) / 255.0) ** 2)
    return -10.0 * math.log10(max(mse, 1e-12))


def valid_steps_game(model_G, valid, opt, iter, rank, world_size, logger, writer, save_fn):
    global best_rgb_psnr
    model_G.eval()
    local = []
    with torch.no_grad():
        for index in valid.indices[rank::world_size]:
            val_L = np.asarray(valid.lr[index]).astype(np.float32) - 128.0
            val_L = torch.from_numpy(np.transpose(val_L, [2, 0, 1])[np.newaxis, ...].copy()).to(rank)
            output = model_G(val_L, 'valid') + 128.0
            output = torch.clamp(output, 0, 255).cpu().numpy()[0]
            output = np.transpose(output, [1, 2, 0])
            img_gt = np.asarray(valid.hr[index])
            out_u8 = output.round().astype(np.uint8)
            y = PSNR(_rgb2ycbcr(img_gt)[:, :, 0], _rgb2ycbcr(out_u8)[:, :, 0], opt.scale)
            local.append([rgb_psnr(output, img_gt), y])
    t = torch.tensor(local, dtype=torch.float64, device=rank).sum(0)
    n = torch.tensor([len(local)], dtype=torch.float64, device=rank)
    dist.all_reduce(t)
    dist.all_reduce(n)
    model_G.train()
    if rank == 0:
        rgb, y = (t / n).tolist()
        metrics_path = os.path.join(opt.expDir, 'validation_metrics.csv')
        new_metrics = not os.path.exists(metrics_path)
        with open(metrics_path, 'a', newline='') as handle:
            metrics = csv.writer(handle)
            if new_metrics:
                metrics.writerow(['iteration', 'monitor_frames', 'rgb_psnr_db', 'y_psnr_db', 'y_shave_pixels'])
            metrics.writerow([iter, int(n.item()), rgb, y, opt.scale])
        logger.info(f'Iter {iter} | GameIR val{int(n.item())} | RGB PSNR: {rgb:.4f} | Y PSNR(shave{opt.scale}): {y:.4f}')
        writer.scalar_summary('PSNR_valid/GameIR_rgb', rgb, iter)
        writer.scalar_summary('PSNR_valid/GameIR_y', y, iter)
        if rgb > best_rgb_psnr:
            best_rgb_psnr = rgb
            save_fn(model_G, opt, iter, True)
