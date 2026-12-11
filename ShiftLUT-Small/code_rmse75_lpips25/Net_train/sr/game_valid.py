import math
import csv
import os
import sys

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, "../../")
from common.utils import PSNR, _rgb2ycbcr
from loss_rmse_lpips import RMSE_EPS, compute_jq

best_q_db = -1e9


def rgb_psnr_and_rmse(sr_uint8_float, hr_uint8):
    """Full-frame RGB PSNR and RMSE on [0,1] (RSI GameIR protocol, no border shave)."""
    mse = float(np.mean((sr_uint8_float.astype(np.float64) / 255.0 - hr_uint8.astype(np.float64) / 255.0) ** 2))
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    rmse = math.sqrt(mse + RMSE_EPS)
    return psnr, rmse


def valid_steps_game(model_G, valid, opt, iter, rank, world_size, logger, writer, save_fn, lpips_net=None):
    global best_q_db
    model_G.eval()
    local = []
    with torch.no_grad():
        for index in valid.indices[rank::world_size]:
            val_L = np.asarray(valid.lr[index]).astype(np.float32) - 128.0
            val_L = torch.from_numpy(np.transpose(val_L, [2, 0, 1])[np.newaxis, ...].copy()).to(rank)
            out_t = torch.clamp(model_G(val_L, 'valid') + 128.0, 0, 255)
            output = np.transpose(out_t.cpu().numpy()[0], [1, 2, 0])
            img_gt = np.asarray(valid.hr[index])
            out_u8 = output.round().astype(np.uint8)
            y = PSNR(_rgb2ycbcr(img_gt)[:, :, 0], _rgb2ycbcr(out_u8)[:, :, 0], opt.scale)
            psnr_val, rmse_val = rgb_psnr_and_rmse(output, img_gt)
            if lpips_net is not None:
                sr01 = out_t / 255.0
                hr01 = torch.from_numpy(np.transpose(img_gt, [2, 0, 1])[np.newaxis, ...].copy()).to(rank).float() / 255.0
                lp_val = float(lpips_net(2.0 * sr01 - 1.0, 2.0 * hr01 - 1.0).mean().item())
            else:
                lp_val = 0.0
            local.append([psnr_val, y, rmse_val, lp_val])
    t = torch.tensor(local, dtype=torch.float64, device=rank).sum(0)
    n = torch.tensor([len(local)], dtype=torch.float64, device=rank)
    dist.all_reduce(t)
    dist.all_reduce(n)
    model_G.train()
    if rank == 0:
        rgb, y, rmse_m, lp_m = (t / n).tolist()
        j_val, q_val = compute_jq(rmse_m, lp_m)
        metrics_path = os.path.join(opt.expDir, 'validation_metrics.csv')
        new_metrics = not os.path.exists(metrics_path)
        with open(metrics_path, 'a', newline='') as handle:
            metrics = csv.writer(handle)
            if new_metrics:
                metrics.writerow(['iteration', 'monitor_frames', 'rgb_psnr_db', 'y_psnr_db', 'rmse', 'lpips_full_alex', 'j_score', 'q_db', 'y_shave_pixels'])
            metrics.writerow([iter, int(n.item()), rgb, y, rmse_m, lp_m, j_val, q_val, opt.scale])
        logger.info(
            f'Iter {iter} | GameIR val{int(n.item())} | RGB PSNR: {rgb:.4f} | Y PSNR(shave{opt.scale}): {y:.4f} | '
            f'RMSE: {rmse_m:.5f} | LPIPS_full: {lp_m:.5f} | J: {j_val:.5f} | Q: {q_val:.4f} dB'
        )
        writer.scalar_summary('PSNR_valid/GameIR_rgb', rgb, iter)
        writer.scalar_summary('PSNR_valid/GameIR_y', y, iter)
        writer.scalar_summary('LPIPS_valid/GameIR_full_alex', lp_m, iter)
        writer.scalar_summary('Q_valid/GameIR_q_db', q_val, iter)
        if q_val > best_q_db:
            best_q_db = q_val
            save_fn(model_G, opt, iter, True)
