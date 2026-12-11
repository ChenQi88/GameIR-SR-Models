"""PPT-derived per-image RGB RMSE and Alex LPIPS objective."""

import math
import os
from pathlib import Path


LOSS_NAME = 'rmse_lpips_75_25'
RMSE_WEIGHT = 0.75
LPIPS_WEIGHT = 0.25
RMSE_REFERENCE = 0.03
LPIPS_REFERENCE = 0.1
RMSE_EPS = 1e-8


def rmse_from_mse(mse):
    if not math.isfinite(mse) or mse < 0:
        raise ValueError('frame MSE must be finite and nonnegative')
    return math.sqrt(mse + RMSE_EPS)


def combined_loss(rmse, lpips):
    if not math.isfinite(rmse) or not math.isfinite(lpips) or min(rmse, lpips) < 0:
        raise ValueError('RMSE and LPIPS must be finite and nonnegative')
    return RMSE_WEIGHT * rmse / RMSE_REFERENCE + LPIPS_WEIGHT * lpips / LPIPS_REFERENCE


def objective_db(loss):
    if not math.isfinite(loss) or loss <= 0:
        raise ValueError('combined loss must be finite and strictly positive')
    return -20 * math.log10(loss)


def load_alex_lpips(config, device):
    from .metrics import _cached_lpips

    assets = config['metric_assets']
    if assets.get('lpips_enabled') is not True:
        raise ValueError('the fixed objective requires Alex LPIPS')
    if (assets.get('region'), assets.get('lpips_net'), assets.get('lpips_version')) != (
        'full_rgb_frame', 'alex', '0.1'
    ):
        raise ValueError('the fixed objective requires full-frame Alex LPIPS v0.1')
    actual_home = os.environ.get('TORCH_HOME')
    if not actual_home or Path(actual_home).resolve() != Path(assets['torch_home']).resolve():
        raise ValueError('TORCH_HOME must bind to the configured metric cache')
    metric = _cached_lpips()
    if (metric.backbone_sha256 != assets['lpips_backbone_sha256'] or
        metric.calibration_sha256 != assets['lpips_calibration_sha256']):
        raise ValueError('Alex LPIPS assets do not match the experiment pins')
    return metric.to(device).eval().requires_grad_(False)


def lpips_per_image(metric, prediction, target):
    return metric(2 * prediction - 1, 2 * target - 1).reshape(prediction.shape[0])


def reconstruction_loss(prediction, target, metric):
    """Mean of per-image objectives, with gradients through RGB and LPIPS."""
    rmse = ((prediction - target).square().flatten(1).mean(1) + RMSE_EPS).sqrt()
    perceptual = lpips_per_image(metric, prediction, target)
    return (RMSE_WEIGHT * rmse / RMSE_REFERENCE + LPIPS_WEIGHT * perceptual / LPIPS_REFERENCE).mean()
