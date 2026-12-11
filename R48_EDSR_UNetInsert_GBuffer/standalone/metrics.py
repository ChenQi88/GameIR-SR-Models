"""RGB local SSIM (11x11 Gaussian sigma=1.5 valid) matching the official evaluation protocol."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def local_ssim(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """RGB local SSIM: valid 11x11 Gaussian, sigma=1.5, population covariance, c1=0.01^2, c2=0.03^2."""
    if prediction.shape != target.shape or prediction.ndim != 4 or min(target.shape[-2:]) < 11:
        raise ValueError("local_ssim requires matching NCHW images at least 11x11")
    offsets = torch.arange(-5, 6, device=prediction.device, dtype=prediction.dtype)
    kernel = torch.exp(-offsets.square() / (2.0 * 1.5**2))
    kernel /= kernel.sum()
    channels = prediction.shape[1]

    def blur(value: torch.Tensor) -> torch.Tensor:
        horizontal = kernel.reshape(1, 1, 1, 11).expand(channels, 1, 1, 11)
        vertical = kernel.reshape(1, 1, 11, 1).expand(channels, 1, 11, 1)
        return F.conv2d(F.conv2d(value, horizontal, groups=channels), vertical, groups=channels)

    mean_x, mean_y = blur(prediction), blur(target)
    var_x = (blur(prediction.square()) - mean_x.square()).clamp_min(0)
    var_y = (blur(target.square()) - mean_y.square()).clamp_min(0)
    cov = blur(prediction * target) - mean_x * mean_y
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mean_x * mean_y + c1) * (2 * cov + c2)) / (
        (mean_x.square() + mean_y.square() + c1) * (var_x + var_y + c2)
    )
    return float(score.mean().clamp(-1, 1).item())
