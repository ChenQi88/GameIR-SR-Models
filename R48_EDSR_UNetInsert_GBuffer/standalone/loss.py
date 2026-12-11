"""Per-image RGB RMSE + Alex LPIPS v0.1 composite objective (rmse_lpips_75_25)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import torch

LOSS_NAME = "rmse_lpips_75_25"
RMSE_WEIGHT = 0.75
LPIPS_WEIGHT = 0.25
RMSE_REFERENCE = 0.03
LPIPS_REFERENCE = 0.10
RMSE_EPS = 1e-8
LPIPS_ALEX_CALIBRATION_SHA256 = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"


def rmse_from_mse(mse: float) -> float:
    return math.sqrt(mse + RMSE_EPS)


def combined_loss(rmse: float, lpips_val: float) -> float:
    return RMSE_WEIGHT * rmse / RMSE_REFERENCE + LPIPS_WEIGHT * lpips_val / LPIPS_REFERENCE


def objective_db(j_loss: float) -> float:
    return -20.0 * math.log10(j_loss)


def load_alex_lpips(device: torch.device, allow_download: bool = False) -> torch.nn.Module:
    """Load official lpips AlexNet v0.1 (frozen, eval mode, gradients still flow to prediction).

    By default verifies local cache at $TORCH_HOME/hub/checkpoints/alexnet-owt-7be5be79.pth.
    Pass allow_download=True if running on a fresh local machine without cached weights.
    """
    import lpips

    calibration = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    if not calibration.is_file():
        raise FileNotFoundError(f"LPIPS calibration not found: {calibration}")
    cal_sha = hashlib.sha256(calibration.read_bytes()).hexdigest()
    if cal_sha != LPIPS_ALEX_CALIBRATION_SHA256:
        raise ValueError(f"LPIPS calibration SHA mismatch: {cal_sha}")

    backbone = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
    if backbone.is_file():
        with torch.random.fork_rng(devices=[]):
            metric = lpips.LPIPS(net="alex", pnet_rand=True, model_path=str(calibration), verbose=False)
        state = torch.load(backbone, map_location="cpu", weights_only=True)
        for part in (metric.net.slice1, metric.net.slice2, metric.net.slice3, metric.net.slice4, metric.net.slice5):
            part.load_state_dict({k: state["features." + k] for k in part.state_dict()}, strict=True)
    elif allow_download:
        with torch.random.fork_rng(devices=[]):
            metric = lpips.LPIPS(net="alex", version="0.1", verbose=False)
    else:
        raise FileNotFoundError(
            f"Local AlexNet cache missing at {backbone}. "
            "Set TORCH_HOME to the directory containing hub/checkpoints/alexnet-owt-7be5be79.pth "
            "or pass --allow-lpips-download."
        )
    return metric.to(device).eval().requires_grad_(False)


def lpips_per_image(metric: torch.nn.Module, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return metric(2.0 * prediction - 1.0, 2.0 * target - 1.0).reshape(prediction.shape[0])


def reconstruction_loss(prediction: torch.Tensor, target: torch.Tensor, metric: torch.nn.Module) -> torch.Tensor:
    """Mean of per-image J_i = 0.75 * RMSE_i / 0.03 + 0.25 * LPIPS_i / 0.10 (unclamped prediction)."""
    rmse = ((prediction - target).square().flatten(1).mean(1) + RMSE_EPS).sqrt()
    perceptual = lpips_per_image(metric, prediction, target)
    return (RMSE_WEIGHT * rmse / RMSE_REFERENCE + LPIPS_WEIGHT * perceptual / LPIPS_REFERENCE).mean()
