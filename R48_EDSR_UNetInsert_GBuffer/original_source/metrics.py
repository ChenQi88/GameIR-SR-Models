import math
from pathlib import Path
import hashlib
import torch
from torch.nn import functional as F

def local_ssim(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """RGB local SSIM: valid 11x11 Gaussian, sigma=1.5, population covariance.

    Every local window and RGB channel has equal weight.  This is deliberately
    versioned separately from the legacy global-image SSIM above.  There is no
    border padding or resolution-dependent downsampling.  Images must be >=11px.
    """
    if prediction.shape != target.shape or prediction.ndim != 4 or min(target.shape[-2:]) < 11:
        raise ValueError("local SSIM requires matching NCHW images at least 11x11")
    offsets = torch.arange(-5, 6, device=prediction.device, dtype=prediction.dtype)
    kernel = torch.exp(-offsets.square() / (2 * 1.5**2))
    kernel /= kernel.sum()
    channels = prediction.shape[1]

    def blur(value: torch.Tensor) -> torch.Tensor:
        horizontal = kernel.reshape(1, 1, 1, 11).expand(channels, 1, 1, 11)
        vertical = kernel.reshape(1, 1, 11, 1).expand(channels, 1, 11, 1)
        return F.conv2d(F.conv2d(value, horizontal, groups=channels), vertical, groups=channels)

    mean_x, mean_y = blur(prediction), blur(target)
    variance_x = (blur(prediction.square()) - mean_x.square()).clamp_min(0)
    variance_y = (blur(target.square()) - mean_y.square()).clamp_min(0)
    covariance = blur(prediction * target) - mean_x * mean_y
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / (
        (mean_x.square() + mean_y.square() + c1) * (variance_x + variance_y + c2)
    )
    return float(score.mean().clamp(-1, 1).item())

def center_crop_for_lpips(
    prediction: torch.Tensor, target: torch.Tensor, crop_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if crop_size < 1:
        raise ValueError("lpips crop size must be positive")
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("LPIPS expects matching NCHW prediction and target")
    height, width = target.shape[-2:]
    source_size = min(crop_size, height, width)
    top = (height - source_size) // 2
    left = (width - source_size) // 2
    prediction = prediction[
        :, :, top : top + source_size, left : left + source_size
    ]
    target = target[:, :, top : top + source_size, left : left + source_size]
    if source_size < crop_size:
        prediction = F.interpolate(
            prediction,
            size=(crop_size, crop_size),
            mode="bicubic",
            align_corners=False,
        )
        target = F.interpolate(
            target,
            size=(crop_size, crop_size),
            mode="bicubic",
            align_corners=False,
        )
    return prediction.clamp(0, 1), target.clamp(0, 1)

def _cached_lpips():
    """Never call a pretrained torchvision constructor or download function."""
    import lpips
    backbone = Path(torch.hub.get_dir()) / 'checkpoints/alexnet-owt-7be5be79.pth'
    if not backbone.is_file() or backbone.stat().st_size != 244408911:
        raise FileNotFoundError(
            'verified local official AlexNet cache required at ' + str(backbone)
            + '; prepare the official metric asset separately (TORCH_HOME controls the cache root). No weights are bundled.'
        )
    digest = hashlib.sha256()
    with backbone.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(chunk)
    if not digest.hexdigest().startswith('7be5be79'):
        raise ValueError('local AlexNet checksum mismatch')
    calibration = Path(lpips.__file__).parent / 'weights/v0.1/alex.pth'
    if not calibration.is_file():
        raise FileNotFoundError('local official LPIPS calibration required')
    calibration_sha256 = hashlib.sha256(calibration.read_bytes()).hexdigest()
    if calibration_sha256 != LPIPS_ALEX_CALIBRATION_SHA256:
        raise ValueError('local LPIPS AlexNet calibration checksum mismatch')
    # pnet_rand=True constructs the architecture without requesting weights.
    with torch.random.fork_rng(devices=[]):
        metric = lpips.LPIPS(net='alex',pnet_rand=True,model_path=str(calibration),verbose=False)
    state = torch.load(backbone,map_location='cpu',weights_only=True)
    # lpips preserves torchvision feature indices within each named slice.
    for part in (metric.net.slice1,metric.net.slice2,metric.net.slice3,metric.net.slice4,metric.net.slice5):
        part.load_state_dict({key:state['features.'+key] for key in part.state_dict()},strict=True)
    metric.backbone_sha256 = digest.hexdigest()
    metric.calibration_sha256 = calibration_sha256
    return metric

LPIPS_ALEX_CALIBRATION_SHA256 = 'df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0'
