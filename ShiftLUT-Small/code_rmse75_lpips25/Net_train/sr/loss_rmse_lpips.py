"""Normalized percent loss matching V3 report Slide 21/13 and LossRSI r48rsi/losses.py.

L = mean_i( 0.75 * rmse_i / 0.03 + 0.25 * lpips_alex_i / 0.10 )
Q = -20 * log10(J), where J = 0.75 * rmse_mean / 0.03 + 0.25 * lpips_mean / 0.10.
"""
import math
import torch
import lpips

RMSE_EPS = 1e-8


def per_image_rmse(sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(((sr - hr) ** 2).flatten(1).mean(1) + RMSE_EPS)


def compute_jq(rmse_mean: float, lpips_mean: float) -> tuple[float, float]:
    j = 0.75 * rmse_mean / 0.03 + 0.25 * lpips_mean / 0.10
    q = -20.0 * math.log10(max(j, 1e-12))
    return float(j), float(q)


class RmseLpipsLoss(torch.nn.Module):
    def __init__(
        self,
        device,
        w_rmse: float = 0.75,
        w_lpips: float = 0.25,
        ref_rmse: float = 0.03,
        ref_lpips: float = 0.10,
    ):
        super().__init__()
        self.w_rmse = float(w_rmse)
        self.w_lpips = float(w_lpips)
        self.ref_rmse = float(ref_rmse)
        self.ref_lpips = float(ref_lpips)
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        for p in self.lpips.parameters():
            p.requires_grad_(False)

    def forward(self, sr: torch.Tensor, hr: torch.Tensor):
        rmse_v = per_image_rmse(sr, hr)
        lp_v = self.lpips(2.0 * sr - 1.0, 2.0 * hr - 1.0).view(-1)
        total = (self.w_rmse * rmse_v / self.ref_rmse + self.w_lpips * lp_v / self.ref_lpips).mean()
        return total, rmse_v.mean().detach(), lp_v.mean().detach()
