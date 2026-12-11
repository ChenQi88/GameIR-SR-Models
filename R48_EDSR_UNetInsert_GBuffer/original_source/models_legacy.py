"""Scratch-only x2 EDSR and SwinIR family implementations.

EDSR topology follows Sanghyun Son's EDSR-PyTorch (MIT, 2018).
SwinIR topology follows Ze Liu / Jingyun Liang's network_swinir.py
(Copyright 2021 SwinIR Authors, Apache-2.0). This file is a compact
reimplementation, not the upstream file or pretrained checkpoint. See
THIRD_PARTY_MODELS.md for sources, license text and deliberate differences.
"""
from __future__ import annotations

import copy
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def architecture_contract(spec: Mapping) -> dict:
    """Validate the fixed family and return its explicit topology + size.

    Optimizer, convergence and data settings belong to the candidate recipe,
    not this constructor. Unknown architecture keys are rejected.
    """
    spec = copy.deepcopy(dict(spec))
    family = str(spec.get("family", "")).lower()
    if spec.get("scale", 2) != 2:
        raise ValueError("this project currently supports x2 only")
    if family == "edsr":
        allowed = {"family", "scale", "width", "blocks", "res_scale"}
        if set(spec) - allowed:
            raise ValueError(f"unsupported EDSR keys: {sorted(set(spec) - allowed)}")
        width = _positive_int(spec.get("width", 64), "width")
        blocks = _positive_int(spec.get("blocks", 16), "blocks")
        res_scale = float(spec.get("res_scale", 0.1))
        if not 0 < res_scale <= 1:
            raise ValueError("res_scale must be finite and in (0, 1]")
        return {"family": family, "scale": 2, "width": width,
                "blocks": blocks, "res_scale": res_scale,
                "fixed_topology": "RGB-mean/3x3-stem/Conv-ReLU-Conv-residuals/long-feature-skip/PixelShuffle2/3x3-RGB+mean",
                "batch_normalization": False, "pretrained": False}
    if family == "swinir":
        allowed = {"family", "scale", "embed_dim", "depths", "num_heads",
                   "window_size", "mlp_ratio"}
        if set(spec) - allowed:
            raise ValueError(f"unsupported SwinIR keys: {sorted(set(spec) - allowed)}")
        width = _positive_int(spec.get("embed_dim", 60), "embed_dim")
        depths = spec.get("depths", [6, 6, 6, 6])
        if not isinstance(depths, (list, tuple)) or not depths:
            raise ValueError("depths must be a nonempty sequence")
        depths = [_positive_int(d, "depth") for d in depths]
        heads = spec.get("num_heads", 6)
        if isinstance(heads, (list, tuple)):
            if len(heads) != len(depths) or any(h != 6 for h in heads):
                raise ValueError("all RSTBs must use six heads")
        elif heads != 6:
            raise ValueError("the fixed SwinIR family uses six heads")
        if width % 6:
            raise ValueError("embed_dim must be divisible by six heads")
        if spec.get("window_size", 8) != 8:
            raise ValueError("the fixed SwinIR family uses window_size=8")
        if float(spec.get("mlp_ratio", 2)) != 2:
            raise ValueError("the fixed SwinIR family uses mlp_ratio=2")
        return {"family": family, "scale": 2, "embed_dim": width,
                "depths": depths, "num_heads": 6, "window_size": 8,
                "mlp_ratio": 2, "resi_connection": "1conv",
                "patch_norm": True, "upscaler": "pixelshuffle",
                "upsample_feature_channels": 64,
                "fixed_topology": "RGB-mean/3x3-stem/RSTBs[alternating-W-MSA-SW-MSA+MLP]/long-feature-skip/Conv64-PixelShuffle2-ConvRGB+mean",
                "drop_path_rate": 0.0, "pretrained": False}
    raise ValueError("family must be edsr or swinir; S5/family replacement is disabled")


class EDSRResidualBlock(nn.Module):
    def __init__(self, width, res_scale):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x))) * self.res_scale


class EDSR(nn.Module):
    def __init__(self, contract):
        super().__init__()
        width = contract["width"]
        self.contract = contract
        self.register_buffer("rgb_mean", torch.tensor([.4488, .4371, .4040]).view(1, 3, 1, 1))
        self.head = nn.Conv2d(3, width, 3, padding=1)
        self.blocks = nn.Sequential(*[EDSRResidualBlock(width, contract["res_scale"])
                                      for _ in range(contract["blocks"])])
        self.body_tail = nn.Conv2d(width, width, 3, padding=1)
        self.up = nn.Sequential(nn.Conv2d(width, 4 * width, 3, padding=1), nn.PixelShuffle(2))
        self.tail = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, x):
        _check_rgb(x)
        features = self.head(x - self.rgb_mean)
        features = self.body_tail(self.blocks(features)) + features
        return self.tail(self.up(features)) + self.rgb_mean


def _check_rgb(x):
    if x.ndim != 4 or x.shape[1] != 3 or x.shape[2] < 1 or x.shape[3] < 1:
        raise ValueError("expected nonempty NCHW RGB input")


def window_partition(x, size):
    b, h, w, c = x.shape
    return x.reshape(b, h // size, size, w // size, size, c).permute(
        0, 1, 3, 2, 4, 5).contiguous().reshape(-1, size * size, c)


def window_reverse(x, size, h, w):
    b = x.shape[0] // ((h // size) * (w // size))
    return x.reshape(b, h // size, w // size, size, size, -1).permute(
        0, 1, 3, 2, 4, 5).contiguous().reshape(b, h, w, -1)


class WindowAttention(nn.Module):
    def __init__(self, width, window=8, heads=6):
        super().__init__()
        self.heads, self.window = heads, window
        self.scale = (width // heads) ** -.5
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        coordinates = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij"))
        coordinates = coordinates.flatten(1)
        relative = (coordinates[:, :, None] - coordinates[:, None, :]).permute(1, 2, 0).contiguous()
        relative[:, :, 0] += window - 1
        relative[:, :, 1] += window - 1
        relative[:, :, 0] *= 2 * window - 1
        self.register_buffer("relative_position_index", relative.sum(-1))
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self, x, mask=None):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attention = (q * self.scale) @ k.transpose(-2, -1)
        relative = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        relative = relative.reshape(n, n, self.heads).permute(2, 0, 1)
        attention = attention + relative.unsqueeze(0)
        if mask is not None:
            nw = mask.shape[0]
            attention = attention.reshape(b // nw, nw, self.heads, n, n)
            attention = attention + mask[None, :, None, :, :]
            attention = attention.reshape(b, self.heads, n, n)
        output = (attention.softmax(-1) @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(output)


class SwinBlock(nn.Module):
    def __init__(self, width, shift=0, window=8):
        super().__init__()
        self.shift, self.window = shift, window
        self.norm1 = nn.LayerNorm(width)
        self.attn = WindowAttention(width, window, 6)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def _mask(self, h, w, device, dtype):
        # Includes mask construction in every shifted full forward, as in
        # upstream's dynamic-size path; no untimed external feature caching.
        labels = torch.zeros((1, h, w, 1), device=device, dtype=dtype)
        slices = (slice(0, -self.window), slice(-self.window, -self.shift), slice(-self.shift, None))
        label = 0
        for hs in slices:
            for ws in slices:
                labels[:, hs, ws, :] = label
                label += 1
        windows = window_partition(labels, self.window).squeeze(-1)
        difference = windows[:, :, None] - windows[:, None, :]
        return difference.masked_fill(difference != 0, -100.0).masked_fill(difference == 0, 0.0)

    def forward(self, tokens, h, w):
        b, _, c = tokens.shape
        normalized = self.norm1(tokens).reshape(b, h, w, c)
        shifted = torch.roll(normalized, (-self.shift, -self.shift), (1, 2)) if self.shift else normalized
        mask = self._mask(h, w, tokens.device, tokens.dtype) if self.shift else None
        attended = self.attn(window_partition(shifted, self.window), mask)
        spatial = window_reverse(attended, self.window, h, w)
        if self.shift:
            spatial = torch.roll(spatial, (self.shift, self.shift), (1, 2))
        tokens = tokens + spatial.reshape(b, h * w, c)
        return tokens + self.mlp(self.norm2(tokens))


class RSTB(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.blocks = nn.ModuleList([SwinBlock(width, shift=0 if i % 2 == 0 else 4)
                                     for i in range(depth)])
        self.conv = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, tokens, h, w):
        residual = tokens
        for block in self.blocks:
            tokens = block(tokens, h, w)
        spatial = tokens.transpose(1, 2).reshape(tokens.shape[0], -1, h, w)
        return self.conv(spatial).flatten(2).transpose(1, 2) + residual


class SwinIR(nn.Module):
    def __init__(self, contract):
        super().__init__()
        self.contract = contract
        width = contract["embed_dim"]
        self.register_buffer("rgb_mean", torch.tensor([.4488, .4371, .4040]).view(1, 3, 1, 1))
        self.conv_first = nn.Conv2d(3, width, 3, padding=1)
        self.patch_norm = nn.LayerNorm(width)
        self.layers = nn.ModuleList([RSTB(width, depth) for depth in contract["depths"]])
        self.norm = nn.LayerNorm(width)
        self.conv_after_body = nn.Conv2d(width, width, 3, padding=1)
        self.conv_before_upsample = nn.Sequential(nn.Conv2d(width, 64, 3, padding=1), nn.LeakyReLU(.01))
        self.upsample = nn.Sequential(nn.Conv2d(64, 256, 3, padding=1), nn.PixelShuffle(2))
        self.conv_last = nn.Conv2d(64, 3, 3, padding=1)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        _check_rgb(x)
        original_h, original_w = x.shape[-2:]
        pad_h, pad_w = (-original_h) % 8, (-original_w) % 8
        if pad_h or pad_w:
            # Upstream uses reflection padding. Replicate is only a documented
            # fallback for tiny diagnostics whose extent is <= padding size.
            mode = "reflect" if original_h > pad_h and original_w > pad_w else "replicate"
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        x = x - self.rgb_mean
        features = self.conv_first(x)
        h, w = features.shape[-2:]
        tokens = self.patch_norm(features.flatten(2).transpose(1, 2))
        for layer in self.layers:
            tokens = layer(tokens, h, w)
        deep = self.norm(tokens).transpose(1, 2).reshape(features.shape)
        features = features + self.conv_after_body(deep)
        output = self.conv_last(self.upsample(self.conv_before_upsample(features))) + self.rgb_mean
        return output[:, :, :original_h * 2, :original_w * 2]


def build_model(spec: Mapping) -> nn.Module:
    """Always construct a newly initialized model; never load a checkpoint."""
    contract = architecture_contract(spec)
    return EDSR(contract) if contract["family"] == "edsr" else SwinIR(contract)


def count_parameters(model: nn.Module) -> int:
    """Count learned parameters, excluding nonlearned mean/index buffers."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
