"""Standalone R48 model: EDSR (w64, b22, rs0.25) + UNetInsert (w32, b2, after11) + GBuffer guidance.

Module hierarchy and parameter initialization order match the original Pod experiment
(`InputRepresentation(build_hybrid(r48_spec), 'rgb_depth_seg')`), so:
- Total trainable parameters == 1,930,595
- Original Pod `checkpoint.pt['model']` loads with `strict=True` without key remapping.
- With identical seed & PyTorch runtime, initial parameter bytes match `InputRepresentation(build_hybrid(r48_spec), 'rgb_depth_seg')`.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

DEPTH_FAR_METERS = 1000.0
SEG_CLASSES = 256
SEG_EMBEDDING = 8
GUIDE_HIDDEN = 32


class _GuidanceSlot:
    """Transient holder for auxiliary GBuffer planes during forward; excluded from state_dict."""
    value = None
    condition = None


class EDSRResidualBlock(nn.Module):
    def __init__(self, width: int, res_scale: float):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(x))) * self.res_scale


class EDSR(nn.Module):
    def __init__(self, width: int = 64, blocks: int = 22, res_scale: float = 0.25):
        super().__init__()
        self.register_buffer("rgb_mean", torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1))
        self.head = nn.Conv2d(3, width, 3, padding=1)
        self.blocks = nn.Sequential(*[EDSRResidualBlock(width, res_scale) for _ in range(blocks)])
        self.body_tail = nn.Conv2d(width, width, 3, padding=1)
        self.up = nn.Sequential(nn.Conv2d(width, 4 * width, 3, padding=1), nn.PixelShuffle(2))
        self.tail = nn.Conv2d(width, 3, 3, padding=1)


class UNetInsert(nn.Module):
    def __init__(self, outer_width: int = 64, inner_width: int = 32, blocks: int = 2):
        super().__init__()
        self.down = nn.Conv2d(outer_width, inner_width, 3, stride=2, padding=1)
        self.body = nn.Sequential(*[EDSRResidualBlock(inner_width, 1.0) for _ in range(blocks)])
        self.fuse = nn.Conv2d(outer_width + inner_width, outer_width, 3, padding=1)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        coarse = self.body(F.relu(self.down(features)))
        coarse = F.interpolate(coarse, size=features.shape[-2:], mode="bilinear", align_corners=False)
        return features + self.fuse(torch.cat((features, coarse), dim=1))


class EDSRWithInserts(nn.Module):
    def __init__(self, edsr: EDSR, inserts: list[dict], width: int = 64):
        super().__init__()
        self.edsr = edsr
        self.positions = [int(ins["after_block"]) for ins in inserts]
        self.inserts = nn.ModuleList([
            UNetInsert(width, int(ins["width"]), int(ins["blocks"])) for ins in inserts
        ])

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.shape[2] < 1 or rgb.shape[3] < 1:
            raise ValueError("expected nonempty NCHW RGB input")
        model = self.edsr
        features = model.head(rgb - model.rgb_mean)
        hidden = features
        slot = 0
        for index, block in enumerate(model.blocks, start=1):
            hidden = block(hidden)
            if slot < len(self.positions) and index == self.positions[slot]:
                hidden = self.inserts[slot](hidden)
                slot += 1
        features = model.body_tail(hidden) + features
        return model.tail(model.up(features)) + model.rgb_mean


class GBufferEncoder(nn.Module):
    """Depth (meters/1000) -> log depth; seg class ID -> 8-dim embedding; 3x3 ReLU + zero-init 1x1."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.modalities = ("depth", "seg")
        self.seg_embedding = nn.Embedding(SEG_CLASSES, SEG_EMBEDDING)
        self.hidden = nn.Conv2d(1 + SEG_EMBEDDING, GUIDE_HIDDEN, 3, padding=1)
        self.out = nn.Conv2d(GUIDE_HIDDEN, width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def condition(self, aux: torch.Tensor) -> torch.Tensor:
        meters = aux[:, 0:1].clamp(0.0, 1.0) * DEPTH_FAR_METERS
        depth_feat = torch.log1p(meters) / math.log1p(DEPTH_FAR_METERS)
        seg_ids = aux[:, 1].round().long().clamp(0, SEG_CLASSES - 1)
        seg_feat = self.seg_embedding(seg_ids).permute(0, 3, 1, 2)
        return torch.relu(self.hidden(torch.cat((depth_feat, seg_feat), dim=1)))

    def forward(self, aux: torch.Tensor) -> torch.Tensor:
        return self.out(self.condition(aux))


class GuidedStem(nn.Module):
    """Backbone RGB head conv plus a zero-initialized additive GBuffer feature residual."""

    def __init__(self, conv: nn.Conv2d, guide: GBufferEncoder, slot: _GuidanceSlot):
        super().__init__()
        self.conv = conv
        self.guide = guide
        self._slot = slot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        aux = self._slot.value
        if aux is None:
            raise RuntimeError("GuidedStem called outside R48Model.forward")
        features = self.conv(x)
        condition = self.guide.condition(aux)
        self._slot.condition = condition
        guidance = self.guide.out(condition)
        return features + guidance


class R48Model(nn.Module):
    """Complete R48 super-resolution network taking 5-channel [RGB, depth, seg] LR input."""

    def __init__(
        self,
        width: int = 64,
        blocks: int = 22,
        res_scale: float = 0.25,
        insert_after_block: int = 11,
        insert_width: int = 32,
        insert_blocks: int = 2,
    ):
        super().__init__()
        edsr = EDSR(width=width, blocks=blocks, res_scale=res_scale)
        inserts = [{"kind": "unet", "after_block": insert_after_block, "width": insert_width, "blocks": insert_blocks}]
        self.model = EDSRWithInserts(edsr, inserts, width=width)
        self.representation = "rgb_depth_seg"
        self.modalities = ("depth", "seg")
        self._slot = _GuidanceSlot()
        encoder = GBufferEncoder(width=width)
        self.model.edsr.head = GuidedStem(self.model.edsr.head, encoder, self._slot)

    def forward(self, x5: torch.Tensor) -> torch.Tensor:
        if x5.ndim != 4 or x5.shape[1] != 5:
            raise ValueError(f"R48Model expects 5-channel NCHW input [RGB, depth, seg], got {tuple(x5.shape)}")
        rgb, aux = x5[:, :3], x5[:, 3:]
        self._slot.value = aux
        try:
            return self.model(rgb)
        finally:
            self._slot.value = None
            self._slot.condition = None


def build_r48() -> R48Model:
    return R48Model(
        width=64,
        blocks=22,
        res_scale=0.25,
        insert_after_block=11,
        insert_width=32,
        insert_blocks=2,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(17)
    net = build_r48()
    n_params = count_parameters(net)
    print(f"R48Model trainable parameters: {n_params:,}")
    assert n_params == 1_930_595, f"Expected 1,930,595 parameters, got {n_params}"
    dummy = torch.zeros(1, 5, 32, 32)
    with torch.no_grad():
        out = net(dummy)
    print(f"Dummy forward: {tuple(dummy.shape)} -> {tuple(out.shape)}")
