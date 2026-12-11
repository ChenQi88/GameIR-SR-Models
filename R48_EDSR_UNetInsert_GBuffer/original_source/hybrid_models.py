"""Finite model registry and a single optional cross-family residual branch.

The pyramid with coarse_kernel=5 preserves the layers and forward of
CNN r0047-s2-min12000-pyramid-w128-package/model.py (SHA-256
8693d128c1b27a5772dda83d4df7b4c1c36fb2c061a6e2205f604b0c6260cb36).
Only the width and coarse kernel are configurable. All learned state is new.
"""


_COMMON_FIELDS = {"family", "architecture_class", "scale", "width"}
_BACKBONES = {
    "pyramid_cnn": ("cnn", {"coarse_kernel"}),
    "unet": ("unet", {"levels", "blocks_per_level", "skip_merge"}),
    "edsr": ("cnn", {"blocks", "res_scale"}),
    "swinir": ("transformer", {"depths", "num_heads", "mlp_ratio", "window_size"}),
    "generic_transformer": (
        "transformer", {"blocks", "heads", "mlp_ratio", "window_size", "topology"}
    ),
    "rcan": ("cnn", {"groups", "blocks_per_group", "reduction", "res_scale"}),
    "nafnet": ("cnn", {"blocks", "ffn_ratio"}),
}
_FAMILIES = ("cnn", "unet", "transformer")
_SIZE_FIELDS = {
    "pyramid_cnn": {"width"},
    "unet": {"width", "levels", "blocks_per_level"},
    "edsr": {"width", "blocks"},
    "swinir": {"width", "depths"},
    "generic_transformer": {"width", "blocks"},
    "rcan": {"width", "groups", "blocks_per_group"},
    "nafnet": {"width", "blocks"},
}


def _integer(value, minimum, maximum, label):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be an integer from {minimum} to {maximum}")


def _integer_option(value, options, label):
    if type(value) is not int or value not in options:
        raise ValueError(f"{label} must be one of {options}")


_INSERT_FIELDS = {
    "unet": {"kind", "after_block", "width", "blocks"},
    "window_attention": {"kind", "after_block", "depth", "heads", "window", "mlp_ratio"},
}


def _validate_inserts(inserts, backbone):
    """Residual U-Net or window-attention modules placed between EDSR residual blocks."""
    if type(inserts) is not list or len(inserts) > 4:
        raise ValueError("inserts must be a list of at most four modules")
    if not inserts:
        return
    if type(backbone) is not dict or backbone.get("family") != "edsr":
        raise ValueError("inserts are placed between EDSR residual blocks")
    previous = 0
    for insert in inserts:
        kind = insert.get("kind") if type(insert) is dict else None
        if kind not in _INSERT_FIELDS or set(insert) != _INSERT_FIELDS[kind]:
            raise ValueError("insert must be a registered unet or window_attention module")
        _integer(insert["after_block"], 1, backbone["blocks"], "insert position")
        if insert["after_block"] <= previous:
            raise ValueError("insert positions must be strictly increasing")
        previous = insert["after_block"]
        if kind == "unet":
            _integer(insert["width"], 8, 256, "insert U-Net width")
            _integer(insert["blocks"], 1, 8, "insert U-Net blocks")
        else:
            _integer(insert["depth"], 1, 4, "insert attention depth")
            _integer(insert["heads"], 1, 16, "insert attention heads")
            _integer_option(insert["window"], (4, 8), "insert attention window")
            _integer(insert["mlp_ratio"], 1, 4, "insert attention MLP ratio")
            if backbone["width"] % insert["heads"]:
                raise ValueError("insert attention heads must divide the EDSR width")


def validate_model(spec):
    """Validate the declarative model specification before importing PyTorch."""
    if type(spec) is not dict or set(spec) - {"inserts"} != {"backbone", "branches"}:
        raise ValueError("model must contain backbone, branches and optionally inserts")
    backbone, branches = spec["backbone"], spec["branches"]
    if type(backbone) is not dict:
        raise ValueError("backbone must be an object")
    family = backbone.get("family")
    if type(family) is not str or family not in _BACKBONES:
        raise ValueError("unregistered backbone")
    architecture_class, fields = _BACKBONES[family]
    if set(backbone) != _COMMON_FIELDS | fields or backbone["architecture_class"] != architecture_class:
        raise ValueError("backbone fields must match its registered family")
    _integer_option(backbone["scale"], (2,), "scale")
    width = backbone["width"]
    if family == "pyramid_cnn":
        _integer(width, 8, 320, "pyramid width")
        _integer_option(backbone["coarse_kernel"], (3, 5, 7), "coarse kernel")
    elif family == "edsr":
        _integer(width, 4, 256, "EDSR width")
        _integer(backbone["blocks"], 1, 48, "EDSR blocks")
        scale = backbone["res_scale"]
        if type(scale) not in (int, float) or not 0 < scale <= 1:
            raise ValueError("EDSR residual scale must be in (0,1]")
    elif family == "rcan":
        _integer(width, 8, 256, "RCAN width")
        _integer(backbone["groups"], 1, 10, "RCAN residual groups")
        _integer(backbone["blocks_per_group"], 1, 20, "RCAN blocks per group")
        _integer_option(backbone["reduction"], (4, 8, 16), "RCAN channel-attention reduction")
        if width % backbone["reduction"]:
            raise ValueError("RCAN width must be divisible by the channel-attention reduction")
        scale = backbone["res_scale"]
        if type(scale) not in (int, float) or not 0 < scale <= 1:
            raise ValueError("RCAN residual scale must be in (0,1]")
    elif family == "nafnet":
        _integer(width, 8, 256, "NAFNet width")
        if width % 2:
            raise ValueError("NAFNet width must be even for its simple gate")
        _integer(backbone["blocks"], 1, 48, "NAFNet blocks")
        _integer_option(backbone["ffn_ratio"], (2, 4), "NAFNet FFN ratio")
    elif family == "swinir":
        _integer(width, 6, 256, "SwinIR embedding width")
        depths = backbone["depths"]
        if type(depths) is not list or not 1 <= len(depths) <= 4 or width % 6:
            raise ValueError("SwinIR needs 1–4 groups and width divisible by six")
        for depth in depths:
            _integer(depth, 1, 8, "SwinIR depth")
        _integer_option(backbone["num_heads"], (6,), "SwinIR heads")
        _integer_option(backbone["window_size"], (8,), "SwinIR window")
        _integer_option(backbone["mlp_ratio"], (2,), "SwinIR MLP ratio")
    else:
        _integer(width, 4, 256, "backbone width")
        if family == "unet":
            _integer(backbone["levels"], 1, 3, "levels")
            _integer(backbone["blocks_per_level"], 1, 16, "blocks per level")
            if backbone["skip_merge"] not in ("concat", "add"):
                raise ValueError("skip_merge must be concat or add")
        else:
            _integer(backbone["blocks"], 1, 6, "blocks")
            _integer(backbone["heads"], 1, 8, "heads")
            _integer(backbone["mlp_ratio"], 1, 4, "MLP ratio")
            _integer_option(backbone["window_size"], (4, 8), "window size")
            if width % backbone["heads"] or backbone["topology"] not in ("serial", "parallel"):
                raise ValueError("Transformer width must divide into heads and topology must be serial or parallel")

    if type(branches) is not list or len(branches) > 1:
        raise ValueError("branches must be a list with at most one auxiliary branch")
    if branches:
        branch = branches[0]
        if type(branch) is not dict or set(branch) != {"family", "width", "downsample"}:
            raise ValueError("branch must contain exactly family, width and downsample")
        if branch["family"] not in _FAMILIES or branch["family"] == architecture_class:
            raise ValueError("auxiliary family must differ from the primary backbone class")
        _integer(branch["width"], 4, 32, "auxiliary width")
        if branch["width"] % 2:
            raise ValueError("auxiliary width must be even")
        _integer_option(branch["downsample"], (2, 4), "auxiliary downsample")
    _validate_inserts(spec.get("inserts", []), backbone)


def backbone_family(spec):
    validate_model(spec)
    return spec["backbone"]["architecture_class"]


def validate_s4_delta(parent_model, candidate_model):
    """Accept one small backbone setting edit or one auxiliary intervention."""
    validate_model(parent_model)
    validate_model(candidate_model)
    parent = parent_model["backbone"]
    candidate = candidate_model["backbone"]
    if candidate["family"] != parent["family"]:
        raise ValueError("replacing the backbone family belongs to S5")
    backbone_changes = [key for key in parent if parent[key] != candidate[key]]
    branch_changed = parent_model["branches"] != candidate_model["branches"]
    inserts_changed = parent_model.get("inserts", []) != candidate_model.get("inserts", [])
    if len(backbone_changes) + int(branch_changed) + int(inserts_changed) != 1:
        raise ValueError("S4 requires one backbone setting change, one auxiliary edit or one insert edit")
    if branch_changed:
        return ["model.branches"]
    if inserts_changed:
        return ["model.inserts"]
    key = backbone_changes[0]
    if key == "width" and abs(candidate[key] - parent[key]) > max(4, parent[key] // 4):
        raise ValueError("S4 width change exceeds the local channel limit")
    if key == "coarse_kernel" and abs(candidate[key] - parent[key]) > 2:
        raise ValueError("S4 coarse kernel must move one registered size")
    if key in ("levels", "blocks_per_level", "blocks", "heads", "mlp_ratio", "groups", "blocks_per_group"):
        if abs(candidate[key] - parent[key]) != 1:
            raise ValueError(f"S4 {key} must move by one")
    if key == "depths":
        before, after = parent[key], candidate[key]
        if len(before) != len(after) or sum(abs(a-b) for a,b in zip(before,after)) != 1:
            raise ValueError("S4 changes a single SwinIR stage by one block")
    return [f"model.backbone.{key}"]


def validate_resize_delta(parent_model, candidate_model):
    """Accept a one-shot width/depth resize of the same backbone, bounded only by the registry."""
    validate_model(parent_model)
    validate_model(candidate_model)
    parent = parent_model["backbone"]
    candidate = candidate_model["backbone"]
    if candidate["family"] != parent["family"]:
        raise ValueError("replacing the backbone family belongs to S5")
    if parent_model["branches"] != candidate_model["branches"]:
        raise ValueError("a width/depth resize keeps the auxiliary branch unchanged")
    if parent_model.get("inserts", []) != candidate_model.get("inserts", []):
        raise ValueError("a width/depth resize keeps the inserted modules unchanged")
    changes = sorted(key for key in parent if parent[key] != candidate[key])
    if not changes or not set(changes) <= _SIZE_FIELDS[parent["family"]]:
        raise ValueError("a resize changes only the registered width and depth fields")
    return [f"model.backbone.{key}" for key in changes]


def _build_pyramid(config):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class PyramidEncoderDecoderSR(nn.Module):
        def __init__(self):
            super().__init__()
            width = config["width"]
            kernel = config["coarse_kernel"]
            self.fine_analysis = nn.Conv2d(3, width, 3, padding=1)
            self.down_analysis = nn.Conv2d(width, 2 * width, 3, stride=2, padding=1)
            self.coarse_context = nn.Conv2d(2 * width, 2 * width, kernel, padding=kernel // 2)
            self.coarse_decode = nn.Conv2d(2 * width, width, 3, padding=1)
            self.skip_fusion = nn.Conv2d(2 * width, width, 3, padding=1)
            self.hr_synthesis = nn.ConvTranspose2d(width, 3, 4, stride=2, padding=1)
            self.activation = nn.ReLU()

        def forward(self, rgb):
            fine = self.activation(self.fine_analysis(rgb))
            coarse = self.activation(self.down_analysis(fine))
            coarse = self.activation(self.coarse_context(coarse))
            decoded = self.activation(self.coarse_decode(coarse))
            aligned = F.interpolate(decoded, size=fine.shape[-2:], mode="bilinear", align_corners=False)
            fused = self.activation(self.skip_fusion(torch.cat((fine, aligned), dim=1)))
            residual = self.hr_synthesis(fused)
            base = F.interpolate(rgb, scale_factor=2.0, mode="bilinear", align_corners=False)
            return base + residual

    return PyramidEncoderDecoderSR()


def _build_rcan(config):
    """RCAN (Zhang et al., ECCV 2018): residual groups of channel-attention residual blocks, x2."""
    import torch
    from torch import nn

    width = config["width"]

    class ChannelAttention(nn.Module):
        def __init__(self):
            super().__init__()
            squeezed = width // config["reduction"]
            self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, squeezed, 1), nn.ReLU(),
                                      nn.Conv2d(squeezed, width, 1), nn.Sigmoid())

        def forward(self, features):
            return features * self.gate(features)

    class RCAB(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(width, width, 3, padding=1), ChannelAttention())

        def forward(self, features):
            return features + self.body(features) * config["res_scale"]

    class ResidualGroup(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.Sequential(*[RCAB() for _ in range(config["blocks_per_group"])])
            self.conv = nn.Conv2d(width, width, 3, padding=1)

        def forward(self, features):
            return features + self.conv(self.blocks(features))

    class RCAN(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("rgb_mean", torch.tensor([.4488, .4371, .4040]).view(1, 3, 1, 1))
            self.head = nn.Conv2d(3, width, 3, padding=1)
            self.groups = nn.Sequential(*[ResidualGroup() for _ in range(config["groups"])])
            self.body_tail = nn.Conv2d(width, width, 3, padding=1)
            self.up = nn.Sequential(nn.Conv2d(width, 4 * width, 3, padding=1), nn.PixelShuffle(2))
            self.tail = nn.Conv2d(width, 3, 3, padding=1)

        def forward(self, rgb):
            features = self.head(rgb - self.rgb_mean)
            features = self.body_tail(self.groups(features)) + features
            return self.tail(self.up(features)) + self.rgb_mean

    return RCAN()


def _build_nafnet(config):
    """Single-scale x2 NAFNet (Chen et al., ECCV 2022) blocks: LayerNorm, SimpleGate, simplified channel attention."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    width = config["width"]

    class LayerNorm2d(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1, width, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, width, 1, 1))

        def forward(self, features):
            mean = features.mean(1, keepdim=True)
            variance = (features - mean).pow(2).mean(1, keepdim=True)
            return (features - mean) / torch.sqrt(variance + 1e-6) * self.weight + self.bias

    class NAFBlock(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = 2 * width
            ffn = config["ffn_ratio"] * width
            self.norm1 = LayerNorm2d()
            self.conv1 = nn.Conv2d(width, hidden, 1)
            self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
            self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(hidden // 2, hidden // 2, 1))
            self.conv3 = nn.Conv2d(hidden // 2, width, 1)
            self.norm2 = LayerNorm2d()
            self.conv4 = nn.Conv2d(width, ffn, 1)
            self.conv5 = nn.Conv2d(ffn // 2, width, 1)
            self.beta = nn.Parameter(torch.zeros(1, width, 1, 1))
            self.gamma = nn.Parameter(torch.zeros(1, width, 1, 1))

        def forward(self, features):
            hidden = self.conv2(self.conv1(self.norm1(features)))
            first, second = hidden.chunk(2, dim=1)
            hidden = first * second
            hidden = self.conv3(hidden * self.attention(hidden))
            features = features + hidden * self.beta
            first, second = self.conv4(self.norm2(features)).chunk(2, dim=1)
            return features + self.conv5(first * second) * self.gamma

    class NAFNetSR(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Conv2d(3, width, 3, padding=1)
            self.blocks = nn.Sequential(*[NAFBlock() for _ in range(config["blocks"])])
            self.body_tail = nn.Conv2d(width, width, 3, padding=1)
            self.up = nn.Sequential(nn.Conv2d(width, 12, 3, padding=1), nn.PixelShuffle(2))

        def forward(self, rgb):
            features = self.head(rgb)
            features = self.body_tail(self.blocks(features)) + features
            base = F.interpolate(rgb, scale_factor=2.0, mode="bilinear", align_corners=False)
            return base + self.up(features)

    return NAFNetSR()


def _build_auxiliary(config):
    from torch import nn
    from torch.nn import functional as F
    from .models import TokenBlock
    from .models_generative import MultiscaleUNet, ResidualConvBlock
    from .models_legacy import window_partition, window_reverse

    width = config["width"]
    family = config["family"]
    if family == "unet":
        # Existing one-level U-Net feature path, ending on its own LR grid.
        network = MultiscaleUNet(
            {"width": width, "levels": 1, "blocks_per_level": 1, "skip_merge": "concat"},
            input_channels=3, output_channels=3,
        )
        projection = network.out
    else:
        if family == "transformer":
            class WindowFeatures(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.block = TokenBlock(width, heads=2, ratio=2)

                def forward(self, features):
                    window = 4
                    h, w = features.shape[-2:]
                    features = F.pad(features, (0, (-w) % window, 0, (-h) % window))
                    padded_h, padded_w = features.shape[-2:]
                    windows = window_partition(features.permute(0, 2, 3, 1), window)
                    windows = self.block(windows)
                    restored = window_reverse(windows, window, padded_h, padded_w)
                    return restored.permute(0, 3, 1, 2)[:, :, :h, :w].contiguous()

            features = WindowFeatures()
        else:
            features = ResidualConvBlock(width)
        projection = nn.Conv2d(width, 3, 1)
        network = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), features, projection)
    nn.init.zeros_(projection.weight)
    nn.init.zeros_(projection.bias)
    return network


def _attach_inserts(edsr, inserts, width):
    """Wrap a fresh EDSR; every insert starts as an exact identity (zero-initialized output)."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from . import models_legacy as legacy

    class SwinInsertBlock(legacy.SwinBlock):
        def __init__(self, shift, window, heads, ratio):
            nn.Module.__init__(self)
            self.shift, self.window = shift, window
            self.norm1 = nn.LayerNorm(width)
            self.attn = legacy.WindowAttention(width, window, heads)
            self.norm2 = nn.LayerNorm(width)
            self.mlp = nn.Sequential(nn.Linear(width, ratio * width), nn.GELU(), nn.Linear(ratio * width, width))

    class AttentionInsert(nn.Module):
        def __init__(self, config):
            super().__init__()
            window = config["window"]
            self.window = window
            self.blocks = nn.ModuleList([
                SwinInsertBlock(0 if i % 2 == 0 else window // 2, window, config["heads"], config["mlp_ratio"])
                for i in range(config["depth"])])
            self.conv = nn.Conv2d(width, width, 3, padding=1)
            nn.init.zeros_(self.conv.weight)
            nn.init.zeros_(self.conv.bias)

        def forward(self, features):
            h, w = features.shape[-2:]
            pad_h, pad_w = (-h) % self.window, (-w) % self.window
            mode = "reflect" if h > pad_h and w > pad_w else "replicate"
            padded = F.pad(features, (0, pad_w, 0, pad_h), mode=mode) if pad_h or pad_w else features
            ph, pw = padded.shape[-2:]
            tokens = padded.flatten(2).transpose(1, 2)
            for block in self.blocks:
                tokens = block(tokens, ph, pw)
            spatial = tokens.transpose(1, 2).reshape(padded.shape)
            return features + self.conv(spatial)[:, :, :h, :w]

    class UNetInsert(nn.Module):
        def __init__(self, config):
            super().__init__()
            inner = config["width"]
            self.down = nn.Conv2d(width, inner, 3, stride=2, padding=1)
            self.body = nn.Sequential(*[legacy.EDSRResidualBlock(inner, 1.0) for _ in range(config["blocks"])])
            self.fuse = nn.Conv2d(width + inner, width, 3, padding=1)
            nn.init.zeros_(self.fuse.weight)
            nn.init.zeros_(self.fuse.bias)

        def forward(self, features):
            coarse = self.body(F.relu(self.down(features)))
            coarse = F.interpolate(coarse, size=features.shape[-2:], mode="bilinear", align_corners=False)
            return features + self.fuse(torch.cat((features, coarse), dim=1))

    class EDSRWithInserts(nn.Module):
        def __init__(self):
            super().__init__()
            self.edsr = edsr
            self.positions = [insert["after_block"] for insert in inserts]
            self.inserts = nn.ModuleList([
                UNetInsert(insert) if insert["kind"] == "unet" else AttentionInsert(insert) for insert in inserts])

        def forward(self, rgb):
            legacy._check_rgb(rgb)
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

    return EDSRWithInserts()


def build_hybrid(spec):
    """Build fresh x2 RGB weights. An auxiliary branch starts with zero residual."""
    validate_model(spec)
    from torch import nn
    from torch.nn import functional as F
    from .models import build_model

    config = spec["backbone"]
    if config["family"] == "pyramid_cnn":
        backbone = _build_pyramid(config)
    elif config["family"] == "rcan":
        backbone = _build_rcan(config)
    elif config["family"] == "nafnet":
        backbone = _build_nafnet(config)
    elif config["family"] == "swinir":
        flat = {key:value for key,value in config.items() if key != "width"}
        flat["embed_dim"] = config["width"]
        backbone = build_model(flat)
    else:
        backbone = build_model(config)
    if spec.get("inserts"):
        backbone = _attach_inserts(backbone, spec["inserts"], config["width"])
    if not spec["branches"]:
        return backbone
    branch_config = spec["branches"][0]
    factor = branch_config["downsample"]
    auxiliary = _build_auxiliary(branch_config)

    class HybridSR(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.auxiliary = auxiliary

        def forward(self, rgb):
            main = self.backbone(rgb)
            pooled = F.avg_pool2d(rgb, factor, stride=factor, ceil_mode=True, count_include_pad=False)
            residual = self.auxiliary(pooled)
            return main + F.interpolate(residual, size=main.shape[-2:], mode="bilinear", align_corners=False)

    return HybridSR()
