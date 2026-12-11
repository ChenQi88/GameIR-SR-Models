import math
import torch
from torch import nn

COLOR_REPRESENTATIONS = ('rgb', 'yrb', 'luma3')
# Real same-frame 720p GameIR GBuffer appended after the three LR RGB channels.
GBUFFER_MODALITIES = {'rgb_depth': ('depth',), 'rgb_depth_seg': ('depth', 'seg'),
                      'rgb_depth_seg_sft': ('depth', 'seg'), 'rgb_depth_seg_mid': ('depth', 'seg')}
# v7 SFT/FiLM modulation: 'stem' turns the stem guidance into features*(1+gamma)+beta;
# 'mid' keeps the additive stem guidance and adds one SFT after the middle EDSR residual block.
GBUFFER_MODULATION = {'rgb_depth_seg_sft': 'stem', 'rgb_depth_seg_mid': 'mid'}
REPRESENTATIONS = COLOR_REPRESENTATIONS + tuple(GBUFFER_MODALITIES)
DEPTH_FAR_METERS = 1000.0
SEG_CLASSES = 256
SEG_EMBEDDING = 8
GUIDE_HIDDEN = 32
_STEM_NAMES = ('head', 'conv_first', 'fine_analysis')


def auxiliary_modalities(representation):
    if representation not in REPRESENTATIONS:
        raise ValueError('unsupported input representation')
    return GBUFFER_MODALITIES.get(representation, ())


def input_channels(representation):
    return 3 + len(auxiliary_modalities(representation))


def modulation(representation):
    auxiliary_modalities(representation)
    return GBUFFER_MODULATION.get(representation)


class _GuidanceSlot:
    """Holds the GBuffer (and its shared condition features) of the current forward; never in the state dict."""
    value = None
    condition = None


def _zero_conv(channels_in, channels_out):
    conv = nn.Conv2d(channels_in, channels_out, 1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


def _affine(features, gamma_beta):
    gamma, beta = gamma_beta.chunk(2, dim=1)
    return torch.addcmul(features + beta, features, gamma)


class GBufferEncoder(nn.Module):
    """Depth (meters/1000) -> log depth; seg class ID -> learned embedding; two convs to stem width.

    With affine=True the zero-initialized output conv yields (gamma, beta) for an SFT stem.
    """

    def __init__(self, modalities, width, affine=False):
        super().__init__()
        self.modalities = tuple(modalities)
        self.affine = affine
        channels = 0
        if 'depth' in self.modalities:
            channels += 1
        if 'seg' in self.modalities:
            self.seg_embedding = nn.Embedding(SEG_CLASSES, SEG_EMBEDDING)
            channels += SEG_EMBEDDING
        self.hidden = nn.Conv2d(channels, GUIDE_HIDDEN, 3, padding=1)
        self.out = _zero_conv(GUIDE_HIDDEN, 2 * width if affine else width)

    def forward(self, aux):
        return self.out(self.condition(aux))

    def condition(self, aux):
        parts, index = [], 0
        if 'depth' in self.modalities:
            meters = aux[:, index:index + 1].clamp(0, 1) * DEPTH_FAR_METERS
            parts.append(torch.log1p(meters) / math.log1p(DEPTH_FAR_METERS))
            index += 1
        if 'seg' in self.modalities:
            ids = aux[:, index].round().long().clamp(0, SEG_CLASSES - 1)
            parts.append(self.seg_embedding(ids).permute(0, 3, 1, 2))
            index += 1
        features = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return torch.relu(self.hidden(features))


class GuidedStem(nn.Module):
    """The backbone's own input conv plus a zero-initialized GBuffer feature residual."""

    def __init__(self, conv, guide, slot):
        super().__init__()
        self.conv, self.guide = conv, guide
        self._slot = slot

    def forward(self, x):
        aux = self._slot.value
        if aux is None:
            raise RuntimeError('GBuffer stem called outside its representation forward')
        features = self.conv(x)
        pad_h, pad_w = x.shape[-2] - aux.shape[-2], x.shape[-1] - aux.shape[-1]
        if pad_h < 0 or pad_w < 0:
            raise ValueError('GBuffer is larger than the stem input')
        if pad_h or pad_w:
            # Same bottom/right padding rule the backbone applied to its RGB input (SwinIR windows).
            h, w = aux.shape[-2:]
            mode = 'reflect' if h > pad_h and w > pad_w else 'replicate'
            aux = torch.nn.functional.pad(aux, (0, pad_w, 0, pad_h), mode=mode)
        condition = self.guide.condition(aux)
        self._slot.condition = condition
        guidance = self.guide.out(condition)
        if self.guide.affine:
            if guidance.shape[-2:] != features.shape[-2:] or guidance.shape[1] != 2 * features.shape[1]:
                raise ValueError('GBuffer modulation does not match the stem feature grid')
            return _affine(features, guidance)
        if guidance.shape != features.shape:
            raise ValueError('GBuffer guidance does not match the stem feature grid')
        return features + guidance


class ModulatedBlock(nn.Module):
    """A main-path residual block followed by a zero-initialized SFT from the shared stem condition."""

    def __init__(self, block, width, slot):
        super().__init__()
        self.block = block
        self.modulation = _zero_conv(GUIDE_HIDDEN, 2 * width)
        self._slot = slot

    def forward(self, x):
        features = self.block(x)
        condition = self._slot.condition
        if condition is None:
            raise RuntimeError('GBuffer modulation called outside its representation forward')
        if condition.shape[-2:] != features.shape[-2:]:
            raise ValueError('GBuffer condition does not match the modulated feature grid')
        return _affine(features, self.modulation(condition))


def _find_mid_block(model):
    """The EDSR residual chain of the main path; auxiliary branches excluded."""
    from .models_legacy import EDSR
    queue = [('', model)]
    while queue:
        prefix, module = queue.pop(0)
        if isinstance(module, EDSR):
            blocks = module.blocks
            index = (len(blocks) + 1) // 2 - 1
            return blocks, index
        for name, child in module.named_children():
            path = prefix + name
            if path.split('.')[0] == 'auxiliary':
                continue
            queue.append((path + '.', child))
    raise ValueError('mid-body GBuffer modulation requires an EDSR main path')


def _find_stem(model):
    """Breadth-first registered RGB input conv of the main path; auxiliary branches excluded."""
    queue = [('', model)]
    while queue:
        prefix, module = queue.pop(0)
        for name, child in module.named_children():
            path = prefix + name
            if path.split('.')[0] == 'auxiliary':
                continue
            if name in _STEM_NAMES and isinstance(child, nn.Conv2d) and child.in_channels == 3:
                return module, name, child
            queue.append((path + '.', child))
    raise ValueError('this backbone exposes no registered RGB input stem for GBuffer guidance')


class InputRepresentation(nn.Module):
    """Deployable LR-only transforms; their cost belongs to complete forward."""
    supports_training_objective = True

    def __init__(self, model, representation='rgb'):
        super().__init__()
        self.modalities = auxiliary_modalities(representation)
        self.model, self.representation = model, representation
        if self.modalities:
            if getattr(model, 'training_objective_kind', 'pixel_reconstruction') != 'pixel_reconstruction':
                raise ValueError('GBuffer guidance supports pixel reconstruction backbones only')
            self._slot = _GuidanceSlot()
            mode = GBUFFER_MODULATION.get(representation)
            if mode == 'mid':
                blocks, index = _find_mid_block(model)
            parent, name, conv = _find_stem(model)
            encoder = GBufferEncoder(self.modalities, conv.out_channels, affine=mode == 'stem')
            setattr(parent, name, GuidedStem(conv, encoder, self._slot))
            if mode == 'mid':
                blocks[index] = ModulatedBlock(blocks[index], conv.out_channels, self._slot)

    @property
    def training_objective_kind(self):
        return getattr(self.model, 'training_objective_kind', 'pixel_reconstruction')

    def _guided(self, value, aux):
        self._slot.value = aux
        try:
            return self.model(value)
        finally:
            self._slot.value = None
            self._slot.condition = None

    def forward(self, rgb, target=None, loss_name='mse', objective_seed=None):
        expected = 3 + len(self.modalities)
        if rgb.ndim != 4 or rgb.shape[1] != expected:
            raise ValueError('representation %s expects %d input channels' % (self.representation, expected))
        if self.modalities:
            value, aux = rgb[:, :3], rgb[:, 3:]
            prediction = self._guided(value, aux)
            return prediction if target is None else pixel_loss(prediction, target, loss_name)
        if self.representation == 'rgb':
            value = rgb
        else:
            y = .299 * rgb[:,0:1] + .587 * rgb[:,1:2] + .114 * rgb[:,2:3]
            value = torch.cat((y,rgb[:,0:1],rgb[:,2:3]),dim=1) if self.representation == 'yrb' else y.expand(-1,3,-1,-1)
        # No target always means a COMPLETE deployed inference, including every
        # denoising iteration for conditional diffusion. Training and fixed TRAIN
        # probes explicitly supply a target through this same DDP forward.
        if target is None:
            return self.model(value)
        if self.training_objective_kind == 'epsilon_prediction':
            return self.model(value, target=target, loss_name=loss_name,
                              objective_seed=objective_seed)
        return pixel_loss(self.model(value), target, loss_name)


def pixel_loss(prediction, target, loss_name):
    if loss_name == 'rmse':
        residual = prediction - target
        # L2 norm divided by sqrt(N) is RMSE and has a zero gradient at exact match.
        return torch.linalg.vector_norm(residual) / math.sqrt(residual.numel())
    if loss_name == 'l1':
        return torch.nn.functional.l1_loss(prediction, target)
    if loss_name == 'mse':
        return torch.nn.functional.mse_loss(prediction, target)
    raise ValueError('unimplemented training loss')


def compute_training_loss(model, rgb, target, loss_name, objective_seed=None):
    """Call the real wrapped forward so DDP sees every objective parameter.

    The fallback retains support for plain supervised modules used by small
    engineering fixtures. No unwrapped model performs a trainable forward.
    """
    unwrapped = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    if getattr(unwrapped, 'supports_training_objective', False):
        return model(rgb, target=target, loss_name=loss_name, objective_seed=objective_seed)
    return pixel_loss(model(rgb), target, loss_name)


def training_objective_kind(model):
    unwrapped = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    return getattr(unwrapped, 'training_objective_kind', 'pixel_reconstruction')
