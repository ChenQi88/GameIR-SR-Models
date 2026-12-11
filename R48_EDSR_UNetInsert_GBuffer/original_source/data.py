"""Read an identity-bound paired x2 split, including existing GameIR metadata. There is deliberately no test-data API."""
from pathlib import Path
import random
import numpy as np
import torch
from PIL import Image
from .dataset_manifest import inspect_manifest
from .common import sha
from .gameir_profile import resolve_dataset_paths, resolve_rgb_path
import hashlib
import json

GBUFFER_BINDING = Path(__file__).resolve().parents[2] / 'reference' / 'gameir_gbuffer_720p.json'
GBUFFER_BINDING_SHA256 = 'fc7936f317d0f5a564289230733736c13b332a003ab7cad1a36e84524c20d631'
_GBUFFER_CACHE = {}


def load_gbuffer_binding(manifest_sha):
    if GBUFFER_BINDING_SHA256 not in _GBUFFER_CACHE:
        if sha(GBUFFER_BINDING) != GBUFFER_BINDING_SHA256:
            raise ValueError('GBuffer binding file changed')
        _GBUFFER_CACHE[GBUFFER_BINDING_SHA256] = json.loads(GBUFFER_BINDING.read_text(encoding='utf-8'))
    binding = _GBUFFER_CACHE[GBUFFER_BINDING_SHA256]
    if binding['dataset_manifest_sha256'] != manifest_sha or binding['test_bound'] is not False:
        raise ValueError('GBuffer binding belongs to a different dataset manifest')
    return binding


def decode_gbuffer(kind, array):
    """Depth as meters/1000 (GameIR official RGB24 code) or the semantic class ID, both float32."""
    if array.ndim != 3 or array.shape[-1] != 4:
        raise ValueError('GameIR GBuffer must be RGBA')
    if kind == 'depth':
        code = array[..., 0].astype(np.float64) + 256 * array[..., 1].astype(np.float64) + 65536 * array[..., 2].astype(np.float64)
        return (code / 16777215.0).astype(np.float32)
    if kind == 'seg':
        return array[..., 0].astype(np.float32)
    raise ValueError('unknown GBuffer modality')


class PairedData:
    def __init__(self, manifest_path, split, expected_sha, expected_counts=None, *, dataset=None, relocation=None,
                 auxiliary=()):
        if split not in ('train', 'validation'):
            raise ValueError('Only original train/validation may be opened')
        if any(kind not in ('depth', 'seg') for kind in auxiliary) or len(set(auxiliary)) != len(auxiliary):
            raise ValueError('auxiliary inputs are depth and/or seg')
        binding = dataset if dataset is not None else dict(manifest=str(manifest_path), manifest_sha256=expected_sha)
        if binding['manifest'] != str(manifest_path) or binding['manifest_sha256'] != expected_sha:
            raise ValueError('explicit dataset differs from requested manifest/SHA')
        self.paths = resolve_dataset_paths(binding, relocation)
        self.path = self.paths['manifest']
        raw, self.data_root, counts, _ = inspect_manifest(self.path, expected_sha, expected_counts)
        self.data_root = self.paths['data_root']
        rows = raw['pairs']
        self.rows = [r for r in rows if r['split'] == split]
        if not self.rows:
            raise ValueError('empty split')
        self.split = split
        self._verified_rgb = {}
        self.auxiliary = tuple(auxiliary)
        self._gbuffer = None
        if self.auxiliary:
            binding = load_gbuffer_binding(expected_sha)
            missing = [r['id'] for r in self.rows if r['id'] not in binding['rows']
                       or binding['rows'][r['id']]['split'] != split
                       or any(kind not in binding['rows'][r['id']] for kind in self.auxiliary)]
            if missing:
                raise ValueError('GBuffer binding lacks %d %s frames, e.g. %s' % (len(missing), split, missing[0]))
            self._gbuffer = binding['rows']

    def __len__(self):
        return len(self.rows)

    def _verify(self, p, size, digest):
        info = p.stat()
        if info.st_size != size:
            raise ValueError('original GBuffer file size changed: ' + str(p))
        identity = (info.st_size, info.st_mtime_ns, digest)
        if self._verified_rgb.get(str(p)) != identity:
            if sha(p) != digest:
                raise ValueError('original GBuffer file SHA changed: ' + str(p))
            self._verified_rgb[str(p)] = identity

    def _open_auxiliary(self, row, lr):
        planes = []
        for kind in self.auxiliary:
            item = self._gbuffer[row['id']][kind]
            if item['path'] != row['lr'][:-len('.rgb.png')] + '.' + kind + '.png':
                raise ValueError('GBuffer is not the same-frame LR asset: ' + row['id'])
            p = resolve_rgb_path(item['path'], self.paths)
            self._verify(p, item['size'], item['sha256'])
            with Image.open(p) as image:
                plane = decode_gbuffer(kind, np.array(image))
            if plane.shape != tuple(lr.shape[-2:]):
                raise ValueError('GBuffer geometry differs from the LR frame: ' + str(p))
            planes.append(torch.from_numpy(plane).unsqueeze(0))
        return torch.cat([lr] + planes, dim=0)

    def _open(self, row, key):
        p = resolve_rgb_path(row[key], self.paths)
        expected = row.get('file_identity', {}).get(key)
        if expected:
            info = p.stat()
            if info.st_size != expected['size'] or info.st_mtime_ns != expected['mtime_ns']:
                raise ValueError('original RGB file stat changed: ' + str(p))
        expected_digest = row.get('expected_sha256', {}).get(key)
        if expected_digest:
            info = p.stat()
            identity = (info.st_size, info.st_mtime_ns, expected_digest)
            if self._verified_rgb.get(str(p)) != identity:
                if sha(p) != expected_digest:
                    raise ValueError('original RGB file SHA changed: ' + str(p))
                self._verified_rgb[str(p)] = identity
        with Image.open(p) as image:
            array = np.array(image.convert('RGB'), dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    def pair(self, index):
        row = self.rows[index]
        lr, hr = self._open(row, 'lr'), self._open(row, 'hr')
        if hr.shape[-2:] != (2 * lr.shape[-2], 2 * lr.shape[-1]):
            raise ValueError('paired x2 geometry mismatch')
        if self.auxiliary:
            lr = self._open_auxiliary(row, lr)
        return row['id'], lr, hr

    def sample(self, *, seed, patch, augment=True):
        if self.split != 'train':
            raise ValueError('patch sampling is training only')
        rng = random.Random(seed)
        _, lr, hr = self.pair(rng.randrange(len(self)))
        h,w = lr.shape[-2:]
        if patch > min(h,w):
            raise ValueError('training patch exceeds real LR frame')
        y, x = rng.randrange(h-patch+1), rng.randrange(w-patch+1)
        lr,hr = lr[:,y:y+patch,x:x+patch],hr[:,2*y:2*(y+patch),2*x:2*(x+patch)]
        if augment:
            for dim in (1,2):
                if rng.random() < .5:
                    lr,hr = lr.flip(dim),hr.flip(dim)
            if rng.random() < .5:
                lr,hr = lr.transpose(1,2),hr.transpose(1,2)
        return lr.contiguous(),hr.contiguous()

    def fixed_training_probe(self, *, rank, world_size, samples_per_rank=2, seed=17, patch=128):
        """Cache distinct, unaugmented TRAIN crops for loss-only monitoring.

        Every rank derives the same global index list with a private RNG, then
        loads only its own crops. It never consumes the optimizer sampler's RNG
        or opens a validation/test split. Crop pixels and coordinates are pinned
        in the returned provenance so the diagnostic set is inspectable.
        """
        if self.split != 'train':
            raise ValueError('convergence probe may only use the training split')
        if (type(world_size) is not int or world_size < 1 or type(rank) is not int
                or not 0 <= rank < world_size or type(samples_per_rank) is not int
                or samples_per_rank < 1):
            raise ValueError('invalid training probe rank/sample count')
        total = world_size * samples_per_rank
        if total > len(self.rows):
            raise ValueError('fixed training probe needs distinct training images')
        index_rng = random.Random(int(seed) + 4815162342)
        indices = index_rng.sample(range(len(self.rows)), total)
        local, provenance = [], []
        for slot in range(rank * samples_per_rank, (rank + 1) * samples_per_rank):
            index = indices[slot]
            ident, lr, hr = self.pair(index)
            h, w = lr.shape[-2:]
            if patch > min(h, w) or patch < 1:
                raise ValueError('fixed training probe patch exceeds real LR frame')
            crop_seed = int(seed) * 1000000007 + 1000000000039 + slot
            crop_rng = random.Random(crop_seed)
            y, x = crop_rng.randrange(h-patch+1), crop_rng.randrange(w-patch+1)
            lr = lr[:, y:y+patch, x:x+patch].contiguous()
            hr = hr[:, 2*y:2*(y+patch), 2*x:2*(x+patch)].contiguous()
            local.append((lr, hr))
            provenance.append({'global_slot':slot, 'rank':rank, 'id':ident,
                'training_row_index':index, 'split':'train', 'augment':False,
                'crop_seed':crop_seed, 'lr_crop_yxhw':[y,x,patch,patch],
                'lr_crop_sha256':hashlib.sha256(lr.numpy().tobytes()).hexdigest(),
                'hr_crop_sha256':hashlib.sha256(hr.numpy().tobytes()).hexdigest()})
        return local, provenance


def paired_data_from_config(config, split, auxiliary=()):
    """The shared training/evaluation entry, including explicit relocation binding."""
    dataset = config['dataset']
    return PairedData(dataset['manifest'], split, dataset['manifest_sha256'], dataset['counts'],
        dataset=dataset, relocation=config.get('dataset_relocation'), auxiliary=auxiliary)


