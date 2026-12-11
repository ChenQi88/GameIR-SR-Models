"""GameIR x2 paired RGB + RGBA GBuffer dataset, deterministic crop sampler, and fixed 8-crop probe."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def decode_gbuffer(kind: str, array: np.ndarray) -> np.ndarray:
    """Decode GameIR RGBA GBuffer PNG to float32 plane.

    - depth: (R + 256*G + 65536*B) / 16777215.0  (meters / 1000, in [0, 1])
    - seg:   R channel as CARLA semantic class ID (float32)
    """
    if array.ndim != 3 or array.shape[-1] != 4:
        raise ValueError(f"GameIR GBuffer ({kind}) must be RGBA, got shape {array.shape}")
    if kind == "depth":
        code = (
            array[..., 0].astype(np.float64)
            + 256.0 * array[..., 1].astype(np.float64)
            + 65536.0 * array[..., 2].astype(np.float64)
        )
        return (code / 16777215.0).astype(np.float32)
    if kind == "seg":
        return array[..., 0].astype(np.float32)
    raise ValueError(f"unknown GBuffer modality: {kind}")


def _resolve_path(rel_or_abs: str, data_root: Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    candidate = data_root / rel_or_abs
    if candidate.exists():
        return candidate
    # Fallback: remap manifest's relative path under data_root
    return (data_root / Path(rel_or_abs).as_posix().lstrip("/")).resolve()


class GameIRPairedDataset:
    """Reads train (13,440) or validation (1,500) pairs from GameIR dataset_manifest.json.

    Test split (Town05) is deliberately excluded.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        data_root: str | Path | None = None,
        auxiliary: tuple[str, ...] = ("depth", "seg"),
    ):
        if split not in ("train", "validation"):
            raise ValueError("Only 'train' and 'validation' splits are permitted")
        self.manifest_path = Path(manifest_path).resolve()
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if data_root is not None:
            self.data_root = Path(data_root).resolve()
        elif "data_root" in raw and Path(raw["data_root"]).exists():
            self.data_root = Path(raw["data_root"]).resolve()
        else:
            self.data_root = self.manifest_path.parent
        self.split = split
        self.auxiliary = tuple(auxiliary)
        self.rows = [r for r in raw["pairs"] if r["split"] == split]
        if not self.rows:
            raise ValueError(f"Empty split '{split}' in {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _open_rgb(self, rel_path: str) -> torch.Tensor:
        p = _resolve_path(rel_path, self.data_root)
        with Image.open(p) as img:
            arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def _open_auxiliary(self, lr_rel_path: str, lr: torch.Tensor) -> torch.Tensor:
        if not lr_rel_path.endswith(".rgb.png"):
            raise ValueError(f"Expected LR path ending with .rgb.png, got {lr_rel_path}")
        stem = lr_rel_path[: -len(".rgb.png")]
        planes = []
        for kind in self.auxiliary:
            p = _resolve_path(f"{stem}.{kind}.png", self.data_root)
            with Image.open(p) as img:
                plane = decode_gbuffer(kind, np.array(img))
            if plane.shape != tuple(lr.shape[-2:]):
                raise ValueError(f"GBuffer geometry mismatch: {p}")
            planes.append(torch.from_numpy(plane).unsqueeze(0))
        return torch.cat([lr] + planes, dim=0)

    def pair(self, index: int) -> tuple[str, torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        lr = self._open_rgb(row["lr"])
        hr = self._open_rgb(row["hr"])
        if hr.shape[-2:] != (2 * lr.shape[-2], 2 * lr.shape[-1]):
            raise ValueError(f"Paired x2 geometry mismatch for {row['id']}")
        if self.auxiliary:
            lr = self._open_auxiliary(row["lr"], lr)
        return row["id"], lr, hr

    def sample(self, *, seed: int, patch: int = 256, augment: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if self.split != "train":
            raise ValueError("Crop sampling is for training split only")
        rng = random.Random(seed)
        _, lr, hr = self.pair(rng.randrange(len(self)))
        h, w = lr.shape[-2:]
        y = rng.randrange(h - patch + 1)
        x = rng.randrange(w - patch + 1)
        lr = lr[:, y : y + patch, x : x + patch]
        hr = hr[:, 2 * y : 2 * (y + patch), 2 * x : 2 * (x + patch)]
        if augment:
            for dim in (1, 2):
                if rng.random() < 0.5:
                    lr, hr = lr.flip(dim), hr.flip(dim)
            if rng.random() < 0.5:
                lr, hr = lr.transpose(1, 2), hr.transpose(1, 2)
        return lr.contiguous(), hr.contiguous()

    def fixed_training_probe(
        self, *, num_samples: int = 8, seed: int = 17, patch: int = 256
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[dict]]:
        """Derive the exact 8 unaugmented fixed TRAIN crops used by FixedTrainingProbeStopper."""
        if self.split != "train":
            raise ValueError("Convergence probe may only use the training split")
        index_rng = random.Random(int(seed) + 4815162342)
        indices = index_rng.sample(range(len(self.rows)), num_samples)
        samples, provenance = [], []
        for slot, index in enumerate(indices):
            ident, lr, hr = self.pair(index)
            h, w = lr.shape[-2:]
            crop_seed = int(seed) * 1000000007 + 1000000000039 + slot
            crop_rng = random.Random(crop_seed)
            y = crop_rng.randrange(h - patch + 1)
            x = crop_rng.randrange(w - patch + 1)
            lr_c = lr[:, y : y + patch, x : x + patch].contiguous()
            hr_c = hr[:, 2 * y : 2 * (y + patch), 2 * x : 2 * (x + patch)].contiguous()
            samples.append((lr_c, hr_c))
            provenance.append({
                "global_slot": slot,
                "id": ident,
                "training_row_index": index,
                "crop_seed": crop_seed,
                "lr_crop_yxhw": [y, x, patch, patch],
                "lr_crop_sha256": hashlib.sha256(lr_c.numpy().tobytes()).hexdigest(),
                "hr_crop_sha256": hashlib.sha256(hr_c.numpy().tobytes()).hexdigest(),
            })
        return samples, provenance


class DeterministicDrawDataset(Dataset):
    """Maps global draw index i -> sample(seed = seed * 1000000007 + i)."""

    def __init__(self, data: GameIRPairedDataset, total_draws: int, seed: int = 17, patch: int = 256, augment: bool = False):
        self.data = data
        self.total_draws = total_draws
        self.seed = seed
        self.patch = patch
        self.augment = augment

    def __len__(self) -> int:
        return self.total_draws

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.data.sample(
            seed=self.seed * 1000000007 + index,
            patch=self.patch,
            augment=self.augment,
        )
