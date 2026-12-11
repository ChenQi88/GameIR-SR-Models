import json
import os
import random

import numpy as np
from torch.utils.data import Dataset, DataLoader, DistributedSampler

GAME_CACHE = os.environ.get("GAME_CACHE", "/tmp/shiftlut_cache")
VAL_SUBSET_STRIDE = 15  # 100 of the 1500 validation frames for in-training monitoring


class Provider(object):
    """Same interface as data_ddp.Provider, backed by the GameIR train split (3-channel RGB patches)."""

    def __init__(self, batch_size, num_workers, scale, path, patch_size):
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.scale = scale
        self.path = path
        self.patch_size = patch_size

        self.data = GameIR(scale, path, patch_size)
        self.rank = None
        self.world_size = None
        self.data_iter = None
        self.iteration = 0
        self.epoch = 1

    def build(self, rank, world_size):
        self.rank = rank
        self.world_size = world_size

        self.sampler = DistributedSampler(
            self.data,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(os.environ.get('SHIFT_SEED', 1234))
        )
        self.sampler.set_epoch(self.epoch)

        self.data_loader = DataLoader(
            dataset=self.data,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            sampler=self.sampler,
            drop_last=False,
            pin_memory=True,
            persistent_workers=False,
        )

        self.data_iter = iter(self.data_loader)

    def next(self):
        if self.data_iter is None:
            raise RuntimeError("Data iterator not initialized. Call build(rank, world_size) first.")

        try:
            batch = next(self.data_iter)
            self.iteration += 1
            return batch[0].cuda(non_blocking=True), batch[1].cuda(non_blocking=True)
        except StopIteration:
            self.epoch += 1
            self.build(self.rank, self.world_size)
            self.iteration += 1
            batch = next(self.data_iter)
            return batch[0].cuda(non_blocking=True), batch[1].cuda(non_blocking=True)


class GameIR(Dataset):
    """Random LR/HR 3-channel RGB patch for true RGB RMSE + LPIPS training."""

    def __init__(self, scale, path, patch_size, rigid_aug=True):
        super(GameIR, self).__init__()
        self.scale = scale
        self.sz = patch_size
        self.rigid_aug = rigid_aug
        self.path = path or GAME_CACHE
        self.lr_ims = np.load(os.path.join(self.path, "train_lr.npy"), mmap_mode="r")
        self.hr_ims = np.load(os.path.join(self.path, "train_hr.npy"), mmap_mode="r")
        assert self.lr_ims.shape[0] == self.hr_ims.shape[0] == 13440
        assert self.hr_ims.shape[1] == self.lr_ims.shape[1] * scale

    def __getitem__(self, idx):
        lr_shape = self.lr_ims.shape[1:3]
        i = random.randint(0, lr_shape[0] - self.sz)
        j = random.randint(0, lr_shape[1] - self.sz)

        lb = np.array(
            self.hr_ims[
                idx,
                i * self.scale : i * self.scale + self.sz * self.scale,
                j * self.scale : j * self.scale + self.sz * self.scale,
                :,
            ]
        )
        im = np.array(self.lr_ims[idx, i : i + self.sz, j : j + self.sz, :])

        if self.rigid_aug:
            if random.random() < 0.5:
                lb = np.fliplr(lb)
                im = np.fliplr(im)
            if random.random() < 0.5:
                lb = np.flipud(lb)
                im = np.flipud(im)
            k = random.randint(0, 3)
            if k:
                lb = np.rot90(lb, k, axes=(0, 1))
                im = np.rot90(im, k, axes=(0, 1))

        lb = np.ascontiguousarray(np.transpose(lb.astype(np.float32) / 255.0, (2, 0, 1)))
        im = np.ascontiguousarray(np.transpose(im.astype(np.float32) - 128.0, (2, 0, 1)))
        return im, lb

    def __len__(self):
        return self.lr_ims.shape[0]


class GameVal(object):
    """GameIR 1500-frame validation split (same IDs and order as the RSI / HAT studies)."""

    def __init__(self, path=None, subset=True):
        path = path or GAME_CACHE
        self.lr = np.load(os.path.join(path, "validation_lr.npy"), mmap_mode="r")
        self.hr = np.load(os.path.join(path, "validation_hr.npy"), mmap_mode="r")
        with open(os.path.join(path, "cache_info.json"), encoding="utf-8") as f:
            self.ids = json.load(f)["splits"]["validation"]["ids"]
        assert len(self.ids) == self.lr.shape[0] == 1500
        self.indices = list(range(0, len(self.ids), VAL_SUBSET_STRIDE)) if subset else list(range(len(self.ids)))
        monitor_limit = int(os.environ.get('SHIFT_VAL_LIMIT', 0))
        if monitor_limit:
            self.indices = self.indices[:monitor_limit]
