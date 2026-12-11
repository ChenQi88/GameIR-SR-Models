"""Stage-1 -> stage-2 bridge: collect LSS offsets predicted by the stage-1 network.

Mirrors eval_offset.py (rotation-ensemble 'valid' forward on whole images, accumulate per-channel
(dy, dx)), but uses evenly spaced GameIR *training* frames instead of benchmark/validation images.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "../../")
import model_1 as Model

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--scale", type=int, default=2)
ap.add_argument("--stacks", type=int, default=0)
ap.add_argument("--msb_base", type=int, default=6)
ap.add_argument("--cnum", type=int, default=16)
ap.add_argument("--frames", type=int, default=200)
ap.add_argument("--cache", default=os.environ.get("GAME_CACHE", "/public/chenqi/shiftlut/cache"))
args = ap.parse_args()

model_G = Model.TinyLUTRE(scale=args.scale, stacks=args.stacks, use_shift=True, msb_base=args.msb_base, cnum=args.cnum)
model_G.load_state_dict(torch.load(args.weights, weights_only=True), strict=True)
model_G = model_G.cuda().eval()
for cnt in range(args.stacks + 1):
    model_G.module.msb[f"scs{cnt}"].pre_accum()

lr = np.load(os.path.join(args.cache, "train_lr.npy"), mmap_mode="r")
indices = np.linspace(0, lr.shape[0] - 1, args.frames).round().astype(int)
with torch.no_grad():
    for k, index in enumerate(indices):
        x = np.asarray(lr[index]).astype(np.float32) - 128.0
        x = torch.from_numpy(np.transpose(x, [2, 0, 1])[np.newaxis].copy()).cuda()
        model_G(x, 'valid')
        if (k + 1) % 50 == 0:
            print(k + 1, "frames", flush=True)

os.makedirs(args.out, exist_ok=True)
for cnt in range(args.stacks + 1):
    accum = model_G.module.msb[f"scs{cnt}"].accum
    np.save(os.path.join(args.out, f"msb_{cnt}.npy"), accum)
    mean = accum.mean(axis=-1)
    print(f"LSS{cnt}: samples={accum.shape[-1]}, max channel std={accum.std(axis=-1).max():.4g}")
    print("  dy mean", np.round(mean[0], 3).tolist())
    print("  dx mean", np.round(mean[1], 3).tolist())
    print("  integer offsets dy", np.round(mean[0]).astype(int).tolist(), "dx", np.round(mean[1]).astype(int).tolist())
np.save(os.path.join(args.out, "frame_indices.npy"), indices)
print("DONE")
