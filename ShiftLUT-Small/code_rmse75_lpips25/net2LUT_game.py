"""net2LUT.py with command-line parameters (GameIR x2). Conversion logic is unchanged."""
import argparse
import importlib.util
import json
import os

import numpy as np
import torch
from torch.autograd import Function

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--model_py", default="Net_train/sr/model_2.py")
ap.add_argument("--lut_dir", required=True)
ap.add_argument("--scale", type=int, default=2)
ap.add_argument("--stacks", type=int, default=0)
ap.add_argument("--msb_base", type=int, default=6)
ap.add_argument("--cnum", type=int, default=16)
ap.add_argument("--eps", type=float, default=0.50)
args = ap.parse_args()

scale, stacks, msb_base, cnum, EPS = args.scale, args.stacks, args.msb_base, args.cnum, args.eps
LUT_path = args.lut_dir
os.makedirs(LUT_path, exist_ok=True)

spec = importlib.util.spec_from_file_location("shiftlut_model", args.model_py)
Model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Model)

TinyLUTRE = Model.TinyLUTRE
default_cnum = cnum
DepthWise = Model.DepthWise
PointConv = Model.PointConv
UpConv = Model.UpConv

model_G = TinyLUTRE(scale=scale, stacks=stacks, use_shift=True, msb_base=msb_base, cnum=cnum)
lm = torch.load(args.weights, weights_only=True)
model_G.load_state_dict(lm, strict=True)
model_G = model_G.cuda()

def save_constant(self):
    combined_tensors = []
    for i in range(stacks+1):
        msb_tensor = self.msb[f"scs{i}"].offset.view(2,16)
        combined_tensors.append(msb_tensor)
    result_tensor = torch.stack(combined_tensors)
    print(result_tensor.shape)
    result_tensor = result_tensor.to(torch.int)
    np.save(os.path.join(LUT_path, 'offset.npy'), result_tensor.cpu().numpy())

class Round(Function):
    @staticmethod
    def forward(ctx, x):
        out = torch.round(x)
        return out
    @staticmethod
    def backward(ctx, grad_outputs):
        return grad_outputs

def LUTclip(x):
    return x.clamp(-128, 127)

def DW2LUT(m, input_tensor):
    assert isinstance(m, DepthWise)
    assert (m.stack == 1)
    k, b = m.kernels[0], m.biass[0]
    out = Round.apply(LUTclip(k*input_tensor+b))
    out = out.permute(0, 2, 1, 3)
    out = out[..., 0]
    return out.cpu().numpy().astype(np.int8)

def PW2LUT(m, input_tensor):
    assert isinstance(m, PointConv)
    ori = [LUTclip(m.conv[i](input_tensor))[:,:,0,0].cpu().numpy() for i in range(default_cnum)]
    return np.stack(ori, 1).astype(np.int8)

def UP2LUT(m, input_tensor):
    assert isinstance(m, UpConv)
    ori = [LUTclip(m.Conv[i](input_tensor))[:,:,0,0].cpu().numpy() for i in range(default_cnum)]
    return np.stack(ori, 1).astype(np.int8)

def generate_input(base):
    first_ = base.cuda().unsqueeze(1)
    first__ = torch.cat([first_, first_], 1)
    first___ = torch.cat([first__, first__], 1)
    first_8 = torch.cat([first___, first___], 1)
    first_9 = torch.cat([first_8, first_], 1)
    input_tensor_dw = first_9.unsqueeze(1).unsqueeze(1).reshape(-1,1,9,1).float()
    input_tensor_pw = first_.unsqueeze(1).unsqueeze(1).reshape(-1,1,1,1).repeat(1,1,5,5).float()
    return input_tensor_dw, input_tensor_pw

def Query(w, x, sample_d):
    if sample_d == 1:
        return w[x]
    a1 = x//sample_d
    a2 = a1+1
    b = x%sample_d
    weight = b/sample_d
    ans = w[a1*sample_d]*(1-weight) + w[a2*sample_d]*weight
    return ans

def cal(x, step_a, step_b):
    ans = [np.abs(Query(x, i, step_a) - Query(x, i, step_b)).mean() for i in range(64)]
    return np.mean(ans)

def save_LUT(path, LUT, sample_d):
    N, IN, OUT = LUT.shape
    arrays = {}
    meta = {"IN": IN, "OUT": OUT, "LUTs":[]}
    sum = 0
    for in_ch in range(IN):
        for out_ch in range(OUT):
            data = LUT[:, in_ch, out_ch]
            step = sample_d
            if N == 65:
                step = 1
                for candidate_step in [2, 4, 8, 16]:
                    if cal(data, 1, candidate_step) < EPS*(1-1/candidate_step):
                        step = candidate_step
            if step == 1:
                data = data[:64]
            else:
                data = data[::step]
            arrays[f'i{in_ch}o{out_ch}'] = data
            meta["LUTs"].append({"in": in_ch, "out": out_ch, "step": step})
            sum += data.size
    np.savez(path + ".npz", **arrays)
    with open(path + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    return sum

storage = {}

def Branch2LUT(branch, base, branch_name, stacks, sample_d):
    with torch.no_grad():
        input_tensor_dw, input_tensor_pw = generate_input(base)
        tot = 0
        for i in range(stacks+1):
            res = DW2LUT(branch.dsnets[i*2], input_tensor_dw)
            print(f"For {i} in {branch_name}, Resulting DWLUT size: ", res.shape)
            tot += save_LUT(LUT_path+f"/DW{i}_{branch_name}", res, sample_d[i*2])
            if branch_name == 'MSB':
                res = PW2LUT(branch.dsnets[i*2+1], input_tensor_pw)
                print(f"For {i} in {branch_name}, Resulting PWLUT size: ", res.shape)
                tot += save_LUT(LUT_path+f"/PW{i}_{branch_name}", res, sample_d[i*2+1])
        if branch_name == 'MSB':
            res = UP2LUT(branch.up, input_tensor_pw)
            print(f"For {i} in {branch_name}, Resulting PWLUT size: ", res.shape)
            tot += save_LUT(LUT_path+f"/UP_{branch_name}", res, sample_d[-1])
        print(f"For {branch_name}, storage = {tot/1024}KB.")
        storage[branch_name] = tot

save_constant(model_G.module)
msb_steps = [1, 1] * (stacks+1) + [1]
assert (stacks+1)*2+1 == len(msb_steps)

Branch2LUT(model_G.module.msb, torch.arange(-32, 33, 1), 'MSB', stacks, msb_steps)
Branch2LUT(model_G.module.lsb, torch.arange(0, 4, 1), 'LSB', 0, [1])
total = sum(storage.values())
print(f"TOTAL LUT entries (int8 bytes) = {total} = {total/1024:.2f}KB")
with open(os.path.join(LUT_path, "storage.json"), "w") as f:
    json.dump({"entries_by_branch": storage, "total_bytes_int8": total, "total_kb": total / 1024,
               "eps": EPS, "scale": scale, "stacks": stacks, "weights": args.weights}, f, indent=2)
