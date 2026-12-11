# 任务：在本机从零复现 GameIR ×2 超分最优模型 R48（EDSR + U-Net 插入 + GBuffer 引导）

你是一名 PyTorch 工程师。请在我本机写一个**独立、可运行**的复现工程（不依赖原工程代码），从随机初始化训练出下述 R48 模型，并用同一评测协议核对结果。所有回答用简体中文。先阅读全文，再列出你需要我提供的路径/环境信息，然后分步实现：数据读取 → 模型 → 损失 → 训练与收敛判停 → 评测与计时 → 结果对照。

---

## 1. 数据（GameIR ×2，含同帧 GBuffer）

- 原始数据在 Pod：`/public/chenqi/GameIR/prepared-full-v1/`（约 121GB，含 `original/`）；本实验使用的清单是 val1500 子集清单 `prepared-val1500-v1/dataset_manifest.json`（SHA256 前缀 `f658a0fb`）。若本机没有数据，请提示我从 Pod 拷贝（`ssh chenqi-pod` 或 `ssh -p 31254 root@47.82.163.12`）。
- 清单 `pairs` 中每行有 `id`、`split`（train / validation / test）、`lr`、`hr` 路径。只使用 **train 13,440 对** 和 **validation 1,500 对**（25 条场景轨迹）；**不要读取 test（Town05）**。
- LR 960×720，HR 1920×1440，RGB PNG，读入后 `float32 / 255`，CHW。
- GBuffer：与 LR 同帧同尺寸，路径为 LR 路径把结尾 `.rgb.png` 换成 `.depth.png` / `.seg.png`（原工程绑定文件 `reference/gameir_gbuffer_720p.json`，SHA 前缀 `fc7936f3`）。两者都是 **RGBA** PNG：
  - depth：`code = R + 256·G + 65536·B`（按 float64 计算），输入值 `d = code / 16777215`（即 米/1000，范围 [0,1]），float32。
  - seg：取 R 通道作为 CARLA 语义类别 ID，float32。
- 模型输入为 5 通道：`cat([LR_RGB(3), depth(1), seg(1)])`，形状 `[N,5,720,960]`（训练时为裁块）。

## 2. 模型（参数量必须正好 1,930,595）

整体：EDSR（width 64，22 个残差块，res_scale 0.25，scale 2），在第 11 个块后插入一个 U-Net 小分支，并在 head 处加零初始化的 GBuffer 引导残差。全部使用 PyTorch 默认初始化，标注“零初始化”的层把 weight 和 bias 都设为 0。

```
输入 x5 = [rgb(3), aux(2)]
rgb_mean = (0.4488, 0.4371, 0.4040)，形状 [1,3,1,1]

x = rgb - rgb_mean
h = head(x)                         # Conv3x3 3→64, padding 1
h = h + guide(aux)                  # GBuffer 引导，见下
s = h
for i in 1..22:
    s = ResBlock_i(s)               # s + 0.25 * conv3x3(relu(conv3x3(s)))，64→64，有 bias
    if i == 11: s = UNetInsert(s)
s = body_tail(s)                    # Conv3x3 64→64
s = s + h                           # 长跳连（h 为加过引导后的 head 输出）
s = PixelShuffle(2)(Conv3x3 64→256 (s))
y = tail(s)                         # Conv3x3 64→3
y = y + rgb_mean
```

UNetInsert（width 32，2 个块）：
```
d = Conv3x3(64→32, stride 2, padding 1)(f)
d = relu(d)
d = ResBlock32(d); d = ResBlock32(d)        # 同 EDSR 残差块，通道 32，res_scale 1.0
u = interpolate(d, size=f.shape[-2:], mode='bilinear', align_corners=False)
out = f + fuse(cat([f, u], dim=1))          # fuse = Conv3x3(96→64)，零初始化
```

GBuffer 引导 guide(aux)：
```
depth_m = aux[:,0:1].clamp(0,1) * 1000
p1 = log1p(depth_m) / log1p(1000)                          # 1 通道
ids = aux[:,1].round().long().clamp(0,255)
p2 = Embedding(256, 8)(ids).permute(0,3,1,2)               # 8 通道
c = relu(Conv3x3(9→32, padding 1)(cat([p1,p2],1)))
guide = Conv1x1(32→64)(c)                                  # 零初始化
```

写完先打印参数量，必须等于 **1,930,595**；不等就检查结构，不要改数字去凑。

## 3. 训练损失 `rmse_lpips_75_25`

对 batch 中每张图分别计算再取平均（训练时**不** clamp 预测）：
```
rmse_i  = sqrt(mean((pred_i - hr_i)^2) + 1e-8)
lpips_i = LPIPS_alex_v0.1(2*pred_i-1, 2*hr_i-1)            # 官方 lpips 包，net='alex'，version 0.1，整块计算，冻结其参数
loss    = mean_i( 0.75 * rmse_i / 0.03 + 0.25 * lpips_i / 0.10 )
```
LPIPS 网络冻结、eval 模式，但梯度要回传到 pred。AlexNet 骨干使用 torchvision 官方 `alexnet-owt-7be5be79.pth`，校准权重使用 lpips 包自带的 `weights/v0.1/alex.pth`（SHA256 `df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0`）。

## 4. 训练配方

- 从零训练，seed 17：`random.seed(17); np.random.seed(17); torch.manual_seed(17)`（也设 cuda seed）。
- FP32；`torch.backends.cuda.matmul.allow_tf32=False`、`torch.backends.cudnn.allow_tf32=True`、`cudnn.benchmark=False`。
- Adam，lr 5e-4，betas (0.9, 0.99)，weight_decay 0；每步用 `clip_grad_norm_(…, 10)`。
- 全局 batch 4，LR 裁块 256×256（对应 HR 512×512），**不做增强**（不翻转、不转置）。
- 采样：第 i 个样本（全局序号 i = 4·step + k，k = 0..3，step 从 0 开始）使用独立随机数生成器
  ```
  rng = random.Random(17*1000000007 + i)
  idx = rng.randrange(13440)                       # train 行序号（按清单中 train 行原顺序）
  y = rng.randrange(720-256+1); x = rng.randrange(960-256+1)
  lr = LR5[:, y:y+256, x:x+256];  hr = HR[:, 2y:2y+512, 2x:2x+512]
  ```
  原实验是 2 卡 DDP、每卡 batch 2、`DistributedSampler(shuffle=False)`；第 step 步两卡合起来用的正好是样本 {4s, 4s+1, 4s+2, 4s+3}，所以单卡 batch 4 取同样 4 个样本，在数学上等价（梯度为 4 个样本损失均值的梯度）。DataLoader 可用 2 个 worker。
- 收敛判停（`fixed-train-loss-plateau-v2`）：
  - 固定探针：8 个 train 裁块，不增强，256×256。
    `indices = random.Random(17 + 4815162342).sample(range(13440), 8)`；第 slot（0..7）个裁块用 `random.Random(17*1000000007 + 1000000000039 + slot)` 依次抽 y、x。每 200 步在 `model.eval()` + `no_grad` 下算这 8 块的平均训练损失（同第 3 节公式），记为 probe_loss，然后切回 train 模式。
  - 窗口规则：每 1000 步（全局网格）比较两个窗口，即最近 5 个 probe 均值 recent 和前 5 个 probe 均值 old。只有满足 step ≥ 38000 且距离上次 LR 变化 ≥ 2000 步时才检查。判平坦条件为 `old*0.99 < recent <= old*1.01`。
  - 连续 2 次平坦时，LR 乘以 0.25，只降一次；降 LR 后清空窗口重新累计。降 LR 后第一次平坦就停止（`loss_plateau`），取**最后一步权重**（不选 best、不用 EMA）。
  - 上限：48000 步或 4 小时墙钟；到上限按 budget_limited 停止，也用最后权重。
  - 原 R48 实际轨迹：38000 步检查一次平坦，39000 步再次平坦，触发降 LR（从 39001 步起 lr=1.25e-4）；41000 步平坦，停止。共 **41,000 次更新、164,000 个样本**。若你的实现判停点不同，请如实报告，并另跑一个“固定日程”对照：前 39000 步 lr 5e-4，再以 1.25e-4 训练到 41000 步。
- 每 200 步记录 step、训练损失、lr、probe_loss 到 jsonl，并画损失曲线。

## 5. 评测协议（1500 张验证全图）

- `model.eval()`、`no_grad`、FP32，逐帧整图前向（输入 `[1,5,720,960]`，输出 `[1,3,1440,1920]`）。
- 预测先 `clamp(0,1)`，再计算以下指标（不裁边）：
  - `mse = mean((pred-hr)^2)`，`PSNR = 10·log10(1/mse)`，`RMSE = sqrt(mse + 1e-8)`；
  - SSIM：RGB 局部 SSIM，11×11 高斯窗、σ=1.5、valid 卷积（不 padding）、c1=0.01²、c2=0.03²，对所有窗口和通道取平均；
  - LPIPS：整图 alex v0.1（与训练相同的 2x−1 缩放）。
  - 各指标先对每帧计算，再在 1500 帧上取算术平均。
- 目标分数：`J = 0.75·RMSE/0.03 + 0.25·LPIPS/0.10`（用 1500 帧均值），`Q = −20·log10(J)`，**Q 越高越好**。
- GPU 计时：用第 0 帧先做 5 次 warmup 前向；然后每帧做 3 次 `cuda.synchronize` 包住的前向，取 3 次均值作为该帧耗时。报告所有帧的 mean、P95 和 max。原硬门槛是 max ≤ 40.9 ms（在 NVIDIA L20X 上测得），换 GPU 后耗时不可直接比较，请注明本机 GPU 型号。

## 6. 期望结果（原 R48，Pod 上 NVIDIA L20X，torch 2.9.1+cu128）

| PSNR | SSIM | LPIPS | RMSE | J | Q | GPU 帧时 mean / P95 / max |
|---|---|---|---|---|---|---|
| 31.8879 dB | 0.90749 | 0.053255 | 0.026360 | 0.792133 | 2.024038 | 38.695 / 38.770 / 39.845 ms |

参考：同协议下 R49（插入宽度改为 48）得到 Q = 2.0226，两者属于统计持平。从零重训受 GPU、cuDNN 算法和 DataLoader 的非确定性影响，无法逐位一致。若 PSNR 落在 ±0.05 dB 内、Q 落在 ±0.005 内，可视为复现成功；超出时请分析原因，不要调参去凑。

## 7. 建议的验证顺序

1. **先验评测管线**：如果我从 Pod 拷来原权重 `…/runs/evolution_40p9ms/rounds/r0048/checkpoint.pt`（23MB，SHA 前缀 `7e7885c4`；完整目录为 `/public/chenqi/GameIR-RSI-S1S5-RMSE75-LPIPS25-40p9ms-20261207-v7-modulation/runs/evolution_40p9ms/rounds/r0048/`，其中还有 `candidate.json`、`training.json`、`loss.jsonl`、`validation_frames.jsonl`），先检查 state_dict 的键名，映射到你的模型后直接评测。结果应与第 6 节逐帧对上（可用 `validation_frames.jsonl` 逐帧比对 PSNR）。这样可以先排除数据解码、GBuffer 解码和指标实现上的错误。
2. 用 200 步左右的短训练做冒烟测试，确认损失下降、显存够用。**不要用 CPU 训练**，太慢。
3. 再做完整训练（L20X 上约 3~4 小时），完成后跑第 5 节的完整评测，填写对照表：原值、复现值、差值。
4. 最后输出：代码目录结构、运行命令、损失曲线、对照表，以及实现中所有偏离本文的地方（如实列出，不要隐藏）。
