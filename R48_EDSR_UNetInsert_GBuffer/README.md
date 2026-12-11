# R48 最优模型代码包（EDSR + U-Net 插入 + GBuffer 引导，GameIR ×2 SR）

本压缩包包含 GameIR ×2 超分 S1–S5 实验的最终最优父代 **R48**（`r48_s4_unet_insert_w32_b2_after11`）的**独立可运行代码**、**原始实验源码**、**复现 Prompt** 以及 **R48 结果摘要**。

## 1. 目录结构

- `standalone/`：独立可运行 PyTorch 工程（零依赖原 RSI 调度器，可直接用于本机训练和评测，且模型 `state_dict` 键名与 Pod 原 `checkpoint.pt` 100% 一致，可 `strict=True` 加载）：
  - `model.py`：EDSR（width=64，22 块，res_scale=0.25，×2）+ 第 11 块后 UNetInsert（width=32，2 块，零初始化融合）+ Head 零初始化 GBuffer 引导（depth RGB24 对数编码 + seg 8 维嵌入），参数量 **1,930,595**。
  - `data.py`：GameIR ×2 RGB + RGBA GBuffer（`.depth.png` / `.seg.png`）解码、确定性裁块采样器与固定 8-crop 训练探针。
  - `loss.py`：`rmse_lpips_75_25` 复合损失（0.75·RMSE/0.03 + 0.25·LPIPS/0.10）及 Alex LPIPS v0.1 加载。
  - `metrics.py`：RGB 局部 SSIM（11×11 高斯窗、σ=1.5、valid 卷积）。
  - `convergence.py`：`FixedTrainingProbeStopper`（`fixed-train-loss-plateau-v2`）。
  - `train.py`：从零训练脚本（支持单卡或 `torchrun` DDP，支持原动态判停和 `--fixed-schedule` 39000+2000 固定日程）。
  - `eval.py`：1500 帧完整验证与同步 GPU 计时脚本（5 warmup + 每帧 3 次同步前向）。
  - `config_r48.json`：R48 模型与训练完整配置。
- `original_source/`：Pod 最终版本 `v7-modulation` 中与 R48 直接相关的原始 `qrisp_sweep` 源码文件（逐字节保留，供溯源核对）。
- `results_summary/`：Pod 上 R48 的原始配置文件与结果摘要（`candidate.json`、`training.json`、`evaluation.json`、`training_probe.json`、`metrics_summary.json`、`loss.svg`）。
- `R48_REPRO_PROMPT.md`：给本机 AI 从零复现 R48 的完整 Prompt。

## 2. 原 R48 实测结果（NVIDIA L20X，torch 2.9.1+cu128，41,000 次更新）

| 指标 | 数值 |
|---|---|
| 参数量 | 1,930,595 |
| PSNR | 31.8879 dB |
| SSIM | 0.90749 |
| LPIPS (Alex v0.1, 全图) | 0.053255 |
| RMSE | 0.026360 |
| J (`0.75·RMSE/0.03 + 0.25·LPIPS/0.10`) | 0.792133 |
| **Q (`-20·log10 J`)** | **2.024038** |
| GPU 帧时 mean / P95 / max | 38.695 / 38.770 / 39.845 ms（≤ 40.9 ms 门槛） |

## 3. 快速使用（`standalone/`）

```bash
# 1) 验证模型结构与参数量（应输出 1,930,595）
python standalone/model.py

# 2) 用已有 checkpoint.pt 验证 1500 帧指标与本机 GPU 耗时
python standalone/eval.py \
  --manifest /path/to/prepared-val1500-v1/dataset_manifest.json \
  --data-root /path/to/prepared-full-v1 \
  --checkpoint /path/to/r0048/checkpoint.pt \
  --output-dir ./out_eval \
  --allow-lpips-download

# 3) 从零训练（单卡 batch 4；或用 torchrun --nproc_per_node=2 跑 2 卡 DDP）
python standalone/train.py \
  --manifest /path/to/prepared-val1500-v1/dataset_manifest.json \
  --data-root /path/to/prepared-full-v1 \
  --output-dir ./out_train \
  --allow-lpips-download
```

> 原始权重在 Pod：`/public/chenqi/GameIR-RSI-S1S5-RMSE75-LPIPS25-40p9ms-20261207-v7-modulation/runs/evolution_40p9ms/rounds/r0048/checkpoint.pt`（23MB，SHA256 `7e7885c40e4b85fe6d14c277029c625d93b1764b7c56cd933e3b364558eb55f5`）。
