# GameIR-SR-Models

本仓库收录 GameIR ×2 超分实验的两个核心模型代码与结果摘要（均由本机 `D:\SR\代码` 打包源码解压整理）：

## 目录概览

- **`R48_EDSR_UNetInsert_GBuffer/`**：GameIR ×2 S1–S5 实验最终最优父代 **R48**（`r48_s4_unet_insert_w32_b2_after11`）
  - 架构：EDSR（width=64，22 块，res_scale=0.25）+ 第 11 块后 `UNetInsert`（width=32，2 块）+ Head GBuffer 引导（depth RGB24 + seg 8 维嵌入），参数量 **1,930,595**
  - L20X 验证集（1500 帧）指标：PSNR **31.8879 dB**、SSIM **0.90749**、LPIPS **0.053255**、RMSE **0.026360**、J **0.792133**、**Q = 2.024038**，GPU max **39.845 ms**（≤ 40.9 ms 门槛）
  - 包含 `standalone/`（独立可运行训练与评测工程）、`original_source/`（Pod v7 原始源码）、`results_summary/`（原始结果与 loss 曲线）及 `R48_REPRO_PROMPT.md`
- **`ShiftLUT-Small/`**：ShiftLUT-Small 网络训练、转 LUT 与 GameIR 评测/基准代码
  - 包含 `code_rmse75_lpips25/`、`code_mse_original/` 与 `results_summary/`
