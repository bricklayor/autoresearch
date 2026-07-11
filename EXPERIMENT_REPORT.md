# autoresearch 实验运行报告（CPU 环境）

**日期**：2026-07-11
**分支**：`claude/repo-script-execution-9tv0gq`
**结论（TL;DR）**：仓库中的两个脚本 `prepare.py` 与 `train.py` 均已成功完整运行一遍。在 4 核 CPU（无 GPU）环境下，经过固定 5 分钟训练预算，11.5M 参数的 GPT 模型最终取得 **val_bpb = 2.102363**（验证集每字节比特数，越低越好），训练 loss 从随机初始化的 9.011 降至 5.936。

---

## 1. 运行环境

| 项目 | 值 |
|---|---|
| CPU | Intel(R) Xeon(R) Processor @ 2.80GHz，4 核 |
| GPU | **无**（`nvidia-smi` 不存在） |
| 内存 | 15 GiB |
| 操作系统 | Linux 6.18.5 |
| Python | 3.10.20（由 uv 按 `.python-version` 管理） |
| PyTorch | 2.9.1+cpu |

## 2. 与上游代码的差异（CPU 适配）

上游代码硬性依赖单张 NVIDIA GPU（flash-attn3 内核、`device="cuda"`、pinned memory、`torch.cuda.*` 等），在本环境无法直接运行。因此按照 README「Platform support」一节作者给出的小算力平台官方建议做了最小化适配。**所有改动均为设备自动检测：在有 CUDA 的机器上行为与上游完全一致，仅在无 CUDA 时走 CPU 路径。**

1. **`pyproject.toml`**：PyTorch 依赖索引从 `pytorch-cu128` 切换为 `pytorch-cpu`（CUDA 机器可改回）。
2. **`prepare.py`**：
   - 新增 `DEVICE` 自动检测（cuda / cpu）；
   - CPU 下 `MAX_SEQ_LEN` 2048 → **256**、`EVAL_TOKENS` ~21M → **131072**（README 建议第 3、4 条）；
   - 数据加载器的 pinned memory 与目标设备、`evaluate_bpb` 的 `token_bytes` 设备改为跟随 `DEVICE`。
3. **`train.py`**：
   - flash-attn3 仅在 CUDA 下加载；CPU 下用 `F.scaled_dot_product_attention` 回退实现（含滑动窗口的带状因果掩码支持）；
   - `torch.compile`（模型与 Muon/AdamW 融合步）仅在 CUDA 下启用，CPU 走 eager 模式；
   - CPU 超参覆盖（README 建议第 5、6、7 条）：`DEPTH` 8 → **4**、`WINDOW_PATTERN` "SSSL" → **"L"**、`TOTAL_BATCH_SIZE` 2¹⁹ → **2¹⁴**、`DEVICE_BATCH_SIZE` 128 → **16**；
   - `torch.cuda.synchronize()`、峰值显存统计等 CUDA 调用加设备守卫。

**保持不变**：5 分钟固定训练预算（`TIME_BUDGET=300`）、词表大小 8192、评估指标 `evaluate_bpb` 的计算逻辑、模型结构与优化器（Muon + AdamW）本身。

## 3. 实验步骤

```bash
# 1. 安装依赖（torch 2.9.1+cpu 及其余依赖）
uv sync

# 2. 一次性数据准备：下载数据分片 + 训练 BPE 分词器
uv run prepare.py --num-shards 1

# 3. 运行一次完整训练实验（固定 5 分钟训练预算 + 验证集评估）
uv run train.py > run.log 2>&1
```

说明：`--num-shards 1` 下载 1 个训练分片 + 1 个固定验证分片（各约 89MB），满足分词器训练「至少 2 个分片」的要求，同时节省磁盘与带宽；上游默认是 10 个训练分片。

## 4. prepare.py 运行结果

```
Data: downloading 2 shards (0 already exist)...
  Downloaded shard_06542.parquet      # 固定验证分片，88MB
  Downloaded shard_00000.parquet      # 训练分片，89MB
Data: 2/2 shards ready at /root/.cache/autoresearch/data

Tokenizer: training BPE tokenizer...
Tokenizer: trained in 18.9s, saved to /root/.cache/autoresearch/tokenizer/tokenizer.pkl
Tokenizer: sanity check passed (vocab_size=8192)
Done! Ready to train.
```

## 5. train.py 运行结果

### 模型配置

```
Model config: sequence_len=256, vocab_size=8192, n_layer=4, n_head=2,
              n_kv_head=2, n_embd=256, window_pattern='L'
参数量: 11,534,472（wte 2.10M + value_embeds 4.19M + lm_head 2.10M + transformer 3.15M）
估算 FLOPs/token: 3.46e+07
梯度累积步数: 4（16 行 × 256 token × 4 = 16384 token/优化步）
```

### 训练过程（loss 曲线关键点）

| step | 进度 | smooth loss | 吞吐 (tok/s) |
|---|---|---|---|
| 0 | 热身 | 9.011 | 1,222 |
| 5 | 热身 | 8.249 | 1,585 |
| 10 | 0% | 7.533 | 1,619 |
| 15 | 13% | 7.011 | 1,709 |
| 20 | 29% | 6.653 | 1,641 |
| 25 | 46% | 6.411 | 1,630 |
| 30 | 63% | 6.228 | 1,606 |
| 35 | 80% | 6.096 | 1,732 |
| 41 | 99% | **5.936** | 1,773 |

初始 loss 9.011 与理论值 ln(8192) ≈ 9.011 完全一致，说明初始化正确；前 10 步为热身（不计入 5 分钟预算，与上游排除编译时间的设计一致）。

### 最终汇总（脚本原始输出）

```
---
val_bpb:          2.102363
training_seconds: 306.8
total_seconds:    455.1
peak_vram_mb:     0.0        # CPU 运行，无显存
mfu_percent:      0.01       # 以 H100 峰值算力为基准，CPU 下仅供参考
total_tokens_M:   0.7
num_steps:        42
num_params_M:     11.5
depth:            4
```

## 6. 结果解读

- **val_bpb = 2.102**：模型对验证集文本的压缩率约为每字节 2.1 比特。作为参照，随机初始化模型约为 ~3.1 bpb，而 README/program.md 中 H100 基线约 0.998 bpb——H100 5 分钟能训约 5 亿 token，本次 CPU 只训了 70 万 token（约为其 1/700），差距完全符合预期。
- **5 分钟预算机制正常工作**：训练在第 42 步、累计 306.8 秒时停止（每步约 10 秒，最后一步会略微超出 300 秒属正常）；学习率按进度正常执行了 warmdown（lrm 1.00 → 0.02）。
- **整条流水线验证通过**：数据下载 → BPE 分词器训练 → 最佳适配打包数据加载 → Muon+AdamW 训练 → BPB 评估，全链路在 CPU 上无崩溃跑通，退出码 0。

## 7. 复现方法

在本分支（`claude/repo-script-execution-9tv0gq`）上直接执行第 3 节的三条命令即可。若在 NVIDIA GPU 机器上复现上游原始行为，只需把 `pyproject.toml` 中的 torch 索引改回 `https://download.pytorch.org/whl/cu128` 并重新 `uv sync`——代码中的设备检测会自动恢复上游全部默认配置（DEPTH=8、序列长 2048、flash-attn3、torch.compile 等）。
