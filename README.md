# VeriLoRA ZK Training

本目录是从现有 CertLoRA/V-LoRA 原型中独立整理出的“可验证 LoRA 微调”实现。
它只保留训练计算的证明链，不包含梯度裁剪、噪声采样、隐私会计或其他差分隐私组件。

## 验证范围

单次训练步覆盖：

1. LLaMA-7B 形状单层的 RMSNorm、注意力、RoPE、causal Softmax 和 SwiGLU 前向关系；
2. 上述算子的反向传播关系；
3. V 投影上的 LoRA `A/B` 前向增量；
4. LoRA 批梯度 `dA/dB`；
5. 学习率缩放、定点重缩放与 SGD 参数更新；
6. 旧参数、梯度、更新步、新参数及关键低秩 witness 的承诺与打开。

矩阵关系使用 Sumcheck，逐元素乘法使用 Hadamard Sumcheck，离散非线性与
范围关系使用 Lookup，定点除法使用商余关系，线性等式使用随机点 MLE 检查。

| 能力 | 当前状态 |
|---|---|
| 单层前向、反向和 SGD 更新 | 进程内实现 |
| Fiat–Shamir 消息绑定 | 部分实现；关系张量摘要、轮消息与求值已吸收，独立可检查的承诺仍未覆盖所有张量 |
| Transcript 记录 | 可选导出与跨进程重放；可独立检查原有 12 个打开，以及 SGD 更新、学习率乘法和重缩放代数等式的 12 个打开；记录不是整步训练证明 |
| 独立 verifier 与 proof 序列化 | 多线性打开、线性相等、Hadamard 与单独的 range lookup 可跨进程验证；完整训练步未实现 |
| 计算绑定承诺 | 未实现独立生成器的安全设置 |
| 零知识 | 未实现 |

## 系统要求

- Linux x86-64
- NVIDIA GPU 与兼容驱动
- CUDA/NVCC
- C++14 标准库（SHA-256 实现在 `src/sha256.hpp`，无需 OpenSSL）
- GNU Make

默认目标架构为 `sm_80`。其他 GPU 可通过 `ARCH` 覆盖。

## 构建与运行

```bash
make -j2
./build/verilora-zk-training 1 64
```

成功运行必须输出：

```text
VERILORA_ZK_TRAINING_ACCEPT
```

支持的固定配置为 `B=1/2`、`S=64`、LoRA rank 8：

```bash
./build/verilora-zk-training 2 64
```

可选导出 transcript 记录供独立进程重放（这不是完整 proof）：

```bash
./build/verilora-zk-training 1 64 --trace results/training-b1.trace
./build/verilora-replay-transcript results/training-b1.trace
./build/verilora-replay-transcript results/training-b1.trace --check-openings
./build/verilora-replay-transcript results/training-b1.trace --check-update
```

格式和验证边界见 [docs/TRANSCRIPT_TRACE_FORMAT.md](docs/TRANSCRIPT_TRACE_FORMAT.md)。

## 静态发布检查

不需要 GPU：

```bash
scripts/check-release.sh
```

该检查会验证发布文件、脚本语法、Makefile 依赖图、匿名性边界，并确认目录中
不存在差分隐私实现关键词或被排除的旧模块。

## 负向测试

```bash
scripts/run-tamper-tests.sh
```

脚本注入前向、非线性、参数更新和承诺篡改。每个用例都应输出
`VERILORA_ZK_TRAINING_REJECT` 并返回状态码 2。

## 可选真实权重

默认使用确定性的合成张量，不需要下载模型。若已有兼容的 Llama-2-7B
layer-0 Q16 权重目录，可设置：

```bash
VERILORA_WEIGHT_DIR=/path/to/q16-layer0 \
VERILORA_MODEL_REVISION=<40-hex-revision> \
VERILORA_MODEL_DIGEST=<64-hex-digest> \
./build/verilora-zk-training 1 64
```

## 重要边界

这是研究原型，而不是生产级零知识证明系统：

- 大部分关系仍由同一进程检查；SGD 更新、学习率乘法、重缩放代数等式及 24 个打开可由独立重放器检查；
- 完整训练步的 proof 尚未序列化供独立 verifier 重放；
- 多线性打开、线性相等、Hadamard 与 range lookup 的单独文件格式与验证程序已实现，但尚未接入训练步证明；
- 当前承诺没有随机盲因子；
- 承诺生成器由公开标量乘同一个曲线点得到，尚不具备标准独立生成器所需的绑定保证；
- Sumcheck 没有零知识 mask。

挑战标量现在由两个 SHA-256 块拼成 512 位整数再对原 BLS12-381 标量域阶取模；
这改变挑战的抽样分布，但不改变域常量、定点尺度或 lookup 范围。

当前 transcript 在矩阵、Hadamard、线性、加法、转置、RoPE 等关系的首个挑战前
吸收相关张量的 SHA-256 摘要；还吸收矩阵与 Hadamard sumcheck 的轮多项式及终值、lookup 的
查询/输出摘要、multiplicity、轮多项式和终点标量、rescale 的商余摘要与随机点求值、
线性/加法/转置/RoPE/更新随机点求值，以及现有 16 个曲线承诺和 24 份打开证明。
这些曲线承诺在对应张量的关系挑战前吸收。基础权重与其余中间张量
仅有进程内计算的摘要，尚无可供独立 verifier 检查的前置曲线承诺；因此
WP1 的可独立验证绑定目标尚未完成。

因此本目录证明的是所列训练关系的可验证执行，不应表述为完整零知识协议。
更详细的关系映射见 [docs/ZK_TRAINING_SCOPE.md](docs/ZK_TRAINING_SCOPE.md)。
