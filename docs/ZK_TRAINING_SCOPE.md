# 可验证 LoRA 训练关系映射

## 数据流

```text
输入与冻结权重
  -> RMSNorm
  -> Q/K/V 投影 + V-LoRA(A,B)
  -> RoPE -> causal attention -> O 投影
  -> RMSNorm -> SwiGLU MLP
  -> 反向传播
  -> dA / dB
  -> 学习率缩放与定点重缩放
  -> A_next / B_next
  -> 参数、梯度、更新步与关键 witness 承诺打开
```

## 主张—实现—证据

| ID | 训练主张 | 实现位置 | 主要验证原语 |
|---|---|---|---|
| C1 | LoRA 前向增量等于 `(X A^T) B^T` 并正确加入 V 投影 | `src/verilora-zk-training.cu` 中 `LoRA-L`、`LoRA-delta`、`V-add` | 矩阵 Sumcheck、MLE 加法、转置关系 |
| C2 | 注意力、RMSNorm、RoPE、Softmax、SwiGLU 的前向关系一致 | 同一主程序的 forward 段 | 矩阵/Hadamard Sumcheck、Lookup、Rescale、MLE |
| C3 | 反向传播产生与前向图一致的 `dA/dB` | 同一主程序的 backward 段 | 矩阵/Hadamard Sumcheck、Lookup、Rescale、MLE |
| C4 | SGD 更新满足 `A_next=A-rescale(lr*dA)` 与 `B_next=B-rescale(lr*dB)` | 同一主程序的 update 段 | 标量乘法检查、Rescale 商余证明、随机点 MLE |
| C5 | 参数、梯度、更新步、新参数和低秩 witness 的当前承诺及打开关系（生成器尚不具计算绑定保证） | 同一主程序的 commitment/opening 段 | multilinear commitment opening |

## 文件职责

- `src/verilora-zk-training.cu`：训练图、witness 构造、关系调用、更新和输出。
- `src/zkfc.*`：矩阵/内积 Sumcheck。
- `src/zk-relations.*`：Hadamard、线性、二值和 radix/Lookup 通用关系。
- `src/tlookup.*`：Lookup argument。
- `src/rescaling.*`：定点重缩放商余关系。
- `src/commitment.*`、`src/multilinear-opening.*`：张量承诺与多线性打开。
- `src/proof-transcript.*`：Fiat–Shamir transcript。
- `src/verify-timing.*`：进程内 verifier 判定计时。
- `src/opening-file.*`、`src/verilora-verify-opening.cu`、
  `src/verilora-verify-linear.cu`、`src/verilora-verify-hadamard.cu`、
  `src/verilora-verify-lookup.cu`：独立进程验证单个多线性打开、线性相等、
  Hadamard 或 range lookup 关系；尚未覆盖整步训练证明。
  文件格式见 [OPENING_FILE_FORMAT.md](OPENING_FILE_FORMAT.md) 与
  [HADAMARD_FILE_FORMAT.md](HADAMARD_FILE_FORMAT.md)。

当前承诺生成器可由公开标量重现，生成器之间的离散对数关系可知；
因此现有承诺不能作为独立生成器的计算绑定承诺来主张安全性。
Transcript 已吸收轮多项式、lookup 消息、rescale 商余、随机点求值、
16 个曲线承诺及其 24 份打开证明；这些承诺已前移到对应关系挑战之前。
独立重放器可检查这些打开、SGD 的 `next = old - step`、
`raw = learning_rate * gradient` 和 `raw = 65536 * step + remainder` 等式。
余数范围仍未独立验证，因此不能声称已验证完整重缩放关系。
Lookup 终点的五个标量已写入 transcript，并由只读取标量的函数检查终点等式；
独立重放器仍未把这些标量与查询、multiplicity 的承诺打开绑定。
矩阵、Hadamard、线性、加法、转置、RoPE 关系的张量 SHA-256 摘要也在首个
挑战之前吸收。基础权重和其余中间张量尚未具备独立可检查的前置曲线承诺；
这些进程内摘要不构成独立 verifier 的证明输入。

## 明确不在本目录中的组件

为避免把研究目标混在一起，本目录不携带原实现中的隐私增强训练链。目录的发布
检查会拒绝旧的采样表、噪声接口和裁剪模块文件。

## 验收标准

1. `scripts/check-release.sh` 通过；
2. CUDA 环境从零 `make -j2` 通过；
3. `B=1,S=64` 与 `B=2,S=64` 均输出 `VERILORA_ZK_TRAINING_ACCEPT`；
4. `scripts/run-tamper-tests.sh` 的所有注入均被拒绝；
5. 输出明确报告 `independent_verifier=false` 和 `proof_serialized=false`，不得把
   进程内判定误称为独立 verifier。
