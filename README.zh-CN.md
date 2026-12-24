# VeriLoRA ZK Training

[![English](https://img.shields.io/badge/English-lightgrey)](README.md) [![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-blue)](README.zh-CN.md)

本仓库是 VeriLoRA 可验证 LoRA 微调的 CUDA/C++ 研究原型（BLS12-381），在 NDSS 2026 论文 *VeriLoRA: Fine-Tuning Large Language Models with Verifiable Security via Zero-Knowledge Proofs* 的公开代码基础上补全和升级。论文发布时的原始代码保留在标签 `ndss2026-release`。

`main` 分支提供：单个微批的单元证明（单层到全 $L$ 层、交叉熵、反向至 LoRA `dA`/`dB`）、盲化承诺与完整零知识（`VLUNIT v1.0–v1.3`）、外部承诺绑定、纯 CPU 独立验证器和数值规范。

本仓库只证明单个微批内的计算，不证明跨训练步的参数更新。本仓库不包含梯度裁剪、噪声采样、隐私会计或其他差分隐私组件。

**是不是零知识？** 只有 `VLUNIT v1.3` 是。`v1.2` 的承诺具有隐藏性，但证明不是零知识；`v1.0` 和 `v1.1` 可以独立验证，但既不隐藏也不是零知识。详见[能力表](#能力表)。

## 验证范围

### 1. 单层单元证明（`VLUNIT v1.0`，S1 已完成）

`verilora-prove-unit` 与纯 CPU 独立验证器 `verilora-verify-unit` 覆盖 LLaMA-7B 形状单层的完整前向与反向关系（**不含 C4 SGD 参数更新**，参数更新与跨步链接不在单元证明范围内）：

1. 输入/后注意力 RMSNorm、Q/K/V/O 投影、RoPE、causal Softmax 与 SwiGLU MLP 前向关系；
2. 上述算子的反向传播关系；
3. V 投影上的 LoRA `A/B` 前向增量；
4. LoRA 批梯度 `dA/dB` 与向下游传递的输入梯度 `dX`。

所有 17 个边界张量与全部中间操作数张量（`B=1, S=64` 共 2,963 个张量、4,591 条记录、1,645 个关系；`B=2, S=64` 调度共 5,555 个张量、8,655 条记录）均在对应关系首个挑战前完成 BLS12-381 G1 曲线承诺并吸收进 Fiat–Shamir transcript，全部多线性求值打开采用标准求值绑定 Bulletproofs/Hyrax IPA。格式规范见 [docs/UNIT_PROOF_FORMAT.md](docs/UNIT_PROOF_FORMAT.md)，关系清单见 [docs/RELATION_INVENTORY.md](docs/RELATION_INVENTORY.md)。

### 2. 小模型多层端到端单元证明（`VLUNIT v1.1`，S2 已通过闸门）

`verilora-prove-unit --v11` 与纯 CPU 流式独立验证器 `verilora-verify-unit` 在保持 `VLUNIT v1.0` 完全兼容的前提下，扩展为全层端到端微批单元证明（仍不含 C4 SGD 更新）：

1. 词嵌入矩阵行选择打开；
2. 全部 $L$ 层前向与反向传播（逐层在 GPU 仅驻留单层权重，层间边界激活与边界梯度保存在主机内存、不落磁盘，相邻层通过统一边界承诺标识衔接）；
3. 末层 RMSNorm、32k 词表输出头矩阵 Sumcheck、交叉熵损失（分段指数与对数查表，Q20 词表概率与 `softmax - one-hot` logits 梯度、Q16 标量平均损失 `loss_mean_q`）；
4. 全部 9 张扩展公开查找表（详见 [docs/NUMERIC_SPEC.md](docs/NUMERIC_SPEC.md)）与各层 LoRA 梯度 `dA`/`dB`。

已在 24 层全量真实权重 `Sheared-LLaMA-1.3B`（`B=1, S=64, D=2048, FF=5504, H=16, HD=128, R=8, V=32000`；`44,293` 个张量、`67,550` 条记录、声明 `53,809,528 B`（`51.3 MiB`）、证明 `598,204,404 B`（`570.5 MiB`）、`0` 次查表越界）上完成完整 S2 闸门验收：双次证明逐字节一致、独立 24 层 int64 oracle 0 误差、全 25 层边界激活及 24 层 `dA`/`dB` 浮点对照全部满足 [docs/NUMERIC_SPEC.md](docs/NUMERIC_SPEC.md) §5.2 阈值（`loss_rel=4.44e-4`、`H[24]=6.53e-4`、`max(H[0..24])=9.01e-4`、`dA worst=4.64e-2 / min cos=0.9989`、`dB worst=4.04e-2 / min cos=0.9992`）、纯 CPU 零 CUDA 流式验证 `ACCEPT`（峰值 RSS `516.7 MiB`），以及 10 项 24 层真实证明定向篡改与 35 项合成多层端到端篡改全拒。格式扩展见 [docs/UNIT_PROOF_FORMAT_V1_1.md](docs/UNIT_PROOF_FORMAT_V1_1.md)，模型选型见 [docs/S2_MODEL_SELECTION.md](docs/S2_MODEL_SELECTION.md)。

### 3. 盲化承诺、零知识打开与外部承诺绑定（`VLUNIT v1.2`，S3 已通过闸门）

`verilora-prove-unit --v12`、`verilora-commit-base`、纯 CPU 承诺工具 `verilora-commit-ext` 与纯 CPU 独立验证器 `verilora-verify-unit` 在保持 `VLUNIT v1.0` / `v1.1` 完全向后兼容的前提下，实现 Stage S3（T3.1–T3.4）外部承诺绑定与承诺隐藏性：

1. **无存储确定性盲化承诺与盲化零知识打开（T3.1）**：采用 RFC 2104 `HMAC-SHA256` 域分隔 PRF（512 位宽约简至 $\mathbb{F}_r$）与冻结安全盲化基点 $H_{\text{blind}}$（suite-1 `"hyrax-blind"`）为全部边界、中间张量与内联 lookup 逆向量生成行盲因子；全部多线性求值打开升级为带末轮 Okamoto 零知识步的盲化 Bulletproofs/Hyrax IPA（固定 `192 + 192 * d` 字节），保持随机批量合并 MSM 验证。
2. **四类外部承诺绑定（T3.2–T3.4）**：
   - **一次性底座权重承诺存档（`VLUBASE`，`build/verilora-commit-base`）**：离线生成并复用全部 $9L+3$ 底座张量行承诺（24 层真实权重 `Sheared-LLaMA-1.3B` 共 219 个张量、存档 `53,488,332 B` / `51.0 MiB`）；单元证明直接复用存档点，不重复计算底座承诺。
   - **数据集承诺与行选择打开（`VLUDATA` 与 `REC_DATASET_ROW_SELECT 0x0E`）**：用户侧生成公开数据集承诺 $C_D$，单元证明在阶段 0 首个记录按公开样本索引打开 $C_D$ 并校验与声明 `(token_ids, targets)` 的 MLE 一致。
   - **按层分块 LoRA 状态与缩放梯度承诺（`VLULORA` / `VLUBND`）**：沿用 `LAYOUT_FLAT_FOLDED`（`R=8, D<=4096` 时每矩阵 1 个 G1 点），训练方用 `verilora-commit-ext commit-lora` 发布状态承诺 $c^S_{i-1}$ 与缩放梯度承诺 $c^G_{i,j} = [\kappa_i] c^g_{i,j}$，用 `verilora-commit-ext make-bundle` 组成单元绑定包 `VLUBND`；`verilora-verify-unit --base-commit ... --dataset-commit ... --audit-bundle ...` 核对单元证明声明与这三份外部承诺一致。
   - **高精度状态桥（v1.3 可选标志 `kUnitFlagStateRescale`，`--state-shift e`）**：外部承诺的 LoRA 状态可为 $Q(16+e)$ 的高精度整数 $S$；证明中每层以两条标准重缩放证明电路使用的 Q16 矩阵恰为 $\text{centered\_div}(S, 2^e)$（见 `docs/UNIT_PROOF_FORMAT_V1_3.md` 第 6 节）。已测：2 层合成模型 $e=16$ 端到端（含 7 个拒绝用例）与 1.3B 形状 2 层单元证明；并在 24 层真实权重 `Sheared-LLaMA-1.3B` 上以 $e=16$ 完成一次出证与纯 CPU 验证（`67,849` 条记录，出证 `2,919 s`，验证 `157 s`，单次运行，非正式基准）。该次输入状态的取整余数为零（$A$）或取整后全为零（$B$），非平凡取整只由合成用例覆盖。
3. **端到端测试。** `scripts/test-unit-ext-e2e.py` 在 2 层合成权重（`S=4, D=16, V=6`）上跑通底座承诺 → 数据集承诺 → LoRA 承诺 → 绑定包 → 出证 → 纯 CPU 验证（批量与非批量 IPA），检查同输入证明逐字节一致，并检查伪造梯度承诺、错误样本索引、他人数据集承诺、绑定包配对错误与证明字节翻转五类拒绝；另跑一次不带外部承诺的独立证明。v1.2 与 v1.3 均已通过（`sm_80`）。

### 4. 完整零知识与 7B 32 层规模实测（`VLUNIT v1.3`，S4 达成闸门）

`verilora-prove-unit --v13`、`verilora-commit-base --v13`、`verilora-commit-ext commit-dataset --v2` 与纯 CPU 流式零 CUDA 独立验证器 `verilora-verify-unit` 在保持 `VLUNIT v1.0–v1.2` 向后兼容的基础上，完成 Stage S4（T4.1–T4.4）：

1. **Libra Sumcheck 掩码与 Blind-Claim 零知识原语（T4.1）**：全部矩阵、Hadamard、查表与填充零掩码 Sumcheck 均加入独立 Libra 掩码多项式 $g(X)$ 并经 `BatchPoK2Base`、`PedersenMulProof`、`SchnorrH` 与 Blind-Claim ZK-IPA 闭合；声明中移除明文 `token_ids`、`targets` 与 `loss_mean_q`，强制使用带密钥 `VLUDATA\x02` 与私有 one-hot 矩阵乘取代 `0x0D` 明文行选择。
2. **零知识论证文档（T4.2）**：[docs/ZK_ARGUMENT.md](docs/ZK_ARGUMENT.md) 逐项盘点验证器完整视图并给出 ROM 在线模拟器、跨单元组合前提与中止/可靠性界。
3. **32 层全量真实权重 `LLaMA-2-7B` 端到端实测与 T4.4 分项计时（T4.3 / T4.4）**：支持 32k 词表嵌入与输出头自动 2-shard 切分（每片 $16384 \times 4096 = 2^{26}$）。离线 2-shard `VLUBASE`（293 张量、`132,135,115 B` / `126.01 MiB`）经纯基础设施工期优化（全版本 `cmp -s` 逐字节一致）由 `4,798.11 s` 加速至 **`229.69 s`（`20.89×`）**。复用 `VLUBASE` 的 32 层全量真实权重 `LLaMA-2-7B` 在 **`S=64`** 与协议上限 **`S=512`** 双档均端到端 `ACCEPT`（均为 `161,165` 帧、`105,093` 张量、`0` 次查表越界）：
   - **`S=64`**：完整零知识出证 **`9,300.30 s`**（峰值显存 `11,296.94 MiB` / `11.03 GiB`、声明 `126.43 MiB`、证明 `1.53 GiB`），跨机纯 CPU 零 CUDA 独立验证 `ACCEPT`（**`299.76 s` / `5.00 min`**、峰值 RSS **`910.63 MiB`**；共享宿主机同机纯 CPU `663.59 s`），且 7 项 32 层 `1.53 GiB` 证明定向篡改全部返回精确拒绝码；4×7 分项计时 JSON 显示 `opening` 占 `67.64%`、`commit` 占 `27.47%`、`sumcheck` 仅占 `0.45%`。
   - **`S=512`（协议最大序列长度）**：完整零知识出证 **`19,250.14 s`**（峰值显存 `11,566.88 MiB` / `11.30 GiB`、声明 `129.22 MiB`、证明 **`5.72 GiB`**，流式验证器平稳突破 4 GiB 门槛），共享宿主机纯 CPU 零 CUDA 独立验证 `ACCEPT`（**`1,955.85 s` / `32.60 min`**）；4×7 分项计时显示 `commit` 占 `46.74%`、`opening` 占 `43.31%`、`sumcheck` 仅占 `0.37%`（8× token 数仅需 2.07× 出证时间）。
   - 同时 `S=64, 128, 256, 512` 四档 32 层 `--oracle-only` 全部 `0` 越界。格式规范见 [docs/UNIT_PROOF_FORMAT_V1_3.md](docs/UNIT_PROOF_FORMAT_V1_3.md)。

### 5. 旧单层训练步入口（`verilora-zk-training`，保留未删）

保留原有含 C4 SGD 参数更新（学习率缩放、定点重缩放与 `A/B` 参数更新）的进程内实现，以及可选的 transcript 导出与纯 CPU 重放工具（`verilora-replay-transcript`）。矩阵关系使用 Sumcheck，逐元素乘法使用 Hadamard Sumcheck，离散非线性与范围关系使用 Lookup，定点除法使用商余关系，线性等式使用随机点 MLE 检查。

## 能力表

| 能力 | 当前状态 |
|---|---|
| 单层前向和反向 | **可独立验证；非零知识**（`VLUNIT v1.0`：`build/verilora-prove-unit` 输出版本化 `VLUSTM`/`VLUPRF` 文件，纯 CPU 无 GPU 依赖的 `build/verilora-verify-unit` 独立重放验证；覆盖 LLaMA-7B 形状单层前向与反向至 LoRA `dA`/`dB`，不含 C4 SGD 更新） |
| 单层前向、反向和 SGD 更新（旧入口） | 进程内实现（`build/verilora-zk-training`，保留）；可选 transcript 导出与纯 CPU 跨进程重放（`build/verilora-replay-transcript`：默认模式仅重算 Fiat–Shamir transcript，`--check-openings` 检查 12 个基础旧打开，`--check-update` 检查全部 24 个旧打开及 SGD 更新代数等式；**旧多线性打开协议不具备求值绑定性**，且 trace 不是整步训练证明） |
| Fiat–Shamir 与曲线承诺绑定 | `VLUNIT v1.0` 单层与 `VLUNIT v1.1` 多层全覆盖：全部边界与中间操作数张量在对应关系首个挑战前完成 G1 曲线承诺并吸收，所有轮多项式、声称求值、lookup 消息与打开均纳入确定性 SHA-256 Fiat–Shamir transcript；旧入口仅对部分张量使用曲线承诺，其余中间张量为进程内摘要 |
| 计算绑定生成元与求值绑定打开 | 已实现 suite-1（`sha256-tai-cofactor-v1`）hash-to-curve 加余因子清零独立安全生成元，并在全部群元素反序列化、独立验证入口及 `verilora-replay-transcript` 的 `--check-openings` / `--check-update` 语义校验模式中强制 BLS12-381 规范编码、在曲线与主子群校验（重放器默认模式仅按不透明事件字节重算 transcript）；`VLUNIT v1.0` / `v1.1` 单元证明全程采用标准求值绑定 Bulletproofs/Hyrax IPA（旧独立验证程序 `verilora-verify-opening/linear/hadamard/lookup` 及 `verilora-replay-transcript` 仍沿用不具备求值绑定性的旧打开协议） |
| 多层端到端、真实权重与交叉熵损失（S2） | **可独立验证；非零知识**（`VLUNIT v1.1`：`build/verilora-prove-unit --v11` 与纯 CPU 流式无 GPU 依赖的 `build/verilora-verify-unit` 已在 24 层全量真实权重 `Sheared-LLaMA-1.3B`（`B=1, S=64, V=32000`，`67,550` 条记录、`44,293` 个张量、`0` 次查表越界）通过 S2 闸门：双次证明逐字节确定、独立 int64 oracle 0 误差、全 25 层边界激活及 24 层 `dA`/`dB` 浮点对照满足 `docs/NUMERIC_SPEC.md` §5.2 阈值、纯 CPU 验证 `ACCEPT` 且 10 项 24 层定向篡改与 35 项合成多层篡改全拒；`compute-sanitizer` 在 S1 单层 `sm_120` 完整运行；S2 多层路径已在 `sm_80` 小规模复验（范围见 [动态检测状态](#动态检测状态)）；**未盲化、非零知识**） |
| 盲化承诺 / 隐藏性（S3） | **承诺隐藏；证明本身尚非零知识**（`VLUNIT v1.2`：`build/verilora-prove-unit --v12`、`build/verilora-commit-base`、纯 CPU 零 CUDA 的 `build/verilora-commit-ext` 与 `build/verilora-verify-unit` 已实现无存储 PRF 行盲化承诺、盲化 ZK-IPA 打开、一次性 `VLUBASE` 底座存档、公开 `VLUDATA` 与 `REC_DATASET_ROW_SELECT`、按层平折 LoRA 状态/梯度承诺与单元绑定包；端到端测试见 `scripts/test-unit-ext-e2e.py`；Sumcheck 轮多项式与声称求值尚未加 Libra 掩码，故**尚非完整零知识**；`compute-sanitizer` 在 S2/S3 多层路径仅有 `sm_80` 小规模结果（范围见 [动态检测状态](#动态检测状态)）） |
| 零知识 / Sumcheck 掩码与 7B 规模（S4） | **零知识**（`VLUNIT v1.3`：`build/verilora-prove-unit --v13`、`build/verilora-commit-base --v13`、`build/verilora-commit-ext commit-dataset --v2` 与纯 CPU 零 CUDA 的 `build/verilora-verify-unit` 已实现 Libra Sumcheck 掩码、Blind-Claim ZK-IPA、私有微批/损失与带密钥 `VLUDATA\x02`、2-shard 32k 词表切分及 4×7 计时 JSON；已在 32 层全量真实权重 `LLaMA-2-7B` 的 `S=64`（证明 `1.53 GiB`、显存 `11.03 GiB`、出证 `9,300.30 s`、跨机纯 CPU 验 `299.76 s` / RSS `910.63 MiB`）与协议上限 `S=512`（证明 `5.72 GiB`、显存 `11.30 GiB`、出证 `19,250.14 s`、纯 CPU 验 `1,955.85 s`）双档中实测 `ACCEPT`；完整验证者视图与 ROM 模拟器论证见 [docs/ZK_ARGUMENT.md](docs/ZK_ARGUMENT.md)；前提边界：依赖按运行隔离的高熵私钥与标准 DLog/ROM 假设，公开规格/样本行号/运行耗时属公开视图，`compute-sanitizer` 动态检测仅有 `sm_80` 小规模多层结果，尚无真实权重与 32 层规模结果（范围见 [动态检测状态](#动态检测状态)）） |

## 系统要求

- **证明端（GPU）**：Linux x86-64、NVIDIA GPU 与兼容驱动、CUDA/NVCC、GNU Make、Python 3
- **独立验证端（纯 CPU）**：Linux x86-64、支持 C++14 的 `g++`、GNU Make（**无需 NVIDIA GPU 或 CUDA 运行时**；SHA-256 实现在 `src/sha256.hpp`，无需 OpenSSL）

默认 CUDA 目标架构为 `sm_80`。其他 GPU 可通过 `ARCH` 覆盖（例如 `ARCH=sm_120`）。

## 构建与运行

### 单层单元证明与纯 CPU 独立验证（`VLUNIT v1.0`）

```bash
# 构建 GPU 证明器与纯 CPU 独立验证器
make -j2 ARCH=sm_80 build/verilora-prove-unit build/verilora-verify-unit

# 准备输出目录并生成单层单元声明与证明文件（支持 B in {1, 2}, S=64）
mkdir -p results
./build/verilora-prove-unit 1 64 \
  --statement results/unit-b1.vlustm \
  --proof results/unit-b1.vluprf

# 纯 CPU 独立验证（零 GPU/CUDA 依赖，可在无 GPU 机器上单独执行 make build/verilora-verify-unit 后运行）
CUDA_VISIBLE_DEVICES="" ./build/verilora-verify-unit \
  results/unit-b1.vlustm \
  results/unit-b1.vluprf
```

成功运行分别输出：

```text
UNIT_PROVE_ACCEPT batch_size=1 seq_len=64 layer_start=0 records=4591 ...
UNIT_PROOF_ACCEPT verify_s=... records=4591 transcript_digest=0x...
```

验证器默认启用 IPA 合并批量验证，可附加 `--no-batch-ipa` 切换为逐条立即验证；任何编码、曲线/子群、帧结构、transcript 或关系校验失败均输出单行 `UNIT_PROOF_REJECT <ERR_CODE> ...` 并返回状态码 2。

### 导出真实 LLaMA 权重

证明器读取 Q16 整数权重。`scripts/export-q16-weights.py` 把本地的 Hugging Face LLaMA 检查点（单文件或分片，`.safetensors` 或 `.bin`）转换成该格式，并打印对应的证明器参数（含 `--model-digest`）：

```bash
python3 scripts/export-q16-weights.py \
  --model-dir models/Sheared-LLaMA-1.3B \
  --out-dir weights/sheared-1.3b-q16
```

想快速试跑，可以只导出前几层。`--text-file` 会同时写出 token 和 target 文件：

```bash
# 前 2 层，token 取自你自己的文本
python3 scripts/export-q16-weights.py \
  --model-dir models/Sheared-LLaMA-1.3B --out-dir weights/sheared-1.3b-2l \
  --num-layers 2 --text-file my-text.txt --seq-len 64
```

然后对这 2 层做零知识出证（`v1.3`）并验证。盲化密钥必须保密，每次运行都要换新的：

```bash
mkdir -p results/trial
head -c 32 /dev/urandom | xxd -p -c 64 > results/trial/sk.key
W=weights/sheared-1.3b-2l
MODEL_DIGEST=<导出脚本打印的 64 位十六进制摘要>
./build/verilora-prove-unit --v13 \
  --num-layers 2 --batch-size 1 --seq-len 64 \
  --hidden-dim 2048 --ffn-dim 5504 --num-heads 16 --head-dim 128 --lora-rank 8 --vocab-size 32000 \
  --weight-dir $W --model-digest "$MODEL_DIGEST" --model-revision sheared-1.3b-first2 \
  --tokens-file $W/tokens.txt --targets-file $W/targets.txt \
  --step-id 1 --unit-id 0 --blinding-key-file results/trial/sk.key \
  --statement results/trial/unit.vlustm --proof results/trial/unit.vluprf
CUDA_VISIBLE_DEVICES="" ./build/verilora-verify-unit results/trial/unit.vlustm results/trial/unit.vluprf
```

- **支持的模型**：LLaMA 架构，且 `rms_norm_eps=1e-5`、`rope_theta=10000`、无 RoPE 缩放、无分组查询注意力、词嵌入与输出头不共享。`Sheared-LLaMA-1.3B` 和 `LLaMA-2-7B` 符合要求；LLaMA 3 系列会被拒绝。
- **LoRA**：基础检查点里没有 LoRA 矩阵，脚本会写入确定性的演示矩阵。要证明自己的 LoRA 状态，请覆盖 `layer-<l>-lora_a-int.bin`（R × D）和 `layer-<l>-lora_b-int.bin`（D × R）。
- **已测**：`Sheared-LLaMA-1.3B` 的两种检查点格式，以及用其真实权重导出 2 层后完成 `v1.3` 出证与纯 CPU 验证。`LLaMA-2-7B` 形状只用 2 层随机权重检查点测过本脚本。

### 多层端到端单元证明与纯 CPU 独立验证（`VLUNIT v1.1`，S2）

```bash
# 构建 GPU 证明器与纯 CPU 独立验证器
make -j2 ARCH=sm_80 build/verilora-prove-unit build/verilora-verify-unit

# 准备好 Q16 权重目录及逗号分隔的 token/target 文件后，生成 24 层端到端单元声明与证明（Sheared-LLaMA-1.3B, B=1, S=64）
mkdir -p results/s2-demo
MODEL_DIGEST="46bb5014c44a4273f86e9c5f6166c29719ad4ec1bcd935575d9c696dc2505673"
MODEL_REVISION="a4b76938edbf571ea7d7d9904861cbdca08809b4"
./build/verilora-prove-unit --v11 \
  --num-layers 24 --batch-size 1 --seq-len 64 \
  --hidden-dim 2048 --ffn-dim 5504 --num-heads 16 --head-dim 128 \
  --lora-rank 8 --vocab-size 32000 \
  --weight-dir weights/sheared-1.3b-q16 \
  --model-digest "$MODEL_DIGEST" \
  --model-revision "$MODEL_REVISION" \
  --tokens-file results/s2-demo/tokens.txt \
  --targets-file results/s2-demo/targets.txt \
  --statement results/s2-demo/unit-24l.vlustm \
  --proof results/s2-demo/unit-24l.vluprf \
  --timing-json results/s2-demo/timing.json

# 纯 CPU 零 GPU/CUDA 流式独立验证（自动按文件头版本分派 v1.0 / v1.1）
CUDA_VISIBLE_DEVICES="" ./build/verilora-verify-unit \
  results/s2-demo/unit-24l.vlustm \
  results/s2-demo/unit-24l.vluprf
```

### 单元证明单元测试与端到端篡改测试

```bash
# 纯 CPU 密码学、格式与 S1/S2 调度自检（无需 GPU）
CUDA_VISIBLE_DEVICES="" make test-unit-crypto-cpu test-unit-format-cpu test-unit-s2-cpu

# GPU IPA、承诺注册表与 11 类关系证明/篡改测试
make ARCH=sm_80 test-unit-ipa-gpu test-unit-registry-gpu test-unit-relations-gpu

# 纯 CPU 验证器 CLI 边界测试与 v1.0 全段类型 1-bit 翻转 / 结构篡改测试
make test-unit-verify-cli UNIT_VERIFY_STMT=results/unit-b1.vlustm UNIT_VERIFY_PROOF=results/unit-b1.vluprf
make test-unit-proof-tamper UNIT_VERIFY_STMT=results/unit-b1.vlustm UNIT_VERIFY_PROOF=results/unit-b1.vluprf

# v1.1 合成多层端到端（含 0-diff oracle 与 35 项全记录篡改）及 24 层真实权重 S2 闸门验收脚本
python3 scripts/test-unit-s2-e2e.py
python3 scripts/verify-s2-real-e2e.py \
  --model-dir models/Sheared-LLaMA-1.3B \
  --weight-dir weights/sheared-1.3b-q16 \
  --out-dir results/s2-real-gate --seq-len 64

# S3/S4 纯 CPU 零知识单元测试，以及外部承诺绑定端到端测试（v1.3 默认，--v12 测 v1.2）
CUDA_VISIBLE_DEVICES="" make test-unit-zk-cpu
make -j2 ARCH=sm_80 test-unit-ext-e2e
python3 scripts/test-unit-ext-e2e.py --v12 --work-dir results/unit-ext-e2e-v12

# S4 32 层 LLaMA-2-7B 2-Shard 一次性底座承诺与 VLUNIT v1.3 完整零知识单元证明
./build/verilora-commit-base --v13 \
  --num-layers 32 --hidden-dim 4096 --ffn-dim 11008 --num-heads 32 --head-dim 128 --vocab-size 32000 \
  --weight-dir weights/llama2-7b-q16 --model-digest "$MODEL_DIGEST" --model-revision llama-2-7b-base \
  --out results/s4-7b/c_base.vlubase --timing-json results/s4-7b/c_base.timing.json
./build/verilora-prove-unit --v13 \
  --num-layers 32 --batch-size 1 --seq-len 64 \
  --hidden-dim 4096 --ffn-dim 11008 --num-heads 32 --head-dim 128 --lora-rank 8 --vocab-size 32000 \
  --weight-dir weights/llama2-7b-q16 --model-digest "$MODEL_DIGEST" --model-revision llama-2-7b-base \
  --base-commit results/s4-7b/c_base.vlubase --step-id 1 --unit-id 0 --blinding-key-file results/s4-7b/sk.key \
  --statement results/s4-7b/unit-7b.vlustm --proof results/s4-7b/unit-7b.vluprf \
  --timing-json results/s4-7b/unit-7b.timing.json
CUDA_VISIBLE_DEVICES="" ./build/verilora-verify-unit results/s4-7b/unit-7b.vlustm results/s4-7b/unit-7b.vluprf
```

脚本 `test-unit-s2-e2e.py` 和 `verify-s2-real-e2e.py` 需要 NumPy；真实权重脚本还需要 PyTorch 和 Hugging Face `transformers`。`export-q16-weights.py` 需要 NumPy 和 PyTorch，读取 `.safetensors` 时需要 `safetensors`，只有用 `--text-file` 时才需要 `transformers`。

### 旧单层训练步入口（含 C4 SGD 更新）

```bash
make -j2 ARCH=sm_80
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

可选导出 transcript 记录供独立进程重放（这不是完整 proof；默认 `make` 仅构建 `build/verilora-zk-training`，需先一并构建纯 CPU 重放器 `build/verilora-replay-transcript`）：

```bash
make -j2 ARCH=sm_80 build/verilora-zk-training build/verilora-replay-transcript
mkdir -p results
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

该检查会验证发布文件、脚本语法、Makefile 依赖图，确认没有本机路径和邮箱地址，并确认目录中
不存在差分隐私实现关键词或被排除的旧模块。

## 旧入口负向测试

```bash
ARCH=sm_80 scripts/run-tamper-tests.sh
```

脚本注入前向、非线性、参数更新和承诺篡改。每个用例都应输出
`VERILORA_ZK_TRAINING_REJECT` 并返回状态码 2。

## 可选真实权重

默认使用确定性的合成张量，不需要下载模型。若已有兼容的 Llama-2-7B
layer-0 Q16 权重目录，旧入口与单元证明器均支持传入真实权重（单元证明器通过 `--weight-dir`、`--model-revision`、`--model-digest`；旧入口通过环境变量）：

```bash
VERILORA_WEIGHT_DIR=weights/q16-layer0 \
VERILORA_MODEL_REVISION=<40-hex-revision> \
VERILORA_MODEL_DIGEST=<64-hex-digest> \
./build/verilora-zk-training 1 64
```

## 动态检测状态

`compute-sanitizer` 结果（2026-12-16，公开前的 `main` 开发版；A100 80GB PCIe，`sm_80`，CUDA 13.3）。下表只覆盖小规模合成用例，**不等于**真实权重或 32 层规模已通过动态检测。

| 路径与用例 | 工具 | 结果 |
|---|---|---|
| `VLUNIT v1.1`，2 层，`B=1, S=8, D=64`，合成权重，单次出证 | `memcheck` / `initcheck` / `synccheck` | 均 `0 errors` |
| 同上 | `racecheck`（仅 21 个使用 `__shared__` 的核，见下） | `0 hazards`（耗时约 4 小时 40 分） |
| `VLUNIT v1.3`，多步外部绑定端到端用例（驱动脚本未包含在本仓库；2 层，`D=16, S=4`，3 步 × 2 微批，含 `commit-base`，共 14 次进程） | `memcheck` / `initcheck` / `synccheck` | 14 份日志均 `0 errors`，联调脚本 `ALL_ACCEPT` |
| `test-unit-ipa-gpu`（含 IPA 低内存 Pippenger 分支） | `racecheck`（IPA 相关共享内存核） | `0 hazards` |

范围与限制：

- **`racecheck` 的覆盖依据是核清单，而不是整条 v1.3 流程。** 先用 `grep __shared__` 得到 21 个使用共享内存的核，再用 sanitizer API 记录 v1.1 与 v1.3 小用例实际启动的核。两者各启动 74 种核，仅各有一个不使用共享内存的核不同（v1.3 的 `s2_build_onehot_kernel` 与 v1.1 的 `rp_embed_agg_row_kernel`），因此 v1.3 没有新增共享内存核，未对 v1.3 整体重跑 `racecheck`。
- **21 个核中**，16 个在上述小用例中被启动并通过 `racecheck`；`unit_ipa_pippenger_w4_smem_lr_kernel` 仅在 IPA 低内存分支触发，由 `test-unit-ipa-gpu` 单独覆盖（9 次启动）；`Fr_sum_reduction`、`G1Jacobian_sum_reduction`、`G1Jacobian_rowwise_sum_reduction` 仅被旧模块调用，`blstrs__scalar__Scalar_radix_fft` 无调用方，单元证明路径不使用（依据静态阅读与上述启动统计，非 `racecheck` 结果）。
- 共享内存核的清单来自源码文本搜索，经模板或宏引入的可能遗漏。
- 以上均为小形状（`S=4`/`S=8`，IPA 测试含一个 `1×32768` 用例）；更大形状可能走不同分支。
- 未对真实权重（`Sheared-LLaMA-1.3B`、`LLaMA-2-7B`）、32 层或 `S=512` 运行任何 sanitizer。`sm_120` 上仅有 S1 单层结果。

## 重要边界

这是研究原型，而不是生产级零知识证明系统：

- **`VLUNIT v1.0` 单层单元证明（S1 已完成）**：单层前向与反向（至 `dA`/`dB`，不含 C4 SGD 更新）已支持完整序列化与纯 CPU 零 GPU 独立验证，全部操作数张量均具备前置曲线承诺并采用 suite-1 安全生成元与标准求值绑定 Bulletproofs/Hyrax IPA，已通过跨机无 GPU 验证、四项 `compute-sanitizer`（`memcheck`/`initcheck`/`synccheck` 全量及 `racecheck` 全可达 `__shared__` 核互补覆盖）与连续 20 次字节一致确定性验证；但仍仅覆盖单层 `S=64` 合成权重与当前窄 softmax 表域，**承诺尚未盲化（无隐藏性），Sumcheck 与打开尚未加掩码（非零知识）**。
- **`VLUNIT v1.1` 多层真实权重端到端单元证明（S2 已通过闸门）**：覆盖嵌入行选择、24 层真实权重 `Sheared-LLaMA-1.3B`（MHA，不含 GQA）前向、末层 RMSNorm、32k 词表输出头、交叉熵损失（Q20 词表概率/logits 梯度、Q16 标量平均损失）及全部 24 层反向至各层 `dA`/`dB`（不含 C4 SGD 更新），采用 9 张扩展公开查找表（`S=64..512` 扫描无越界，完整 24 层端到端闸门在 `B=1, S=64` 验证通过），并通过 2× 逐字节确定性、独立 int64 oracle 0 误差、全 25 层浮点误差阈值对照、纯 CPU 零 CUDA 流式验证及 10 项 24 层定向篡改拒绝。`compute-sanitizer` 在 S2/S3 多层路径仅有 `sm_80` 小规模结果（范围见 [动态检测状态](#动态检测状态)）。
- **`VLUNIT v1.2` 盲化承诺与外部承诺绑定（S3 已通过闸门）**：实现**承诺隐藏性与盲化零知识打开**，以及底座/数据集/起点状态/输出梯度四类外部承诺绑定（`verilora-commit-ext` 与 `verilora-verify-unit` 均零 CUDA 依赖）。独立使用 `v1.2` 时，Sumcheck 轮多项式与声称求值无 Libra 掩码，故 `v1.2` 格式本身仍为“承诺隐藏、证明非零知识”。
- **`VLUNIT v1.3` 完整零知识与 7B 规模（S4 达成闸门）**：通过 Libra Sumcheck 掩码、Blind-Claim ZK-IPA、带密钥 `VLUDATA\x02` 与私有 one-hot 消除单元证明内的见证与中间求值泄露，并在 32 层全量真实权重 `LLaMA-2-7B`（`B=1, S=64` 与协议上限 `S=512` 双档）中通过端到端 GPU 出证与纯 CPU 零 CUDA 独立验证。零知识论证在标准 BLS12-381 DLog 与 SHA-256 ROM 假设下成立，要求高熵私钥按运行隔离；公开规格、样本行号、跨单元承诺复用关系与运行耗时仍属公开视图；`compute-sanitizer` 在 S2/S3/S4 多层路径仅有 `sm_80` 小规模结果，尚无真实权重与 32 层规模结果（范围见 [动态检测状态](#动态检测状态)）。
- **旧入口与旧独立组件（保留用于回归与对照）**：`verilora-zk-training` 大部分关系仍由进程内检查；`verilora-verify-opening/linear/hadamard/lookup` 已启用 suite-1 安全生成元及 BLS12-381 规范编码/曲线/子群校验；`verilora-replay-transcript` 在默认模式下仅按不透明事件字节重算 Fiat–Shamir transcript，仅在 `--check-openings`（校验 12 份基础打开与承诺，其余更新字段保持不透明）或 `--check-update`（校验全部 24 份打开、承诺与 SGD 更新代数等式）模式下解析群元素并执行上述点校验。上述旧独立组件与重放器仍沿用不具备求值绑定性的旧多线性打开协议（prover 在获知打开点后提交交叉项，可伪造声称求值）。
- 挑战标量由两个 SHA-256 块拼成 512 位整数再对 BLS12-381 标量域阶取模；这不改变域常量、定点尺度或 lookup 范围。
- 各版本能力边界请严格按上文能力表区分：仅 `VLUNIT v1.3` 具备单元零知识；`v1.2` 为承诺隐藏、证明非零知识；`v1.0` / `v1.1` 为可独立验证、非零知识。

更详细的格式、安全、数值、关系与演进计划见 [docs/UNIT_PROOF_FORMAT.md](docs/UNIT_PROOF_FORMAT.md)、[docs/UNIT_PROOF_FORMAT_V1_1.md](docs/UNIT_PROOF_FORMAT_V1_1.md)、[docs/UNIT_PROOF_FORMAT_V1_2.md](docs/UNIT_PROOF_FORMAT_V1_2.md)、[docs/UNIT_PROOF_FORMAT_V1_3.md](docs/UNIT_PROOF_FORMAT_V1_3.md)、[docs/ZK_ARGUMENT.md](docs/ZK_ARGUMENT.md)、[docs/NUMERIC_SPEC.md](docs/NUMERIC_SPEC.md)、[docs/S2_MODEL_SELECTION.md](docs/S2_MODEL_SELECTION.md)、[docs/RELATION_INVENTORY.md](docs/RELATION_INVENTORY.md) 与 [docs/ZK_TRAINING_SCOPE.md](docs/ZK_TRAINING_SCOPE.md)。

## 许可与致谢

本项目以 MIT 许可发布，见 [LICENSE](LICENSE)。

本项目的 CUDA 证明组件源自 [zkLLM](https://github.com/jvhs0706/zkllm-ccs2024)（Haochen Sun、Jason Li、Hongyang Zhang，[arXiv:2404.16109](https://arxiv.org/abs/2404.16109)），同为 MIT 许可，原版权声明保留在 LICENSE 中。感谢原作者公开代码。
