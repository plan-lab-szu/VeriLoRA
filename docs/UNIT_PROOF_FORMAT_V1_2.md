# `VLUNIT v1.2` 盲化承诺、零知识打开与外部承诺绑定规范（Stage S3）

> 状态：S3 增量扩展规范 · 基础规范：[docs/UNIT_PROOF_FORMAT.md](UNIT_PROOF_FORMAT.md)（`v1.0` 冻结，0 字节改动） · 多层规范：[docs/UNIT_PROOF_FORMAT_V1_1.md](UNIT_PROOF_FORMAT_V1_1.md)（`v1.1` 完整保留向后兼容）
> 数值规格：[docs/NUMERIC_SPEC.md](NUMERIC_SPEC.md)（`numeric_spec_version = 1`）

---

## 1. 版本号、能力位与兼容边界

- `VLUNIT v1.0`（`VLUSTM\x01\x00` / `VLUPRF\x01\x00` / `VLUEOF\x01\x00`）与 `VLUNIT v1.1`（`VLUSTM\x01\x01` / `VLUPRF\x01\x01` / `VLUEOF\x01\x01`）保持完全向后兼容，原文件解析与验证逻辑零破坏。
- `VLUNIT v1.2` 使用独立魔数并启用承诺隐藏性（T3.1）及可选的四类外部承诺绑定（T3.2–T3.4）：
  - 声明魔数：`VLUSTM\x01\x02`
  - 证明魔数：`VLUPRF\x01\x02`
  - 文件尾魔数：`VLUEOF\x01\x02`
  - `scope_kind == 2`（多层端到端微批，与 `v1.1` 相同；支持 $L \ge 1$，含 $L=2$ 联调与 $L=24$ 小模型）
  - `generator_suite_id == 1`（suite-1 `sha256-tai-cofactor-v1` 安全生成元，新增使用冻结盲化基点 $H_{\text{blind}} = \text{derive\_safe\_generator}(1, \text{"hyrax-blind"}, 0)$）
  - `numeric_spec_version == 1`
- **标志位 `flags`（u32）**：
  - `kUnitFlagBlindedCommitments = 0x00000001U`（**`v1.2` 必置**）：全部 Hyrax 行承诺带 PRF 盲因子，全部多线性求值打开采用盲化零知识内积论证（Blinded ZK-IPA）。
  - `kUnitFlagExternalBindings = 0x00000002U`（可选）：启用四类外部承诺绑定。置位时，`VLUSTM\x01\x02` 携带 `UnitExternalBindingExt`，证明流在 `EMBED` 前发射 `REC_DATASET_ROW_SELECT (0x0E)`，验证器强制要求传入 `--base-commit`、`--dataset-commit` 与 `--audit-bundle`。
  - 允许取值严格限于 `0x01U`（独立盲化单元证明）与 `0x03U`（外部承诺全绑定模式）；任何其他取值或未知位均以 `ERR_UNSUPPORTED_FLAGS` 拒绝。
- **诚实能力边界**：`v1.2` 实现了**承诺隐藏性与打开零知识**，但 Sumcheck 轮多项式与声称求值尚未加 Libra 掩码（留待 Stage S4 / `v1.3`），因此 `v1.2` 仍**不得宣称整份证明为零知识**。

---

## 2. 无存储确定性 PRF 盲因子与盲化 Hyrax 承诺（T3.1）

### 2.1 域分隔 PRF（RFC 2104 `HMAC-SHA256` + 512 位宽约简）

给定 prover 私钥字节串 $sk$（非空，推荐 32 字节）、ASCII 域标签 $\text{tag}$（非空且不含 `|`）与结构化上下文 $\text{ctx}$：

$$h_0 = \text{HMAC-SHA256}\bigl(sk,\; \text{"VeriLoRA-PRF-v1|"} \| \text{tag} \| \text{"|"} \| \text{ctx} \| \text{0x00}\bigr)$$
$$h_1 = \text{HMAC-SHA256}\bigl(sk,\; \text{"VeriLoRA-PRF-v1|"} \| \text{tag} \| \text{"|"} \| \text{ctx} \| \text{0x01}\bigr)$$
$$\text{PRF}_{\mathbb{F}_r}(sk, \text{tag}, \text{ctx}) = \text{uint512\_be}(h_0 \| h_1) \bmod r \in \mathbb{F}_r.$$

固定域标签与小端上下文编码（杜绝不同对象间的盲因子碰撞，无需落盘存储盲因子）：

| 域标签 `tag` | 上下文 `ctx`（小端字节序） | 用途 |
|---|---|---|
| `"ext-base"` | `model_digest(32B) \|\| u32(layer) \|\| u32(role) \|\| u32(row)` | $9L+3$ 个冻结底座权重张量（全局权重 `layer = 0xFFFF`） |
| `"ext-state"` | `u64(step_id) \|\| u32(layer) \|\| u32(role) \|\| u32(row)` | 第 `step_id` 步每层 LoRA 状态 `LORA_A (0x10)` / `LORA_B (0x11)` |
| `"ext-grad"` | `u64(step_id) \|\| u32(unit_id) \|\| u32(layer) \|\| u32(role) \|\| u32(row)` | 第 `(step_id, unit_id)` 单元每层原始梯度 `LORA_DA (0x30)` / `LORA_DB (0x31)` |
| `"ext-data"` | `dataset_digest(32B) \|\| u32(row)` | 数据集承诺 $C_D$ 每行（样本行号 `row`） |
| `"row-inter"` | `u64(step_id) \|\| u32(unit_id) \|\| u32(tid) \|\| u32(row)` | 单元内边界激活/梯度及 `REC_COMMIT_TENSOR` 中间张量 |
| `"row-inline-inv"` | `u64(step_id) \|\| u32(unit_id) \|\| u32(seq_idx) \|\| u32(sub_id) \|\| u32(row)` | 查找表内联逆向量承诺 |
| `"ipa-eph"` | `fs_state(32B) \|\| u32(len(kind)) \|\| kind \|\| u32(k)` | 盲化 IPA 每轮临时盲因子（`kind in {"L","R","da","dr"}`） |

> **确定性与隐藏性**：同一 $(sk, \text{输入})$ 重复运行产生逐字节一致的承诺与证明；不同 $sk$（或不同 `step_id`/`unit_id`）对同一张量产生计算不可区分的不同 G1 承诺点。**密钥作用域要求**：每个独立的训练运行（或独立 `v1.2` 单次证明）必须使用全新的高熵私钥 $sk$（或在同一次运行内使用单调不重复的 `(step_id, unit_id)`），禁止跨独立训练运行复刻同一 $(sk, \text{step\_id}, \text{unit\_id})$ 承诺不同见证。

### 2.2 盲化行承诺

对物理形状为 $R \times W$（$W = 2^d \le 32768$）的矩阵 $M \in \mathbb{F}_r^{R \times W}$ 与行盲因子 $\rho_0, \dots, \rho_{R-1} \in \mathbb{F}_r$：

$$C_i = \sum_{j=0}^{W-1} [M_{i,j}] G_j + [\rho_i] H_{\text{blind}}, \qquad i \in [0, R).$$

---

## 3. 盲化零知识内积论证（Blinded ZK-IPA，T3.1）

### 3.1 线格式（固定 `192 + 192 * d` 字节）

按序编码，所有标量执行规范 `< r` 检查，所有 G1 点执行 96 字节规范仿射编码、在曲线与素数阶子群检查：

| 顺序 | 字段 | 字节数 | 说明 |
|---:|---|---:|---|
| 1 | `claim` | 32 | 声称的多线性求值 $\langle a^{(0)}, b^{(0)} \rangle \in \mathbb{F}_r$ |
| 2 | `L[0 .. d-1]` | $96 d$ | 各轮盲化交叉项 $L_k$ |
| 3 | `R[0 .. d-1]` | $96 d$ | 各轮盲化交叉项 $R_k$ |
| 4 | `A_zk` | 96 | 末轮 Okamoto 零知识承诺点 |
| 5 | `z_a` | 32 | 末轮折叠标量响应 $d_a + c \cdot a_0 \pmod r$ |
| 6 | `z_r` | 32 | 末轮折叠盲因子响应 $d_r + c \cdot r_d \pmod r$ |

### 3.2 协议与 Fiat–Shamir Transcript 顺序

记行折叠权 $w_{\text{row}}[i] = \widetilde{\text{eq}}(p_{\text{row}}, i)$、列权 $b^{(0)}_j = \widetilde{\text{eq}}(p_{\text{col}}, j)$、折叠行 $a^{(0)} = \sum_i w_{\text{row}}[i] M_i$、折叠盲因子 $r^{(0)} = \sum_i w_{\text{row}}[i] \rho_i$、折叠行承诺 $C_{\text{row}} = \sum_i [w_{\text{row}}[i]] C_i$：

1. 依次吸收 `prefix + ".target"`、`prefix + ".u_col"`、`prefix + ".u_row"`、`prefix + ".claim"`；
2. 派生非零挑战 $w = \text{challenge\_one}(\text{prefix} + \text{".ipa.w"})$（为 0 报 `ERR_DEGENERATE_CHALLENGE`），令 $U' = [w] U_{\text{ipa}}$；
3. 对轮次 $k = 0 \dots d-1$：
   - 取 $l_k, r_k \in \mathbb{F}_r$（经 `"ipa-eph"` 派生），计算：
     $$L_k = \langle a_L, G_R \rangle + [\langle a_L, b_R \rangle] U' + [l_k] H_{\text{blind}}, \qquad R_k = \langle a_R, G_L \rangle + [\langle a_R, b_L \rangle] U' + [r_k] H_{\text{blind}}.$$
   - 吸收 `(prefix + ".ipa.LR." + k, L_k, R_k)`，派生非零挑战 $x_k = \text{challenge\_one}(\text{prefix} + \text{".ipa.x."} + k)$；
   - 更新 $a^{(k+1)} = x_k a_L + x_k^{-1} a_R$、$b^{(k+1)} = x_k^{-1} b_L + x_k b_R$、$G^{(k+1)} = x_k^{-1} G_L + x_k G_R$、$r^{(k+1)} = x_k^2 l_k + r^{(k)} + x_k^{-2} r_k \pmod r$。
4. 末轮 Okamoto 零知识步（令 $a_0 = a^{(d)}_0$、$b_{\text{final}} = b^{(d)}_0$、$r_d = r^{(d)}$、$G_{\text{final}} = \sum_{j=0}^{W-1} [s_j] G_j$）：
   - 取 $(d_a, d_r)$，计算 $A_{\text{zk}} = [d_a] G_{\text{final}} + [w \cdot d_a b_{\text{final}}] U_{\text{ipa}} + [d_r] H_{\text{blind}}$；
   - 吸收 `(prefix + ".ipa.A", A_zk)`，派生非零挑战 $c = \text{challenge\_one}(\text{prefix} + \text{".ipa.c"})$；
   - 发送 $z_a = d_a + c a_0 \pmod r$、$z_r = d_r + c r_d \pmod r$，吸收 `(prefix + ".ipa.z", [z_a, z_r])`。

### 3.3 验证方程与随机批量合并 MSM

单条盲化打开的验证方程（与 `UnitIpaBatchVerifier` 逐项随机线性组合完全兼容）：

$$A_{\text{zk}} + [c] C_{\text{row}} + \sum_{k=0}^{d-1}\bigl([c x_k^2] L_k + [c x_k^{-2}] R_k\bigr) - \sum_{j=0}^{W-1} [z_a s_j] G_j + \bigl[w (c \cdot \text{claim} - z_a b_{\text{final}})\bigr] U_{\text{ipa}} - [z_r] H_{\text{blind}} \stackrel{?}{=} \mathcal{O}_\infty.$$

---

## 4. 外部承诺布局与文件格式（T3.2–T3.4）

### 4.1 外部承诺绑定扩展段 `UnitExternalBindingExt`（仅 `flags & 0x02` 时出现）

在 `VLUSTM\x01\x02` 中紧随 `loss_mean_q`、位于 `boundary_count` 之前，按小端顺序编码（整份 `VLUSTM\x01\x02` 字节经 SHA-256 吸收为 `statement.sha256`）：

| 顺序 | 字段 | 类型 | 说明 |
|---:|---|---|---|
| 1 | `step_id` | `u64` | 训练步号 $i \ge 1$ |
| 2 | `unit_id` | `u32` | 步内微批单元号 $j \ge 0$ |
| 3 | `kappa` | `u64` | 公开正整数缩放因子 $\kappa_i \ge 1$（$G = \kappa_i \cdot g$） |
| 4 | `sigma_id` | `u8[32]` | 训练规格哈希 $H(\sigma)$ |
| 5 | `seal_chain_root` | `u8[32]` | 调用方定义的 32 字节上下文摘要；本格式只检查其与 `VLUBND` 中的同名字段相等，不解释内容 |
| 6 | `base_archive_sha256` | `u8[32]` | 一次性底座承诺存档 `VLUBASE` 的 SHA-256 |
| 7 | `dataset_commit_sha256` | `u8[32]` | 公开数据集承诺文件 `VLUDATA` 的 SHA-256 |
| 8 | `sample_count` | `u32` | 须严格等于 `batch_size` ($B$) |
| 9 | `sample_indices` | `u32[B]` | 公开数据顺序 $\pi(i, j)$ 确定的样本行号（须 `< dataset.num_samples`） |

### 4.2 状态承诺与梯度承诺的布局（T3.2）

- **按层、按矩阵分块承诺**：每层 $\ell \in [0, L)$ 的 `LORA_A (R, D)`、`LORA_B (D, R)`、`LORA_DA (R, D)`、`LORA_DB (D, R)` 统一沿用 `LAYOUT_FLAT_FOLDED (1)` 与 suite-1 `(hyrax-col, hyrax-blind)` 生成元（当 $R \cdot D \le 32768$ 时，如 `Sheared-LLaMA-1.3B` $R=8, D=2048$ 及 `LLaMA-2-7B` $R=8, D=4096$，每个矩阵仅占 **1 个 G1 群元素**；更大矩阵按 `rows = (R*D)/32768` 逐行对齐）。
- **无电路内标量乘**：单元证明输出原始梯度承诺 `c^{g,(\ell,m)}_{i,j}[k] = stmt.LORA_D{A,B}[l].row_commitments[k]`。训练方发布缩放梯度承诺 $c^{G,(\ell,m)}_{i,j}[k] = [\kappa_i]\, c^{g,(\ell,m)}_{i,j}[k]$（对应盲因子为 $\kappa_i \rho^g$）。
- **验证器检查**：
  - 起点状态绑定：对全部 $\ell, k$，`stmt.LORA_A[l][k] == bundle.state_A[l][k]` 且 `stmt.LORA_B[l][k] == bundle.state_B[l][k]`（否则 `ERR_EXT_STATE_MISMATCH`）；
  - 输出梯度绑定：对全部 $\ell, k$，`[kappa] stmt.LORA_DA[l][k] == bundle.scaled_grad_A[l][k]` 且 `[kappa] stmt.LORA_DB[l][k] == bundle.scaled_grad_B[l][k]`（否则 `ERR_EXT_GRAD_MISMATCH`）。

### 4.3 数据集承诺 `VLUDATA\x01` 与 `REC_DATASET_ROW_SELECT (0x0E)`（T3.3）

- **`VLUDATA\x01` 文件格式**（用户一次性生成并公开）：
  - `magic ("VLUDATA\x01", 8B) | flags (u32, bit0=blinded) | generator_suite_id (u16=1) | reserved (u16=0) | num_samples (u32 >= 1) | phys_rows (u32 = next_pow2(num_samples) <= 65536) | seq_len (u32 = S) | vocab_size (u32 = V) | dataset_digest (u8[32]) | row_commitments[phys_rows] (aff96 × phys_rows)`。
  - 第 $u \in [0, \text{num\_samples})$ 行承诺向量为宽 $W_D = 2S$ 的拼接行 $[ \text{tok}_{u,0}, \dots, \text{tok}_{u,S-1}, \text{tgt}_{u,0}, \dots, \text{tgt}_{u,S-1} ] \in \mathbb{F}_r^{2S}$；尾部补零行 $[0, \dots, 0]$。
- **`REC_DATASET_ROW_SELECT (0x0E)` 记录格式**（当 `flags & 0x02` 时作为阶段 0 首个记录、`seq_idx = 0` 发射，紧接 `REC_EMBED_ROW_SELECT`）：
  - 载荷：`u32 num_samples | u32 phys_rows | u32 batch_size | u32 seq_len | u8[32] dataset_commit_sha256 | u32[B] sample_indices | UnitIpaProof(blinded, d = log2(2*S)) open_data`。
  - **Transcript 与验证顺序**：
    1. 校验 `num_samples, phys_rows, seq_len` 与 `--dataset-commit` 一致、`dataset_commit_sha256 == SHA256(vludata) == stmt.ext.dataset_commit_sha256`、`batch_size == stmt.batch_size`、`sample_indices == stmt.ext.sample_indices` 且全部 `< num_samples`（否则 `ERR_EXT_DATA_MISMATCH`）；
    2. 吸收 `("dataset.meta", u32_le(num_samples) || u32_le(phys_rows) || u32_le(B) || u32_le(S) || dataset_commit_sha256 || u32_le(sample_indices[0..B-1]))`；
    3. 仅当 $B > 1$ 时派生 `r_b = challenge("dataset.r_b", log2(B))`（$B = 1$ 时跳过 `dataset.r_b`，直接令 $w_b = [1]$）；随后派生 `r_c = challenge("dataset.r_c", log2(2*S))`；
    4. 验证器计算 $w_b[b] = \widetilde{\text{eq}}(r_b, b)$、聚合行承诺 $C_{D,\text{agg}} = \sum_{b=0}^{B-1} [w_b[b]] C_D[\text{sample\_indices}[b]]$，以及公开声明中 `(stmt.token_ids, stmt.targets)` 在 `(r_b, r_c)` 处的精确 MLE 值 $y_{\text{expected}}$；
    5. 以 `prefix = "dataset.open"`、`target = "dataset.row" || dataset_commit_sha256` 验证盲化 IPA `open_data`（单行承诺 `[C_{D,agg}]`、列点 `r_c`、行点 `[]`），并强制 **`open_data.claim == y_expected`**（否则 `ERR_EXT_DATA_MISMATCH`）。

### 4.4 一次性底座权重承诺存档 `VLUBASE\x01`（T3.4）

- 文件格式：
  `magic ("VLUBASE\x01", 8B) | flags (u32, bit0=blinded) | generator_suite_id (u16=1) | reserved (u16=0) | num_layers (u32) | hidden_dim (u32) | ffn_dim (u32) | num_heads (u32) | head_dim (u32) | vocab_size (u32) | model_digest (u8[32]) | model_revision (len_str) | tensor_count (u32 = 9*L + 3) | tensors[0 .. 9*L+2] (UnitTensorDecl)`。
- 固定张量顺序：全局 3 项（`W_EMBED`, `W_GAMMA_FINAL`, `W_LM_HEAD`），随后每层 $\ell = 0 \dots L-1$ 固定 9 项（`W_GAMMA1, W_GAMMA2, W_Q, W_K, W_V, W_O, W_UP, W_GATE, W_DOWN`）。
- 生成器 `verilora-commit-base` 离线计算一次并单独计时；单元证明器通过 `--base-commit` 直接复用其中的行承诺点（不计入单元证明耗时）；验证器强制校验 `SHA256(vlubase) == stmt.ext.base_archive_sha256` 且全部 $9L+3$ 个底座张量声明逐点相等（否则 `ERR_EXT_BASE_MISMATCH`）。

### 4.5 单元外部绑定包 `VLUBND\x01\x00`（训练方 → 验证器接口）

- 文件格式：
  `magic ("VLUBND\x01\x00", 8B) | generator_suite_id (u16=1) | reserved (u16=0) | num_layers (u32) | lora_rows_per_mat (u32) | step_id (u64) | unit_id (u32) | kappa (u64) | sigma_id (u8[32]) | seal_chain_root (u8[32]) | sample_count (u32=B) | sample_indices (u32[B]) | state_A[L * r] (aff96) | state_B[L * r] (aff96) | scaled_grad_A[L * r] (aff96) | scaled_grad_B[L * r] (aff96)`。
- 全部 G1 点经规范编码、在曲线与子群校验。

---

## 5. 新增拒绝原因码

| 原因码 | 触发场景 |
|---|---|
| `ERR_UNSUPPORTED_FLAGS` | `flags` 包含未支持位，或 `v1.2` 未置位 `0x01`，或缺少必需的外部承诺参数 |
| `ERR_EXT_BASE_MISMATCH` | `VLUBASE` 哈希、模型摘要/尺寸或任一底座权重行承诺与单元声明不一致 |
| `ERR_EXT_DATA_MISMATCH` | `VLUDATA` 哈希、样本索引或 `REC_DATASET_ROW_SELECT` 打开声称值与声明 `(tokens, targets)` 不一致 |
| `ERR_EXT_STATE_MISMATCH` | `VLUBND` 元数据或起点 `LORA_A`/`LORA_B` 承诺与训练时状态承诺不一致 |
| `ERR_EXT_GRAD_MISMATCH` | `[kappa] stmt.LORA_D{A,B}` 与训练时梯度承诺 `bundle.scaled_grad_{A,B}` 不一致 |

## 6. 盲因子的生成约定

新生成的底座、LoRA 状态、原始梯度、中间值及内联逆向量对实际物理张量派生密钥。令 $n$ 为域元素数。取每 32768 个元素为一块，末块取实际长度，元素按规范 32 字节小端序编码。用 $h_j$ 表示第 $j$ 块的 SHA-256。scope 取 §2.1 同一用途的域标签、一个 `|` 和该上下文在 row=0 处的字节串。计算

```text
tag = HMAC-SHA256(sk, "VeriLoRA-WitnessTag-v1|" || scope || LE32(phys_rows) || LE32(phys_cols) || LE64(n) || h_0 || ... || h_last)
K   = HMAC-SHA256(sk, "VeriLoRA-RowKey-v1|" || tag)
```

§2.1 的行 PRF 以 $K$ 为密钥。缩放梯度沿用缩放前的原始矩阵，保持与 $\kappa$ 的标量乘关系。训练侧 `VLULORA\x02` 在原有承诺点后按层、先 A 后 B 写入各矩阵的 32 字节 tag。持有主密钥的训练方凭 tag 重建行盲因子。公开的绑定包、声明和证明无需携带 tag。新生成的盲化底座以 `VLUBASE\x02` 标识此派生方法；验证器仍可读旧存档和已生成的证明。数据集盲因子的既有上下文已经包含由实际 token 和标签算得的数据集摘要。两次字节重现使用相同输入和密钥。
