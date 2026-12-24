# `VLUNIT v1.1` 多层端到端单元证明格式扩展规范（Stage S2）

> 状态：S2 增量扩展规范 · 基础规范：[docs/UNIT_PROOF_FORMAT.md](UNIT_PROOF_FORMAT.md)（`v1.0` 保持冻结、0 字节改动）
> 数值规格：[docs/NUMERIC_SPEC.md](NUMERIC_SPEC.md)（`numeric_spec_version = 1`）
> 选定模型：[docs/S2_MODEL_SELECTION.md](S2_MODEL_SELECTION.md)（`princeton-nlp/Sheared-LLaMA-1.3B`）

---

## 1. 版本、兼容边界与尺寸约束

- `VLUNIT v1.0`（魔数 `VLUSTM\x01\x00` / `VLUPRF\x01\x00` / `VLUEOF\x01\x00`，`scope_kind = 1`，`numeric_spec_version = 0`）保持完全冻结与向后兼容。
- `VLUNIT v1.1` 引入独立魔数与 `scope_kind = 2`（完整 $L$ 层端到端微批：嵌入层 → $L$ 层前向 → 终层 RMSNorm → 输出头与 32k 交叉熵损失 → $L$ 层反向至各层 `dA`/`dB`）：
  - 声明魔数：`VLUSTM\x01\x01`
  - 证明魔数：`VLUPRF\x01\x01`
  - 文件尾魔数：`VLUEOF\x01\x01`
  - `flags == 0`（S2 仍为未盲化承诺、非零知识；盲化与掩码留待 `v1.2`/`v1.3`）
  - `generator_suite_id == 1`（复用 suite-1 `sha256-tai-cofactor-v1` 安全生成元及全部规范编码/曲线/子群校验）
  - `numeric_spec_version == 1`（[docs/NUMERIC_SPEC.md](NUMERIC_SPEC.md)）
- 挑战派生、规范标量/群点编码、Bulletproofs/Hyrax IPA 打开协议、文件帧头（`seq_idx | record_type | body_byte_length`）及拒绝原因码表（`v1.0` §8.4）全部沿用冻结定义。

### 1.1 声明解析期强校验的 IPA 物理尺寸上界（Fail-Closed `ERR_BOUNDS`）

所有物理张量严格满足 `v1.0` 上界：$R_p \le 65536$、$C_p \le 32768$、$R_p \cdot C_p \le 2^{26}$。在声明头解码阶段即强制校验（不满足立即以 `ERR_BOUNDS` 拒绝）：

- $L \ge 1$（`num_layers <= 64`）、`layer_start == 0`
- $B \ge 1$（2 的幂）、$S \ge 2$（2 的幂）、$T = B \cdot S \in [2, 2048]$（2 的幂）
- $D, H, HD, R$ 均为 2 的幂且 $D = H \cdot HD$、$2 \le D \le 32768$、$2 \le HD \le 256$、$2 \le R \le 64$
- $FF \ge 2$、$FF_p = \text{next\_pow2}(FF) \le 32768$
- $V \ge 2$、$V_p = \text{next\_pow2}(V) \le 32768$
- **联合元素乘积与多 limb 辅助张量上界**（全 64 位无溢出判断，覆盖所有 4-limb `REC_RESCALE`、2-limb `Radix16Range` 与 8-limb `RMSNormFwd` 辅助张量）：
  - 物理行数上界：$4 \cdot T \le 65536$、$4 \cdot D \le 65536$、$4 \cdot B \cdot H \cdot S \le 65536$、$8 \cdot T \le 65536$、$V_p \le 65536$、$FF_p \le 65536$
  - 元素乘积上界：
    - $V_p \cdot D \le 2^{26}$、$4 \cdot T \cdot V_p \le 2^{26}$（覆盖 `W_EMBED`、`W_LM_HEAD`、`logits`/`p_ce` 及其 4-limb/2-limb 辅助张量；当 $V_p = 32768$ 时等价约束 $T \le 512$）
    - $D \cdot FF_p \le 2^{26}$、$4 \cdot T \cdot FF_p \le 2^{26}$（覆盖 MLP 全部前反向 4-limb 重缩放辅助张量）
    - $4 \cdot T \cdot D \le 2^{26}$、$4 \cdot D \cdot R \le 2^{26}$、$4 \cdot B \cdot H \cdot S \cdot S \le 2^{26}$（覆盖注意力 `P_ALL`、`dA`/`dB` 与全部层内 4-limb 重缩放辅助张量）
  - 任一不等式不满足时，声明头解码器立即以 `ERR_BOUNDS` 拒绝。

---

## 2. `VLUSTM\x01\x01` 公开声明二进制布局

小端顺序编码，整文件字节流经 SHA-256 计算 `statement_sha256` 并作为 transcript 首个吸收项（标签 `"statement.sha256"`）：

| 顺序 | 字段 | 类型 | 校验约束 |
|---:|---|---|---|
| 1 | `magic` | `u8[8]` | 严格等于 `"VLUSTM\x01\x01"` |
| 2 | `flags` / `scope_kind` / `generator_suite_id` / `scope_flags` | `u32 / u16 / u16 / u32` | `flags == 0`, `scope_kind == 2`, `generator_suite_id == 1`, `scope_flags in {0, 1}` |
| 3 | `num_layers` / `layer_start` / `batch_size` / `seq_len` | `u32 × 4` | 见 §1.1 |
| 4 | `hidden_dim` / `ffn_dim` / `num_heads` / `head_dim` / `lora_rank` / `vocab_size` | `u32 × 6` | 见 §1.1 |
| 5 | `numeric_spec_version` / `fixed_point_q` / `prob_scale_p` | `u32 × 3` | `1`, `65536`, `1048576` |
| 6 | `rms_eps_den_raw` / `attn_scale_q` / `rope_theta_num` | `u64 / u32 / u32` | `rms_eps_den_raw == llround(D * Q^2 * 1e-5)`（`eps=1e-5` 绑定数值规格，如 `D=2048` 时为 `87960930`），`attn_scale_q == llround(65536/sqrt(HD))`，`rope_theta_num == 10000` |
| 7 | `model_digest` / `model_revision` | `u8[32]` / `len_str` | `len <= 128`；真实权重时 `model_digest != 0` |
| 8 | `token_ids` | `u32[T]` | 每项严格 `< vocab_size`（越界返回 `ERR_STATEMENT_SCHEMA`） |
| 9 | `targets` | `u32[T]` | 每项严格 `< vocab_size`（越界返回 `ERR_STATEMENT_SCHEMA`） |
| 10 | `loss_mean_q` | `i64` | 声明的平均交叉熵损失 Q16 有符号整数 |
| 11 | `boundary_count` | `u32` | 严格等于 $15L + 6$ |
| 12 | `boundaries[0 .. 15L+5]` | `UnitTensorDecl[]` | 与 `v1.0` 同结构，全部 G1 点做规范编码/曲线/子群校验 |

### 2.1 固定边界 `tensor_id` 编号表（共 $15L + 6$ 项）

| `tensor_id` | 角色 `role_id` | `layer_idx` | 逻辑形状 | 物理形状 / 布局 | 说明 |
|---|---|---|---|---|---|
| `0` | `ROLE_W_EMBED (0x0040)` | `0xFFFF` | `(V, D)` | `(V_p, D)` `Padded2D` | 词嵌入权重矩阵（尾部补零） |
| `1` | `ROLE_W_GAMMA_FINAL (0x0041)` | `0xFFFF` | `(1, D)` | `(1, D)` `Padded2D` | 终层 RMSNorm 权重 |
| `2` | `ROLE_W_LM_HEAD (0x0042)` | `0xFFFF` | `(V, D)` | `(V_p, D)` `Padded2D` | 输出头权重矩阵（不绑定词嵌入） |
| `3 .. 3+L` | `ROLE_BOUNDARY_H (0x0043)` | `0xFFFF` | `(T, D)` | `(T, D)` `Padded2D` | 层间前向边界 `H[0] .. H[L]` |
| `4+L .. 4+2L` | `ROLE_BOUNDARY_GH (0x0044)` | `0xFFFF` | `(T, D)` | `(T, D)` `Padded2D` | 层间反向边界 `GH[0] .. GH[L]`（未除 $T$） |
| `5+2L` | `ROLE_LOSS_MEAN (0x0045)` | `0xFFFF` | `(1, 2)` | `(1, 2)` `Padded2D` | 平均交叉熵标量容器（列 0 = `loss_mean_q`，列 1 = `0`，与 `(1, 2)` 直接视图与 `d = 1` IPA 匹配） |
| `base(l) + 0..12` | 同 `v1.0` `0x0001..0x0011`, `0x0030..0x0031` | `l` | 按层形状 | 与 `v1.0` 同布局 | 第 $l$ 层（$\text{base}(l) = 6 + 2L + 13l$）固定 13 项：`W_GAMMA1, W_GAMMA2, W_Q, W_K, W_V, W_O, W_UP, W_GATE, W_DOWN, LORA_A, LORA_B, LORA_DA, LORA_DB`（层内中间张量 `layer_idx = l`，`HEAD_CE` 中间张量 `layer_idx = 0xFFFF`） |

---

## 3. 新增与泛化记录的完整线格式及 Transcript 顺序

### 3.1 `REC_EMBED_ROW_SELECT (0x0D)` — 嵌入层稀疏行选择打开

证明对全部 $t \in [0, T), c \in [0, D)$ 成立 `H[0][t, c] == W_EMBED[token_ids[t], c]`（含重复 `token_id`）。

- **载荷线格式**：
  1. `embed_tid (u32)`（须等于 `0`）
  2. `out_tid (u32)`（须等于 `3`, 即 `H[0]`）
  3. `T (u32)`、`D (u32)`、`V (u32)`（须严格等于声明参数）
  4. `open_out (UnitIpaProof)`：`H[0]` 在 `(r_pos, r_col)` 处的 IPA 载荷（$d = \log_2 D$ 轮）
  5. `open_emb (UnitIpaProof)`：稀疏聚合单行承诺 $C_{\text{agg}}$ 在 `r_col` 处的 IPA 载荷（$d = \log_2 D$ 轮）
- **确定性 Transcript 吸收与验证顺序**：
  1. 吸收 `("embed.meta", u32_le(embed_tid) || u32_le(out_tid) || u32_le(T) || u32_le(D) || u32_le(V))`；
  2. 吸收 `("embed.tokens_sha256", SHA256(u32_le(token_ids[0..T-1])))`；
  3. 派生挑战 `r_pos = challenge("embed.r_pos", log2(T))`、`r_col = challenge("embed.r_col", log2(D))`；
  4. 验证器按公开 `token_ids` 计算 $w_{\text{pos}}[t] = \widetilde{\text{eq}}(r_{\text{pos}}, t)$ 与稀疏词表行权重 $\alpha_v = \sum_{t:\,\text{token\_ids}[t]=v} w_{\text{pos}}[t]$（仅遍历 $T$ 项，最多 $T$ 个非零权重），并在 CPU 上用多标量乘计算单行聚合承诺 $C_{\text{agg}} = \sum_{v:\,\alpha_v \ne 0} [\alpha_v] C_{W_{\text{embed}}, v}$；
  5. 以 `prefix = "embed.open_out"`、`target = u32_le(out_tid)` 验证 `open_out`（点 `(r_col, r_pos)`），得 `y_out = open_out.claim`；
  6. 以 `prefix = "embed.open_emb"`、`target = "embed.agg" || u32_le(embed_tid)` 验证 `open_emb`（单行承诺 `[C_agg]`、点 `(r_col, [])`），得 `y_emb = open_emb.claim`；
  7. 强制 **`y_out == y_emb`**，不等则以 `ERR_PERM_MISMATCH` 拒绝。

### 3.2 `REC_LAYER_BOUNDARY (0x0B)` — 相邻层边界承诺衔接

- **载荷线格式（固定 24 字节）**：
  `u32 left_layer | u32 right_layer | u32 fwd_left_tid | u32 fwd_right_tid | u32 bwd_left_tid | u32 bwd_right_tid`
- **确定性 Transcript 吸收与验证顺序**：
  1. 校验 `left_layer == l`、`right_layer == l + 1`、`fwd_left_tid == fwd_right_tid == 3 + (l + 1)`、`bwd_left_tid == bwd_right_tid == 4 + L + (l + 1)`（不匹配返回 `ERR_UNEXPECTED_RECORD`）；
  2. 核对两层引用的边界张量 `UnitTensorDecl` 元数据及全部行承诺点完全一致；
  3. 吸收 `("boundary.link", payload_24B)`。

### 3.3 新增公开哨兵 ID（§5.1 扩展）

新增六个公开本地可求值哨兵 ID（沿用 `v1.0` §5.1 哨兵机制，无须承诺，验证器在 $O(T \log V_p)$ 或 $O(\log V_p)$ 内直接求值）：
- `kPubOneHotTargets = 0xFFFF0009U`：形状 `(T, V_p)`，第 $t$ 行第 `targets[t]` 列为 `1`、其余为 `0`。随机点 $(r_t, r_v)$ 处求值为 $\sum_{t=0}^{T-1} \widetilde{\text{eq}}(r_t, t) \cdot \widetilde{\text{eq}}(r_v, \text{targets}[t])$。
- `kPubOnesV = 0xFFFF000AU`：形状 `(V_p, 1)`（或等价行向量 `(1, V_p)`），前 $V$ 项为 `1`、尾部 $V_p - V$ 项为 `0`，按坐标 `u` 求值 $\sum_{v=0}^{V-1} \widetilde{\text{eq}}(u, v)$（$O(\log V_p)$ 前缀求值）。
- `kPubOnesT = 0xFFFF000BU`：沿用 `v1.0` `PUB_ONES` / `PUB_ONES_S` 单列哨兵约定，同时接受 `(T, 1)` 与单列输出行向量 `(1, T)`（在 `(u_batch, [])` 或 `([], u_batch)` 上均恒求值为 `1`），用于 `MATMUL(sel (T, V_p), PUB_ONES_V (V_p, 1), PUB_ONES_T)` 验证每行恰选一个最大词表列。
- `kPubVocabMask = 0xFFFF000CU`：形状 `(T, V_p)`，前 $V$ 列为 `1`、尾部 $V_p - V$ 列为 `0`，用于屏蔽 `VocabSoftmaxCE` 尾部填充列。
- `kPubOneCol0 = 0xFFFF000DU`：形状 `(1, 2)`，向量 `[1, 0]`，用于将 `LOSS_MEAN (1, 2)` 绑定至声明标量 `loss_mean_q` 且强制列 1 为 `0`。
- `kPubOnesTCol0 = 0xFFFF000EU`：形状 `(T, 2)`，列 `0` 全为 `1`、列 `1` 全为 `0`，用于 `MATMUL(loss_rows (1, T), PUB_ONES_T_COL0 (T, 2), loss_sum (1, 2))` 求和到 `(1, 2)` 标量容器 `loss_sum`。

### 3.4 `REC_RESCALE (0x0A)` 泛化（单段 $s \le 65536$ 与二段 $s = 2^{20}$）

- **单段模式（$2 \le s \le 65536$ 且 $s$ 为 2 的幂）**：完整覆盖所有合法 $T \in [2, 2048]$、$D \in [2, 32768]$（含 `8192, 16384, 32768`）、SiLU 步长 `512` 与主尺度 `65536`；载荷、子体与 transcript 标签与 `v1.0` 完全一致。
- **二段模式（$s = Q_p = 1048576 = 2^{20}$，仅 `v1.1` 可用，专用于 `lm_head` 反向 `d_hf`）**：
  - 紧邻前置按固定顺序提交 **7 个**辅助张量：`rem (M, N)`、`r_lo (M, N)`、`r_hi (M, N)`、`r_lo_mult (1, 65536, folded=true)`、`r_hi_mult (1, 16)`、`q_limbs (4*M_p, N_p)`、`ql_mult (1, 65536, folded=true)`；
  - 载荷线格式（与单段 `REC_RESCALE` 共用前置 `M | N | scale_s | quotient_limbs | reserved` 头部）：`u32 M | u32 N | u32 scale_s (=1048576) | u16 quotient_limbs (=4) | u16 reserved (=0) | View48 in | View48 quot | View48 rem | View48 r_lo | View48 r_hi | View48 q_limbs | AffineBody(rescale.eq.) | AffineBody(rescale.rem_decomp.) | LookupRangeBody(rescale.rem_lo.) | LookupRangeBody(rescale.rem_hi.) | AffineBody(rescale.ql_eq.) | LookupRangeBody(rescale.ql_range.)`；
  - **父记录 Transcript 吸收与子体操作数强绑定**：
    1. 首先吸收父记录头 `("rescale.meta", u32_le(M) || u32_le(N) || u32_le(scale_s) || u16_le(quotient_limbs) || u16_le(reserved) || view48(in) || view48(quot) || view48(rem) || view48(r_lo) || view48(r_hi) || view48(q_limbs))`（`reserved` 必须为 `0`）；
    2. `AffineBody("rescale.eq.")`：强制形状 `(M, N)`、常数项 `0`、项表 `[+1*in, -1048576*quot, -1*rem]`；
    3. `AffineBody("rescale.rem_decomp.")`：强制形状 `(M, N)`、常数项 `+524288`、项表 `[+1*rem, -1*r_lo, -65536*r_hi]`；
    4. `LookupRangeBody("rescale.rem_lo.")`：强制 `query_in == unit_make_lookup_query_view(r_lo, 65536, 0)`、`mult == r_lo_mult`、`table_low == 0`、`table_N == 65536`；
    5. `LookupRangeBody("rescale.rem_hi.")`：强制 `query_in == unit_make_lookup_query_view(r_hi, 16, 0)`、`mult == r_hi_mult`、`table_low == 0`、`table_N == 16`；
    6. `AffineBody("rescale.ql_eq.")` 与 `LookupRangeBody("rescale.ql_range.")`：与 `v1.0` §6.3 `0x0A` 商 4-limb 校验完全一致（绑定 `quot`, `q_limbs`, `ql_mult`）。
    *(以上 6 个子体按序使用带尾点前缀 `rescale.eq.`、`rescale.rem_decomp.`、`rescale.rem_lo.`、`rescale.rem_hi.`、`rescale.ql_eq.`、`rescale.ql_range.` 吸收进 transcript；唯一约束 `rem in [-524288, 524287]` 且无域回绕。)*

---

## 4. `VLUPRF\x01\x01` 确定性全阶段调度与流式内存约束

`VLUPRF\x01\x01` 头部格式与 `v1.0` 相同（魔数改为 `"VLUPRF\x01\x01"`，包含 `statement_sha256`、`record_count`），按以下确定性顺序发射全部帧并由 `VLUEOF\x01\x01` 封尾：

1. **阶段 0（`EMBED`）**：
   - `REC_EMBED_ROW_SELECT(TID 0, TID 3, T, D, V)`。
2. **阶段 $1 \dots L$（`LAYER[0] .. LAYER[L-1]`）**：
   - 复用模块化单层调度 `build_s2_layer_schedule(cfg, l)`：
     - 边界绑定：`X = H[l]`, `Y = H[l+1]`, `DY = GH[l+1]`, `DX = GH[l]`, 底座权重与 `LORA_A/B/DA/DB` 取自 `base(l) + 0..12`；
     - `RMSNormFwd` 使用参数化 `RMS_EPS_DEN_RAW` 与 `PUB_RMS_TARGET`；`RMSNormBwd` 使用 `scale_s = D`；`RoPE` 使用参数化 `(S, HD, rope_theta)`；
     - **二段 `CausalSoftmax`**：将 `v1.0` 的单表 `EXP` 替换为 `neg_sh = d0 + 4096*d1`（`REC_AFFINE_EQUAL`）→ `LookupMapping(d0, e0, id=4, N=4096)` → `LookupMapping(d1, e1, id=5, N=4096)` → `HadamardRescaled_New(e0, e1 -> mapped)`，其余行最大值 `sel` 与 `p_view` 商余约束同 `v1.0`；
     - **一阶 `[-128, +128)` `SiLU` / `SiLU_GRAD`**：分解 `gate + 8388608 = 512*q + r`（`q, r, r_off` 均经 `emit_commit_zp(T, FF)` 保证补零位为 `0`，`REC_AFFINE_EQUAL` + `LookupRange(r, 0, 512)` + `REC_AFFINE_EQUAL(r_off - r + 256 = 0)`）→ `LookupMapping(q, s0, id=7, N=32768)` + `LookupMapping(q, g0, id=8, N=32768)` → `delta_act = HadamardRescaled_New(g0, r_off, T, FF, 65536)` → `AFFINE(act - s0 - delta_act = 0)`；反向复用 `(q, r_off, g0)` → `LookupMapping(q, h0, id=9, N=32768)` → `delta_deriv = HadamardRescaled_New(h0, r_off, T, FF, 512)` → `AFFINE(silu_deriv - g0 - delta_deriv = 0)`；
     - **延后 $1/T$**：阶段 6 中先算 `dB_unscaled = MatmulRescaled_New(GV^T, l, Q)` 再 `Rescale(dB_unscaled, LORA_DB[l], T)`；`dA_unscaled = MatmulRescaled_New(dl^T, n1, Q)` 再 `Rescale(dA_unscaled, LORA_DA[l], T)`；
   - 若 $l < L - 1$，紧随发出 `REC_LAYER_BOUNDARY(l, l+1)`；
   - 每层结束时，纯 CPU 验证器立即完成本阶段 IPA 批量验证（基于 `(statement_sha256, stage_idx, fs.state())` 派生随机权重）并释放本层所有局部中间张量的 G1 行承诺（仅保留 $15L+6$ 个全局边界承诺），保证多层验证峰值内存受控。
3. **阶段 $L+1$（`HEAD_CE` 确定性宏序列）**：
   1. `(inv_f, hf) = RMSNormFwd(H[L], W_GAMMA_FINAL)`；
   2. `logits = MatmulRescaled_New(hf, VIEW_TRANSPOSE(W_LM_HEAD), T, D, V, ROLE_ACT)`（`Padded2D` 逻辑形状 `(T, V)`、物理 `(T, V_p)`，经 `emit_commit_zp` 保证尾部 $V_p - V$ 列严格为 `0`）；
   3. **`VocabSoftmaxCE(logits -> p_ce, den_ce, max_v, shifted)`**（全部词表矩阵张量统一采用逻辑形状 `(T, V)`、物理 `(T, V_p)` 的 `Padded2D` 与 `Premise P1` 补零约束，无缝衔接 `logits`、`W_LM_HEAD` 与 `VIEW_ROW_BROADCAST(..., T, V)`）：
      - 预提交 `(T, V)` 补零张量 `sel, shifted, neg_sh, d0, d1, e0, e1, q_prod, rem, rem_sl, p_ce` 与 `(1, T)` 张量 `max_v, den_ce, half_ce, parity_ce`（注：所有 `(T, V)` 张量按需经 `emit_commit_zp` 附 `REC_MASK_ZERO(T, V)` 保证尾部 $V_p - V$ 列恒为 `0`）；
      - 行最大值约束：`HAD(T, V, sel, sel, sel)` → `MATMUL(T, V, 1, sel, PUB_ONES_V, PUB_ONES_T)` → `AFFINE(T, V, shifted - logits + VIEW_ROW_BROADCAST(max_v, T, V) = 0)` → `AFFINE(T, V, neg_sh + shifted = 0)` → `HAD(T, V, PUB_ZERO, sel, neg_sh)`；
      - 二段指数：`AFFINE(T, V, neg_sh - d0 - 4096*d1 = 0)` → `LookupMapping(d0, e0, id=4, N=4096)` → `LookupMapping(d1, e1, id=6, N=16384)` → `exp_v = HadamardRescaled_New(e0, e1, T, V, ROLE_SOFTMAX_AUX, 65536)`；
      - 概率商余（$Q_p = 2^{20}$）：`MATMUL(T, V, 1, exp_v, PUB_ONES_V, den_ce)` → `HAD(1, T, parity_ce, parity_ce, parity_ce)` → `AFFINE(1, T, den_ce - 2*half_ce - parity_ce = 0)` → `Radix16Range(half_ce, 1, T, 0, 2)` → `Radix16Range(p_ce, T, V, 0, 2)` → `HAD(T, V, q_prod, p_ce, VIEW_ROW_BROADCAST(den_ce, T, V))` → `AFFINE(T, V, 1048576*exp_v + VIEW_ROW_BROADCAST(half_ce, T, V) - q_prod - rem = 0)` → `Radix16Range(rem, T, V, 0, 2)` → `Radix16Range(rem_sl, T, V, 0, 2)` → `AFFINE(T, V, rem + rem_sl + 1 - VIEW_ROW_BROADCAST(den_ce, T, V) = 0)`；
   4. **`LogDenUniqueMid(den_ce -> log_den)`**：
      - 预提交 `(1, T)` 张量 `e_ce, pow2_ce, log_e_ce, m_idx_ce, m_ce, log_m_ce, prod_ce, r_ce, r_sl_ce, log_den`；
      - `LookupMapping(e_ce, pow2_ce, id=12, N=16)` → `LookupMapping(e_ce, log_e_ce, id=10, N=16)` → `LookupMapping(m_idx_ce, log_m_ce, id=11, N=32768)` → `AFFINE(1, T, m_ce - m_idx_ce - 32768 = 0)` → `HAD(1, T, prod_ce, pow2_ce, m_ce)` → `AFFINE(1, T, den_ce - 2*prod_ce - r_ce = 0)` → `AFFINE(1, T, r_sl_ce + r_ce + 1 - 2*pow2_ce = 0)` → `LookupRange(r_ce, 0, 65536)` → `LookupRange(r_sl_ce, 0, 65536)` → `AFFINE(1, T, log_den - log_e_ce - log_m_ce = 0)`；
   5. **目标损失与平均损失绑定（固定注册顺序与 `(1, 2)` 标量容器布局）**：
      - 按固定顺序预提交 4 个中间张量：`tgt_prod (ROLE_SOFTMAX_AUX, T, V)`（`emit_commit_zp`）、`tgt_shifted (ROLE_SOFTMAX_AUX, 1, T)`、`loss_rows (ROLE_ACT, 1, T)`、`loss_sum (ROLE_RAW, 1, 2)`；
      - `HAD(T, V, tgt_prod, shifted, PUB_ONE_HOT_TARGETS)`（`shifted` 在有效列等于 `logits - max_v`）→ `MATMUL(T, V, 1, tgt_prod, PUB_ONES_V, tgt_shifted)` → `AFFINE(1, T, loss_rows - log_den + tgt_shifted = 0)` → `MATMUL(1, T, 2, loss_rows, PUB_ONES_T_COL0, loss_sum)`（`loss_sum[0] = sum(loss_rows)`, `loss_sum[1] = 0`）→ `Rescale(loss_sum, LOSS_MEAN, 1, 2, T, 4)`（`loss_sum` 与边界 `TID 5+2L` 逻辑/物理形状均为 `(1, 2)`，直接视图匹配且支持 `d = 1` IPA 打开）→ `AFFINE(1, 2, LOSS_MEAN - loss_mean_q * PUB_ONE_COL0 = 0)`（强制 `LOSS_MEAN[0] == loss_mean_q` 且 `LOSS_MEAN[1] == 0`）；
   6. **输出头与终层 RMSNorm 反向（固定注册顺序）**：
      - 预提交 `d_logits (ROLE_GRAD_AUX, T, V)`（`emit_commit_zp`）；
      - `AFFINE(T, V, d_logits - p_ce + 1048576 * PUB_ONE_HOT_TARGETS = 0)`（尾部 $V_p - V$ 列由 `emit_commit_zp` 与 `p_ce` / `PUB_ONE_HOT_TARGETS` 均为 0 自动保证为 0）；
      - `d_hf = MatmulRescaled_New(d_logits, W_LM_HEAD, T, V, D, ROLE_GRAD_AUX, scale_s=1048576)`（二段余数重缩放，7 个辅助张量按 §3.4 固定顺序注册）；
      - `gh_f = RMSNormBwd(H[L], W_GAMMA_FINAL, d_hf, inv_f)` → `AFFINE(T, D, GH[L] - gh_f = 0)`。
4. **文件尾（`VLUEOF\x01\x01`）**：
   - 与 `v1.0` 同结构，吸收 `summary.record_count`，验证 `transcript_digest`、零尾部字节与全部 IPA 打开（支持每层安全批处理或全局批处理，且 `--no-batch-ipa` 逐条验证结果等价）。

### 4.1 主机内存与流式要求（T2.5）

- 证明端设备侧（GPU）同一时刻最多驻留 **1 层**底座权重与层内临时张量，层间边界 `(H[0..L], GH[0..L])` 驻留主机内存（以 32 字节 `Fr_t` 保存时，`Sheared-LLaMA-1.3B` `L=24, S=64` 约 200 MiB、`S=512` 约 1.6 GiB），**禁止通过磁盘交换层间激活或梯度**。
- 验证端为纯 CPU 零 GPU 程序，逐帧流式读取 `VLUPRF\x01\x01` 并及时释放已完成层的局部中间张量承诺。
