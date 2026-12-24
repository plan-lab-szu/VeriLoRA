# 单元证明公开声明与记录格式规格（`VLUNIT` v1.0）

> 版本：`v1.0` · 日期：2026-12-08
> 配套关系清单：[RELATION_INVENTORY.md](RELATION_INVENTORY.md)

---

## 1. 范围、版本锁定与不变量

本规格定义 `VeriLoRA-next` 单元证明的**双文件二进制线格式**与纯 CPU 独立验证器 `verilora-verify-unit` 的完整校验规则，使任意两套独立实现在相同输入下产生字节级一致的挑战流、证明文件与裁决结果：

1. **公开声明文件（Statement，魔数 `VLUSTM\x01\x00`）**：定义冻结的模型/数值参数组、生成元套件与 17 个边界张量承诺。
2. **单元证明文件（Proof，魔数 `VLUPRF\x01\x00`）**：绑定至声明文件完整字节的 SHA-256 摘要，包含按确定性调度表严格编号的类型化记录流与 transcript 终态文件尾。

### v1.0 范围锁定（Fail-Closed）

- **`v1.0` 仅接受 `scope_kind == 1 (SINGLE_LAYER)`、`flags == 0`、`generator_suite_id == 1` 以及 §4.1 冻结的 S1 参数组（$B \in \{1, 2\}, S = 64, D = 4096, FF = 11008, H = 32, HD = 128, r = 8, Q = 65536$）**。任何其他 `scope_kind`、非零 `flags`、套件或参数组合必须无条件拒绝（`ERR_UNSUPPORTED_SCOPE` / `ERR_UNSUPPORTED_FLAGS` / `ERR_STATEMENT_SCHEMA`），待 S2（`v1.1` 多层与损失）、S3（`v1.2` 盲化承诺与外部绑定）、S4（`v1.3` Libra 掩码）各自定稿调度表与泄露分析后再按版本启用。
- **排除 C4 更新关系**：学习率乘法、更新重缩放与 SGD 参数更新不进入单元证明。
- **淘汰旧打开协议**：既有 `src/multilinear-opening.cu` 的 `(C00, C01, C10, C11)` 协议在已知求值点后再提交交叉项，不具备求值绑定性，**在 `VLUNIT v1.0` 中彻底弃用**，统一替换为可证绑定的标准 **Bulletproofs/Hyrax 内积论证（IPA）**（见 §6.2）。
- **验证器边界**：`verilora-verify-unit` 为纯 CPU C++ 程序，**零 GPU kernel 调用、零 prover 见证访问**；墙钟验证时间从打开声明与证明文件起至输出裁决止。

---

## 2. 基础编码、曲线常量与整数语义契约

所有整数采用**小端无符号（little-endian）**编码，禁止结构体对齐填充；有符号整数 `i32` 采用小端二进制补码。任何校验失败必须立即 `REJECT` 并返回退出码 `2`。所有尺寸乘积与分配长度在 `uint64_t` 内做溢出检查；上限约束为：单张量物理元素数 $\le 2^{26}$、`phys_rows <= 65536`、`phys_cols <= 32768`、`record_count <= 1048576`（违者 `ERR_BOUNDS`）。

### 2.1 BLS12-381 常量（已独立数值验证）

| 符号 | 值（大端十六进制） | 说明 |
|---|---|---|
| 标量域阶 $r$ | `0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001` | `Fr` 模数（255 位） |
| 基域模数 $p$ | `0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab` | `Fp` 模数（381 位） |
| 曲线方程 | $E(\mathbb{F}_p): y^2 = x^3 + 4$ | BLS12-381 $\mathbb{G}_1$ 曲线 |
| BLS 参数 $x_0$ | `-0xd201000000010000` | $\#E(\mathbb{F}_p) = p - x_0 = h_1 \cdot r$ |
| 余因子 $h_1$ | `0x396c8c005555e1568c00aaab0000aaab` | $3 h_1 = (x_0 - 1)^2$ |
| 自同态常数 $\beta_{\text{endo}}$ | `0x5f19672fdf76ce51ba69c6076a0f77eaddb3a93be6f89688de17d813620a00022e01fffffffefffe` | $\beta_{\text{endo}}^3 \equiv 1 \pmod p$，满足 $\psi(P) = (\beta_{\text{endo}} x, y) = [-x_0^2] P$ |

### 2.2 线格式基础类型

| 类型 | 字节数 | 线表示 | 强校验规则 |
|---|---:|---|---|
| `Fr` | 32 | 8 个小端 `u32` limb（**标准整数表示，非 Montgomery**） | 必须满足 $0 \le v < r$（`ERR_NONCANONICAL_FR`） |
| `Fp` | 48 | 12 个小端 `u32` limb（**标准整数表示，非 Montgomery**） | 必须满足 $0 \le v < p$（`ERR_NONCANONICAL_FP`） |
| `G1` | 96 | 规范未压缩仿射 `(Fp x, Fp y)`（无 `z` 坐标，消除 Jacobian 延展性） | 1. `(0, 0)` 唯一编码 $\mathcal{O}_\infty$（因 $(0,0) \notin E(\mathbb{F}_p)$）；<br>2. 非零点须满足 $y^2 \equiv x^3 + 4 \pmod p$（`ERR_POINT_NOT_ON_CURVE`）；<br>3. 须通过素数阶子群检查：以全曲线标量乘加群取负计算 $Q = [-x_0^2]P$，校验 $Q = (\beta_{\text{endo}} x \bmod p, y)$（等价于 $[r]P = \mathcal{O}_\infty$，`ERR_POINT_NOT_IN_SUBGROUP`） |
| `Bytes` | `4 + L` | `u32 len` + `len` 原始字节 | `len` 须在字段上限内（`ERR_BOUNDS`） |

### 2.3 有符号整数不回绕定理、可信声明前提与舍入口径

固定点有符号整数 $z \in [-B, B]$ 编码为 $z \bmod r \in \mathbb{F}_r$（其中 $B < (r-1)/2 \approx 2^{254}$）。若两个有符号整数表达式 $E_1, E_2 \in \mathbb{Z}$ 分别满足 $|E_1| \le B_1$、$|E_2| \le B_2$ 且 $B_1 + B_2 < (r - 1)/2$，则 $E_1 \equiv E_2 \pmod r \iff E_1 = E_2$（在 $\mathbb{Z}$ 上）。

- **v1.0 独立单层可信声明前提（Trusted-Statement Contract）**：在 S3 接入外部承诺认证前，独立验证器仅收到 `VLUSTM` 中的行承诺与声明哈希，无法独立检查冻结底座与层输入承诺的离线构造过程。因此 **`VLUNIT v1.0` 的 `UNIT_PROOF_ACCEPT` 严格证明：在公开声明的 13 个边界输入承诺满足以下两项前提的条件下，4 个边界输出承诺（`Y`, `DX`, `LORA_DA`, `LORA_DB`）精确满足整层全部算术、查表与整数舍入关系**：
  - **前提 P1（边界零填充）**：`W_UP`、`W_GATE`、`W_DOWN` 在有效矩形 $\mathcal{D}$ 外的所有物理填充单元均为 `0`（由 T3.4 离线 $C_{\text{base}}$ 承诺生成器与 S1 夹具构造保证）。
  - **前提 P2（边界有符号整数界）**：全部边界输入张量（`W_*`, `LORA_A/B`, `LAYER_INPUT_X`, `UPSTREAM_GRAD_DY`）均落在有符号整数区间 $[-2^{23}, 2^{23}-1]$（Q16 下 $[-128.0, 128.0)$；由离线 $C_{\text{base}}$、S2 前序层/损失或 S3 状态 $c^S_{i-1}$ 归纳保证）。该前提同时确保诚实 RMS 平方和 $\sum_{j=0}^{4095} x_j^2 + \text{RMS\_EPS\_DEN\_RAW} \le 4096 \cdot 2^{46} + 1.76 \times 10^8 < 2^{59} < 2^{64}$，不溢出见证端 `uint64_t` 累加器与 4-limb 分母界。
- **统一中心舍入规则（`centered_div`）**：本规格中全部重缩放（含 `SoftmaxBwd` 的 `dot` 与 `gs`）统一采用向 $+\infty$ 的中心余数舍入：对偶数 $s$，唯一整数商 $X'$ 与余数 $R$ 满足 $X = s X' + R$ 且 $R \in [-s/2, s/2 - 1]$（即 `centered_div(x, s) = floor((x + s/2) / s)`，匹配 `src/rescaling.cu:31-35`）。**T1.4 单元证明端须修正既有 `softmax_backward_kernel`（`src/verilora-zk-training.cu:807,811` 的 C++ 截断 `/`）为 `centered_div`**，确保所有有符号梯度下的完备性。
- **全 DAG 归纳上界（含未重缩放仿射和）**：
  - 每次 `REC_RESCALE` 固定 $L = 4$ 个 `u16` limb，密码学强制有符号商 $X' \in [-2^{63}, 2^{63}-1]$（与 `int64_t` 一致，且 $L = L_p = 4$ 无空闲 limb 块）；
  - 全图所有未重缩放仿射和均具显式上界：`v = vbase + delta`（$\le 2 \cdot 2^{63}$）、`r1 = X + attn_out`（$< 2^{64}$）、`Y = r1 + mlp`（$< 3 \cdot 2^{63}$）、`gn2 = gn2_up + gn2_gate`（$\le 2 \cdot 2^{63}$）、`gr1 = DY + gr1_norm`（$< 3 \cdot 2^{63}$）、`gn1 = gn1_q + gn1_k + gn1_v + gn1_lora`（$\le 4 \cdot 2^{63} = 2^{65}$）、`DX = gr1 + gx_norm`（$< 5 \cdot 2^{63}$）、`score_sraw/gs_sraw = 5793 * score/gs`（$< 2^{76}$）、`SoftmaxBwd` 的 `diff = gp - dot`（$\le 2 \cdot 2^{63}$）；
  - 最坏情况下，任意宽 $K \le 16384 = 2^{14}$ 的矩阵乘原始和满足 $|X| \le 2^{14} \cdot (2^{65})^2 = 2^{144}$，故 `REC_RESCALE` 两侧满足 $B_X + s \cdot 2^{63} + s/2 < 2^{145} \ll (r - 1)/2 \approx 2^{254}$；
  - `RMSNormFwd` 对 `r1` 计算 `squares` 与 `sums` 时，$|r_1|^2 < 2^{128}$、行平方和 $< 4096 \cdot 2^{128} = 2^{140} \ll (r - 1)/2$，不回绕定理配合 `Radix16Range(den, 4)` 强制真实整数分母 $\text{den} \in [1, 2^{64}-1]$，`lo_sl`/`hi_sl` 采用 $L = 8$（`uint128`，无空闲块）满足上下界不等式之和 $< 2^{131} \ll (r - 1)/2$；
  - `CausalSoftmax` 采用 `Radix16Range(p_view, 2)`、`Radix16Range(half, 2)`、`Radix16Range(rem/rem_sl, 2)`，允许因果第 0 行 `p[0,0] = 65536` 且满足 $p \cdot \text{den} + \text{rem} < 2^{55} \ll (r - 1)/2$。

---

## 3. 安全生成元派生（T1.2 绑定前提）

- `generator_suite_id = 1`（`sha256-tai-cofactor-v1`，v1.0 唯一允许值；其他值均 `ERR_UNSUPPORTED_GENERATOR_SUITE`）：
  对公开 `(family_tag: ASCII, index: u64)`，确定性构造 $P \in \mathbb{G}_1 \setminus \{\mathcal{O}_\infty\}$：
  1. 枚举 `u32` 计数器 $c = 0, 1, \dots, 2^{20}-1$（耗尽则报错 `ERR_GENERATOR_DERIVATION`）；
  2. `base = "VeriLoRA-G1-Gen-v1|" || family_tag || "|" || u64_le(index) || "|" || u32_le(c)`；
  3. 计算 64 字节 $d = \text{SHA256}(\text{base} \| \text{"|0"}) \,\|\, \text{SHA256}(\text{base} \| \text{"|1"})$，按大端 512 位整数对 $p$ 取模得 $x \in \mathbb{F}_p$；
  4. 计算 $rhs = x^3 + 4 \pmod p$；若 $rhs^{(p-1)/2} \not\equiv 1 \pmod p$ 则递增 $c$；否则取 $y_0 = rhs^{(p+1)/4} \pmod p$、$y = \min(y_0, p - y_0)$；
  5. 余因子清除 $P = [h_1](x, y)$；若 $P = \mathcal{O}_\infty$ 则递增 $c$，否则返回 $P$。
- `generator_suite_id = 2`：预留给 RFC 9380 `BLS12381G1_XMD:SHA-256_SSWU_RO_`。

### 三个独立生成元族与前缀嵌套

1. **`hyrax-col`**（索引 $0 \dots 32767$）：数据列基点 $G_0, \dots, G_{W-1}$。全协议物理列宽上限 $W_{\max} = 32768$；相同 `(phys_rows, phys_cols)` 与套件的张量天然具备加法同态性。
2. **`hyrax-ipa-u`**（索引 `0`）：Bulletproofs/Hyrax IPA 内积绑定独立基点 $U$。
3. **`hyrax-blind`**（索引 `0`）：S3 预留盲化基点 $H$（v1.0 不使用）。

### 校验向量（`generator_suite_id = 1`）

| 族与索引 | 命中计数器 $c$ | 规范仿射 $x$（大端 96 hex） | 规范仿射 $y$（大端 96 hex） |
|---|---:|---|---|
| `hyrax-col[0]` | `0` | `0x08bcd2034f0ef20662dc4f52e299a617aa0869255a491fca3d992984d55ddaec2dd94d9512ef280d2cce8dff291fad44` | `0x03595273fc59e8dee13d2b7c033a93bbe77f3b51b93129974c67ee32df7b415b8ba9e71e20902f620dd6e86c79c19f79` |
| `hyrax-col[1]` | `0` | `0x05cf4a241a0b93d1e384f547dec9e1e9573087c4dfc17ab449648a9a26c347eef7623e2dd959fd98f6d17c9e40174f91` | `0x000f992c43b4ebe23dd86a346fe4427f8c7aee721c2c64c6fd5ef4a46d88af3d668baf83fb8416e77e9640290a64a7db` |
| `hyrax-ipa-u[0]` | `0` | `0x1635b18ec3e365ecfc723c72e89ebd853c85a1fb48d8288c193b0e95fbb97ee3443092b8229a7d9354ab300e423b5305` | `0x089432b534f3c0e48fc9045e7645e9e862fe08ca40f66dfec9ae726547d27397783dca48832011c371eaab47f4d52269` |
| `hyrax-blind[0]` | `2` | `0x127e830598335a01b807150213d6eb72d62b6e905b77a38169da9165f304b9f00e3b4869e54d4192304c9d1ab116673d` | `0x17d5f1e21c3ab3583e1f612168160423c0cc480ebe98d184e39fe4ec49d6e2b6c3f24f9391566ae88bdc8bd5a8ddf4db` |

---

## 4. 公开声明文件格式（`VLUSTM\x01\x00`）与显式物理布局

### 4.1 二进制布局与 v1.0 冻结参数组

| 段 | 字段 | 类型 | v1.0 强校验规则 |
|---|---|---|---|
| **文件头** | `magic` | `[u8; 8]` | 固定 `VLUSTM\x01\x00` |
| | `flags` | `u32` | 必须为 `0`（非零即 `ERR_UNSUPPORTED_FLAGS`） |
| | `scope_kind` | `u16` | 必须为 `1`（`SINGLE_LAYER`；其他值 `ERR_UNSUPPORTED_SCOPE`） |
| | `generator_suite_id` | `u16` | 必须为 `1`（其他值 `ERR_UNSUPPORTED_GENERATOR_SUITE`） |
| | `scope_flags` | `u32` | bit 0：`SCOPE_FLAG_SYNTH_WEIGHTS`（仅允许 `model_digest` 全 0 时置 1）；bit 1–31 必须为 0 |
| **冻结 S1 模型与数值配置** | `num_layers` | `u32` | 必须为 `1` |
| | `layer_start` | `u32` | 层号（S1 须满足 `layer_start <= 65535`，默认 `0`；所有声明与中间张量 `u16 layer_idx` 须精确匹配此值） |
| | `batch_size` (`B`) | `u32` | **必须为 `1` 或 `2`**（其他值 `ERR_UNSUPPORTED_SCOPE`） |
| | `seq_len` (`S`) | `u32` | **必须为 `64`** |
| | `hidden_dim` (`D`) | `u32` | **必须为 `4096`** |
| | `ffn_dim` (`FF`) | `u32` | **必须为 `11008`** |
| | `num_heads` (`H`) | `u32` | **必须为 `32`** |
| | `head_dim` (`HD`) | `u32` | **必须为 `128`** |
| | `lora_rank` (`r`) | `u32` | **必须为 `8`** |
| | `vocab_size` (`V`) | `u32` | **必须为 `0`** |
| | `numeric_spec_version` | `u32` | **必须为 `0`**（对应本规格 §5.2 冻结 Q16 表与 `attn_scale = 5793`） |
| | `fixed_point_q` (`Q`) | `u32` | **必须为 `65536`** |
| | `rms_eps_den_raw` | `u64` | **必须为 `175921860`** |
| | `model_digest` | `[u8; 32]` | 底座权重清单摘要；若非 `SCOPE_FLAG_SYNTH_WEIGHTS` 不得全 0 |
| | `model_revision` | `Bytes` | 上限 128 B |
| | `external_ext` | `Bytes` | 必须为空（`len == 0`）；S3+ 承载外部绑定 |
| **边界承诺表** | `boundary_count` | `u32` | 必须为 `17` |
| | `boundaries[17]` | `TensorDecl[17]` | `tensor_id = 0..16` 严格按 §4.3 顺序声明 |
| **文件尾** | `eof` | — | 无多余字节（`ERR_TRAILING_BYTES`） |

### 4.2 显式物理布局（`layout_kind`）与平坦坐标切分

每条 `TensorDecl` 编码为：
`u32 tensor_id | u16 role_id | u16 layer_idx | u8 layout_kind | u8 reserved_zero[3] | u32 logical_rows | u32 logical_cols | u32 phys_rows | u32 phys_cols | G1 row_commitments[phys_rows]`

强校验 `reserved_zero == {0, 0, 0}`、`layer_idx == (u16)statement.layer_start`（`layer_start <= 65535`）、`phys_cols <= 32768`、`phys_rows <= 65536`、`uint64_t(phys_rows) * phys_cols <= (1ULL << 26)`。`layout_kind` 仅允许以下两种值（其他值 `ERR_STATEMENT_SCHEMA`）：

1. **`layout_kind = 0`（`LAYOUT_2D_PADDED`）**：
   - 物理轴必须精确满足 `phys_rows = (logical_rows == 1) ? 1 : next_pow2(logical_rows)` 与 `phys_cols = max(2, next_pow2(logical_cols))`，且 $1 \le M \le M_p$、$1 \le N \le N_p$；
   - 有效矩形 $\mathcal{D} = [0, M) \times [0, N) \subseteq [0, M_p) \times [0, N_p)$；所有 $\mathcal{D}$ 外填充单元必须为 `0`（底座由 P1 保证；**凡 prover 提交的 $M < M_p$ 或 $N < N_p$ 的中间张量，须在注册后按 §8 立即通过 `REC_MASK_ZERO` 密码学强制为 `0`**，而 `REC_RESCALE` 的 `rem` 与 `q_limbs` 由父记录仿射/查表方程自动迫使 $\mathcal{D}$ 外为 `0`）；
   - **平坦坐标与 IPA 切分**：给定逻辑 2D 点 `(u_col, u_row)`（LSB-first，`u_col` 宽 $\log_2(N_p)$、`u_row` 宽 $\log_2(M_p)$，单行时 `u_row` 为空），IPA 直接使用 `(p_col = u_col, p_row = u_row)`。
2. **`layout_kind = 1`（`LAYOUT_FLAT_FOLDED`）**：
   - 仅允许 `logical_rows` 与 `logical_cols` 均为 2 的幂且总元素数 $E = M \cdot N \ge 2$；物理轴必须精确满足 **`phys_cols = min(E, 32768)`**、**`phys_rows = E / phys_cols`**；
   - 无任何填充单元（$\chi_{\mathcal{D}} \equiv 1$）；
   - **平坦坐标与 IPA 切分**：给定逻辑 2D 点 `(u_col, u_row)`（总长 $\log_2 E$），先拼接为单一 LSB-first 向量 `p = u_col || u_row`，再按物理列宽切分为 **`p_col = p[0 .. log2(phys_cols)-1]`** 与 **`p_row = p[log2(phys_cols) .. log2(E)-1]`** 送入 IPA。
   - **用途**：`LORA_A/B/dA/dB`（逻辑 `(8, 4096)`/`(4096, 8)` 折叠为 `(1, 32768)` 单行承诺，每矩阵单 G1 点）与超长 1D 重数表（如 `u16_range` `(1, 65536) -> (2, 32768)`、`SILU` `(1, 524288) -> (16, 32768)`），将全协议生成元列宽严格封顶在 `32768`。

### 4.3 S1 公开声明 17 个边界张量（`TID 0..16`）

记 $T = B \cdot 64$（`64` 或 `128`）。

| `TID` | `role_id` | 名称 | `layout_kind` | `(logical_rows, logical_cols)` | `(phys_rows, phys_cols)` | 外部归属 |
|---:|---:|---|---:|---|---|---|
| `0` | `0x0001` | `W_GAMMA1` | `0` | `(1, 4096)` | `(1, 4096)` | $C_{\text{base}}$ |
| `1` | `0x0002` | `W_GAMMA2` | `0` | `(1, 4096)` | `(1, 4096)` | $C_{\text{base}}$ |
| `2` | `0x0003` | `W_Q` | `0` | `(4096, 4096)` | `(4096, 4096)` | $C_{\text{base}}$ |
| `3` | `0x0004` | `W_K` | `0` | `(4096, 4096)` | `(4096, 4096)` | $C_{\text{base}}$ |
| `4` | `0x0005` | `W_V` | `0` | `(4096, 4096)` | `(4096, 4096)` | $C_{\text{base}}$ |
| `5` | `0x0006` | `W_O` | `0` | `(4096, 4096)` | `(4096, 4096)` | $C_{\text{base}}$ |
| `6` | `0x0007` | `W_UP` | `0` | `(4096, 11008)` | `(4096, 16384)` | $C_{\text{base}}$（P1 零填充） |
| `7` | `0x0008` | `W_GATE` | `0` | `(4096, 11008)` | `(4096, 16384)` | $C_{\text{base}}$（P1 零填充） |
| `8` | `0x0009` | `W_DOWN` | `0` | `(11008, 4096)` | `(16384, 4096)` | $C_{\text{base}}$（P1 零填充） |
| `9` | `0x0010` | `LORA_A` | `1` | `(8, 4096)` | `(1, 32768)` | $c^S_{i-1}$ |
| `10` | `0x0011` | `LORA_B` | `1` | `(4096, 8)` | `(1, 32768)` | $c^S_{i-1}$ |
| `11` | `0x0020` | `LAYER_INPUT_X` | `0` | `(T, 4096)` | `(T, 4096)` | 输入激活 $x$（P2） |
| `12` | `0x0021` | `LAYER_OUTPUT_Y` | `0` | `(T, 4096)` | `(T, 4096)` | 输出激活 $y$ |
| `13` | `0x0022` | `UPSTREAM_GRAD_DY` | `0` | `(T, 4096)` | `(T, 4096)` | 上游梯度（P2） |
| `14` | `0x0023` | `DOWNSTREAM_GRAD_DX` | `0` | `(T, 4096)` | `(T, 4096)` | 下游梯度 `gx` |
| `15` | `0x0030` | `LORA_DA` | `1` | `(8, 4096)` | `(1, 32768)` | $c^g$（与 `LORA_A` 同布局） |
| `16` | `0x0031` | `LORA_DB` | `1` | `(4096, 8)` | `(1, 32768)` | $c^g$（与 `LORA_B` 同布局） |

---

## 5. 可组合视图化打开机制（`TensorView`）与冻结公开表

### 5.1 48 字节 `TensorView` 与公开 MLE 哨兵

每处张量操作数引用编码为定长 48 字节 `TensorView`：
`u32 tensor_id | u8 view_mode | u8 view_flags | u16 reserved_zero | u32 param0 | u32 param1 | Fr pad_const`

- `reserved_zero` 必须为 `0`；`view_flags` 仅 bit 0（`VIEW_FLAG_TRANSPOSE = 0x01`）已定义，bit 1–7 必须为 `0`；**凡非 `VIEW_CONST_PAD (3)` 的视图（`view_mode ∈ {0, 1, 2, 4, 5, 6}`）必须满足 `pad_const == 0`**（违者 `ERR_VIEW_MISMATCH`）。
- **验证器本地公开 MLE 保留哨兵 `tensor_id`（必须配 `view_mode = 0, view_flags = 0, param0 = 0, param1 = 0, pad_const = 0`）**：
  - `0xFFFF0001 = PUB_ZERO`：恒 `0`；
  - `0xFFFF0002 = PUB_ONES(4096)`：`(4096, 1)` 全 `1`（MLE 恒 `1`）；
  - `0xFFFF0003 = PUB_ONES_S(64)`：`(64, 1)` 或 `(1, 64)` 全 `1`（MLE 恒 `1`）；
  - `0xFFFF0004 = PUB_CAUSAL_MASK(64, 64)`：`(64, 64)` 下三角矩阵 `M[r, c] = (r >= c) ? 1 : 0`；
  - `0xFFFF0005 = PUB_ROPE_COS(T, 4096)`：将 `(u_col, u_row)` 拆为 `u_col = (u_lane[0..5], u_half, u_head[0..4])`、`u_row = (u_pos[0..5], u_batch)`，精确 MLE 为 $\widetilde{\text{ROPE\_COS\_64x64}}(u_{\text{lane}}, u_{\text{pos}})$；
  - `0xFFFF0006 = PUB_ROPE_SIN_FWD(T, 4096)`：精确 MLE 为 $(2 u_{\text{half}} - 1) \cdot \widetilde{\text{ROPE\_SIN\_64x64}}(u_{\text{lane}}, u_{\text{pos}})$（匹配 `within < 64 ? -s : +s`）；
  - `0xFFFF0007 = PUB_ROPE_SIN_INV(T, 4096)`：精确 MLE 为 $(1 - 2 u_{\text{half}}) \cdot \widetilde{\text{ROPE\_SIN\_64x64}}(u_{\text{lane}}, u_{\text{pos}})$（匹配反向 `within < 64 ? +s : -s`）；
  - `0xFFFF0008 = PUB_RMS_TARGET(1, T)`：恒常数 $4 \cdot 4096 \cdot 65536^4 = \text{0x40000000000000000000}$。
  - 任何 `tensor_id >= 0xFFFF0000` 仅允许以上 8 值；公开哨兵**不序列化 `OpeningProof` 且不执行 IPA transcript 步骤**。

设目标关系请求的逻辑 2D 坐标为 `(u_col, u_row)`（LSB-first，单元素轴为空向量）。若置 `VIEW_FLAG_TRANSPOSE`，先交换为 `(u_row, u_col)` 再应用下方基础映射：

| `view_mode` | 名称 | 参数与精确求值规则（验证器端） |
|---:|---|---|
| `0` | `VIEW_DIRECT` | `param0 = param1 = 0, pad_const = 0`。按 §4.2 布局规则在 `(u_col, u_row)` 打开 `tensor_id` |
| `1` | `VIEW_ROW_BROADCAST` | 源为 `LAYOUT_2D_PADDED` 1D 行向量 `(1, R)`（参数 `param0 = R, param1 = C`）。以 `(u_col_src = u_row, empty)` 打开源张量得 $v$；若目标列轴有填充（$C < C_p$）输出 $v \cdot \widetilde{\mathbf{1}_{[0, C)}}(u_{\text{col}})$，否则输出 $v$ |
| `2` | `VIEW_COL_BROADCAST` | 源为 `LAYOUT_2D_PADDED` 1D 行向量 `(1, C)`（如 `W_GAMMA1/2`；参数 `param0 = R, param1 = C`）。以 `(u_col_src = u_col, empty)` 打开源张量得 $v$；若目标行轴有填充（$R < R_p$）输出 $v \cdot \widetilde{\mathbf{1}_{[0, R)}}(u_{\text{row}})$，否则输出 $v$ |
| `3` | `VIEW_CONST_PAD` | 源为已证零填充的 `LAYOUT_2D_PADDED` 张量（$\mathcal{D}=[0,M)\times[0,N) \subseteq [0,M_p)\times[0,N_p)$），在查询域 $2^K \ge M_p N_p$（`param0 = K, param1 = 0`）上对 $\mathcal{D}$ 外全部单元（含每行 `[N, N_p)`、末尾行 `[M, M_p)` 与外部 `[M_p N_p, 2^K)`）统一填 `pad_const`。将点 $p \in \mathbb{F}^K$ 拆为 `(p_col, p_row, p_ext)`，打开源张量于 `(p_col, p_row)` 得 $v_0$，计算：<br>$\chi_{\text{live}}(p) = \widetilde{\mathbf{1}_{[0, N)}}(p_{\text{col}}) \cdot \widetilde{\mathbf{1}_{[0, M)}}(p_{\text{row}}) \cdot \text{eq}(p_{\text{ext}}, 0)$，<br>$\widetilde{T_{\text{padded}}}(p) = \text{eq}(p_{\text{ext}}, 0) \cdot v_0 + \text{pad\_const} \cdot (1 - \chi_{\text{live}}(p))$ |
| `4` | `VIEW_HEAD_SLICE` | 源为 `(B, S, H, HD)` 全 2 的幂 `(T, D)` 张量（`param0 = b < B, param1 = h < H`）。给定 `(S, HD)` 点 `(u_hd, u_s)`（经 `VIEW_FLAG_TRANSPOSE` 时先交换），拼装 `u_col = (u_hd, bits(h))`、`u_row = (u_s, bits(b))` 打开父张量 |
| `5` | `VIEW_BHS_SLICE` | 源为 `(B*H*S, S)` 聚合张量（如 `P_ALL`，`param0 = b < B, param1 = h < H`）。给定 `(S, S)` 点 `(u_col_s, u_row_s)`（支持 `VIEW_FLAG_TRANSPOSE`），拼装 `u_col = u_col_s`、`u_row = (u_row_s, bits(h), bits(b))` 打开父张量 |
| `6` | `VIEW_ROW_SELECT` | 源为 `(logical_rows, logical_cols)`（物理 `(phys_rows, phys_cols)`），按块号 `param0 = block_idx` 与块高 `param1 = block_rows`（须为整除 `phys_rows` 的 2 的幂且 `block_idx * block_rows < logical_rows`；单行选 `block_rows = 1`）切块。给定 `(u_col, u_row)`（`block_rows == 1` 时 `u_row` 为空），拼装 **`(u_col, u_row, bits(block_idx))`**（`bits(block_idx)` 宽 $\log_2(\text{phys\_rows} / \text{block\_rows})$）打开源张量 |

> **公共前缀示性函数递归定义**：对 $0 \le L \le 2^d$ 与 LSB-first 坐标 $u = (u_0, \dots, u_{d-1})$，$\widetilde{\mathbf{1}_{[0, L)}}(u)$ 定义为：$L=0 \Rightarrow 0$；$L=2^d \Rightarrow 1$；若 $L \le 2^{d-1}$ 则 $(1 - u_{d-1})\widetilde{\mathbf{1}_{[0,L)}}(u_{0..d-2})$；否则 $(1 - u_{d-1}) + u_{d-1}\widetilde{\mathbf{1}_{[0, L-2^{d-1})}}(u_{0..d-2})$。

### 5.2 v1.0 冻结公开非线性与 RoPE 表（精确生成规则与 SHA-256 摘要）

所有表项均以 IEEE-754 `binary64` 计算后按 `llround`（half-away-from-zero）取整为小端 `i32`（再以有符号整数对称提升为 `Fr`）；实现方生成后**必须在启动时自检下表全部 5 个小端 `i32` 字节流 SHA-256 摘要**（已跨 C `libm` 与 Python `math` 逐项验证 100% 字节一致）：

| 表名 / `table_id` | 域与项数 $N$ | 精确生成公式（$Q = 65536$） | 首/末项与小端 `i32[]` SHA-256 摘要 |
|---|---|---|---|
| `EXP` (`table_id = 1`) | $x_q \in [-8191, 0]$，$N = 8192$ | `llround(Q * exp(x_q / Q))` | `M[0]=57836, M[8191]=65536`<br>`0ed71882ba6797b334de4d28630ccf1c8ed967ac5725596e3cc0cc65033ce2ad` |
| `SILU` (`table_id = 2`) | $x_q \in [-262144, 262143]$，$N = 524288$ | $x = x_q / Q, \sigma = 1/(1+e^{-x})$，`llround((x * σ) * Q)` | `M[0]=-4715, M[262144]=0, M[524287]=257428`<br>`5f298eb12a02ad9586de832ce168d542141cc25176414685296083705ee6f156` |
| `SILU_GRAD` (`table_id = 3`) | $x_q \in [-262144, 262143]$，$N = 524288$ | `llround((σ * (1 + x * (1 - σ))) * Q)` | `M[0]=-3451, M[262144]=32768, M[524287]=68987`<br>`74ed33f7206217809eb316ef6386f7bb6ecbc4cd061771db8527dfe36df25481` |
| `ROPE_COS_64x64` | `pos ∈ [0, 64), lane ∈ [0, 64)`，行主序 $4096$ 项 | $\theta = \text{pos} / 10000^{2\cdot\text{lane}/128}$，`llround(cos(θ) * Q)` | `p0l0=65536, p1l0=35409, p63l63=65534`<br>`41191e57df9a712f59a3dc5d1c71d38dca1720ca077a57c2d29b6d02459db9c9` |
| `ROPE_SIN_64x64` | `pos ∈ [0, 64), lane ∈ [0, 64)`，行主序 $4096$ 项 | $\theta = \text{pos} / 10000^{2\cdot\text{lane}/128}$，`llround(sin(θ) * Q)` | `p0l0=0, p1l0=55147, p63l63=477`<br>`cb067c8868184226de4cb19c6790e3743f7fb0c755b53ef0f5de284ff228230a` |

---

## 6. 证明文件封装、可证绑定打开（IPA）与记录目录

### 6.1 文件封装（`VLUPRF\x01\x00`）

| 段 | 字段 | 类型 | 校验规则 |
|---|---|---|---|
| **文件头** | `magic` | `[u8; 8]` | 固定 `VLUPRF\x01\x00` |
| | `flags` | `u32` | 须严格等于声明文件 `flags`（v1.0 为 `0`） |
| | `statement_sha256` | `[u8; 32]` | 须等于声明文件完整字节的 SHA-256（`ERR_STATEMENT_HASH_MISMATCH`） |
| | `record_count` | `u32` | 必须精确等于 §8.3 冻结调度表长度（`B=1` 为 `4591`，`B=2` 为 `8655`） |
| | `body_byte_length` | `u64` | 记录流总字节数，解析完毕必须精确相等 |
| **记录流** | `records[record_count]` | `RecordFrame[]` | 每帧：`u16 record_type \| u16 record_flags \| u32 seq_idx \| u32 payload_len \| u8 payload[payload_len]`；强校验 `record_flags == 0`、`seq_idx == next_seq`（从 `0` 严格递增至 `record_count - 1`）、payload 精确耗尽 |
| **文件尾** | `eof_magic` | `[u8; 8]` | 固定 `VLUEOF\x01\x00` |
| | `transcript_digest` | `[u8; 32]` | 须等于重放结束后的 32 字节 transcript 终态（`ERR_TRANSCRIPT_DIGEST`） |
| | `eof` | — | 须 `next_seq == record_count` 且无尾部多余字节（`ERR_TRAILING_BYTES`） |

### 6.2 可证求值绑定的多线性打开载荷（`OpeningProof` — Bulletproofs/Hyrax IPA）

对物理形状 `(R = phys_rows, W = phys_cols = 2^d >= 2)`、行承诺 `C_rows[0..R-1]` 在 IPA 物理坐标 `(p_col, p_row)` 处打开声称值 `claim`：

- **线编码**：`Fr claim | G1 L[d] | G1 R[d] | Fr a_final`（`32 + 192*d + 32` 字节）。
- **诚实证明者构造（确定性字节对齐规范）**：
  1. 令初始行折叠向量 $a^{(0)}_j = \sum_{i=0}^{R-1} \text{eq}(p_{\text{row}}, i) \cdot M_{i,j}$（$j \in [0, W)$，$R=1$ 时 $a^{(0)}_j = M_{0,j}$），列权重向量 $b^{(0)}_j = \text{eq}(p_{\text{col}}, j)$，生成元 $G^{(0)}_j = G_j$，声称值 $\text{claim} = \langle a^{(0)}, b^{(0)} \rangle$；
  2. 按 §7.3 吸收目标标识、`p_col`、`p_row`、`claim` 后派 $w \in \mathbb{F}_r$，令 $U' = [w] U$；
  3. 对 $k = 0 \dots d-1$（按列坐标高位优先，取半宽 $n_k = 2^{d-1-k}$）：将当前向量按前半/后半切分为 $a_L = a^{(k)}[0..n_k-1], a_R = a^{(k)}[n_k..2n_k-1]$（$b_L, b_R, G_L, G_R$ 同理），计算并发送规范群点：
     $$L_k = \sum_{i=0}^{n_k-1} [a_L[i]] G_R[i] + \Bigl[\sum_{i=0}^{n_k-1} a_L[i]\, b_R[i]\Bigr] U', \qquad R_k = \sum_{i=0}^{n_k-1} [a_R[i]] G_L[i] + \Bigl[\sum_{i=0}^{n_k-1} a_R[i]\, b_L[i]\Bigr] U'$$
     吸收 $(L_k, R_k)$ 后派 $x_k \in \mathbb{F}_r$，折叠更新：$a^{(k+1)}_i = x_k a_L[i] + x_k^{-1} a_R[i]$、$b^{(k+1)}_i = x_k^{-1} b_L[i] + x_k b_R[i]$、$G^{(k+1)}_i = [x_k^{-1}] G_L[i] + [x_k] G_R[i]$；
  4. 轮次结束后输出 `a_final` $= a^{(d)}_0$ 并吸收至 transcript。
- **验证器方程（离散对数假设下严格求值绑定）**：
  1. 折叠行承诺：$C_{\text{row}} = \sum_{i=0}^{R-1} \text{eq}(p_{\text{row}}, i) \cdot C_{\text{rows}}[i]$（若 $R=1$ 则 $C_{\text{row}} = C_{\text{rows}}[0]$）；
  2. 按 §7.3 `ABSORB_AND_VERIFY_IPA` 吸收目标标识、`p_col`、`p_row`、`claim` 后派 $w \in \mathbb{F}_r$（$w = 0 \Rightarrow$ `ERR_DEGENERATE_CHALLENGE`），令 $U' = [w] U$、$P_0 = C_{\text{row}} + [\text{claim}] U'$；
  3. 对 $k = 0 \dots d-1$（列坐标高位优先 $m = d - 1 - k$）：读取规范 $(L_k, R_k) \in \mathbb{G}_1^2$，先吸收再派 $x_k \in \mathbb{F}_r$（$x_k = 0 \Rightarrow$ `ERR_DEGENERATE_CHALLENGE`），更新 $P_{k+1} = [x_k^2] L_k + P_k + [x_k^{-2}] R_k$；
  4. 读取并吸收 $a_0 = \text{a\_final} \in \mathbb{F}_r$；
  5. 计算 $b_{\text{final}} = \prod_{k=0}^{d-1} \bigl(x_k^{-1}(1 - p_{\text{col}}[d-1-k]) + x_k \cdot p_{\text{col}}[d-1-k]\bigr)$、$s_j = \prod_{k=0}^{d-1} \bigl((j \gg (d-1-k)) \& 1 \,?\; x_k : x_k^{-1}\bigr)$、$G_{\text{final}} = \sum_{j=0}^{W-1} [s_j] G_j$；
  6. 核验 $P_d \stackrel{?}{=} [a_0] G_{\text{final}} + [a_0 \cdot b_{\text{final}}] U'$（不等则 `ERR_OPENING_REJECTED`）。

### 6.3 全部类型化记录目录（`0x01`–`0x0C`）与强制验证器方程

> **Sumcheck 轮多项式系数序列化统一约定**：本目录中所有 `rounds[i][0..deg]` 均按**升幂基**编码为 $[c_0, c_1, \dots, c_{\text{deg}}]$，表示单变量多项式 $\sum_{j=0}^{\text{deg}} c_j t^j$。

| `type` | 名称 | Payload 精确字段 | 强制验证器核验方程 |
|---:|---|---|---|
| `0x01` | `REC_COMMIT_TENSOR` | `TensorDecl` | 校验 `tensor_id == next_tid` 且严格匹配 §8 调度表下一个槽位的 `(role_id, layer_idx, layout_kind, logical_rows, logical_cols, phys_rows, phys_cols)`；全 `G1` 过曲线/子群检查后注册 |
| `0x02` | `REC_OPENING` | `TensorView view \| u8 point_mode \| u8 reserved_zero[3] \| u32 point_len \| OpeningProof open` | v1.0 强制 `point_mode == 0` 且 `reserved_zero == {0,0,0}`（`point_mode != 0` 拒绝 `ERR_VIEW_MISMATCH`；显式固定点模式留待 v1.1+）；校验 `point_len` 等于视图逻辑坐标维数，派随机点并验证 IPA |
| `0x03` | `REC_AFFINE_EQUAL` | `u32 logical_rows \| u32 logical_cols \| u16 term_count \| u16 reserved_zero \| Fr const_term \| (Fr coeff, TensorView view)[term_count] \| OpeningProof opens[non_pub_count]` | 校验 `reserved_zero == 0`；派 $u = (u_c, u_r)$（宽 $d_c + d_r$）；逐项执行视图映射（公开哨兵本地求值且省略 `OpeningProof`，非公开项按序消耗 `opens` 验 IPA）得 $v_i$；计算 $\chi_{\mathcal{D}} = \widetilde{\mathbf{1}_{[0,M)}}(u_r)\widetilde{\mathbf{1}_{[0,N)}}(u_c)$；强验 $\sum_{i=0}^{k-1} \text{coeff}[i] \cdot v_i + \text{const\_term} \cdot \chi_{\mathcal{D}} \stackrel{?}{=} 0$（`ERR_AFFINE_MISMATCH`） |
| `0x04` | `REC_TRANSPOSE` | `u32 rows \| u32 cols \| TensorView a \| TensorView b \| OpeningProof open_a \| OpeningProof open_b` | 派 `u_c`（宽 $d_c$）、`u_r`（宽 $d_r$）；验 `a` 于 `(u_c, u_r)` 与 `b` 于 `(u_r, u_c)` 打开相等（`ERR_PERM_MISMATCH`） |
| `0x05` | `REC_ROPE_PAIR_PERM` | `u32 num_tokens_heads \| u32 half_hd \| TensorView in \| TensorView paired \| OpeningProof open_in \| OpeningProof open_pair` | $d_l = \log_2(\text{half\_hd}), d_t = \log_2(\text{num\_tokens\_heads})$；派 `u_lane, u_half, u_th`；将平坦点 `p = u_lane \|\| [u_half] \|\| u_th`（以及 `in` 的 `1 - u_half`）按物理列宽拆为 `p_col = p[0..d_c-1], p_row = p[d_c..d_c+d_r-1]`；验 `paired` 与 `in` 打开相等（`ERR_PERM_MISMATCH`） |
| `0x06` | `REC_HADAMARD` | `u32 logical_rows \| u32 logical_cols \| TensorView out \| TensorView left \| TensorView right \| Fr rounds[d][3] \| Fr final_claim \| OpeningProof open_out? \| OpeningProof open_left? \| OpeningProof open_right?` | $d = d_c + d_r = \log_2(M_p N_p) \ge 1$（`u`/`v` 均拆为 `col = [0..d_c-1], row = [d_c..d-1]`）。派 $u \in \mathbb{F}^d$；令 `cur = is_pub(out) ? eval_pub(out, u) : open_out.claim`；对 $i = 0 \dots d-1$（$idx = d-1-i$）：记升幂未加权二次多项式 $q_i(t) = c_0 + c_1 t + c_2 t^2$，乘以 $\text{eq}(u[idx], t) = (1 - u[idx])(1 - t) + u[idx]\cdot t$ 得三次多项式 $p_i(t) = \text{eq}(u[idx], t) \cdot q_i(t)$，验 `cur == p_i(0) + p_i(1)`，派 $v[idx]$，并按**未加权**多项式更新 `cur = q_i(v[idx])`（匹配 `src/proof.cu:255`）；终值验 `cur == final_claim == v_left * v_right`；验全部非公开操作数 IPA |
| `0x07` | `REC_MATMUL` | `u32 m \| u32 k \| u32 n \| TensorView a \| TensorView b \| TensorView c \| Fr rounds[d_k][3] \| Fr final_claim \| OpeningProof open_c? \| OpeningProof open_a \| OpeningProof open_b?` | $d_m = \log_2(m_p), d_k = \log_2(k_p), d_n = (n == 1) ? 0 : \log_2(n_p)$。派 `u_batch`（宽 $d_m$），仅当 $d_n > 0$ 时再派 `u_out`（宽 $d_n$）；`cur = is_pub(c) ? eval_pub(c, c_pt) : open_c.claim`；对 $i = 0 \dots d_k-1$（$idx = d_k-1-i$）：升幂二次多项式 $p_i(t) = c_0 + c_1 t + c_2 t^2$ 验 `cur == p_i(0) + p_i(1)`，派 $u_k[idx]$，更新 `cur = p_i(u_k[idx])`；终值验 `cur == final_claim == v_a * v_b`。**显式打开坐标映射（低列位在前）**：<br>• **`n > 1`**：`c` 于 `(u_col = u_out, u_row = u_batch)`、`a` 于 `(u_col = u_k, u_row = u_batch)`、`b` 于 `(u_col = u_out, u_row = u_k)`；<br>• **`n == 1`（归约至规范 1D 行向量 `(1, m)`）**：**`c` 于 `(u_col = u_batch, u_row = empty)`**、`a` 于 `(u_col = u_k, u_row = u_batch)`、`b` 为 `(k, 1)` 列向量（S1 中恒为 `PUB_ONES`/`PUB_ONES_S` 本地求值 `1`；若为 `(1, k)` 已承诺向量则打开于 `(u_col = u_k, u_row = empty)`） |
| `0x08` | `REC_LOOKUP_RANGE` | `u32 query_D \| u32 table_N \| i32 table_low \| TensorView query \| TensorView mult \| G1 inv_rows[inv_r] \| Fr rounds[K][4] \| Fr final_claim \| Fr terminal[5] \| OpeningProof open_query \| OpeningProof open_inv \| OpeningProof open_mult` | **确定性查询域与填充值规则**：设源张量物理元素数为 $E_{\text{src}} = M_p N_p$，强校验 **`query_D == max(E_src, table_N)`**（$2^K$）；当 $E_{\text{src}} < \text{table\_N}$ 或源张量带 2D 填充时 `query` 必须用 **`VIEW_CONST_PAD(K, pad_const = 0)`**（v1.0 全部范围表均含 `0`，重数在索引 `0 - table_low` 计入 $D - |\mathcal{D}|$ 填充次数），否则用 `VIEW_DIRECT`。内联逆查询固定 **`inv_c = min(query_D, 32768), inv_r = query_D / inv_c`**；重数 `mult` 为 `mult_c = min(table_N, 32768), mult_r = table_N / mult_c`。派 $\beta$ → 验 `table_low + i + beta != 0` 对 $\forall i \in [0, N)$（`ERR_LOOKUP_ZERO_DENOM`）→ 校验并吸收 `inv_rows[inv_r]` → 派 $\alpha, u \in \mathbb{F}^K$ → 初始声明 `cur = alpha + alpha^2`；Phase 1（$d_1 = K - n$）与 Phase 2（$d_2 = n$）逐轮验升幂三次多项式 $p_i(t) = \sum_{j=0}^3 c_j t^j$ 满足 `cur == p_i(0) + p_i(1)`、派 $v_1[d_1-1-i]$ 或 $v_2[d_2-1-(i-d_1)]$、更新 `cur = p_i(ch)`；令 $v = (v_2, v_1)$，$\alpha_{\text{final}} = \alpha \prod_{j=0}^{K-1}\text{eq}(u[j], v[j])$，$\alpha_{\text{sq}} = \alpha^2 \prod_{j=0}^{n-1}\text{eq}(u[j], v_2[j])$；记 `terminal = (A, S, B, T, m)`，验 `cur == final_claim` 及精确终值方程：<br>`final_claim == alpha_final * A * (S + beta) + (N/D) * alpha_sq * B * (T + beta) + A - (N/D) * m * B`；<br>验 $T = \widetilde{\text{table}}(v_2)$、$B = \widetilde{\text{inv\_table}_\beta}(v_2)$、$S = \text{eval}(\text{query}, v)$、$A = \text{open\_inv}(v)$（绑定至 `inv_rows`）、$m = \text{open\_mult}(v_2)$（不含冗余未验的 `mult_claim`） |
| `0x09` | `REC_LOOKUP_MAPPING` | `u32 query_D \| u32 table_N \| u16 table_id \| u16 reserved_zero \| TensorView query_in \| TensorView query_out \| TensorView mult \| G1 inv_rows[inv_r] \| Fr rounds[K][4] \| Fr final_claim \| Fr terminal[5] \| OpeningProof open_in \| OpeningProof open_out \| OpeningProof open_inv \| OpeningProof open_mult` | `reserved_zero == 0`，`table_id ∈ {1, 2, 3}` 对应 §5.2 冻结表；`query_D = max(E_src, table_N)` 与 `inv_r`/`mult` 规则同 `0x08`；先派 `r_c` 再派 `beta` → 验合并表 $T_{\text{com}}[i] = T[i] + r_c M[i]$ 满足 $T_{\text{com}}[i] + \beta \ne 0$ → 校验并吸收 `inv_rows[inv_r]` → 派 `alpha, u` → 执行与 `0x08` 相同的两阶段三次 sumcheck 与终值方程；验 $T_{\text{com}}(v_2) = \text{terminal}[3]$、$B_{\text{com}}(v_2) = \text{terminal}[2]$、$S_{\text{com}} = \text{eval}(\text{query\_in}, v) + r_c \cdot \text{eval}(\text{query\_out}, v) = \text{terminal}[1]$（两输入按 `VIEW_CONST_PAD` 填 `(T[0], M[0])`，`mult[0]` 计入 $D - |\mathcal{D}|$ 填充次数），验 4 份 IPA |
| `0x0A` | `REC_RESCALE` | `u32 logical_rows \| u32 logical_cols \| u32 scale_s \| u16 quotient_limbs \| u16 reserved_zero \| TensorView input \| TensorView quotient \| TensorView remainder \| TensorView q_limbs \| AFFINE_BODY(eq) \| LOOKUP_RANGE_BODY(rem) \| AFFINE_BODY(q_recomp) \| LOOKUP_RANGE_BODY(q_limbs)` | `reserved_zero == 0`，S1 锁定 `quotient_limbs = 4`（$L = L_p = 4$，无空闲块）；4 个子体**直接内联其原始 Payload 字节（无嵌套 `RecordFrame` 帧头）**，验证器强校验子体操作数精确绑定至父记录 `(input, quotient, remainder, q_limbs)`：<br>1. `eq`：$X(u) - s \cdot X'(u) - R(u) = 0$（对零填充张量自动导出 $\mathcal{D}$ 外 $R = 0$）；<br>2. `rem`：验 `remainder`（`pad_const = 0`）落在 $[-s/2, s/2-1]$；<br>3. `q_recomp`：验 $X'(u') + 2^{63}\chi_{\mathcal{D}}(u') - \sum_{\ell=0}^{3} 2^{16\ell}\text{VIEW\_ROW\_SELECT}(\text{q\_limbs}, \ell, M_p)(u') = 0$；<br>4. `q_limbs`：验 `q_limbs`（`pad_const = 0`）全项落在 `[0, 65536)`（$\mathcal{D}$ 外因 `X'=0, chi_D=0` 与非负 limb 和自动迫使各 limb 为 0） |
| `0x0B` | `REC_LAYER_BOUNDARY` | 预留（v1.0 拒绝 `ERR_UNEXPECTED_RECORD`） | S2 `v1.1` 多层衔接使用 |
| `0x0C` | `REC_MASK_ZERO` | `u32 logical_rows \| u32 logical_cols \| TensorView target \| Fr rounds[d][3] \| Fr final_claim \| OpeningProof open_out \| OpeningProof open_in` | 强制 `target` 在 $\mathcal{D} = [0, M) \times [0, N)$ 外全为 `0`：等价于 `target = target ⊙ 1_D` 的 Hadamard sumcheck，终值由验证器本地计算 $v_{\text{mask}} = \widetilde{\mathbf{1}_{[0,N)}}(v_c)\widetilde{\mathbf{1}_{[0,M)}}(v_r)$ 并验 `final_claim == v_in * v_mask`，验 `open_out(u)` 与 `open_in(v)` |

---

## 7. 字节级 Fiat–Shamir Transcript 规格（`VeriLoRA-UnitProof-FS-v1`）

### 7.1 精确原语伪代码（32 字节原始状态）

```text
function FS_INIT():
    state = SHA256("VeriLoRA-UnitProof-FS-v1")          // 32 raw bytes
    counter = 0                                          // u64
    state = FS_ABSORB(state, "domain", "VeriLoRA-UnitProof-FS-v1")
    return (state, counter)

function FS_ABSORB(state, tag_ascii, val_bytes):
    return SHA256(state || 0x01 || u32_le(len(tag_ascii)) || tag_ascii
                        || u32_le(len(val_bytes)) || val_bytes)

function FS_CHALLENGE(state, counter, tag_ascii, count):
    req = tag_ascii || "." || ascii_decimal(counter)
    counter = counter + 1
    state = FS_ABSORB(state, "challenge.request", req)
    state = FS_ABSORB(state, "challenge.length", u32_le(count))
    out = []
    for i in 0 .. count - 1:
        base = state || 0x02 || u32_le(len(req)) || req || u32_le(i)
        wide = SHA256(base || 0x00) || SHA256(base || 0x01)   // 64 bytes
        out[i] = uint512_be(wide) mod r                       // canonical Fr
    for i in 0 .. count - 1:
        state = FS_ABSORB(state, "challenge.response." || ascii_decimal(i), fr_le32(out[i]))
    return (state, counter, out)
```

> 编码约定：`fr_le32` 为 32 字节小端标准 `Fr`；`fr_vec(xs)` 为 `concat_{x in xs} fr_le32(x)`（空向量为 0 字节）；`g1_aff96` 为 96 字节规范仿射；`view48` 为 §5.1 的 48 字节原始线编码；`dec(n)` 为无前导零 ASCII 十进制。**禁止**任何环境变量旁路。

### 7.2 原语已知答案校验向量（Primitive KAT）

输入：`FS_INIT()` → `FS_ABSORB("statement.sha256", 32×0x00)` → `FS_CHALLENGE("kat.sample", 2)`：
- `init_state` = `c404e9298ef75d1372ac5330e8e2c7ec491b075581b0cf8703326197c58ddc15`
- `ch[0]` = `0x3d429971cfc6e25650311ad410880b7a812e51ab24fdc9fa5fd447a74c306b3a`
- `ch[1]` = `0x0b2d46742780d131329c14c98a62f72bfe4f0f745633590ea07581edb7d2f990`
- `final_state` = `6d9d5c9271725c8fe4e0d292080c232cc5812a11c53ae36918cd849cc8d89164`

### 7.3 全部记录的逐字节吸收—挑战伪代码（唯一规范）

```text
// 全局初始化与结束
(st, ctr) = FS_INIT()
FS_ABSORB("statement.sha256", statement_sha256)          // 32 bytes
// 每条顶层 RecordFrame 进入前（REC_RESCALE 内部子体不执行此行）：
FS_ABSORB("rec.hdr", u16_le(record_type) || u32_le(seq_idx))
// 全部记录处理完毕后：
FS_ABSORB("summary.record_count", u32_le(record_count))
assert st == footer.transcript_digest

// 通用 IPA 子过程（普通视图 target_bytes = view48；lookup 内联逆查询 target_bytes = "inline.inv"）
function ABSORB_AND_VERIFY_IPA(prefix, target_bytes, p_col, p_row, open):
    FS_ABSORB(prefix + ".target", target_bytes)
    FS_ABSORB(prefix + ".u_col",  fr_vec(p_col))
    FS_ABSORB(prefix + ".u_row",  fr_vec(p_row))
    FS_ABSORB(prefix + ".claim",  fr_le32(open.claim))
    w = FS_CHALLENGE(prefix + ".ipa.w", 1)[0]
    for k in 0 .. d - 1:
        FS_ABSORB(prefix + ".ipa.LR." + dec(k), g1_aff96(open.L[k]) || g1_aff96(open.R[k]))
        x[k] = FS_CHALLENGE(prefix + ".ipa.x." + dec(k), 1)[0]
    FS_ABSORB(prefix + ".ipa.a", fr_le32(open.a_final))
    // 按 §6.2 校验群等式 P_d == [a_final] G_final + [a_final * b_final] ([w] U)

// 0x01 REC_COMMIT_TENSOR
FS_ABSORB("commit.meta", u32_le(tid) || u16_le(role) || u16_le(layer) || u8(layout_kind)
                         || u32_le(M) || u32_le(N) || u32_le(Mp) || u32_le(Np))
for r in 0 .. phys_rows - 1:
    FS_ABSORB("commit.row." + dec(r), g1_aff96(C_rows[r]))

// 0x02 REC_OPENING
FS_ABSORB("open.meta", view48 || u8(point_mode) || u32_le(point_len))
u = FS_CHALLENGE("open.u", point_len)
ABSORB_AND_VERIFY_IPA("open", view48, p_col, p_row, open)

// 0x03 REC_AFFINE_EQUAL（顶层调用时 P = ""；REC_RESCALE 嵌套时 P = "rs.eq." 或 "rs.qrec."）
function AFFINE_BODY(P):
    FS_ABSORB(P + "aff.meta", u32_le(M) || u32_le(N) || u16_le(term_count) || fr_le32(const_term))
    for i in 0 .. term_count - 1:
        FS_ABSORB(P + "aff.term." + dec(i), fr_le32(coeff[i]) || view48[i])
    u = FS_CHALLENGE(P + "aff.u", d_c + d_r)          // u_c = u[0..d_c-1], u_r = u[d_c..d_c+d_r-1]
    for i in 0 .. term_count - 1:
        if not is_public_sentinel(view[i]):
            ABSORB_AND_VERIFY_IPA(P + "aff.t." + dec(i), view48[i], p_col_i, p_row_i, open_i)

// 0x04 REC_TRANSPOSE
FS_ABSORB("tr.meta", u32_le(rows) || u32_le(cols) || view48(a) || view48(b))
u_c = FS_CHALLENGE("tr.uc", d_c)
u_r = FS_CHALLENGE("tr.ur", d_r)
ABSORB_AND_VERIFY_IPA("tr.a", view48(a), p_col_a, p_row_a, open_a)
ABSORB_AND_VERIFY_IPA("tr.b", view48(b), p_col_b, p_row_b, open_b)

// 0x05 REC_ROPE_PAIR_PERM
FS_ABSORB("rope.meta", u32_le(num_th) || u32_le(half_hd) || view48(in) || view48(paired))
u_lane = FS_CHALLENGE("rope.ulane", d_l)
u_half = FS_CHALLENGE("rope.uhalf", 1)[0]
u_th   = FS_CHALLENGE("rope.uth",   d_t)
ABSORB_AND_VERIFY_IPA("rope.in",   view48(in),     p_col_in,   p_row_in,   open_in)
ABSORB_AND_VERIFY_IPA("rope.pair", view48(paired), p_col_pair, p_row_pair, open_pair)

// 0x06 REC_HADAMARD（0x0C REC_MASK_ZERO 使用相同前缀 "mz."，且仅含 target 单视图）
FS_ABSORB("had.meta", u32_le(M) || u32_le(N) || view48(out) || view48(left) || view48(right))
u = FS_CHALLENGE("had.u", d)
FS_ABSORB("had.init-claim", fr_le32(init_claim))
for i in 0 .. d - 1:
    FS_ABSORB("had.round." + dec(i), fr_vec(rounds[i][0..2]))
    v[d - 1 - i] = FS_CHALLENGE("had.v." + dec(i), 1)[0]
FS_ABSORB("had.final-claim", fr_le32(final_claim))
if not is_public_sentinel(out):   ABSORB_AND_VERIFY_IPA("had.open.out",   view48(out),   ..., open_out)
if not is_public_sentinel(left):  ABSORB_AND_VERIFY_IPA("had.open.left",  view48(left),  ..., open_left)
if not is_public_sentinel(right): ABSORB_AND_VERIFY_IPA("had.open.right", view48(right), ..., open_right)
// 注：0x0C REC_MASK_ZERO 依次吸收 "mz.meta" (M||N||view48(target)), 派 "mz.u", 吸收 "mz.init-claim",
//     各轮 "mz.round."+i / "mz.v."+i, "mz.final-claim", 并执行 "mz.open.out" 与 "mz.open.in" 两次 IPA。

// 0x07 REC_MATMUL
FS_ABSORB("mm.meta", u32_le(m) || u32_le(k) || u32_le(n) || view48(a) || view48(b) || view48(c))
u_batch = FS_CHALLENGE("mm.ubatch", d_m)
u_out   = (d_n > 0) ? FS_CHALLENGE("mm.uout", d_n) : []
FS_ABSORB("mm.init-claim", fr_le32(init_claim))
for i in 0 .. d_k - 1:
    FS_ABSORB("mm.round." + dec(i), fr_vec(rounds[i][0..2]))
    u_k[d_k - 1 - i] = FS_CHALLENGE("mm.uk." + dec(i), 1)[0]
FS_ABSORB("mm.final-claim", fr_le32(final_claim))
if not is_public_sentinel(c): ABSORB_AND_VERIFY_IPA("mm.open.c", view48(c), ..., open_c)
ABSORB_AND_VERIFY_IPA("mm.open.a", view48(a), ..., open_a)
if not is_public_sentinel(b): ABSORB_AND_VERIFY_IPA("mm.open.b", view48(b), ..., open_b)

// 0x08 REC_LOOKUP_RANGE（顶层 P = ""；REC_RESCALE 嵌套时 P = "rs.rem." 或 "rs.qlimb."）
function LOOKUP_RANGE_BODY(P):
    FS_ABSORB(P + "lu.meta", u32_le(query_D) || u32_le(table_N) || i32_le(table_low)
                             || view48(query) || view48(mult))
    beta = FS_CHALLENGE(P + "lu.beta", 1)[0]
    for r in 0 .. inv_r - 1:
        FS_ABSORB(P + "lu.inv." + dec(r), g1_aff96(inv_rows[r]))
    alpha = FS_CHALLENGE(P + "lu.alpha", 1)[0]
    u     = FS_CHALLENGE(P + "lu.u", K)
    FS_ABSORB(P + "lu.init-claim", fr_le32(alpha + alpha * alpha))
    for i in 0 .. K - 1:
        FS_ABSORB(P + "lu.round." + dec(i), fr_vec(rounds[i][0..3]))
        ch = FS_CHALLENGE(P + "lu.v." + dec(i), 1)[0]
    FS_ABSORB(P + "lu.terminal",    fr_vec(terminal[0..4]))
    FS_ABSORB(P + "lu.final-claim", fr_le32(final_claim))
    ABSORB_AND_VERIFY_IPA(P + "lu.open.q",   view48(query), ..., open_query)
    ABSORB_AND_VERIFY_IPA(P + "lu.open.inv", "inline.inv",  ..., open_inv)
    ABSORB_AND_VERIFY_IPA(P + "lu.open.m",   view48(mult),  ..., open_mult)

// 0x09 REC_LOOKUP_MAPPING
FS_ABSORB("lum.meta", u32_le(query_D) || u32_le(table_N) || u16_le(table_id)
                      || view48(query_in) || view48(query_out) || view48(mult))
r_c  = FS_CHALLENGE("lum.rc",   1)[0]
beta = FS_CHALLENGE("lum.beta", 1)[0]
for r in 0 .. inv_r - 1:
    FS_ABSORB("lum.inv." + dec(r), g1_aff96(inv_rows[r]))
alpha = FS_CHALLENGE("lum.alpha", 1)[0]
u     = FS_CHALLENGE("lum.u", K)
FS_ABSORB("lum.init-claim", fr_le32(alpha + alpha * alpha))
for i in 0 .. K - 1:
    FS_ABSORB("lum.round." + dec(i), fr_vec(rounds[i][0..3]))
    ch = FS_CHALLENGE("lum.v." + dec(i), 1)[0]
FS_ABSORB("lum.terminal",    fr_vec(terminal[0..4]))
FS_ABSORB("lum.final-claim", fr_le32(final_claim))
ABSORB_AND_VERIFY_IPA("lum.open.in",  view48(query_in),  ..., open_in)
ABSORB_AND_VERIFY_IPA("lum.open.out", view48(query_out), ..., open_out)
ABSORB_AND_VERIFY_IPA("lum.open.inv", "inline.inv",      ..., open_inv)
ABSORB_AND_VERIFY_IPA("lum.open.m",   view48(mult),      ..., open_mult)

// 0x0A REC_RESCALE
FS_ABSORB("rs.meta", u32_le(M) || u32_le(N) || u32_le(scale_s) || u16_le(quotient_limbs)
                     || view48(input) || view48(quotient) || view48(remainder) || view48(q_limbs))
AFFINE_BODY("rs.eq.")
LOOKUP_RANGE_BODY("rs.rem.")
AFFINE_BODY("rs.qrec.")
LOOKUP_RANGE_BODY("rs.qlimb.")
```

### 7.4 带注释的记录级已知答案校验向量（Record-Level KAT，Python 独立验证）

基于 `generator_suite_id = 1`（`hyrax-col[0..3]` 与 `hyrax-ipa-u[0]`）与 `statement_sha256 = 32×0x00`，连续重放两条真实记录并验证全部 IPA 群等式：

1. **记录 0（`0x03 REC_AFFINE_EQUAL`, `seq=0`）**：校验 `1 * TID18(4×4 direct) + (-1) * VIEW_CONST_PAD(TID17, M=2, N=3, Mp=2, Np=4, K=4, pad_const=7) == 0`，其中 `TID17 = [[1,2,3,0],[4,5,6,0]]`、`TID18` 为补 `7` 后的 16 项张量：
   - `aff.u[0]` = `0x1be2eccb143b753ad5bc94b0734c92df73a16a423800a99d077aa8de1806263c`
   - `open_0.claim` = `0x6be4896500e86e0c1eb0afaf292373ac5d8746bf93571620be85002dc2de6c8b`
   - `open_1.claim`（源 `(2,4)` 打开值）= `0x6aaad766d2b9c00c64a9a051d61c376ffbe40fb51c79313d1702956d2d9c50a9`
   - `aff.t.1.ipa.w` = `0x2c233d52ebd22af47636174b7b28674d9f90581561a81467c61b400385db74ff`
   - `open_1.a_final` = `0x4e1464e209bd59deb48e452a33aa473f601257e2b0f45fedd990976c8f5a190c`
   - 记录 0 后 `state` = `a84475c4f63fca8f85dc9951f7ab0152264f52e6f2cb6c9b20d9bda8348e804d`
2. **记录 1（`0x08 REC_LOOKUP_RANGE`, `seq=1`）**：`query_D = 4 (K=2), table_N = 2 (n=1), table_low = 0`，`TID19 = [1,0,1,0]`、`TID20 = [2,2]`，内联 `inv_rows[1]`：
   - `lu.beta` = `0x5ee6a2bf21b60085cd1b52c8d534ac0283364b21e35acece39f519b40aa529bb`
   - `lu.alpha` = `0x5151c15a3049d911cb6dbed6d05490d3f36513cef2c1617040bada4b53acae5b`
   - `v_full = (v2_0, v1_0)` = `(0x5f99f8a88930903b1ff0d58f88604887e05ba4c33bf9b9670302337ce7bc2139, 0x461b7d660966ad12e07038de85989bfdd701c6d5625163b9c68e26eecf6fe9fc)`
   - `final_claim` = `0x232c36d5835fd96a4d02952a46ed9dd8d528855d6b158f6e41f37af46803a622`
   - `open_inv.a_final` = `0x38402d098e01747b316b6a9d0e2aa7ee6126335f6d9e60c16968bdc0c02c60b6`
   - 吸收 `("summary.record_count", u32_le(2))` 后终态 `transcript_digest` = `ba415680a129336ec42e9ced5f6ff43d2b19d1ef57ffd108a94738f832ae79ae`

---

## 8. S1 单层确定性验证调度表（Normative）

验证器按本节固定图序精确消费全部 `REC_COMMIT_TENSOR` 与关系记录，**禁止任何未排程的承诺、跳过、重排或额外记录**。

### 8.1 中间张量角色枚举（`role_id`）

| `role_id` | 名称 | 说明 |
|---:|---|---|
| `0x1001` | `ROLE_RAW` | 未重缩放的 matmul/hadamard/缩放原始和 |
| `0x1002` | `ROLE_ACT` | 前向激活输出（含 `P_ALL`, `CONTEXT`） |
| `0x1003` | `ROLE_REM` | `REC_RESCALE` 中心余数张量 |
| `0x1004` | `ROLE_LIMBS` | `Radix16Range` / `REC_RESCALE` 的 `u16` limb 块张量（`L ∈ {2, 4, 8}`） |
| `0x1005` | `ROLE_MULT` | `REC_LOOKUP_RANGE` / `REC_LOOKUP_MAPPING` 重数张量（$N > 32768$ 用 `LAYOUT_FLAT_FOLDED`） |
| `0x1006` | `ROLE_RMS_AUX` | `RMSNormFwd` / `RMSNormBwd` 内部辅助张量 |
| `0x1007` | `ROLE_ROPE_AUX` | `RoPE` 内部辅助张量（`paired, left, right, raw`） |
| `0x1008` | `ROLE_SOFTMAX_AUX` | `CausalSoftmax` / `SoftmaxBwd` 内部辅助张量 |
| `0x1009` | `ROLE_GRAD_AUX` | 反向梯度中间张量（含 `GV, GQR, GKR, dl`） |

### 8.2 复用子调度宏（含全部辅助张量精确注册点）

记 `COMMIT(role, M, N, folded=false)` 表示消费一条 `REC_COMMIT_TENSOR` 并分配递增 `next_tid`；`COMMIT_ZP(role, M, N)` 表示执行 `COMMIT(role, M, N)`，且**若 $M < M_p$ 或 $N < N_p$ 则紧跟一条 `REC_MASK_ZERO`**。

- **`LookupRange(q_view, low, table_N)`**：`mult = COMMIT(ROLE_MULT, 1, table_N, folded=(table_N > 32768))` → 发 `REC_LOOKUP_RANGE`（`query_D = max(E_src, table_N)`）。
- **`LookupMapping(in_view, out_view, table_id, table_N)`**：`mult = COMMIT(ROLE_MULT, 1, table_N, folded=(table_N > 32768))` → 发 `REC_LOOKUP_MAPPING`（`query_D = max(E_src, table_N)`）。
- **`Radix16Range(val_view, M, N, offset, L)`**（$L \in \{2, 4, 8\}$）：`limbs = COMMIT(ROLE_LIMBS, L * M_p, N_p)` → 发 `REC_AFFINE_EQUAL` 验 `val + offset * chi_D - sum_{l=0}^{L-1} 2^{16l} VIEW_ROW_SELECT(limbs, l, M_p) == 0` → `LookupRange(limbs, 0, 65536)`。
- **`Rescale(in_view, out_view, M, N, s, L=4)`**：依次 `rem = COMMIT(ROLE_REM, M, N)` → `rem_mult = COMMIT(ROLE_MULT, 1, s, folded=(s > 32768))` → `q_limbs = COMMIT(ROLE_LIMBS, L * M_p, N_p)` → `ql_mult = COMMIT(ROLE_MULT, 1, 65536, folded=true)` → 发 `REC_RESCALE(in_view, out_view, rem, q_limbs, s, L)`（内部子体直接使用 `rem_mult` 与 `ql_mult`）。
- **`MatmulRescaled_New(A, B, M, K, N, out_role)`**：`raw = COMMIT_ZP(ROLE_RAW, M, N)` → `out = COMMIT_ZP(out_role, M, N)` → 发 `REC_MATMUL(A, B, raw)` → `Rescale(raw, out, M, N, 65536, 4)` → 返回 `out`。
- **`MatmulRescaled_Into(A, B, target_view, M, K, N)`**（用于写入已声明的 `TID 15/16` 或已预注册的 `CONTEXT/GV/GQR/GKR` 头切片，**禁止重复注册输出**）：`raw = COMMIT_ZP(ROLE_RAW, M, N)` → 发 `REC_MATMUL(A, B, raw)` → `Rescale(raw, target_view, M, N, 65536, 4)`。
- **`HadamardRescaled_New(A, B, M, N, out_role)`**：`raw = COMMIT_ZP(ROLE_RAW, M, N)` → `out = COMMIT_ZP(out_role, M, N)` → 发 `REC_HADAMARD(raw, A, B)` → `Rescale(raw, out, M, N, 65536, 4)` → 返回 `out`。
- **`RMSNormFwd(x, gamma)`**：依次注册 `squares(ROLE_RMS_AUX, T, D)`、11 个 `(1,T)` `ROLE_RMS_AUX`（`sums, den, inv, lo_f, hi_f, lo_sq, hi_sq, lo_p, hi_p, lo_sl, hi_sl`）、`raw1(ROLE_RAW, T, D)`、`norm(ROLE_RMS_AUX, T, D)`、`raw2(ROLE_RAW, T, D)`、`out(ROLE_ACT, T, D)`；依次执行：`HAD(squares, x, x)` → `MATMUL(squares, PUB_ONES, sums)` → `AFFINE(den - sums - RMS_EPS_DEN_RAW = 0)` → `Radix16Range(inv, 1, T, 0, 2)` → `Radix16Range(den, 1, T, 0, 4)` → `AFFINE(lo_f - 2*inv + 1 = 0)` → `AFFINE(hi_f - 2*inv - 1 = 0)` → `HAD(lo_sq, lo_f, lo_f)` → `HAD(hi_sq, hi_f, hi_f)` → `HAD(lo_p, lo_sq, den)` → `HAD(hi_p, hi_sq, den)` → `AFFINE(lo_p + lo_sl - PUB_RMS_TARGET = 0)` → `AFFINE(hi_p - hi_sl - PUB_RMS_TARGET = 0)` → `Radix16Range(lo_sl, 1, T, 0, 8)` → `Radix16Range(hi_sl, 1, T, 0, 8)` → `HAD(raw1, x, VIEW_ROW_BROADCAST(inv))` → `Rescale(raw1, norm, T, D, 65536, 4)` → `HAD(raw2, norm, VIEW_COL_BROADCAST(gamma))` → `Rescale(raw2, out, T, D, 65536, 4)` → 返回 `(inv, out)`。
- **`RoPE(in_tid, dir)`**：依次注册 4 个 `(T,D)` `ROLE_ROPE_AUX`（`paired, left, right, raw`）与 `out(out_role, T, D)`（`out_role = (dir == fwd) ? ROLE_ACT : ROLE_GRAD_AUX`）；令 `sin_pub = (dir == fwd) ? PUB_ROPE_SIN_FWD : PUB_ROPE_SIN_INV`；依次执行：`REC_ROPE_PAIR_PERM(in_tid, paired)` → `HAD(left, in_tid, PUB_ROPE_COS)` → `HAD(right, paired, sin_pub)` → `AFFINE(raw - left - right = 0)` → `Rescale(raw, out, T, D, 65536, 4)` → 返回 `out`。
- **`CausalSoftmax(score, p_view)`**：依次注册 9 个 `(S,S)` `ROLE_SOFTMAX_AUX`（`sel, diff, shifted, neg_sh, mapped, exp_v, q_prod, rem, rem_sl`）与 4 个 `(1,S)` `ROLE_SOFTMAX_AUX`（`max_v, den, half, parity`）；*(诚实证明者确定性平局规则：同分最大值时 `sel[r, j] = 1` 必须选择满足 $j \le r$ 的**最小列索引 $j$**，与 `src/verilora-zk-training.cu` 一致；验证器可靠性接受任意合法最大值选择)*；依次执行：`HAD(sel, sel, sel)` → `HAD(sel, sel, PUB_CAUSAL_MASK)` → `AFFINE(diff - score + VIEW_ROW_BROADCAST(max_v) = 0)` → `HAD(shifted, diff, PUB_CAUSAL_MASK)` → `AFFINE(neg_sh + shifted = 0)` → `LookupRange(neg_sh, 0, 8192)`（`VIEW_CONST_PAD(K=13, pad_const=0)`，`mult[0]` 计入 4096 填充项）→ `HAD(PUB_ZERO, sel, neg_sh)` → `MATMUL(sel, PUB_ONES_S, PUB_ONES_S)` → `LookupMapping(shifted, mapped, 1, 8192)` → `HAD(exp_v, mapped, PUB_CAUSAL_MASK)` → `MATMUL(exp_v, PUB_ONES_S, den)` → `HAD(parity, parity, parity)` → `AFFINE(den - 2*half - parity = 0)` → `Radix16Range(half, 1, S, 0, 2)` → `Radix16Range(p_view, S, S, 0, 2)` → `HAD(q_prod, p_view, VIEW_ROW_BROADCAST(den))` → `AFFINE(65536*exp_v + VIEW_ROW_BROADCAST(half) - q_prod - rem = 0)` → `Radix16Range(rem, S, S, 0, 2)` → `Radix16Range(rem_sl, S, S, 0, 2)` → `AFFINE(rem + rem_sl + 1 - VIEW_ROW_BROADCAST(den) = 0)`。
- **`SoftmaxBwd(p_view, gp)`**：依次注册 4 个 `(S,S)` `ROLE_SOFTMAX_AUX`（`prods, diff, raw, gs`）与 2 个 `(1,S)` `ROLE_SOFTMAX_AUX`（`dot_raw, dot`）→ `HAD(prods, p_view, gp)` → `MATMUL(prods, PUB_ONES_S, dot_raw)` → `Rescale(dot_raw, dot, 1, S, 65536, 4)` → `AFFINE(diff - gp + VIEW_ROW_BROADCAST(dot) = 0)` → `HAD(raw, p_view, diff)` → `Rescale(raw, gs, S, S, 65536, 4)` → 返回 `gs`。
- **`RMSNormBwd(x, gamma, gy, inv)`**：依次注册 11 个 `(T,D)` `ROLE_RMS_AUX`（`gw_raw, gw, dt_raw, dt, f_raw, first, xinv_raw, xinv, s_raw, second, gx_out`）与 6 个 `(1,T)` `ROLE_RMS_AUX`（`dot, dot_mean, inv2_raw, inv2, inv3_raw, inv3`）；依次执行：`HAD(gw_raw, gy, VIEW_COL_BROADCAST(gamma))` → `Rescale(gw_raw, gw, T, D, 65536, 4)` → `HAD(dt_raw, gw, x)` → `Rescale(dt_raw, dt, T, D, 65536, 4)` → `MATMUL(dt, PUB_ONES, dot)` → `Rescale(dot, dot_mean, 1, T, 4096, 4)` → `HAD(f_raw, VIEW_ROW_BROADCAST(inv), gw)` → `Rescale(f_raw, first, T, D, 65536, 4)` → `HAD(inv2_raw, inv, inv)` → `Rescale(inv2_raw, inv2, 1, T, 65536, 4)` → `HAD(inv3_raw, inv2, inv)` → `Rescale(inv3_raw, inv3, 1, T, 65536, 4)` → `HAD(xinv_raw, x, VIEW_ROW_BROADCAST(inv3))` → `Rescale(xinv_raw, xinv, T, D, 65536, 4)` → `HAD(s_raw, xinv, VIEW_ROW_BROADCAST(dot_mean))` → `Rescale(s_raw, second, T, D, 65536, 4)` → `AFFINE(gx_out - first + second = 0)` → 返回 `gx_out`。

### 8.3 单层顶层 6 阶段顺序与确定性帧数表

1. **阶段 1（前向主干）**：`(inv1, n1) = RMSNormFwd(TID 11, TID 0)` → `q = MatmulRescaled_New(n1, TID 2, T, D, D, ROLE_ACT)` → `k = MatmulRescaled_New(n1, TID 3, ...)` → `vbase = MatmulRescaled_New(n1, TID 4, ...)` → `l = MatmulRescaled_New(n1, TRANSPOSE(TID 9), T, D, 8, ROLE_ACT)` → `delta = MatmulRescaled_New(l, TRANSPOSE(TID 10), T, 8, D, ROLE_ACT)` → `v = COMMIT(ROLE_ACT, T, D)` → `AFFINE(v - vbase - delta = 0)` → `qr = RoPE(q, fwd)` → `kr = RoPE(k, fwd)`；
2. **阶段 2（前向多头注意力）**：预先 `P_ALL = COMMIT(ROLE_ACT, B*32*64, 64)`、`CONTEXT = COMMIT(ROLE_ACT, T, D)`；对 `b = 0..B-1, h = 0..31` 字典序展开：
   - `score = MatmulRescaled_New(HEAD_SLICE(qr,b,h), HEAD_SLICE+TRANSPOSE(kr,b,h), 64, 128, 64, ROLE_ACT)` → `score_sraw = COMMIT(ROLE_RAW, 64, 64)` → `score_s = COMMIT(ROLE_ACT, 64, 64)` → `AFFINE(score_sraw - 5793*score = 0)` → `Rescale(score_sraw, score_s, 64, 64, 65536, 4)` → `CausalSoftmax(score_s, BHS_SLICE(P_ALL,b,h))` → `MatmulRescaled_Into(BHS_SLICE(P_ALL,b,h), HEAD_SLICE(v,b,h), HEAD_SLICE(CONTEXT,b,h), 64, 64, 128)`；
3. **阶段 3（前向 O-proj、残差与 SwiGLU MLP）**：`attn_out = MatmulRescaled_New(CONTEXT, TID 5, T, D, D, ROLE_ACT)` → `r1 = COMMIT(ROLE_ACT, T, D)` → `AFFINE(r1 - TID 11 - attn_out = 0)` → `(inv2, n2) = RMSNormFwd(r1, TID 1)` → `up = MatmulRescaled_New(n2, TID 6, T, D, FF, ROLE_ACT)` → `gate = MatmulRescaled_New(n2, TID 7, T, D, FF, ROLE_ACT)` → `act = COMMIT_ZP(ROLE_ACT, T, FF)` → `LookupMapping(gate, act, 2, 524288)` → `hidden = HadamardRescaled_New(act, up, T, FF, ROLE_ACT)` → `mlp = MatmulRescaled_New(hidden, TID 8, T, FF, D, ROLE_ACT)` → `AFFINE(TID 12 - r1 - mlp = 0)`；
4. **阶段 4（反向 MLP 与 RMSNorm2）**：`ghidden = MatmulRescaled_New(TID 13, TRANSPOSE(TID 8), T, D, FF, ROLE_GRAD_AUX)` → `gact = HadamardRescaled_New(ghidden, up, T, FF, ROLE_GRAD_AUX)` → `gup = HadamardRescaled_New(ghidden, act, T, FF, ROLE_GRAD_AUX)` → `silu_deriv = COMMIT_ZP(ROLE_GRAD_AUX, T, FF)` → `LookupMapping(gate, silu_deriv, 3, 524288)` → `ggate = HadamardRescaled_New(gact, silu_deriv, T, FF, ROLE_GRAD_AUX)` → `gn2_up = MatmulRescaled_New(gup, TRANSPOSE(TID 6), T, FF, D, ROLE_GRAD_AUX)` → `gn2_gate = MatmulRescaled_New(ggate, TRANSPOSE(TID 7), T, FF, D, ROLE_GRAD_AUX)` → `gn2 = COMMIT(ROLE_GRAD_AUX, T, D)` → `AFFINE(gn2 - gn2_up - gn2_gate = 0)` → `gr1_norm = RMSNormBwd(r1, TID 1, gn2, inv2)` → `gr1 = COMMIT(ROLE_GRAD_AUX, T, D)` → `AFFINE(gr1 - TID 13 - gr1_norm = 0)` → `gcontext = MatmulRescaled_New(gr1, TRANSPOSE(TID 5), T, D, D, ROLE_GRAD_AUX)`；
5. **阶段 5（反向多头注意力，原样复用前向 `P_ALL`）**：预先 `GV = COMMIT(ROLE_GRAD_AUX, T, D)`、`GQR = COMMIT(ROLE_GRAD_AUX, T, D)`、`GKR = COMMIT(ROLE_GRAD_AUX, T, D)`；对 `b = 0..B-1, h = 0..31` 展开：
   - `MatmulRescaled_Into(BHS_SLICE+TRANSPOSE(P_ALL,b,h), HEAD_SLICE(gcontext,b,h), HEAD_SLICE(GV,b,h), 64, 64, 128)` → `gp = MatmulRescaled_New(HEAD_SLICE(gcontext,b,h), HEAD_SLICE+TRANSPOSE(v,b,h), 64, 128, 64, ROLE_GRAD_AUX)` → `gs = SoftmaxBwd(BHS_SLICE(P_ALL,b,h), gp)` → `gs_sraw = COMMIT(ROLE_RAW, 64, 64)` → `gs_pre = COMMIT(ROLE_GRAD_AUX, 64, 64)` → `AFFINE(gs_sraw - 5793*gs = 0)` → `Rescale(gs_sraw, gs_pre, 64, 64, 65536, 4)` → `MatmulRescaled_Into(gs_pre, HEAD_SLICE(kr,b,h), HEAD_SLICE(GQR,b,h), 64, 64, 128)` → `MatmulRescaled_Into(TRANSPOSE(gs_pre), HEAD_SLICE(qr,b,h), HEAD_SLICE(GKR,b,h), 64, 64, 128)`；
6. **阶段 6（反向 RoPE、LoRA `dB`/`dA` 与下游 `DX`）**：`gq = RoPE(GQR, inv)` → `gk = RoPE(GKR, inv)` → `MatmulRescaled_Into(TRANSPOSE(GV), l, TID 16, D, T, 8)` → `dl = MatmulRescaled_New(GV, TID 10, T, D, 8, ROLE_GRAD_AUX)` → `MatmulRescaled_Into(TRANSPOSE(dl), n1, TID 15, 8, T, D)` → `gn1_q = MatmulRescaled_New(gq, TRANSPOSE(TID 2), T, D, D, ROLE_GRAD_AUX)` → `gn1_k = MatmulRescaled_New(gk, TRANSPOSE(TID 3), T, D, D, ROLE_GRAD_AUX)` → `gn1_v = MatmulRescaled_New(GV, TRANSPOSE(TID 4), T, D, D, ROLE_GRAD_AUX)` → `gn1_lora = MatmulRescaled_New(dl, TID 9, T, 8, D, ROLE_GRAD_AUX)` → `gn1 = COMMIT(ROLE_GRAD_AUX, T, D)` → `AFFINE(gn1 - gn1_q - gn1_k - gn1_v - gn1_lora = 0)` → `gx_norm = RMSNormBwd(TID 11, TID 0, gn1, inv1)` → `AFFINE(TID 14 - gr1 - gx_norm = 0)`。

#### 冻结调度表精确计数（Python 调度展开器核验）

| `batch_size` (`B`) | 总 `tensor_id`（17 边界 + 中间） | 阶段 1 | 阶段 2 | 阶段 3 | 阶段 4 | 阶段 5 | 阶段 6 | 精确 `record_count` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `1` | `2963`（`17 + 2946`） | `125` | `2242` | `108` | `138` | `1827` | `151` | **`4591`** |
| `2` | `5555`（`17 + 5538`） | `125` | `4482` | `108` | `138` | `3651` | `151` | **`8655`** |

### 8.4 标准输出与拒绝原因码

- 成功：`UNIT_PROOF_ACCEPT verify_s=<wall_s> records=<N> transcript_digest=0x<64hex>`（退出码 `0`）
- 失败：`UNIT_PROOF_REJECT <code> <detail>`（退出码 `2`）

| 原因码 | 触发场景 |
|---|---|
| `ERR_IO` / `ERR_MAGIC_OR_VERSION` / `ERR_BOUNDS` | 读写失败、魔数/版本错误、尺寸/分配越界 |
| `ERR_UNSUPPORTED_FLAGS` / `ERR_UNSUPPORTED_SCOPE` / `ERR_UNSUPPORTED_GENERATOR_SUITE` | 启用了 v1.0 未定稿的标志位、模式、参数组或生成元套件 |
| `ERR_STATEMENT_SCHEMA` / `ERR_STATEMENT_HASH_MISMATCH` | 声明边界表不符合单层 17 角色规格，或与证明头摘要不符 |
| `ERR_NONCANONICAL_FR` / `ERR_NONCANONICAL_FP` | 域元素编码 $\ge$ 模数 |
| `ERR_POINT_NOT_ON_CURVE` / `ERR_POINT_NOT_IN_SUBGROUP` | 群点不在 BLS12-381 $\mathbb{G}_1$ 素数阶子群 |
| `ERR_GENERATOR_DERIVATION` / `ERR_DEGENERATE_CHALLENGE` | 生成元重试耗尽，或 IPA 挑战 $w, x_k$ 为 0 |
| `ERR_RECORD_FRAMING` / `ERR_UNEXPECTED_RECORD` / `ERR_TRAILING_BYTES` | 帧截断、序号乱序、未排程承诺、缺失/重复记录或尾部多余字节 |
| `ERR_UNKNOWN_TENSOR_ID` / `ERR_VIEW_MISMATCH` | 引用未知张量、视图参数/标志不符或 `block_idx * block_rows >= logical_rows` |
| `ERR_SUMCHECK_ROUND` / `ERR_SUMCHECK_TERMINAL` | 矩阵、Hadamard、零填充掩码或 lookup 的轮多项式/终值不成立 |
| `ERR_LOOKUP_RANGE_MISMATCH` / `ERR_LOOKUP_ZERO_DENOM` / `ERR_LOOKUP_TABLE_EVAL` | 表范围不符、$T_i + \beta = 0$ 或公开表求值不匹配 |
| `ERR_AFFINE_MISMATCH` / `ERR_PERM_MISMATCH` | 仿射、转置或 RoPE 置换等式不成立 |
| `ERR_OPENING_REJECTED` / `ERR_TRANSCRIPT_DIGEST` | IPA 打开群等式失败，或终态 transcript 摘要不匹配 |

---

## 9. S2 / S3 / S4 版本化扩展预留边界（非 v1.0 启用项）

以下扩展在 `v1.0` 中均被 `flags == 0 && scope_kind == 1` **显式拒绝（fail-closed）**，待对应阶段定稿协议方程、调度表与泄露分析后以新版本号启用：

1. **S2（`v1.1` 多层与完整损失）**：新增 `scope_kind = 2` 的完整调度表（嵌入层查表、$L$ 层循环复用 §8 并通过 `REC_LAYER_BOUNDARY` 强制相邻层 $l, l+1$ 满足前向 **`LAYER_OUTPUT_Y[l] == LAYER_INPUT_X[l+1]`** 与反向 **`UPSTREAM_GRAD_DY[l] == DOWNSTREAM_GRAD_DX[l+1]`**、输出头 `REC_MATMUL`、32k 词表分段 softmax + log 交叉熵与 `softmax - one_hot` 梯度）。
2. **S3（`v1.2` 盲化承诺与外部承诺认证，T3.1–T3.4）**：
   - **调用方外部认证**：仅凭 `statement_sha256` 只绑定到传入的声明文件；S3 验证入口须接收受信任的外部承诺（$C_{\text{base}}$ 清单摘要、训练时状态承诺 $c^S_{i-1}$、训练时缩放梯度承诺 $c^G_{i,j}$、数据集承诺 $C_D$ 与公开 `step_id, unit_id, sample_indices, kappa`），验证声明中 $C_{\text{base}}$ 与 $c^S_{i-1}$ 行承诺逐项相等，并对单元证明输出的原始盲化梯度承诺 $c^g = \text{Com}(g; \rho_g)$（`LORA_DA`/`LORA_DB`）校验标量乘关系 **`c^G_{i,j} == [kappa] c^g`**（有效盲因子为 $\kappa \rho_g$）。
   - **布局对齐（T3.2）**：每层 `LORA_A/B` 与 `LORA_DA/DB` 共用 `hyrax-col`、`hyrax-blind` 与 `LAYOUT_FLAT_FOLDED` `(1, r*D)` 单行布局。
   - **数据集绑定（T3.3）**：样本索引 $\pi(i,j)$ 公开，通过对 $C_D$ 在 `(u_col, bits(sample_index))` 处的 `VIEW_ROW_SELECT(sample_index, 1)` 打开绑定输入 token 与标签，并约束与模型实际消费的 token 张量相等（第三方审计下私有 token 的嵌入查找采用已承诺 `token_ids` 的 `REC_LOOKUP_MAPPING`，不得暴露私有 token 索引）。
   - **S3 诚实泄露口径**：启用 `FLAG_BLINDED_COMMITMENTS` 后，所有承诺与 IPA 打开均加盲因子实现承诺隐藏，**但 sumcheck 轮多项式与关系标量求值声明仍处于明文**（对应 S3 闸门“承诺隐藏；证明本身尚非零知识”）；完全隐藏求值声明留待 S4 零知识扩展。
3. **S4（`v1.3` 零知识掩码，T4.1–T4.2）**：启用 `FLAG_MASKED_SUMCHECK` 须在专门的 v1.3 规格与 `docs/ZK_ARGUMENT.md` 中完整定义：Libra 掩码多项式承诺 $C_g$ 及其布尔超立方体和与初始声明的合并方程、矩阵/Hadamard/零填充掩码/双阶段 lookup 的掩码终值方程，以及盲化求值声明上的零知识仿射检验。
