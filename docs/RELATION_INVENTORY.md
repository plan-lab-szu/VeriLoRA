# 单层前向与反向关系清单（T0.2）

> 审计基线：`src/verilora-zk-training.cu`（共 1,779 行）及其调用的底层协议实现（`src/zkfc.cu`、`src/zk-relations.cu`、`src/tlookup.cu`、`src/rescaling.cu`、`src/commitment.cu`、`src/multilinear-opening.cu`、`src/opening-trace.cu`、`src/proof.cu`、`src/proof-transcript.cu`），基于 `codex/wp2-verifier`（`2a26884`）。  
> 本清单为 T1.1（`docs/UNIT_PROOF_FORMAT.md`）、T1.3（全操作数曲线承诺）与 T1.4（证明端记录流输出）提供完整清单。

---

## 1. 模型常量、尺寸与查找表配置

- **模型与定点参数**（`src/verilora-zk-training.cu:29–49`）：`Q = 65536`（$2^{16}$）、`D = 4096`、`FF = 11008`（$\lceil\log_2 \text{FF}\rceil=14$）、`HEADS = 32`（$H$）、`HD = 128`（$d_h = D/H$）、`RANK = 8`（$r$）、`LR_Q = 64`（仅 C4 使用，$1/1024$ in Q16）、`RMS_EPS_DEN_RAW = 175921860`。
- **运行维度**：支持 `B ∈ {1, 2}`、`S = 64`，记 $T = B \cdot S$、$BH = B \cdot H$。默认 `B=1, S=64` 时 $T=64, BH=32$；`B=2, S=64` 时 $T=128, BH=64$。
- **查找表实例**（L1184–1197 及局部 `Rescaling`）：
  - `Rescaling(Q=65536)`：内部 `tLookupRange(-32768, 65536)`（表长 $N=2^{16}$）。
  - `Rescaling(D=4096)`（仅 `prove_rms_backward` 内）：`tLookupRange(-2048, 4096)`（$N=2^{12}$）。
  - `exp_lookup`：`tLookupRangeMapping(-8191, 8192, ...)`（$N=2^{13}$，仅覆盖实数 $[-0.125, 0]$）。
  - `silu_lookup` / `silu_grad_lookup`：`tLookupRangeMapping(-262144, 524288, ...)`（$N=2^{19}$）。
  - `u16_range`：`tLookupRange(0, 65536)`（$N=2^{16}$）。
  - `softmax_shift_range`：`tLookupRange(0, 8192)`（$N=2^{13}$）。
- **现有生成元**（L1202–1204，`Commitment::random`）：`gen_grad`（宽 $rD=32{,}768$）、`gen_activation`（宽 $SD=262{,}144$）、`gen_low_rank`（宽 $Sr=512$），当前均由公开标量乘同一基点派生（T1.2 待替换）。

---

## 2. 关系数量汇总（单元证明 vs C4 更新）

| 关系类型 | 实现入口 | 单元证明（符号，$BH=B\cdot 32$） | 单元证明（$B=1,S=64$） | 单元证明（$B=2,S=64$） | C4 更新（不进单元证明） | 当前独立验证状态 |
|---|---|---:|---:|---:|---:|---|
| 矩阵 Sumcheck | `prove_matmul` → `zkFC::prove` | $24 + 9BH$ | **312** | 600 | 0 | 仅进程内 |
| Hadamard Sumcheck（直接） | `zkrel_prove_hadamard` | $40 + 7BH$ | **264** | 488 | 0 | 仅进程内 |
| 二值检查（委托 Hadamard） | `zkrel_prove_binary` | $2BH$ | **64** | 128 | 0 | 仅进程内 |
| 线性相等 MLE | `zkrel_prove_linear_equal`（含 `radix16` 内） | $26 + 11BH$ | **378** | 730 | 0 | 仅进程内 |
| 加法 MLE | `prove_add`（不含可选篡改钩子） | 9 | **9** | 9 | 0 | 仅进程内 |
| 转置 MLE | `prove_transpose` | 2 | **2** | 2 | 0 | 仅进程内 |
| RoPE 配对置换 MLE | `prove_rope` 内联检查 | 4 | **4** | 4 | 0 | 仅进程内 |
| 常量标量乘 | `prove_scalar_mul`（当前为 GPU 逐元素比对） | $2BH$ | **64** | 128 | 2 | 仅进程内（C4 另在 `--check-update` 核验） |
| 定点重缩放（含商余 MLE + 范围 lookup） | `Rescaling::prove` | $48 + 10BH$ | **368** | 688 | 2 | 仅进程内（C4 商余等式在 `--check-update` 核验，余数范围未独立验） |
| 显式范围 Lookup | `zkrel_prove_lookup_range`（含 `radix16`） | $8 + 3BH$ | **104** | 200 | 0 | 仅进程内 |
| 映射 Lookup | `lookup_map` / `exp_lookup.prove` | $2 + BH$ | **34** | 66 | 0 | 仅进程内 |
| *└─ 合计 `tLookup` 调用* | *重缩放内 + 显式范围 + 映射* | *$58 + 14BH$* | ***506*** | *954* | *2* | *仅进程内（终点标量未绑定打开）* |
| SGD 更新代数等式（6 式） | L1596–1640 `sgd-update` | 0 | **0** | 0 | 1 | `--check-update` 可独立核验 |
| 曲线承诺生成 | `Commitment::commit_rows` | 8 | **8** | 8 | 8 | 16 个均在对应挑战前吸收 |
| 多线性打开 | `prove_commitment_opening` / `prove_update_claim_opening` | 8 | **8** | 8 | 16（4 随机 + 12 更新点） | `--check-openings`（12）/ `--check-update`（24）可独立核验 |

---

## 3. 按执行顺序的完整关系清单

操作数绑定状态图例：**`[C]`** = 挑战前已曲线承诺并吸收；**`[H]`** = 仅进程内 SHA-256 摘要吸收；**`[N]`** = 无承诺也无摘要；**`[P]`** = 公开确定性常量张量（验证器可自行重算）。尺寸以默认 `B=1, S=64`（$T=64$）为例。

### 阶段 0：初始化与入口承诺（L1100–1211）

| 序号 | 行号 | 类别 / 标签 | 操作数与尺寸 | 绑定状态 | 归属 |
|---|---|---|---|---|---|
| 0.1 | L1113–1135 | Transcript 域与公开元信息 | `batch, seq, hidden, ffn, rank, rms-eps, silu-table, model-*` | 公开吸收 | 单元 |
| 0.2 | L1202–1204 | 公共生成元派生 | `gen_grad(32768)`, `gen_activation(262144)`, `gen_low_rank(512)` | Transcript 派生（无绑定性） | 单元 |
| 0.3 | L1205, 1209 | 曲线承诺 #1 `A` | `wa` `(8, 4096)`（`1×32768`） | `[C]` | 单元（边界） |
| 0.4 | L1206, 1210 | 曲线承诺 #2 `B` | `wb` `(4096, 8)`（`1×32768`） | `[C]` | 单元（边界） |

### 阶段 1：单层前向传播（L1213–1347）—— **全部归属单元证明**

| 序号 | 行号 | 类别 / 标签 | 操作数与尺寸（$B=1,S=64$） | 绑定状态 | 备注 |
|---|---|---|---|---|---|
| 1.1 | L1220–1223 | 曲线承诺 #3 `normalized-input` | `n1` `(64, 4096)`（`1×262144`） | `[C]` | 紧跟 `rms_forward` 后生成 |
| 1.2 | L1226–1227 | `prove_rms_forward("rms1")`（展开 18 子关系，L570–657） | 输入 `x(262144), gamma1(4096)`；输出 `inv1(64), n1(262144)`；含 7 Hadamard、1 Matmul `(64,4096)×(4096,1)`、4 显式线性等式、4 `radix16`（各 1 范围 lookup `u16_range` + 1 线性等式）、2 `Rescaling(Q)`（`262144`） | `n1[C]`，`ones/target[P]`，`gamma1[N]`，lookup 逆 `A,B[N]`，其余 `[H]` | `inv1/gamma1` 广播与 `2*inv1±1` 未证明 |
| 1.3 | L1231 | `Q` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `n1(64,4096)×wq(4096,4096)→raw_q` | `n1[C]`，`wq/raw_q/q/rem/m[H]`，`A,B[N]` | 先验重缩放再验 Matmul |
| 1.4 | L1232 | `K` (`matmul_rescaled`) | 同上：`n1×wk→raw_k→k` | `n1[C]`，其余 `[H]`/`[N]` | — |
| 1.5 | L1233 | `Vbase` (`matmul_rescaled`) | 同上：`n1×wv→raw_vbase→vbase` | `n1[C]`，其余 `[H]`/`[N]` | — |
| 1.6 | L1234–1245 | 承诺 #4 `low-rank-activation` + `LoRA-L` (`matmul_rescaled`) | 回调承诺 `l(64,8)`（`1×512`）；`Rescaling(Q)`(`512→65536`) + Matmul `n1(64,4096)×at(4096,8)→raw_l` | `n1[C], l[C]`，`at/raw_l/rem/m[H]`，`A,B[N]` | `at = wa^T` 转置延后至 1.9 才验 |
| 1.7 | L1246–1247 | `LoRA-delta` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `l(64,8)×bt(8,4096)→raw_delta` | `l[C]`，`bt/raw_delta/delta[H]`，`A,B[N]` | `bt = wb^T` 转置延后至 1.10 才验 |
| 1.8 | L1252 | `V-add` (`prove_add`) | `v = vbase + delta` (`262144`) | 全 `[H]` | — |
| 1.9 | L1253 | `A-transpose` (`prove_transpose`) | `wa(8,4096) ↔ at(4096,8)` | `wa[C]`，`at[H]` | — |
| 1.10 | L1254 | `B-transpose` (`prove_transpose`) | `wb(4096,8) ↔ bt(8,4096)` | `wb[C]`，`bt[H]` | — |
| 1.11 | L1263 | `RoPE-Q` (`prove_rope`，展开 6 子关系，L429–492) | `q→qr` (`262144`)：1 内联配对置换 MLE `(2048,2,64)` + 2 Hadamard + 2 线性等式 + 1 `Rescaling(Q)` | `a,b` 三角表 `[P]`，lookup `A,B[N]`，其余 `[H]` | — |
| 1.12 | L1264 | `RoPE-K` (`prove_rope`，6 子关系) | `k→kr` (`262144`)，同 1.11 | 同 1.11 | — |
| 1.13 | L1273–1304 | **前向多头注意力循环（×$BH=32$）** | 每头先未证明提取 `qh,kh,vh(64,128)` 并未证明转置 `kht(128,64)`，随后执行： | — | 循环尾未证明拷贝 `sm.p→p_all` 及 scatter `ch→context` |
| 1.13a | L1279–1280 | └ `QK` (`matmul_rescaled`) ×32 | `Rescaling(Q)`(`4096→65536`) + Matmul `qh(64,128)×kht(128,64)→raw_score` | 全 `[H]`（`A,B[N]`） | — |
| 1.13b | L1287–1289 | └ `attention-scale` 重缩放 ×32 | `Rescaling(Q)`：`score_scaled_raw→score_scaled` (`4096→65536`) | 全 `[H]`（`A,B[N]`） | — |
| 1.13c | L1291–1292 | └ `attention-scale` (`prove_scalar_mul`) ×32 | `score_scaled_raw == 5793 * score` (`4096`) | 全 `[H]` | GPU 逐元素比对，非 MLE |
| 1.13d | L1294–1296 | └ `causal_softmax`（展开 21 子关系，L825–978）×32 | 8 显式线性等式 + 2 `binary` + 5 Hadamard + 1 `shift_range` lookup (`8192`) + 2 Matmul `(64,64)×(64,1)` + 1 `exp_lookup` 映射 lookup (`8192`) + 2 `radix16`（各 1 `u16_range` lookup + 1 线性等式） | `public_mask/ones_S[P]`，lookup `A,B[N]`，其余 `[H]` | `max/den/half` 广播与 `0-shifted` 未证明 |
| 1.13e | L1300–1301 | └ `PV` (`matmul_rescaled`) ×32 | `Rescaling(Q)`(`8192→65536`) + Matmul `sm.p(64,64)×vh(64,128)→raw_ch` | 全 `[H]`（`A,B[N]`） | — |
| 1.14 | L1305–1306 | `O-proj` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `context(64,4096)×wo(4096,4096)` | 全 `[H]`（`A,B[N]`） | — |
| 1.15 | L1311 | `residual1` (`prove_add`) | `r1 = x + attn_out` (`262144`) | 全 `[H]` | — |
| 1.16 | L1320–1321 | `prove_rms_forward("rms2")`（18 子关系） | `r1, gamma2 → inv2, n2` (`262144`)，结构同 1.2 | `n2[H]`（未曲线承诺），`gamma2[N]` | — |
| 1.17 | L1324 | `up-proj` (`matmul_rescaled`) | `Rescaling(Q)`(`704512→2^20`) + Matmul `n2(64,4096)×wup(4096,11008)` | 全 `[H]`（`A,B[N]`） | 非 2 的幂列宽补齐至 $2^{20}$ |
| 1.18 | L1325 | `gate-proj` (`matmul_rescaled`) | `Rescaling(Q)`(`704512→2^20`) + Matmul `n2(64,4096)×wgate(4096,11008)` | 全 `[H]`（`A,B[N]`） | — |
| 1.19 | L1326–1327 | `silu` (`lookup_map`) | `silu_lookup(524288)`：`gate(704512→2^20) → act(704512)` | `gate/act/m[H]`，`A,B[N]` | — |
| 1.20 | L1328–1331 | `silu-hadamard` (`hadamard_rescaled`) | `Rescaling(Q)`(`704512→2^20`) + Hadamard `raw_hidden = act ⊙ up` (`2^20`) | 全 `[H]`（`A,B[N]`） | — |
| 1.21 | L1332–1333 | `down-proj` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `hidden(64,11008)×wdown(11008,4096)` | 全 `[H]`（`A,B[N]`） | — |
| 1.22 | L1338 | `residual2` (`prove_add`) | `y = r1 + mlp` (`262144`) | 全 `[H]` | 输出激活 `y` 尚未承诺 |

### 阶段 2：单层反向传播（L1349–1528）—— **全部归属单元证明**

*(注：反向不仅计算 `dA`/`dB`，还完整算出下游梯度 `gx` 供多层串联使用。)*

| 序号 | 行号 | 类别 / 标签 | 操作数与尺寸（$B=1,S=64$） | 绑定状态 | 备注 |
|---|---|---|---|---|---|
| 2.1 | L1350–1352 | `d-hidden` (`matmul_rescaled`) | `Rescaling(Q)`(`704512→2^20`) + Matmul `upstream(64,4096)×wdown_t(4096,11008)` | 全 `[H]`（`A,B[N]`） | `wdown_t` 转置未证明 |
| 2.2 | L1353–1355 | `d-act` (`hadamard_rescaled`) | `Rescaling(Q)` + Hadamard `ghidden ⊙ up` (`704512→2^20`) | 全 `[H]`（`A,B[N]`） | — |
| 2.3 | L1356–1358 | `d-up` (`hadamard_rescaled`) | `Rescaling(Q)` + Hadamard `ghidden ⊙ act` (`704512→2^20`) | 全 `[H]`（`A,B[N]`） | — |
| 2.4 | L1359–1361 | `silu-derivative` (`lookup_map`) | `silu_grad_lookup(524288)`：`gate(704512→2^20) → silu_deriv(704512)` | `gate/silu_deriv/m[H]`，`A,B[N]` | — |
| 2.5 | L1362–1364 | `d-gate` (`hadamard_rescaled`) | `Rescaling(Q)` + Hadamard `gact ⊙ silu_deriv` (`704512→2^20`) | 全 `[H]`（`A,B[N]`） | — |
| 2.6 | L1365–1368 | `d-up-input` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `gup(64,11008)×wup_t(11008,4096)` | 全 `[H]`（`A,B[N]`） | `wup_t` 转置未证明 |
| 2.7 | L1366–1370 | `d-gate-input` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `ggate(64,11008)×wgate_t(11008,4096)` | 全 `[H]`（`A,B[N]`） | `wgate_t` 转置未证明 |
| 2.8 | L1375 | `d-mlp-input-add` (`prove_add`) | `gn2 = gn2_up + gn2_gate` (`262144`) | 全 `[H]` | — |
| 2.9 | L1382–1383 | `prove_rms_backward("rms2-backward")`（17 子关系，L698–750） | `r1, gamma2, gn2, inv2 → gr1_norm(262144)`：7 Hadamard + 1 Matmul `(64,4096)×(4096,1)` + 7 `Rescaling(Q)` + 1 `Rescaling(D=4096)` + 1 线性等式 | `ones[P]`，`gamma2[N]`，lookup `A,B[N]`，其余 `[H]` | 4 处广播未证明 |
| 2.10 | L1384 | `residual2-backward` (`prove_add`) | `gr1 = upstream + gr1_norm` (`262144`) | 全 `[H]` | — |
| 2.11 | L1389–1391 | `d-context` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `gr1(64,4096)×wo_t(4096,4096)` | 全 `[H]`（`A,B[N]`） | `wo_t` 转置未证明 |
| 2.12 | L1396–1440 | **反向多头注意力循环（×$BH=32$）** | 每头先未证明提取 `qh,kh,vh,gch`、拷贝 `ph` 并未证明转置 `pt, vht, gst`： | — | 循环内未证明 scatter `gvh→gv`, `gqh→gqr`, `gkh→gkr` |
| 2.12a | L1407–1408 | └ `d-V-head` (`matmul_rescaled`) ×32 | `Rescaling(Q)`(`8192→65536`) + Matmul `pt(64,64)×gch(64,128)→raw_gvh` | 全 `[H]`（`A,B[N]`） | — |
| 2.12b | L1410–1412 | └ `d-P` (`matmul_rescaled`) ×32 | `Rescaling(Q)`(`4096→65536`) + Matmul `gch(64,128)×vht(128,64)→raw_gp` | 全 `[H]`（`A,B[N]`） | — |
| 2.12c | L1419 | └ `prove_softmax_backward`（6 子关系，L988–1010）×32 | 2 Hadamard + 1 Matmul `(64,64)×(64,1)` + 2 `Rescaling(Q)` + 1 线性等式 (`4096`) | `ones_S[P]`，`A,B[N]`，其余 `[H]` | `dot_broadcast` 与 `gp-dot_broadcast` 未证明 |
| 2.12d | L1425–1427 | └ `attention-scale-backward` 重缩放 ×32 | `Rescaling(Q)`：`gs_scaled_raw→gs_pre` (`4096→65536`) | 全 `[H]`（`A,B[N]`） | — |
| 2.12e | L1429–1430 | └ `attention-scale-backward` (`prove_scalar_mul`) ×32 | `gs_scaled_raw == 5793 * gs` (`4096`) | 全 `[H]` | GPU 逐元素比对，非 MLE |
| 2.12f | L1432–1433 | └ `d-Q-head` (`matmul_rescaled`) ×32 | `Rescaling(Q)`(`8192→65536`) + Matmul `gs_pre(64,64)×kh(64,128)` | 全 `[H]`（`A,B[N]`） | — |
| 2.12g | L1434–1436 | └ `d-K-head` (`matmul_rescaled`) ×32 | `Rescaling(Q)`(`8192→65536`) + Matmul `gst(64,64)×qh(64,128)` | 全 `[H]`（`A,B[N]`） | — |
| 2.13 | L1442–1445 | 曲线承诺 #5 `V-gradient` | `gv` `(64, 4096)`（`1×262144`） | `[C]` | — |
| 2.14 | L1452–1453 | `RoPE-Q-backward` (`prove_rope`, `inverse=true`，6 子关系) | `gqr→gq` (`262144`) | `a,b[P]`，`A,B[N]`，其余 `[H]` | — |
| 2.15 | L1454–1455 | `RoPE-K-backward` (`prove_rope`, `inverse=true`，6 子关系) | `gkr→gk` (`262144`) | 同 2.14 | — |
| 2.16 | L1460–1471 | 承诺 #6 `dB` + `dB` (`matmul_rescaled`) | 回调承诺 `db(4096,8)`（`1×32768`）；`Rescaling(Q)`(`32768→65536`) + Matmul `gvt(4096,64)×l(64,8)→raw_db` | `l[C], db[C]`，`gvt/raw_db/rem/m[H]`，`A,B[N]` | `gvt = gv^T` 转置未证明 |
| 2.17 | L1473–1482 | 承诺 #7 `low-rank-gradient` + `dL` (`matmul_rescaled`) | 回调承诺 `dl(64,8)`（`1×512`）；`Rescaling(Q)`(`512→65536`) + Matmul `gv(64,4096)×wb(4096,8)→raw_dl` | `gv[C], wb[C], dl[C]`，`raw_dl/rem/m[H]`，`A,B[N]` | — |
| 2.18 | L1483–1494 | 承诺 #8 `dA` + `dA` (`matmul_rescaled`) | 回调承诺 `da(8,4096)`（`1×32768`）；`Rescaling(Q)`(`32768→65536`) + Matmul `dlt(8,64)×n1(64,4096)→raw_da` | `n1[C], da[C]`，`dlt/raw_da/rem/m[H]`，`A,B[N]` | `dlt = dl^T` 转置未证明 |
| 2.19 | L1495–1499 | `dX-Q` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `gq(64,4096)×wq_t(4096,4096)` | 全 `[H]`（`A,B[N]`） | `wq_t` 转置未证明 |
| 2.20 | L1496–1501 | `dX-K` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `gk(64,4096)×wk_t(4096,4096)` | 全 `[H]`（`A,B[N]`） | `wk_t` 转置未证明 |
| 2.21 | L1497–1503 | `dX-Vbase` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `gv(64,4096)×wv_t(4096,4096)` | `gv[C]`，其余 `[H]`/`[N]` | `wv_t` 转置未证明 |
| 2.22 | L1504–1505 | `dX-LoRA` (`matmul_rescaled`) | `Rescaling(Q)`(`262144`) + Matmul `dl(64,8)×wa(8,4096)` | `dl[C], wa[C]`，其余 `[H]`/`[N]` | — |
| 2.23 | L1512–1514 | `dX-QK-add` / `dX-VL-add` / `dX-attn-add` (`prove_add` ×3) | `gn1 = (gn1_q + gn1_k) + (gn1_v + gn1_lora)` (`262144`) | 全 `[H]` | — |
| 2.24 | L1521–1522 | `prove_rms_backward("rms1-backward")`（17 子关系） | `x, gamma1, gn1, inv1 → gx_norm(262144)`，同 2.9 | `ones[P]`，`gamma1[N]`，其余 `[H]`/`[N]` | — |
| 2.25 | L1523 | `residual1-backward` (`prove_add`) | `gx = gr1 + gx_norm` (`262144`) | 全 `[H]` | 下游梯度 `gx` 尚未承诺 |

### 阶段 3：C4 更新段（L1530–1644）—— **[C4：不进单元证明，原代码保留不删]**

| 序号 | 行号 | 类别 / 标签 | 操作数与尺寸 | 绑定状态 | 独立重放状态 |
|---|---|---|---|---|---|
| 3.1 | L1535–1537 | 承诺 #9 `lr-A-raw` **[C4]** | `lr_a_raw` (`1×32768`) | `[C]` | `--check-update` |
| 3.2 | L1540 | `A-learning-rate` (`prove_scalar_mul`) **[C4]** | `lr_a_raw == 64 * da` (`32768`) | `da[C], lr_a_raw[C]` | 进程内 + `--check-update` |
| 3.3 | L1545–1551 | 承诺 #10 `step-A`、#11 `remainder-A` **[C4]** | `step_a`, `rem_a` (`1×32768`) | `[C]` | `--check-update` |
| 3.4 | L1554 | `Rescaling(Q)` `lr_a_raw → step_a` **[C4]** | `lr_a_raw, step_a, rem_a[C]`；`lookup_rem, m[H]`；`A,B[N]` | 部分 `[C]` | 商余等式已独立验；余数范围仅进程内 |
| 3.5 | L1559–1561 | 承诺 #12 `lr-B-raw` **[C4]** | `lr_b_raw` (`1×32768`) | `[C]` | `--check-update` |
| 3.6 | L1564 | `B-learning-rate` (`prove_scalar_mul`) **[C4]** | `lr_b_raw == 64 * db` (`32768`) | `db[C], lr_b_raw[C]` | 进程内 + `--check-update` |
| 3.7 | L1569–1575 | 承诺 #13 `step-B`、#14 `remainder-B` **[C4]** | `step_b`, `rem_b` (`1×32768`) | `[C]` | `--check-update` |
| 3.8 | L1578 | `Rescaling(Q)` `lr_b_raw → step_b` **[C4]** | 同 3.4 | 部分 `[C]` | 同 3.4 |
| 3.9 | L1585–1594 | 承诺 #15 `A-next`、#16 `B-next` **[C4]** | `wa_next`, `wb_next` (`1×32768`) | `[C]` | `--check-update` |
| 3.10 | L1596–1640 | `sgd-update` 代数等式（6 式）**[C4]** | 在 `ua, ub`（各 15 维）验 `next=old-step`, `raw=64*grad`, `raw=65536*step+rem` | 全 `[C]` | `--check-update` 可独立核验 |

### 阶段 4：打开证明与 Trace 尾（L1646–1707）

- **12 个随机点打开**（L1647–1670，`--check-openings` 可独立核验）：
  - **单元证明（8 个）**：`A-opening`、`B-opening`、`dA-opening`、`dB-opening`、`normalized-input-opening`、`V-gradient-opening`、`low-rank-activation-opening`、`low-rank-gradient-opening`。
  - **C4（4 个，不进单元证明）**：`step-A-opening`、`step-B-opening`、`A-next-opening`、`B-next-opening`。
- **12 个 `sgd-update-openings` 更新点打开**（L1671–1695，**全部归属 C4**，`--check-update` 可独立核验）：`A/B` 各自的 `next, old, step, raw, gradient, remainder`。

---

### 3.1 子协议逐条调用明细（展开自上表复合助手）

为满足 T0.2 对**每一次关系调用**逐项列明操作数、尺寸与承诺状态的要求，下表展开 5 个复用子协议内部的全部底层调用（尺寸以 $B=1, S=64$ 为例）：

#### A. `prove_rms_forward`（L570–657，调用 ×2：`rms1` @ L1226、`rms2` @ L1320）

| 子序号 | 行号 | 关系类型 / 标签 | 操作数与尺寸 | 绑定状态 |
|---|---|---|---|---|
| r.1 | L575–576 | Hadamard `squares` | `squares = x * x` (`262144`) | `x, squares[H]` |
| r.2 | L579–580 | Matmul `row-sum` | `sums = squares(64,4096) × ones(4096,1)` | `squares, sums[H]`, `ones[P]` |
| r.3 | L582–584 | Linear-equal `epsilon` | `denominator == sums + RMS_EPS_DEN_RAW` (`64`) | `denominator, sums[H]` |
| r.4 | L609–610 | Radix16 `inverse-range` | `inv` (`64`, 2 limbs): 1×`lookup_range(128→65536, u16)` + 1×`linear_equal(64)` | `inv, flat_limbs, recomposed, m[H]`, `A,B[N]` |
| r.5 | L611–612 | Radix16 `denominator-range` | `denominator` (`64`, 4 limbs): 1×`lookup_range(256→65536, u16)` + 1×`linear_equal(64)` | 同上 |
| r.6 | L618–619 | Hadamard `inverse-lo-square` | `lo_square = lo_factor * lo_factor` (`64`) | 全 `[H]`（`lo_factor=2*inv-1` 未证） |
| r.7 | L620–621 | Hadamard `inverse-hi-square` | `hi_square = hi_factor * hi_factor` (`64`) | 全 `[H]`（`hi_factor=2*inv+1` 未证） |
| r.8 | L624–625 | Hadamard `inverse-lo-product` | `lower_product = lo_square * denominator` (`64`) | 全 `[H]` |
| r.9 | L626–627 | Hadamard `inverse-hi-product` | `upper_product = hi_square * denominator` (`64`) | 全 `[H]` |
| r.10 | L629–630 | Linear-equal `inverse-lo-bound` | `lower_product + lo_slack == target_tensor` (`64`) | `target[P]`，其余 `[H]` |
| r.11 | L631–632 | Linear-equal `inverse-hi-bound` | `target_tensor + hi_slack == upper_product` (`64`) | `target[P]`，其余 `[H]` |
| r.12 | L633–634 | Radix16 `inverse-lower` | `lo_slack` (`64`, 6 limbs): 1×`lookup_range(384→65536, u16)` + 1×`linear_equal(64)` | 全 `[H]`（`A,B[N]`） |
| r.13 | L635–636 | Radix16 `inverse-upper` | `hi_slack` (`64`, 6 limbs): 1×`lookup_range(384→65536, u16)` + 1×`linear_equal(64)` | 全 `[H]`（`A,B[N]`） |
| r.14 | L645–646 | Hadamard `x-inv` | `raw1 = x * inv_broadcast` (`262144`) | 全 `[H]`（`inv→inv_broadcast` 未证） |
| r.15 | L649 | `Rescaling(Q)` `rs1` | `raw1 → normalized` (`262144`) | `raw1, normalized, rem, m[H]`, `A,B[N]` |
| r.16 | L651–652 | Hadamard `gamma` | `raw2 = normalized * gamma_broadcast` (`262144`) | 全 `[H]`（`gamma[N]` 未直接进入） |
| r.17 | L654 | `Rescaling(Q)` `rs2` | `raw2 → proved_y` (`262144`) | `raw2, proved_y, rem, m[H]`, `A,B[N]` |
| r.18 | L655–656 | Linear-equal `output` | `y == proved_y` (`262144`) | `rms1` 中 `n1[C]`；`rms2` 中 `n2[H]` |

#### B. `prove_rope`（L429–492，调用 ×4：`RoPE-Q/K` @ L1263–1264、`RoPE-Q/K-backward` @ L1452–1455）

| 子序号 | 行号 | 关系类型 / 标签 | 操作数与尺寸 | 绑定状态 |
|---|---|---|---|---|
| p.1 | L462–477 | 配对置换 MLE `pair-permutation` | `paired(2048,2,64) ↔ input(2048,2,64)` (`262144`) | `input, paired[H]` |
| p.2 | L481–482 | Hadamard `cos-product` | `left = input * cos_table` (`262144`) | `cos_table[P]`，其余 `[H]` |
| p.3 | L483–484 | Hadamard `sin-product` | `right = paired * sin_table` (`262144`) | `sin_table[P]`，其余 `[H]` |
| p.4 | L485–486 | Linear-equal `rotation-sum` | `raw == left + right` (`262144`) | 全 `[H]` |
| p.5 | L489 | `Rescaling(Q)` | `raw → proved_output` (`262144`) | `raw, proved_output, rem, m[H]`, `A,B[N]` |
| p.6 | L490–491 | Linear-equal `output` | `output == proved_output` (`262144`) | 全 `[H]` |

#### C. `causal_softmax`（L825–978，每头调用 ×$BH=32$ @ L1294）

| 子序号 | 行号 | 关系类型 / 标签 | 操作数与尺寸 | 绑定状态 |
|---|---|---|---|---|
| s.1 | L868–869 | Linear-equal `causal-mask-public` | `mask == public_mask` (`4096`) | `mask[H]`, `public_mask[P]` |
| s.2 | L870–871 | Binary `max-selector-binary` | `selector == selector * selector` (`4096`) | `selector[H]` |
| s.3 | L873–874 | Hadamard `max-selector-active-product` | `selected_active = selector * mask` (`4096`) | 全 `[H]` |
| s.4 | L875–876 | Linear-equal `max-selector-active` | `selected_active == selector` (`4096`) | 全 `[H]` |
| s.5 | L883–885 | Hadamard `shift-relation` | `shifted_relation = mask * (score_scaled - max_broadcast)` (`4096`) | 全 `[H]`（`max_broadcast` 未证行常数） |
| s.6 | L886–887 | Linear-equal `shift-output` | `shifted == shifted_relation` (`4096`) | 全 `[H]` |
| s.7 | L890–891 | Range Lookup `shift-range` | `nonnegative_shift` (`4096→8192`) ∈ `[0, 8192)` | `nonnegative_shift, m[H]`, `A,B[N]`（`0-shifted` 未证） |
| s.8 | L893–895 | Hadamard `max-selected` | `selected_slack = selector * nonnegative_shift` (`4096`) | 全 `[H]` |
| s.9 | L896–898 | Linear-equal `max-selected-zero` | `selected_slack == 0` (`4096`) | 全 `[H]` |
| s.10 | L901–902 | Matmul `max-one-per-row` | `selector_rows = selector(64,64) × ones_S(64,1)` | `ones_S[P]`，其余 `[H]` |
| s.11 | L903–904 | Linear-equal `max-one-per-row-value` | `selector_rows == ones_S` (`64`) | `ones_S[P]`，`selector_rows[H]` |
| s.12 | L905–914 | Mapping Lookup `exp_lookup` | `shifted(4096→8192) → mapped(4096)`，`EXP_TABLE=8192` `[-8191, 0]` | `shifted, mapped, m[H]`, `A,B[N]` |
| s.13 | L915–916 | Hadamard `exp-mask` | `exp_values = mapped * mask` (`4096`) | 全 `[H]` |
| s.14 | L920–921 | Matmul `denominator` | `den = exp_values(64,64) × ones_S(64,1)` | `ones_S[P]`，其余 `[H]` |
| s.15 | L927–928 | Hadamard `normalization-product` | `quotient_product = p * den_broadcast` (`4096`) | 全 `[H]`（`den_broadcast` 未证） |
| s.16 | L951–952 | Binary `denominator-parity` | `parity == parity * parity` (`64`) | `parity[H]` |
| s.17 | L953–954 | Linear-equal `denominator-half` | `den == 2*half + parity` (`64`) | 全 `[H]` |
| s.18 | L959–962 | Linear-equal `normalization-division` | `Q*exp_values + half_broadcast == quotient_product + remainder` (`4096`) | 全 `[H]`（`half_broadcast` 未证） |
| s.19 | L963–964 | Radix16 `remainder-range` | `remainder` (`4096`, 2 limbs): 1×`lookup_range(8192→65536, u16)` + 1×`linear_equal(4096)` | 全 `[H]`（`A,B[N]`） |
| s.20 | L966–968 | Radix16 `remainder-upper-range` | `remainder_slack` (`4096`, 2 limbs): 1×`lookup_range(8192→65536, u16)` + 1×`linear_equal(4096)` | 全 `[H]`（`A,B[N]`） |
| s.21 | L969–973 | Linear-equal `remainder-upper-bound` | `remainder + remainder_slack + 1 == den_broadcast` (`4096`) | 全 `[H]` |

#### D. `prove_rms_backward`（L698–750，调用 ×2：`rms2-backward` @ L1382、`rms1-backward` @ L1521）

| 子序号 | 行号 | 关系类型 / 标签 | 操作数与尺寸 | 绑定状态 |
|---|---|---|---|---|
| rb.1 | L710–711 | Hadamard `grad-gamma` | `gw_raw = gy * gamma_broadcast` (`262144`) | 全 `[H]`（`gamma[N]` 未直接进入） |
| rb.2 | L712 | `Rescaling(Q)` `q1` | `gw_raw → gw` (`262144`) | `[H]`/`[N]` |
| rb.3 | L714–715 | Hadamard `dot-products` | `dot_terms_raw = gw * x` (`262144`) | 全 `[H]` |
| rb.4 | L716 | `Rescaling(Q)` `q2` | `dot_terms_raw → dot_terms` (`262144`) | `[H]`/`[N]` |
| rb.5 | L719 | Matmul `dot-sum` | `dot = dot_terms(64,4096) × ones(4096,1)` | `ones[P]`，其余 `[H]` |
| rb.6 | L720 | `Rescaling(D=4096)` `by_d` | `dot → dot_mean` (`64→4096`) | `[H]`/`[N]` |
| rb.7 | L725–726 | Hadamard `first` | `first_raw = inv_broadcast * gw` (`262144`) | 全 `[H]`（`inv_broadcast` 未证） |
| rb.8 | L727 | `Rescaling(Q)` `q3` | `first_raw → first` (`262144`) | `[H]`/`[N]` |
| rb.9 | L729–730 | Hadamard `inv-square` | `inv2_raw = inv * inv` (`64`) | 全 `[H]` |
| rb.10 | L731 | `Rescaling(Q)` `q4` | `inv2_raw → inv2_sq` (`64→65536`) | `[H]`/`[N]` |
| rb.11 | L733–734 | Hadamard `inv-cube` | `inv3_raw = inv2_sq * inv` (`64`) | 全 `[H]` |
| rb.12 | L735 | `Rescaling(Q)` `q5` | `inv3_raw → inv3` (`64→65536`) | `[H]`/`[N]` |
| rb.13 | L741–742 | Hadamard `x-inv3` | `xinv_raw = x * inv3_broadcast` (`262144`) | 全 `[H]`（`inv3_broadcast` 未证） |
| rb.14 | L743 | `Rescaling(Q)` `q6` | `xinv_raw → xinv` (`262144`) | `[H]`/`[N]` |
| rb.15 | L745–746 | Hadamard `second` | `second_raw = xinv * dot_broadcast` (`262144`) | 全 `[H]`（`dot_broadcast` 未证） |
| rb.16 | L747 | `Rescaling(Q)` `q7` | `second_raw → second` (`262144`) | `[H]`/`[N]` |
| rb.17 | L748–749 | Linear-equal `output` | `gx_norm == first - second` (`262144`) | 全 `[H]` |

#### E. `prove_softmax_backward`（L988–1010，每头调用 ×$BH=32$ @ L1419）

| 子序号 | 行号 | 关系类型 / 标签 | 操作数与尺寸 | 绑定状态 |
|---|---|---|---|---|
| sb.1 | L991–992 | Hadamard `dot-products` | `products = ph * gp` (`4096`) | 全 `[H]` |
| sb.2 | L995–996 | Matmul `dot-sum` | `dot_raw = products(64,64) × ones_S(64,1)` | `ones_S[P]`，其余 `[H]` |
| sb.3 | L998 | `Rescaling(Q)` `dot_rs` | `dot_raw → dot` (`64→65536`) | `[H]`/`[N]` |
| sb.4 | L1004–1006 | Hadamard `jacobian` | `raw = ph * (gp - dot_broadcast)` (`4096`) | 全 `[H]`（`dot_broadcast` 与减法未证） |
| sb.5 | L1007 | `Rescaling(Q)` `out_rs` | `raw → proved_gs` (`4096→65536`) | `[H]`/`[N]` |
| sb.6 | L1008–1009 | Linear-equal `output` | `gs == proved_gs` (`4096`) | 全 `[H]` |

---

## 4. T1.3 待补曲线承诺张量分类（单层单元证明，不含 C4）

### 4.1 公开声明边界张量（共 17 个：已承诺 4 个，缺失 13 个）

- **已承诺（4 个）**：`wa` (`A`)、`wb` (`B`)、`da` (`dA`)、`db` (`dB`)。
- **待承诺冻结底座权重（9 个，单层合计 202,383,360 标量；T3.4 离线预承诺 $C_{\text{base}}$）**：`gamma1(4096)`、`gamma2(4096)`、`wq/wk/wv/wo`（各 `16,777,216`）、`wup/wgate/wdown`（各 `45,088,768`）。
- **待承诺层边界激活与梯度（4 个，供多层衔接）**：输入激活 `x`、输出激活 `y`、上游梯度 `upstream`、下游梯度 `gx`（各 `262,144`）。

### 4.2 内部中间张量与辅助见证张量（`n1, l, gv, dl` 已承诺）

| 类别 | 数量（符号 / $B=1$） | 典型张量与尺寸 | T1.1 / T1.3 设计提示 |
|---|---:|---|---|
| 非循环前向中间张量 | 20 | `inv1, inv2(64)`；`at, bt(32768)`；`q, k, vbase, delta, v, qr, kr, context, attn_out, r1, n2, mlp(262144)`；`up, gate, act, hidden(704512)` | `at, bt` 可在 T1.1 中改为原张量交换坐标打开，免二次承诺 |
| 非循环反向中间张量 | 23 激活/梯度 + 9 转置 | `ghidden, gact, gup, silu_deriv, ggate(704512)`；`gn2_*, gr1_*, gcontext, gqr, gkr, gq, gk, gn1_*, gx_norm(262144)`；9 个权重/梯度转置 | 9 个转置若改用交换坐标打开，可省去 9 份重承诺（尤其 7 个底座权重转置） |
| 多头注意力循环张量 | $20BH$ / 640 | 前向 9 项/头（`qh,kh,vh,kht,ch,score,score_scaled_raw,score_scaled,sm.p`）+ 反向 11 项/头（`gch,gvh,vht,gqh,gkh,pt,gp,gs,gs_scaled_raw,gs_pre,gst`） | 结合切分/聚合布局可大幅减少小张量承诺数 |
| `matmul`/`hadamard` 未重缩放 `raw` | $24 + 6BH$ / 216 | 20 非循环 matmul `raw` + $6BH$ 循环 matmul `raw` + 4 Hadamard `raw` | 重缩放商余直接消费，须按记录流绑定或与重缩放合并承诺 |
| 子协议内部中间张量 | $112 + 30BH$ / 1,072 | `rms_forward` ×2（52）、`rms_backward` ×2（40）、`rope` ×4（20）、`causal_softmax` ×$BH$（$24BH$）、`softmax_backward` ×$BH$（$6BH$） | 广播张量在 T1.1 中改由 1D 源向量坐标投影打开，可免去 2D 广播张量承诺 |
| Lookup / Rescaling 辅助张量 | $58 + 14BH$ 组 / 506 组 | 每组含：`multiplicity`（$N$）、$\beta$ 后逆查询 `A`（与独立 `verilora-verify-lookup` 对齐），以及 `Rescaling` 的余数 `rem`/`lookup_rem` | 公开表 `T` 与表逆 `B` 由验证器自行推导，无需 prover 承诺 |

---

## 5. 审计发现的未证明粘合与可靠性缺口（T1.1 / T1.3 / T1.4 必补）

通读源码发现 8 类当前进程内原型**缺失代数约束或存在舍入语义偏差**的环节；在构造独立验证的单元证明时必须写入 `docs/UNIT_PROOF_FORMAT.md` 并补齐：

1. **未证明的转置（$9 + 4BH$ 处）**：除 `A-transpose`、`B-transpose`（且它们在 `LoRA-L`/`LoRA-delta` 之后才检查）外，其余 9 处权重/梯度转置与 $4BH$ 处注意力头转置均无任何转置关系约束。建议在 T1.1 协议层支持矩阵 sumcheck 对已承诺矩阵直接按转置坐标 `(u_c, u_r)` 打开。
2. **未证明的行广播（$12 + 4BH$ 处 `broadcast_rows_kernel`）**：RMSNorm 的 `gamma1`/`gamma2` 经未证明广播进入计算，导致 `gamma1`、`gamma2` 本身从未直接进入任何被验证关系；softmax 的 `max_broadcast` 未被约束为行常数。建议在 T1.1 中将行广播直接表达为 1D 张量在行坐标上的 MLE 求值。
3. **未证明的多头切分与拼回（$7BH$ `extract_sample_head`、$4BH$ `scatter_sample_head`、$2BH$ `p_all` 拷贝）**：单头注意力张量与完整 `(T, D)` 张量之间缺少约束；2 的幂布局下可通过父张量固定头前缀坐标的打开或显式置换关系绑定。
4. **未证明的局部算术与 `prove_scalar_mul`**：`prove_rms_forward` 中的 `2*inv1±1`、`causal_softmax` 中的 `0 - shifted` 与 `score - max_broadcast`、`prove_softmax_backward` 中的 `gp - dot_broadcast`、`zkrel_prove_radix16` 中 `flat_limbs` 与各 limb 的拼接关系均未显式检查；且 `prove_scalar_mul` 当前仅做 GPU 逐元素比对，在 T1.4 须替换为随机点 MLE 等式记录。
5. **Lookup 逆查询 `A` 未前置承诺**：`src/tlookup.cu` 当前未在生成 $\alpha$ 挑战前对 `A = 1/(S + \beta)` 生成并吸收曲线承诺（独立原型 `src/verilora-verify-lookup.cu` 已修复此顺序，T1.4 须统一对齐）。
6. **旧多线性打开协议不具备求值绑定性**：`src/multilinear-opening.cu` 在已知打开点 `u_in` 后才提交 `(C00, C01, C10, C11)`，且验证器仅约束 `C00 + C11 == current` 与交叉项和 `u(1-u)(C01 + C10)`，恶意 prover 可自由调整 `C01` 伪造任意求值声明。T1.1 起必须替换为可证绑定的标准 Bulletproofs/Hyrax 内积论证（IPA），禁止沿用旧打开协议。
7. **重缩放与 Softmax 除法缺少商值整数界**：仅在 $\mathbb{F}_r$ 内验证 $X = s X' + R$ 及 $R \in [-s/2, s/2-1]$ 因 $s$ 在 $\mathbb{F}_r$ 中可逆，并不能强制 $X'$ 为真实有符号整数商；T1.1 须补充对商与除法输出的有符号范围约束，使模 $r$ 相等等价于整数相等。
8. **`softmax_backward_kernel` 有符号舍入偏差**：`src/verilora-zk-training.cu:807,811` 的 `softmax_backward_kernel` 使用 C++ 有符号除法 `(raw + Q/2) / Q`（负数向零截断，如 `raw = -65536` 得 `0`），而 `prove_softmax_backward` 中的 `Rescaling(Q)` 使用中心余数 `centered_div`（`raw = -65536` 得 `-1`）。T1.4 构造单元证明端时必须统一使用 `centered_div`，消除与 `REC_RESCALE` 的语义不一致。
