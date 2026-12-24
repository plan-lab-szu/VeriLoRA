# T2.1 小模型选型与 D2 决策记录

> 阶段：S2
> 选定模型：**`princeton-nlp/Sheared-LLaMA-1.3B`**（MHA，不启用 GQA）

---

## 1. 选型约束

- 架构：LLaMA 结构（RMSNorm、RoPE、SwiGLU）
- 注意力：**MHA**（`num_key_value_heads == num_attention_heads`，避免引入 GQA 改造）
- 词表：约 32k
- 参数量：$\le 3\text{B}$
- 权重：公开可获取，可按固定 revision 与 SHA-256 校验复现

---

## 2. 候选对比表

| 候选模型 | 参数量 | 层数 $L$ | 隐藏维 $D$ | FFN 维 $FF$ | Q / KV 头数 | 头维 $HD$ | 词表 $V$ | 许可证 / 使用条款 | S2 工程适配评估 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`princeton-nlp/Sheared-LLaMA-1.3B`**（**选定**） | 1.3B | **24** | **2048** ($2^{11}$) | 5504（补齐至 **8192** = $2^{13}$） | **16 / 16**（MHA） | **128** ($2^7$) | **32000**（补齐至 **32768** = $2^{15}$） | Apache-2.0（模型卡注明衍生自 LLaMA-2，遵循 Llama 2 社区许可条款） | **最佳匹配**：$D$、$H$、$HD$ 全为 2 的幂，$HD=128$ 与 7B 完全一致，嵌入/输出头补齐后为 $32768 \times 2048 = 2^{26}$，恰好落在当前单张量元素上限内 |
| `openlm-research/open_llama_3b_v2` | 3.43B | 26 | 3200（非 2 的幂） | 8640 | 32 / 32（MHA，默认） | 100（非 2 的幂） | 32000 | Apache-2.0 | 实际参数量约 3.43B（略超 3B 上限），且 $D=3200$ 与 $HD=100$ 均非 2 的幂，需改造 RMSNorm 反向缩放与 RoPE/头切片布局；显存与证明规模明显高于 1.3B |
| `princeton-nlp/Sheared-LLaMA-2.7B` | 2.7B | 32 | 2560（非 2 的幂） | 6912 | 20 / 20（MHA） | 128 | 32000 | Apache-2.0 / Llama 2 条款 | $D=2560$、$H=20$ 非 2 的幂，布局改造成本高于 1.3B |
| `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` | 1.1B | 22 | 2048 | 5632 | **32 / 4（GQA）** | 64 | 32000 | Apache-2.0 | 为 GQA 结构，需新增 `num_kv_heads` 与 KV 分组反传聚合逻辑（约 2–4 工程日） |
| `HuggingFaceTB/SmolLM-1.7B` / `SmolLM2-1.7B` | 1.7B | 24 | 2048 | 8192 | 32 / 32（MHA） | 64 | **49152**（补齐至 65536） | Apache-2.0 | 词表补齐至 65536 后 $65536 \times 2048 = 2^{27}$ 超过现有单张量上限且超出列宽上限 $W_{\max}=32768$，且绑定词嵌入 |

---

## 3. 选定模型固定版本与物理补齐布局

- **仓库**：`princeton-nlp/Sheared-LLaMA-1.3B`
- **固定 Revision**：`a4b76938edbf571ea7d7d9904861cbdca08809b4`
- **权重文件**：`pytorch_model.bin`
- **期望 SHA-256**：`46bb5014c44a4273f86e9c5f6166c29719ad4ec1bcd935575d9c696dc2505673`
- **关键配置项**：
  - `model_type = "llama"`，`hidden_act = "silu"`，`tie_word_embeddings = false`
  - `num_hidden_layers = 24`，`hidden_size = 2048`，`intermediate_size = 5504`
  - `num_attention_heads = 16`，`num_key_value_heads = 16`（MHA），`head_dim = 128`
  - `vocab_size = 32000`，`rms_norm_eps = 1e-5`，`rope_theta = 10000.0`（配置省略项沿用 LLaMA 默认 `attention_bias = false`、`mlp_bias = false`、`rope_theta = 10000.0`）
  - LoRA 配置（与 S1/研究计划一致）：作用于每层 `v_proj`，默认秩 $r = 8$

### 物理张量补齐形状（2 的幂对齐）

| 张量角色 | 逻辑形状 | 物理形状（补零） | 元素数 | 与 S1 上限对比 |
|---|---|---|---:|---|
| `W_EMBED` / `W_LM_HEAD` | `(32000, 2048)` | `(32768, 2048)` | $2^{26}$ | 恰好满足 $E \le 2^{26}$、$W \le 32768$ |
| `W_Q`, `W_K`, `W_V`, `W_O` | `(2048, 2048)` | `(2048, 2048)` | $2^{22}$ | 无补零 |
| `W_UP`, `W_GATE` | `(2048, 5504)` | `(2048, 8192)` | $2^{24}$ | 尾部 2688 列补零 |
| `W_DOWN` | `(5504, 2048)` | `(8192, 2048)` | $2^{24}$ | 尾部 2688 行补零 |
| `LORA_A` / `LORA_DA` | `(8, 2048)` | `(8, 2048)` | $2^{14}$ | 无补零 |
| `LORA_B` / `LORA_DB` | `(2048, 8)` | `(2048, 8)` | $2^{14}$ | 无补零 |
| `GAMMA1`, `GAMMA2`, `GAMMA_FINAL` | `(1, 2048)` | `(1, 2048)` | $2^{11}$ | 无补零 |
| 层间边界 `H[l]`, `GH[l]`（$B=1, S \in \{64,128,256,512\}$） | `(T, 2048)` | `(T, 2048)` | $2^{17}\text{–}2^{20}$ | 无补零 |

---

## 4. D2 决策结论

1. 选定 **`princeton-nlp/Sheared-LLaMA-1.3B`** 作为 S2 端到端小模型与 S3 联调小模型。
2. **S2 不实现 GQA**（保持 MHA）；如后续需要 GQA 候选，再另行按 `2–4` 工程日评估扩展。
3. 真实权重在 $S \in \{64, 128, 256, 512\}$ 下的全层算子域扫描与浮点参照误差结果写入 [docs/NUMERIC_SPEC.md](NUMERIC_SPEC.md)（T2.2 / T2.3 / T2.6）。
