# VLUNIT v1.3 Unit Proof Format Specification (Stage S4: Full Zero-Knowledge & 7B Vocab Sharding)

> Version: `VLUNIT v1.3` (Stage S4: `T4.1`–`T4.4`)
> Base specifications: [UNIT_PROOF_FORMAT.md](UNIT_PROOF_FORMAT.md) (`v1.0`, frozen), [UNIT_PROOF_FORMAT_V1_1.md](UNIT_PROOF_FORMAT_V1_1.md) (`v1.1`), [UNIT_PROOF_FORMAT_V1_2.md](UNIT_PROOF_FORMAT_V1_2.md) (`v1.2`), [NUMERIC_SPEC.md](NUMERIC_SPEC.md) (frozen), and [ZK_ARGUMENT.md](ZK_ARGUMENT.md).

`VLUNIT v1.3` extends `VLUNIT v1.2` to achieve full zero-knowledge unit proofs for third-party auditing and to support 2-shard vocabulary matrices for 7B-scale models (`D = 4096, V = 32000`) within the single-tensor `2^26` physical element bound. All `v1.0`, `v1.1`, and `v1.2` formats remain strictly backward-compatible.

---

## 1. File Magic, Version Flags, and Transcript Domain

| File | Magic (8 bytes) | Notes |
|---|---|---|
| Statement (`*.vlustm`) | `"VLUSTM\x01\x03"` | Third-party ZK statement: omits plaintext `token_ids`, `targets`, and `loss_mean_q` |
| Proof (`*.vluprf`) | `"VLUPRF\x01\x03"` | Masked Sumcheck + private scalar commitments + blind-claim IPA |
| Proof Footer | `"VLUEOF\x01\x03"` | 8B magic + 32B final transcript digest |
| Dataset Commit v2 (`*.vludata`) | `"VLUDATA\x02"` | Keyed `dataset_id` (required by v1.3 external-binding mode; `VLUDATA\x01` rejected in v1.3) |
| Base Weight Archive (`*.vlubase`) | `"VLUBASE\x01"` | Reuses v1.2 magic; sets `flags & 0x08` when `vocab_sharded2` (9L + 5 tensors) |

### Capability Flags (`u32 flags`)
- `0x00000001` (`kUnitFlagBlindedCommitments`): **required** (`1`) in `v1.3`.
- `0x00000002` (`kUnitFlagExternalBindings`): optional (`1` when bound to `VLUBASE`, `VLUDATA\x02`, `VLUBND`).
- `0x00000004` (`kUnitFlagZkMasked`): **required** (`1`) in `v1.3`.
- `0x00000008` (`kUnitFlagVocabSharded2`): **deterministic** — MUST be `1` iff `next_pow2(vocab_size) * hidden_dim > 2^26`, and `0` otherwise. When `1`, `vocab_size > 16384` and `vocab_size <= 32768`, with `shard0_rows = 16384` and `shard1_rows = vocab_size - 16384`, and `hidden_dim <= 4096` so each shard has physical size `16384 * hidden_dim <= 2^26`.
- `0x00000010` (`kUnitFlagStateRescale`): optional. When `1`, the statement carries a public `u32 state_shift = e` with `1 <= e <= 16` and the LoRA state boundary tensors hold the **high-precision state** `S` at scale `Q(16+e)`; see Section 6. When `0`, no `state_shift` field is present and every byte of the format is exactly as before.
- All other flag bits MUST be `0` (`ERR_UNSUPPORTED_FLAGS`).

### Transcript Initialization
`v1.3` initializes the SHA-256 Fiat–Shamir transcript with a distinct domain tag:
```
absorb("VeriLoRA-Unit-v1.3|statement", statement_sha256[32])
```
followed by absorbing every boundary `UnitTensorDecl` in index order (identical framing to `v1.1/v1.2`).

---

## 2. Statement Layout & 2-Shard Vocabulary Boundaries

### 2.1 Public Instance (`VLUSTM\x01\x03`)
The binary statement encodes:
1. `magic[8] = "VLUSTM\x01\x03"`, `flags`, `scope_kind = 2`, `generator_suite_id = 1`, `scope_flags`
2. Public configuration `UnitS2Config` (`num_layers`, `layer_start`, `batch_size`, `seq_len`, `hidden_dim`, `ffn_dim`, `num_heads`, `head_dim`, `lora_rank`, `vocab_size`, `numeric_spec_version = 1`, `fixed_point_q`, `prob_scale_p`, `rms_eps_den_raw`, `attn_scale_q`, `rope_theta_num`), followed by `u32 state_shift` **iff** `flags & kUnitFlagStateRescale`
3. `model_digest[32]`, length-prefixed `model_revision`
4. **No plaintext `token_ids`, `targets`, or `loss_mean_q`.**
5. If `flags & kUnitFlagExternalBindings`: `UnitExternalBindingExt` (carries public `step_id`, `unit_id`, `kappa`, `sigma_id`, `seal_chain_root`, `base_archive_sha256`, `dataset_commit_sha256`, `sample_indices[B]`).
6. `boundary_count` and `boundaries[0..boundary_count-1]`.

### 2.2 Boundary Tensor Table
New role IDs:
- `0x0046` (`kRoleOneHotTokens`): private `(T, V)` one-hot indicator rows for micro-batch input tokens.
- `0x0047` (`kRoleOneHotTargets`): private `(T, V)` one-hot indicator rows for micro-batch target labels.
- `0x0048` (`kRoleWEmbedShard1`): second vocabulary shard `(V - 16384, D)` of `W_EMBED`.
- `0x0049` (`kRoleWLmHeadShard1`): second vocabulary shard `(V - 16384, D)` of `W_LM_HEAD`.

Boundary tensor IDs (`T = B * S`):
- **Unsharded vocab (`!vocab_sharded2`, total `15*L + 8` boundaries)**:
  - `0`: `W_EMBED` `(V, D)`
  - `1`: `W_GAMMA_FINAL` `(1, D)`
  - `2`: `W_LM_HEAD` `(V, D)`
  - `3 .. 3+L`: `H[0..L]` `(T, D)`
  - `4+L .. 4+2L`: `GH[0..L]` `(T, D)`
  - `5+2L`: `LOSS_MEAN` `(1, 2)` (hidden commitment to `[loss_mean_q, 0]`)
  - `6+2L`: `ONEHOT_TOKENS` `(T, V)`
  - `7+2L`: `ONEHOT_TARGETS` `(T, V)`
  - `8+2L + 13*l + {0..12}`: layer `l` base weights (9), LoRA state `A, B` (2), LoRA grad `dA, dB` (2).
- **2-shard vocab (`vocab_sharded2`, total `15*L + 10` boundaries)**:
  - `0`: `W_EMBED_S0` `(16384, D)` (`kRoleWEmbed`)
  - `1`: `W_EMBED_S1` `(V - 16384, D)` (`kRoleWEmbedShard1`)
  - `2`: `W_GAMMA_FINAL` `(1, D)` (`kRoleWGammaFinal`)
  - `3`: `W_LM_HEAD_S0` `(16384, D)` (`kRoleWLmHead`)
  - `4`: `W_LM_HEAD_S1` `(V - 16384, D)` (`kRoleWLmHeadShard1`)
  - `5 .. 5+L`: `H[0..L]` `(T, D)`
  - `6+L .. 6+2L`: `GH[0..L]` `(T, D)`
  - `7+2L`: `LOSS_MEAN` `(1, 2)`
  - `8+2L`: `ONEHOT_TOKENS` `(T, V)`
  - `9+2L`: `ONEHOT_TARGETS` `(T, V)`
  - `10+2L + 13*l + {0..12}`: layer `l` base weights (9), LoRA state `A, B` (2), LoRA grad `dA, dB` (2).

### 2.3 Dataset Commit v2 (`VLUDATA\x02`)
`VLUDATA\x02` has the exact same wire structure as `VLUDATA\x01`, except:
- Magic bytes are `"VLUDATA\x02"`.
- `dataset_digest[32]` is replaced by the keyed dataset identifier:
  ```
  dataset_id = HMAC-SHA256(data_key, "VeriLoRA-DatasetId-v2|" || canonical_dataset_digest[32])
  ```
- Row blinders are derived using the data owner's `data_key` under `"VeriLoRA-DataV2-Row|"`.
- In `VLUNIT v1.3`, `verilora-verify-unit` rejects `VLUDATA\x01` with `ERR_EXT_DATA_MISMATCH`.

### 2.4 New View Mode & Public Sentinel
- **`kViewColSelect = 7`** (`param0 = block_idx`, `param1 = block_cols`): requires `Padded2D` tensor with power-of-two `block_cols`, `phys_cols % block_cols == 0`, `block_idx * block_cols < logical_cols`, and `(block_idx + 1) * block_cols <= phys_cols`. Appends the MSB bits of `block_idx` above `u_col` (length `log2(block_cols)`) to form physical column coordinates `p_col`. Used to address shards `[0, 16384)` and `[16384, V)` of `(T, V)` matrices (`ONEHOT_TOKENS`, `logits_raw`, `d_logits`) without duplicating tensors.
- **`kPubColIndexV = 0xFFFF000F`**: public vector of length `V` (shape `(V, 1)` or `(1, V)`) with entry `i` equal to `Fr(i)` for `0 <= i < V` and `0` for `V <= i < next_pow2(V)`.
- **`kPubOneHotTargets` (`0xFFFF0009`)**: **forbidden** in `v1.3` (`ERR_VIEW_MISMATCH`).

---

## 3. Core Zero-Knowledge Primitives (`src/unit-zk-primitives.*`)

All primitives operate over BLS12-381 `G1` using suite-1 generators:
- `G_col[0..32767] = derive_safe_generators(1, "hyrax-col", 32768)`
- `U = derive_safe_generator(1, "hyrax-ipa-u", 0)`
- `H = derive_safe_generator(1, "hyrax-blind", 0)`

Every G1 point decoded from the proof is validated for canonical encoding, on-curve, and prime-order subgroup membership. All prover randomness is derived deterministically via domain-separated HMAC-SHA256 PRF from `(sk, statement_sha256, seq_idx, sub_tag, transcript_state)` (zero external RNG).

### 3.1 Private Scalar Commitment & Batch 2-Base PoK (`BatchPoK2Base`)
A private scalar `v` is committed as `C_v = [v]U + [gamma]H` (96B).
Before any `C_v` enters a Blind-Claim IPA or linear/product check, the prover proves knowledge of `(v_i, gamma_i)` for a batch `{C_0, ..., C_{m-1}}`:
- Wire: `G1 R` | `Fr z_v` | `Fr z_g` (160B).
- Transcript:
  1. Absorb `C_0, ..., C_{m-1}` under `prefix + ".c." + i` and `R` under `prefix + ".R"`.
  2. Derive challenges `e_0, ..., e_{m-1} = challenge(prefix + ".e", m)`.
  3. Absorb `(z_v, z_g)` under `prefix + ".z"`.
- Verification equation (batchable):
  ```
  [z_v]U + [z_g]H - R - sum_{i=0}^{m-1} [e_i]C_i == O
  ```

### 3.2 Zero-Value Linear Check (`SchnorrH`)
Given a verifier-computed linear combination point `D = sum c_i C_{v_i} + [c_0]U` claimed to equal `[delta]H`:
- Wire: `G1 R` | `Fr z` (128B).
- Transcript:
  1. Absorb `D` under `prefix + ".D"` and `R` under `prefix + ".R"`.
  2. Derive challenge `e = challenge_one(prefix + ".e")`.
  3. Absorb `z` under `prefix + ".z"`.
- Verification equation (batchable):
  ```
  [z]H - R - [e]D == O
  ```

### 3.3 Pedersen Product Proof (`PedersenMulProof`)
Given `C_a = [a]U + [gamma_a]H`, `C_b = [b]U + [gamma_b]H`, and `C_c = [ab]U + [gamma_c]H`:
- Wire: `G1 R_a` | `G1 R_b` | `G1 R_c` | `Fr z_a` | `Fr z_ga` | `Fr z_b` | `Fr z_gb` | `Fr z_d` (448B).
- Transcript:
  1. Absorb `C_a, C_b, C_c, R_a, R_b, R_c` under `prefix + ".pts"`.
  2. Derive challenge `e = challenge_one(prefix + ".e")`.
  3. Absorb `(z_a, z_ga, z_b, z_gb, z_d)` under `prefix + ".z"`.
- Verification equations (3 batchable equations; proves representations of `C_a`, `C_b`, and `c = ab`):
  ```
  [z_a]U + [z_ga]H - R_a - [e]C_a == O
  [z_b]U + [z_gb]H - R_b - [e]C_b == O
  [z_b]C_a + [z_d]H - R_c - [e]C_c == O
  ```

### 3.4 Blind-Claim IPA (`UnitBlindClaimIpa`)
Proves that a blinded row-committed tensor `C_rows` evaluated at `(p_col, p_row)` equals the scalar committed inside an already representation-proven Pedersen commitment `C_v = [v]U + [gamma_v]H`, **without revealing `v`**:
- Wire: `G1 L[d]` | `G1 R[d]` | `G1 A_zk` | `Fr z_a` | `Fr z_r` (`160 + 192*d` bytes; no `Fr claim` field).
- Transcript:
  1. Absorb `target_bytes`, `p_col`, `p_row`, and `C_v` (96B, replacing plaintext `claim`).
  2. Derive non-zero challenge `w = challenge_one(prefix + ".w")`.
  3. Fold `P_0 = C_row_folded + [w]C_v` with initial blinder `r_0 = r_row_folded + w * gamma_v` through standard blinded Bulletproofs/Hyrax IPA rounds `(L_k, R_k, x_k)` and terminal Schnorr `(A_zk, c_zk, z_a, z_r)`.
- Supports direct arbitrary column weight vectors `vec_w` (used for Libra mask polynomial evaluation at `eta_1 * w_h + eta_2 * w_r` in addition to tensor MLE weights `eq(p_col, .)`).
- View affine transform (`v_view = scale * v_raw + addend`):
  - If `scale != 0`, verifier computes `C_raw = [scale^{-1}](C_view - [addend]U)` and binds `C_raw` in Blind-Claim IPA.
  - If `scale == 0`, verifier skips IPA folding and checks `SchnorrH(C_view - [addend]U)` directly.

### 3.5 Libra Sumcheck Masking Polynomial (`UnitZkMaskPoly`)
For a Sumcheck of `l` rounds and univariate degree `d` (`d = 2` for MatMul/Hadamard/MaskZero; `d = 3` for Lookup):
```
g(X_0, ..., X_{l-1}) = a_0 + sum_{k=0}^{l-1} sum_{p=1}^{d} a_{k,p} X_k^p
```
- Coefficient vector `vec_a` has length `M = 1 + d*l <= 79`, padded with zeros to `M_pad = max(2, next_pow2(M)) <= 128`.
- Mask commitment: single G1 point `C_g = sum_{j=0}^{M-1} [a_j]G_col[j] + [gamma_g]H`.
- Hypercube sum vector `w_h` (length `M`):
  - **Plain Sumcheck (MatMul, Lookup)**: `w_h[0] = 2^l`, `w_h[1 + k*d + (p-1)] = 2^{l-1}`.
  - **`eq(u, .)`-weighted Sumcheck (Hadamard, MaskZero)**: `w_h[0] = 1`, `w_h[1 + k*d + (p-1)] = u_k`.
- Evaluation vector `w_r` at final round challenge vector `r = (r_0, ..., r_{l-1})`:
  - `w_r[0] = 1`, `w_r[1 + k*d + (p-1)] = r_k^p`.
- Combined evaluation check: after Sumcheck finishes, prover sends `C_{g(r)}` (covered by `BatchPoK2Base`), verifier derives `(eta_1, eta_2)`, and prover runs one `log2(M_pad)`-round Blind-Claim IPA proving `<vec_a, eta_1 * w_h + eta_2 * w_r>` opens to `eta_1 * C_h + eta_2 * C_{g(r)}` against `C_g`.

---

## 4. `VLUNIT v1.3` Record Formats (Zero Plaintext Witness Leakage)

All records retain the 12-byte `UnitRecordFrameHeader` (`record_type`, `record_flags = 0`, `seq_idx`, `payload_len`) and absorb `("rec.hdr", u16(type) || u32(seq))`.

- **`0x01 REC_COMMIT_TENSOR`**: unchanged blinded Hyrax row commitments.
- **`0x02 REC_OPENING`**: `C_v` + `BatchPoK2Base({C_v})` + `BlindClaimIpa(C_v)`.
- **`0x03 REC_AFFINE_EQUAL`**: metadata & `aff.u` challenge -> private operand commitments `{C_i}` + `BatchPoK2Base({C_i})` -> per-operand `BlindClaimIpa` -> `SchnorrH(sum c_i C_i + public_const * U)`.
- **`0x04 REC_TRANSPOSE`** & **`0x05 REC_ROPE_PAIR_PERM`**: `{C_a, C_b}` + `BatchPoK2Base` + two `BlindClaimIpa` + `SchnorrH` (equality / RoPE linear relation).
- **`0x06 REC_HADAMARD`** (`d=2`, `eq`-weighted):
  1. Absorb `had.meta`, derive `u`.
  2. Emit `C_y` (if `out` private), `C_g`, `C_h`, `BatchPoK2Base({C_y?, C_h})`, derive non-zero `rho`.
  3. Emit `s_0 = y + rho * h` + `SchnorrH(C_y + rho * C_h - s_0 * U)`.
  4. Emit `d` masked round polynomials `rounds[i][0..2]` + `s_f`; check `(1-u_idx)q_i(0) + u_idx q_i(1) == cur` and `cur == s_f`.
  5. Emit `C_{g(v)}`, private `{C_left?, C_right?}`, `C_prod` (if both private), `BatchPoK2Base` + `PedersenMulProof(C_left, C_right, C_prod)` (if both private).
  6. Derive `(eta_1, eta_2)`; verify mask `BlindClaimIpa(C_g, eta_1 w_h + eta_2 w_v -> eta_1 C_h + eta_2 C_{g(v)})`; verify `out`/`left`/`right` `BlindClaimIpa`; verify `SchnorrH(C_prod_or_lin + rho * C_{g(v)} - s_f * U)`.
- **`0x0C REC_MASK_ZERO`**: identical to `0x06 REC_HADAMARD` with public right operand `v_mask` (no `PedersenMulProof`).
- **`0x07 REC_MATMUL`** (`d=2`, plain): identical to `0x06 REC_HADAMARD` with plain `w_h` and plain round check `q_i(0) + q_i(1) == cur`.
- **`0x08 REC_LOOKUP_RANGE`** & **`0x09 REC_LOOKUP_MAPPING`** (`d=3`, plain, public `y_pub = alpha + alpha^2`):
  1. Absorb `meta`, derive `(r_c?, beta)`, zero-denominator check, read & absorb blinded `inv_rows`, derive `(alpha, u)`.
  2. Emit `C_g`, `C_h`, `BatchPoK2Base({C_h})`, derive non-zero `rho`, emit `s_0 = y_pub + rho * h` + `SchnorrH(rho * C_h - (s_0 - y_pub) * U)`.
  3. Run `K` masked degree-3 rounds -> `s_f` and `v_full = (v_2, v_1)`.
  4. Verifier computes public `T(v_2), B(v_2), a_1, a_2, r = table_N / query_D`.
  5. Prover emits `C_{g(v)}`, `C_A`, `C_m`, `C_{AS}`, and (`C_q` for range; `C_{q_in}, C_{q_out}` for mapping where `C_S = C_{q_in} + r_c * C_{q_out}`). Proves `BatchPoK2Base({C_{g(v)}, C_m, C_q / (C_{q_in}, C_{q_out})})` and `PedersenMulProof(C_A, C_S, C_{AS})`.
  6. Derive `(eta_1, eta_2)`; verify mask `BlindClaimIpa`; verify `q`/`q_in`/`q_out`, `inv`, `m` `BlindClaimIpa`; verify terminal `SchnorrH`:
     ```
     a_1 * C_{AS} + (a_1 * beta + 1) * C_A - (r * B) * C_m + rho * C_{g(v)}
       + (r * a_2 * B * (T + beta) - s_f) * U == [delta_f]H
     ```
- **`0x0A REC_RESCALE`**: nested `v1.3` affine and lookup-range sub-bodies (both 1-limb and 2-limb).
- **`0x0B REC_LAYER_BOUNDARY`**: unchanged (public layer linkage).
- **`0x0D REC_EMBED_ROW_SELECT`**: **forbidden** in `v1.3` (replaced by private `ONEHOT_TOKENS` matrix multiplication).
- **`0x0E REC_DATASET_ROW_SELECT`** (v1.3 private binding):
  - Header carries `(num_samples, phys_rows, B, S, ds_sha[32], sample_indices[B], tok_idx_tid, tgt_idx_tid)`.
  - Derives `r_b` (if `B > 1`) and `r_c = (r_lo[log2 S], r_hi[1])`.
  - Emits `(C_{y_D}, C_{y_tok}, C_{y_tgt})` + `BatchPoK2Base` + 3 `BlindClaimIpa` openings (`C_{D,agg}` at `r_c`, `tok_idx` at `(r_lo, r_b)`, `tgt_idx` at `(r_lo, r_b)`) + `SchnorrH(C_{y_D} - (1 - r_hi) C_{y_tok} - r_hi C_{y_tgt})`.

---

## 5. `VLUNIT v1.3` Stage 0 & Stage `L+1` Schedules

### Stage 0 (`EMBED_AND_DATA`)
1. Enforce `ONEHOT_TOKENS` `(T, V)` and `ONEHOT_TARGETS` `(T, V)` are valid one-hot rows in `[0, V)`:
   - `REC_MASK_ZERO(T, V, ONEHOT_TOKENS)`, `REC_HADAMARD(T, V, OH_tok, OH_tok, OH_tok)`, `REC_MATMUL(T, V, 1, OH_tok, kPubOnesV, kPubOnesT)`.
   - Same 3 records for `ONEHOT_TARGETS`.
2. If `flags & kUnitFlagExternalBindings`:
   - Commit `tok_idx (1, T)` and `tgt_idx (1, T)`.
   - `REC_MATMUL(T, V, 1, OH_tok, kPubColIndexV, tok_idx)` and `REC_MATMUL(T, V, 1, OH_tgt, kPubColIndexV, tgt_idx)`.
   - `REC_DATASET_ROW_SELECT` binding `C_D[sample_indices]` to `(tok_idx, tgt_idx)`.
3. Private Embedding lookup -> `H[0] (T, D)`:
   - **Unsharded**: `REC_MATMUL(T, V, D, OH_tok, W_EMBED, H[0])`.
   - **2-shard (`V0 = 16384, V1 = V - 16384`)**:
     - Commit `h0_s0 (T, D)` and `h0_s1 (T, D)`.
     - `REC_MATMUL(T, V0, D, view_col_select(OH_tok, 0, 16384), W_EMBED_S0, h0_s0)`.
     - `REC_MATMUL(T, V1, D, view_col_select(OH_tok, 1, 16384), W_EMBED_S1, h0_s1)`.
     - `REC_AFFINE_EQUAL(T, D, 0, {+1 H[0], -1 h0_s0, -1 h0_s1})`.

### Stage `L+1` (`HEAD_CE`)
- **Logits forward**:
  - Unsharded: `logits_raw = hf @ W_LM_HEAD^T`, `logits = rescale(logits_raw, Q)`.
  - 2-shard: commit `logits_raw (T, V)` (`emit_commit_zp`); `REC_MATMUL(T, D, V0, hf, W_LM_HEAD_S0^T, view_col_select(logits_raw, 0, 16384))`; `REC_MATMUL(T, D, V1, hf, W_LM_HEAD_S1^T, view_col_select(logits_raw, 1, 16384))`; `logits = rescale(logits_raw, Q)`.
- **Target loss & hidden `LOSS_MEAN`**:
  - Replace `kPubOneHotTargets` with `view_direct(ONEHOT_TARGETS)` in `tgt_prod = shifted * ONEHOT_TARGETS` and `d_logits = p_ce - QP * ONEHOT_TARGETS`.
  - Compute `loss_sum -> rescale(T) -> LOSS_MEAN`; replace plaintext `loss_mean_q` check with `REC_MASK_ZERO(1, 1, LOSS_MEAN)` (ensuring slot 1 is 0 while keeping `LOSS_MEAN[0]` hidden!).
- **Logits backward**:
  - Unsharded: `d_hf = rescale(d_logits @ W_LM_HEAD, QP)`.
  - 2-shard: commit `d_hf_s0 (T, D)`, `d_hf_s1 (T, D)`, `d_hf_raw (T, D)`; `REC_MATMUL(T, V0, D, view_col_select(d_logits, 0, 16384), W_LM_HEAD_S0, d_hf_s0)`; `REC_MATMUL(T, V1, D, view_col_select(d_logits, 1, 16384), W_LM_HEAD_S1, d_hf_s1)`; `REC_AFFINE_EQUAL(T, D, 0, {+1 d_hf_raw, -1 d_hf_s0, -1 d_hf_s1})`; `d_hf = rescale(d_hf_raw, QP)`.

---

## 6. State Rescale Bridge (`kUnitFlagStateRescale`)

**Purpose.** Training keeps the LoRA state at higher precision than the circuit computes with: the state is `S` at scale `Q(16+e)` (`e = state_shift`), while the forward/backward circuit uses the Q16 matrices `A_q = centered_div(S_A, 2^e)` and `B_q = centered_div(S_B, 2^e)`. Without a bridge, an external state commitment (`VLULORA`/`VLUBND`) cannot be equal to the circuit's LoRA tensors, because they hold different values. The flag makes the proof show that the Q16 tensors the circuit used are exactly the rounded committed state.

**Boundary tensors.** The boundary table (Section 2.2, tensor ids, layouts, roles) is unchanged. With the flag set, `LORA_A` (`base+9`) and `LORA_B` (`base+10`) of every layer are the state `S_A`, `S_B` (signed integers at `Q(16+e)`); their blinders and the external binding (`ERR_EXT_STATE_MISMATCH`) are unchanged, so the bundle's `state_A/state_B` must equal the commitments to `S`, not to the rounded matrices.

**Layer schedule change.** At the start of each layer stage, before Sub-stage 1, with `s = 2^e`:
1. `commit` `A_q` (role `ROLE_ACT`, `FlatFolded`, `(R, D)`); `REC_RESCALE(R, D, s, L = 4, in = view_direct(LORA_A), out = view_direct(A_q))` (the standard single-segment rescale of `UNIT_PROOF_FORMAT.md`, `s <= 65536`).
2. `commit` `B_q` (role `ROLE_ACT`, `FlatFolded`, `(D, R)`); `REC_RESCALE(D, R, s, L = 4, in = view_direct(LORA_B), out = view_direct(B_q))`.
3. Every later use of `LORA_A`/`LORA_B` in that layer (forward `low`, `delta`; backward `dl`, `gn1_lora`) reads `A_q`/`B_q` instead. `dA`/`dB` outputs (`LORA_DA`/`LORA_DB`) are unchanged.

Each layer therefore adds exactly 12 records: 2 x (1 commit of `A_q`/`B_q` + 4 auxiliary commits of the standard rescale + 1 `REC_RESCALE`); measured on the 2-layer synthetic e2e test, 1981 -> 2005 records. With the flag clear the schedule is unchanged and the standalone digest is byte-identical to before (`0xd891dfef...`). `state_shift` is part of the statement and hence of `statement_sha256` and the transcript, so the verifier rebuilds the schedule with the same `e`.

**Soundness.** The rescale relation enforces `S = 2^e * A_q + R` with `R in [-2^(e-1), 2^(e-1) - 1]` and `A_q` in the signed 64-bit range, which determines `A_q = centered_div(S, 2^e)` uniquely. Combined with the existing external binding of `S`, a prover cannot compute the circuit with a state other than the committed one.

**Restrictions.** `v1.3` only (a v1.2 statement with this flag is `ERR_UNSUPPORTED_FLAGS`); `lora_rank` and `hidden_dim` must be powers of two. `state_shift = 0` with the flag set, or non-zero without it, is `ERR_STATEMENT_SCHEMA`.
