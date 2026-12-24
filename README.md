# VeriLoRA ZK Training

[![English](https://img.shields.io/badge/English-blue)](README.md) [![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-lightgrey)](README.zh-CN.md)

This repository is a CUDA/C++ research prototype (BLS12-381) for VeriLoRA, verifiable LoRA fine-tuning. It completes and upgrades the public code of the NDSS 2026 VeriLoRA paper, *VeriLoRA: Fine-Tuning Large Language Models with Verifiable Security via Zero-Knowledge Proofs*. The code as originally released with the paper is kept under the tag `ndss2026-release`.

The `main` branch provides unit proofs for one micro-batch (from a single layer up to all $L$ layers, cross-entropy loss, and backward to the LoRA gradients `dA`/`dB`), blinded commitments and full zero knowledge (`VLUNIT v1.0–v1.3`), external commitment bindings, a CPU-only standalone verifier, and a numeric specification.

This repository proves only the computation inside a single micro-batch. It does not prove parameter updates across training steps. It contains no gradient clipping, noise sampling, privacy accounting, or other differential privacy components.

**Is it zero-knowledge?** Only `VLUNIT v1.3` is. `v1.2` has hiding commitments but its proofs are not zero-knowledge; `v1.0` and `v1.1` are independently verifiable but neither hiding nor zero-knowledge. See the [capability table](#capability-table).

Most of the detailed documents under `docs/` are currently written in Chinese.

## What is proved

### 1. Single-layer unit proof (`VLUNIT v1.0`, S1 complete)

`verilora-prove-unit` and the CPU-only standalone verifier `verilora-verify-unit` cover all forward and backward relations of one LLaMA-7B-shaped layer (**excluding the C4 SGD parameter update**; parameter updates and cross-step linking are outside the scope of unit proofs):

1. forward relations of the input/post-attention RMSNorm, Q/K/V/O projections, RoPE, causal Softmax, and SwiGLU MLP;
2. backward relations of the operators above;
3. the LoRA `A/B` forward increment on the V projection;
4. the LoRA batch gradients `dA/dB` and the input gradient `dX` passed downstream.

All 17 boundary tensors and all intermediate operand tensors (2,963 tensors, 4,591 records, and 1,645 relations for `B=1, S=64`; 5,555 tensors and 8,655 records for the `B=2, S=64` schedule) are committed on the BLS12-381 G1 curve and absorbed into the Fiat–Shamir transcript before the first challenge of the corresponding relation. All multilinear evaluation openings use the standard evaluation-binding Bulletproofs/Hyrax IPA. See [docs/UNIT_PROOF_FORMAT.md](docs/UNIT_PROOF_FORMAT.md) for the format and [docs/RELATION_INVENTORY.md](docs/RELATION_INVENTORY.md) for the relation inventory.

### 2. Multi-layer end-to-end unit proof for a small model (`VLUNIT v1.1`, S2 gate passed)

`verilora-prove-unit --v11` and the CPU-only streaming verifier `verilora-verify-unit` stay fully compatible with `VLUNIT v1.0` and extend it to an end-to-end micro-batch unit proof over all layers (still excluding the C4 SGD update):

1. row-selection openings of the word embedding matrix;
2. forward and backward passes of all $L$ layers (only one layer's weights reside on the GPU at a time; inter-layer boundary activations and gradients stay in host memory and are never written to disk; adjacent layers are joined through shared boundary commitment identifiers);
3. the final RMSNorm, the matrix Sumcheck of the 32k-vocabulary output head, and the cross-entropy loss (segmented exponential and logarithm lookups, Q20 vocabulary probabilities and `softmax - one-hot` logits gradients, and the Q16 scalar mean loss `loss_mean_q`);
4. all 9 extended public lookup tables (see [docs/NUMERIC_SPEC.md](docs/NUMERIC_SPEC.md)) and the per-layer LoRA gradients `dA`/`dB`.

The full S2 gate has passed on all 24 layers of the real weights of `Sheared-LLaMA-1.3B` (`B=1, S=64, D=2048, FF=5504, H=16, HD=128, R=8, V=32000`; `44,293` tensors, `67,550` records, statement `53,809,528 B` (`51.3 MiB`), proof `598,204,404 B` (`570.5 MiB`), `0` out-of-range lookups): two proving runs are byte-identical; an independent 24-layer int64 oracle shows 0 error; the floating-point comparison of all 25 layer-boundary activations and the 24 layers of `dA`/`dB` meets every threshold in [docs/NUMERIC_SPEC.md](docs/NUMERIC_SPEC.md) §5.2 (`loss_rel=4.44e-4`, `H[24]=6.53e-4`, `max(H[0..24])=9.01e-4`, `dA worst=4.64e-2 / min cos=0.9989`, `dB worst=4.04e-2 / min cos=0.9992`); CPU-only, zero-CUDA streaming verification returns `ACCEPT` (peak RSS `516.7 MiB`); and 10 targeted tampers of the real 24-layer proof and 35 tampers of the synthetic multi-layer end-to-end proof are all rejected. See [docs/UNIT_PROOF_FORMAT_V1_1.md](docs/UNIT_PROOF_FORMAT_V1_1.md) for the format extension and [docs/S2_MODEL_SELECTION.md](docs/S2_MODEL_SELECTION.md) for the model selection.

### 3. Blinded commitments, zero-knowledge openings, and external commitment bindings (`VLUNIT v1.2`, S3 gate passed)

`verilora-prove-unit --v12`, `verilora-commit-base`, the CPU-only commitment tool `verilora-commit-ext`, and the CPU-only standalone verifier `verilora-verify-unit` stay fully backward compatible with `VLUNIT v1.0` / `v1.1` and implement the external commitment bindings and commitment hiding of Stage S3 (T3.1–T3.4):

1. **Storage-free deterministic blinded commitments and blinded zero-knowledge openings (T3.1)**: an RFC 2104 `HMAC-SHA256` domain-separated PRF (512-bit output reduced to $\mathbb{F}_r$) and the frozen safe blinding generator $H_{\text{blind}}$ (suite-1 `"hyrax-blind"`) produce row blinders for all boundary tensors, intermediate tensors, and inline lookup inverse vectors. All multilinear evaluation openings are upgraded to a blinded Bulletproofs/Hyrax IPA with a final Okamoto zero-knowledge step (fixed `192 + 192 * d` bytes), and randomized batched MSM verification is retained.
2. **Four kinds of external commitment bindings (T3.2–T3.4)**:
   - **One-time base-weight commitment archive (`VLUBASE`, `build/verilora-commit-base`)**: row commitments of all $9L+3$ base tensors are generated offline and reused (219 tensors for the real 24-layer weights of `Sheared-LLaMA-1.3B`, archive `53,488,332 B` / `51.0 MiB`). Unit proofs reuse the archived points directly and do not recompute the base commitments.
   - **Dataset commitment and row-selection opening (`VLUDATA` and `REC_DATASET_ROW_SELECT 0x0E`)**: the user generates a public dataset commitment $C_D$. The first record of phase 0 of the unit proof opens $C_D$ at the public sample indices and checks that it agrees with the MLE of the declared `(token_ids, targets)`.
   - **Per-layer LoRA state and scaled-gradient commitments (`VLULORA` / `VLUBND`)**: these use `LAYOUT_FLAT_FOLDED` (1 G1 point per matrix when `R=8, D<=4096`). The training side publishes the state commitment $c^S_{i-1}$ and the scaled-gradient commitment $c^G_{i,j} = [\kappa_i] c^g_{i,j}$ with `verilora-commit-ext commit-lora`, and assembles the unit binding bundle `VLUBND` with `verilora-commit-ext make-bundle`. `verilora-verify-unit --base-commit ... --dataset-commit ... --audit-bundle ...` checks that the unit proof statement agrees with these three external commitments.
   - **High-precision state bridge (optional v1.3 flag `kUnitFlagStateRescale`, `--state-shift e`)**: the externally committed LoRA state may be a high-precision integer $S$ in $Q(16+e)$. For each layer, two standard rescaling proofs show that the Q16 matrix used by the circuit is exactly $\text{centered\_div}(S, 2^e)$ (see section 6 of `docs/UNIT_PROOF_FORMAT_V1_3.md`). Tested: a 2-layer synthetic model with $e=16$ end to end (including 7 rejection cases) and a 2-layer unit proof with the 1.3B shape; and, on the real 24-layer weights of `Sheared-LLaMA-1.3B` with $e=16$, one proving run and CPU-only verification (`67,849` records, proving `2,919 s`, verification `157 s`; a single run, not a formal benchmark). In that run the rounding remainders of the input state were zero ($A$) or the state rounded to all zeros ($B$), so non-trivial rounding is covered only by the synthetic cases.
3. **End-to-end test.** `scripts/test-unit-ext-e2e.py` runs base commitment → dataset commitment → LoRA commitment → binding bundle → proving → CPU-only verification (batched and unbatched IPA) on 2 layers of synthetic weights (`S=4, D=16, V=6`). It checks that proofs for the same input are byte-identical and that five kinds of invalid input are rejected: a forged gradient commitment, a wrong sample index, another party's dataset commitment, a mismatched binding bundle, and a flipped proof byte. It also runs one standalone proof without external commitments. Both v1.2 and v1.3 pass (`sm_80`).

### 4. Full zero knowledge and 32-layer 7B measurements (`VLUNIT v1.3`, S4 gate reached)

`verilora-prove-unit --v13`, `verilora-commit-base --v13`, `verilora-commit-ext commit-dataset --v2`, and the CPU-only, zero-CUDA streaming verifier `verilora-verify-unit` stay backward compatible with `VLUNIT v1.0–v1.2` and complete Stage S4 (T4.1–T4.4):

1. **Libra Sumcheck masking and Blind-Claim zero-knowledge primitives (T4.1)**: every matrix, Hadamard, lookup, and zero-padding-mask Sumcheck adds an independent Libra masking polynomial $g(X)$ and is closed through `BatchPoK2Base`, `PedersenMulProof`, `SchnorrH`, and the Blind-Claim ZK-IPA. The plaintext `token_ids`, `targets`, and `loss_mean_q` are removed from the statement, and the keyed `VLUDATA\x02` with a private one-hot matrix product is mandatory in place of the plaintext row selection `0x0D`.
2. **Zero-knowledge argument (T4.2)**: [docs/ZK_ARGUMENT.md](docs/ZK_ARGUMENT.md) enumerates the full verifier view and gives the ROM online simulator, the preconditions for composition across units, and the abort and soundness bounds.
3. **End-to-end measurements and T4.4 timing breakdown on all 32 layers of the real `LLaMA-2-7B` weights (T4.3 / T4.4)**: the 32k-vocabulary embedding and output head are split automatically into 2 shards ($16384 \times 4096 = 2^{26}$ each). Pure infrastructure optimization (byte-identical under `cmp -s` for all versions) reduced the time to build the offline 2-shard `VLUBASE` (293 tensors, `132,135,115 B` / `126.01 MiB`) from `4,798.11 s` to **`229.69 s` (`20.89×`)**. Reusing that `VLUBASE`, the full 32-layer real weights of `LLaMA-2-7B` reach end-to-end `ACCEPT` at both **`S=64`** and the protocol maximum **`S=512`** (both `161,165` frames, `105,093` tensors, `0` out-of-range lookups):
   - **`S=64`**: full zero-knowledge proving takes **`9,300.30 s`** (peak GPU memory `11,296.94 MiB` / `11.03 GiB`, statement `126.43 MiB`, proof `1.53 GiB`). CPU-only, zero-CUDA standalone verification on a different machine returns `ACCEPT` (**`299.76 s` / `5.00 min`**, peak RSS **`910.63 MiB`**; `663.59 s` CPU-only on the shared host), and 7 targeted tampers of the 32-layer `1.53 GiB` proof all return the exact rejection code. The 4×7 timing breakdown JSON attributes `67.64%` to `opening`, `27.47%` to `commit`, and only `0.45%` to `sumcheck`.
   - **`S=512` (maximum sequence length of the protocol)**: full zero-knowledge proving takes **`19,250.14 s`** (peak GPU memory `11,566.88 MiB` / `11.30 GiB`, statement `129.22 MiB`, proof **`5.72 GiB`**; the streaming verifier handles proofs beyond 4 GiB). CPU-only, zero-CUDA standalone verification on the shared host returns `ACCEPT` (**`1,955.85 s` / `32.60 min`**). The 4×7 timing breakdown attributes `46.74%` to `commit`, `43.31%` to `opening`, and only `0.37%` to `sumcheck` (8× the tokens for only 2.07× the proving time).
   - 32-layer `--oracle-only` runs at `S=64, 128, 256, 512` all show `0` out-of-range lookups. See [docs/UNIT_PROOF_FORMAT_V1_3.md](docs/UNIT_PROOF_FORMAT_V1_3.md) for the format.

### 5. Legacy single-layer training step (`verilora-zk-training`, retained)

The original in-process implementation including the C4 SGD parameter update (learning-rate scaling, fixed-point rescaling, and the `A/B` update) is retained, together with optional transcript export and a CPU-only replay tool (`verilora-replay-transcript`). Matrix relations use Sumcheck, element-wise products use Hadamard Sumcheck, discrete nonlinearities and range relations use Lookup, fixed-point division uses quotient-remainder relations, and linear equations use MLE checks at random points.

## Capability table

| Capability | Current status |
|---|---|
| Single-layer forward and backward | **Independently verifiable; not zero-knowledge** (`VLUNIT v1.0`: `build/verilora-prove-unit` writes versioned `VLUSTM`/`VLUPRF` files, and the CPU-only, GPU-free `build/verilora-verify-unit` replays and verifies them independently; covers forward and backward of one LLaMA-7B-shaped layer down to LoRA `dA`/`dB`, excluding the C4 SGD update) |
| Single-layer forward, backward, and SGD update (legacy entry) | In-process implementation (`build/verilora-zk-training`, retained); optional transcript export and CPU-only cross-process replay (`build/verilora-replay-transcript`: the default mode only recomputes the Fiat–Shamir transcript, `--check-openings` checks the 12 basic legacy openings, and `--check-update` checks all 24 legacy openings and the algebraic SGD update equations; **the legacy multilinear opening protocol is not evaluation-binding**, and the trace is not a proof of the whole training step) |
| Fiat–Shamir and curve commitment binding | Full coverage in single-layer `VLUNIT v1.0` and multi-layer `VLUNIT v1.1`: all boundary and intermediate operand tensors are committed on the G1 curve and absorbed before the first challenge of the corresponding relation, and all round polynomials, claimed evaluations, lookup messages, and openings enter a deterministic SHA-256 Fiat–Shamir transcript. The legacy entry uses curve commitments for only some tensors; its other intermediate tensors are in-process digests |
| Computationally binding generators and evaluation-binding openings | Suite-1 (`sha256-tai-cofactor-v1`) independent safe generators from hash-to-curve plus cofactor clearing are implemented. BLS12-381 canonical-encoding, on-curve, and prime-subgroup checks are enforced for all group-element deserialization, in the standalone verifier entry points, and in the `--check-openings` / `--check-update` semantic modes of `verilora-replay-transcript` (the default replay mode only recomputes the transcript over opaque event bytes). `VLUNIT v1.0` / `v1.1` unit proofs use the standard evaluation-binding Bulletproofs/Hyrax IPA throughout (the legacy standalone verifiers `verilora-verify-opening/linear/hadamard/lookup` and `verilora-replay-transcript` still use the legacy opening protocol, which is not evaluation-binding) |
| Multi-layer end to end, real weights, and cross-entropy loss (S2) | **Independently verifiable; not zero-knowledge** (`VLUNIT v1.1`: `build/verilora-prove-unit --v11` and the CPU-only, GPU-free streaming `build/verilora-verify-unit` passed the S2 gate on all 24 layers of the real `Sheared-LLaMA-1.3B` weights (`B=1, S=64, V=32000`, `67,550` records, `44,293` tensors, `0` out-of-range lookups): two byte-identical proving runs, 0 error against an independent int64 oracle, floating-point comparison of all 25 layer-boundary activations and 24 layers of `dA`/`dB` within the `docs/NUMERIC_SPEC.md` §5.2 thresholds, CPU-only verification `ACCEPT`, and rejection of all 10 targeted 24-layer tampers and 35 synthetic multi-layer tampers. `compute-sanitizer` ran in full on the S1 single layer on `sm_120`; the S2 multi-layer path was rechecked at small scale on `sm_80` (scope in [Dynamic analysis status](#dynamic-analysis-status)); **unblinded, not zero-knowledge**) |
| Blinded commitments / hiding (S3) | **Hiding commitments; the proof itself is not yet zero-knowledge** (`VLUNIT v1.2`: `build/verilora-prove-unit --v12`, `build/verilora-commit-base`, and the CPU-only, zero-CUDA `build/verilora-commit-ext` and `build/verilora-verify-unit` implement storage-free PRF row-blinded commitments, blinded ZK-IPA openings, the one-time `VLUBASE` base archive, public `VLUDATA` with `REC_DATASET_ROW_SELECT`, per-layer flat-folded LoRA state/gradient commitments, and unit binding bundles; for the end-to-end test see `scripts/test-unit-ext-e2e.py`; Sumcheck round polynomials and claimed evaluations have no Libra masks, so this is **not full zero knowledge**; `compute-sanitizer` has only small-scale `sm_80` results on the S2/S3 multi-layer paths (scope in [Dynamic analysis status](#dynamic-analysis-status))) |
| Zero knowledge / Sumcheck masking and 7B scale (S4) | **Zero-knowledge** (`VLUNIT v1.3`: `build/verilora-prove-unit --v13`, `build/verilora-commit-base --v13`, `build/verilora-commit-ext commit-dataset --v2`, and the CPU-only, zero-CUDA `build/verilora-verify-unit` implement Libra Sumcheck masking, the Blind-Claim ZK-IPA, a private micro-batch and loss with keyed `VLUDATA\x02`, 2-shard splitting of the 32k vocabulary, and the 4×7 timing JSON; measured `ACCEPT` on all 32 layers of the real `LLaMA-2-7B` weights at both `S=64` (proof `1.53 GiB`, GPU memory `11.03 GiB`, proving `9,300.30 s`, CPU-only verification on a different machine `299.76 s` / RSS `910.63 MiB`) and the protocol maximum `S=512` (proof `5.72 GiB`, GPU memory `11.30 GiB`, proving `19,250.14 s`, CPU-only verification `1,955.85 s`); the full verifier view and ROM simulator argument are in [docs/ZK_ARGUMENT.md](docs/ZK_ARGUMENT.md); preconditions: high-entropy secret keys isolated per run and the standard DLog/ROM assumptions; the public specification, sample row indices, and running time belong to the public view; `compute-sanitizer` has only small-scale multi-layer results on `sm_80`, with none for real weights or 32 layers (scope in [Dynamic analysis status](#dynamic-analysis-status))) |

## Requirements

- **Prover (GPU)**: Linux x86-64, an NVIDIA GPU with a compatible driver, CUDA/NVCC, GNU Make, Python 3
- **Standalone verifier (CPU only)**: Linux x86-64, `g++` with C++14 support, GNU Make (**no NVIDIA GPU or CUDA runtime needed**; SHA-256 is implemented in `src/sha256.hpp`, so OpenSSL is not required)

The default CUDA target architecture is `sm_80`. Override it for other GPUs with `ARCH` (for example `ARCH=sm_120`).

## Build and run

### Single-layer unit proof and CPU-only verification (`VLUNIT v1.0`)

```bash
# Build the GPU prover and the CPU-only standalone verifier
make -j2 ARCH=sm_80 build/verilora-prove-unit build/verilora-verify-unit

# Create the output directory and generate the single-layer statement and proof (B in {1, 2}, S=64)
mkdir -p results
./build/verilora-prove-unit 1 64 \
  --statement results/unit-b1.vlustm \
  --proof results/unit-b1.vluprf

# CPU-only verification (no GPU/CUDA dependency; on a machine without a GPU, run make build/verilora-verify-unit first)
CUDA_VISIBLE_DEVICES="" ./build/verilora-verify-unit \
  results/unit-b1.vlustm \
  results/unit-b1.vluprf
```

Successful runs print:

```text
UNIT_PROVE_ACCEPT batch_size=1 seq_len=64 layer_start=0 records=4591 ...
UNIT_PROOF_ACCEPT verify_s=... records=4591 transcript_digest=0x...
```

The verifier batches IPA checks by default; pass `--no-batch-ipa` to verify each one immediately. Any encoding, curve/subgroup, framing, transcript, or relation failure prints a single line `UNIT_PROOF_REJECT <ERR_CODE> ...` and returns exit code 2.

### Export real LLaMA weights

The prover reads weights as Q16 integers. `scripts/export-q16-weights.py` converts a local Hugging Face LLaMA checkpoint (single-file or sharded, `.safetensors` or `.bin`) and prints the matching prover flags, including `--model-digest`:

```bash
python3 scripts/export-q16-weights.py \
  --model-dir models/Sheared-LLaMA-1.3B \
  --out-dir weights/sheared-1.3b-q16
```

For a quick trial, export only the first layers. `--text-file` also writes the token and target files:

```bash
# First 2 layers, with tokens taken from your own text
python3 scripts/export-q16-weights.py \
  --model-dir models/Sheared-LLaMA-1.3B --out-dir weights/sheared-1.3b-2l \
  --num-layers 2 --text-file my-text.txt --seq-len 64
```

Then prove and verify this 2-layer trial with zero knowledge (`v1.3`). The blinding key is secret; use a fresh one for every run:

```bash
mkdir -p results/trial
head -c 32 /dev/urandom | xxd -p -c 64 > results/trial/sk.key
W=weights/sheared-1.3b-2l
MODEL_DIGEST=<64-hex-digest printed by the export script>
./build/verilora-prove-unit --v13 \
  --num-layers 2 --batch-size 1 --seq-len 64 \
  --hidden-dim 2048 --ffn-dim 5504 --num-heads 16 --head-dim 128 --lora-rank 8 --vocab-size 32000 \
  --weight-dir $W --model-digest "$MODEL_DIGEST" --model-revision sheared-1.3b-first2 \
  --tokens-file $W/tokens.txt --targets-file $W/targets.txt \
  --step-id 1 --unit-id 0 --blinding-key-file results/trial/sk.key \
  --statement results/trial/unit.vlustm --proof results/trial/unit.vluprf
CUDA_VISIBLE_DEVICES="" ./build/verilora-verify-unit results/trial/unit.vlustm results/trial/unit.vluprf
```

- **Supported models**: LLaMA-architecture models with `rms_norm_eps=1e-5`, `rope_theta=10000`, no RoPE scaling, no grouped-query attention, and untied embeddings. This covers `Sheared-LLaMA-1.3B` and `LLaMA-2-7B`; LLaMA 3 models are rejected.
- **LoRA**: a base checkpoint has no LoRA matrices, so the script writes deterministic demo matrices. To prove your own LoRA state, overwrite the `layer-<l>-lora_a-int.bin` (R × D) and `layer-<l>-lora_b-int.bin` (D × R) files.
- **Tested**: `Sheared-LLaMA-1.3B` from both checkpoint formats, and a 2-layer export of its real weights through `v1.3` proving and CPU-only verification. For the `LLaMA-2-7B` shape, this script was tested only on a 2-layer checkpoint with random weights.

### Multi-layer end-to-end unit proof and CPU-only verification (`VLUNIT v1.1`, S2)

```bash
# Build the GPU prover and the CPU-only standalone verifier
make -j2 ARCH=sm_80 build/verilora-prove-unit build/verilora-verify-unit

# With a Q16 weight directory and comma-separated token/target files ready, generate the 24-layer end-to-end statement and proof (Sheared-LLaMA-1.3B, B=1, S=64)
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

# CPU-only, zero-GPU/CUDA streaming verification (dispatches v1.0 / v1.1 from the file header)
CUDA_VISIBLE_DEVICES="" ./build/verilora-verify-unit \
  results/s2-demo/unit-24l.vlustm \
  results/s2-demo/unit-24l.vluprf
```

### Unit tests and end-to-end tamper tests for unit proofs

```bash
# CPU-only self-checks of the cryptography, format, and S1/S2 schedules (no GPU needed)
CUDA_VISIBLE_DEVICES="" make test-unit-crypto-cpu test-unit-format-cpu test-unit-s2-cpu

# GPU IPA, commitment registry, and proof/tamper tests for the 11 relation types
make ARCH=sm_80 test-unit-ipa-gpu test-unit-registry-gpu test-unit-relations-gpu

# CLI edge cases of the CPU-only verifier, and 1-bit flips / structural tampers over all v1.0 section types
make test-unit-verify-cli UNIT_VERIFY_STMT=results/unit-b1.vlustm UNIT_VERIFY_PROOF=results/unit-b1.vluprf
make test-unit-proof-tamper UNIT_VERIFY_STMT=results/unit-b1.vlustm UNIT_VERIFY_PROOF=results/unit-b1.vluprf

# v1.1 synthetic multi-layer end to end (with a 0-diff oracle and 35 tampers over all records), and the 24-layer real-weight S2 gate
python3 scripts/test-unit-s2-e2e.py
python3 scripts/verify-s2-real-e2e.py \
  --model-dir models/Sheared-LLaMA-1.3B \
  --weight-dir weights/sheared-1.3b-q16 \
  --out-dir results/s2-real-gate --seq-len 64

# S3/S4 CPU-only zero-knowledge unit tests, and the external commitment end-to-end test (v1.3 by default, --v12 for v1.2)
CUDA_VISIBLE_DEVICES="" make test-unit-zk-cpu
make -j2 ARCH=sm_80 test-unit-ext-e2e
python3 scripts/test-unit-ext-e2e.py --v12 --work-dir results/unit-ext-e2e-v12

# S4: one-time 2-shard base commitment for 32-layer LLaMA-2-7B, and the full zero-knowledge VLUNIT v1.3 unit proof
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

The scripts `test-unit-s2-e2e.py` and `verify-s2-real-e2e.py` need NumPy; the real-weight scripts also need PyTorch and Hugging Face `transformers`. `export-q16-weights.py` needs NumPy and PyTorch, `safetensors` for `.safetensors` checkpoints, and `transformers` only with `--text-file`.

### Legacy single-layer training step (with the C4 SGD update)

```bash
make -j2 ARCH=sm_80
./build/verilora-zk-training 1 64
```

A successful run must print:

```text
VERILORA_ZK_TRAINING_ACCEPT
```

The supported fixed configurations are `B=1/2`, `S=64`, LoRA rank 8:

```bash
./build/verilora-zk-training 2 64
```

You can export the transcript for replay in a separate process (this is not a complete proof; the default `make` builds only `build/verilora-zk-training`, so build the CPU-only replayer `build/verilora-replay-transcript` as well):

```bash
make -j2 ARCH=sm_80 build/verilora-zk-training build/verilora-replay-transcript
mkdir -p results
./build/verilora-zk-training 1 64 --trace results/training-b1.trace
./build/verilora-replay-transcript results/training-b1.trace
./build/verilora-replay-transcript results/training-b1.trace --check-openings
./build/verilora-replay-transcript results/training-b1.trace --check-update
```

See [docs/TRANSCRIPT_TRACE_FORMAT.md](docs/TRANSCRIPT_TRACE_FORMAT.md) for the format and its verification limits.

## Static release checks

No GPU needed:

```bash
scripts/check-release.sh
```

This checks the release files, script syntax, the Makefile dependency graph, and the absence of local paths and e-mail addresses, and confirms that the tree contains no differential privacy implementation keywords or excluded legacy modules.

## Negative tests for the legacy entry

```bash
ARCH=sm_80 scripts/run-tamper-tests.sh
```

The script tampers with the forward pass, nonlinearities, parameter update, and commitments. Every case must print `VERILORA_ZK_TRAINING_REJECT` and return exit code 2.

## Optional real weights

Deterministic synthetic tensors are used by default, so no model download is needed. If you have a compatible Llama-2-7B layer-0 Q16 weight directory, both the legacy entry and the unit prover accept real weights (the unit prover through `--weight-dir`, `--model-revision`, and `--model-digest`; the legacy entry through environment variables):

```bash
VERILORA_WEIGHT_DIR=weights/q16-layer0 \
VERILORA_MODEL_REVISION=<40-hex-revision> \
VERILORA_MODEL_DIGEST=<64-hex-digest> \
./build/verilora-zk-training 1 64
```

## Dynamic analysis status

`compute-sanitizer` results (2026-12-16, a development version of `main` before this release; A100 80GB PCIe, `sm_80`, CUDA 13.3). The table covers only small synthetic cases. It does **not** mean that real weights or the 32-layer scale have passed dynamic analysis.

| Path and case | Tool | Result |
|---|---|---|
| `VLUNIT v1.1`, 2 layers, `B=1, S=8, D=64`, synthetic weights, one proving run | `memcheck` / `initcheck` / `synccheck` | `0 errors` each |
| Same as above | `racecheck` (only the 21 kernels that use `__shared__`, see below) | `0 hazards` (took about 4 h 40 min) |
| `VLUNIT v1.3`, multi-step end-to-end case with external bindings (driver script not included in this repository; 2 layers, `D=16, S=4`, 3 steps × 2 micro-batches, including `commit-base`, 14 processes in total) | `memcheck` / `initcheck` / `synccheck` | `0 errors` in all 14 logs, driver script `ALL_ACCEPT` |
| `test-unit-ipa-gpu` (including the low-memory Pippenger branch of the IPA) | `racecheck` (IPA-related shared-memory kernels) | `0 hazards` |

Scope and limits:

- **`racecheck` coverage is based on a kernel inventory, not on a full v1.3 run.** `grep __shared__` gave 21 kernels that use shared memory, and the sanitizer API then recorded the kernels actually launched by the small v1.1 and v1.3 cases. Each case launched 74 kernels, and they differ in only one kernel each, neither using shared memory (`s2_build_onehot_kernel` in v1.3 and `rp_embed_agg_row_kernel` in v1.1). v1.3 therefore adds no shared-memory kernels, and `racecheck` was not rerun on v1.3 as a whole.
- **Of the 21 kernels**, 16 were launched in the small cases above and passed `racecheck`. `unit_ipa_pippenger_w4_smem_lr_kernel` is triggered only in the low-memory branch of the IPA and was covered separately by `test-unit-ipa-gpu` (9 launches). `Fr_sum_reduction`, `G1Jacobian_sum_reduction`, and `G1Jacobian_rowwise_sum_reduction` are called only by legacy modules, and `blstrs__scalar__Scalar_radix_fft` has no caller; the unit proof path does not use them (based on static reading and the launch statistics above, not on `racecheck` results).
- The inventory of shared-memory kernels comes from a text search of the source and may miss kernels introduced through templates or macros.
- All of the above use small shapes (`S=4`/`S=8`; the IPA test includes one `1×32768` case). Larger shapes may take different branches.
- No sanitizer was run on real weights (`Sheared-LLaMA-1.3B`, `LLaMA-2-7B`), 32 layers, or `S=512`. On `sm_120` there are only S1 single-layer results.

## Important limits

This is a research prototype, not a production zero-knowledge proof system:

- **`VLUNIT v1.0` single-layer unit proof (S1 complete)**: single-layer forward and backward (down to `dA`/`dB`, excluding the C4 SGD update) support full serialization and CPU-only, zero-GPU standalone verification. All operand tensors have prior curve commitments and use suite-1 safe generators and the standard evaluation-binding Bulletproofs/Hyrax IPA. It passed verification on a different machine without a GPU, four `compute-sanitizer` tools (`memcheck`/`initcheck`/`synccheck` in full, and `racecheck` with complementary coverage of all reachable `__shared__` kernels), and 20 consecutive byte-identical determinism runs. It still covers only a single layer with `S=64`, synthetic weights, and the current narrow softmax table domain. **Commitments are not blinded (no hiding), and Sumcheck and openings are not masked (not zero-knowledge).**
- **`VLUNIT v1.1` multi-layer, real-weight, end-to-end unit proof (S2 gate passed)**: covers embedding row selection, the forward pass of the real 24-layer weights of `Sheared-LLaMA-1.3B` (MHA, no GQA), the final RMSNorm, the 32k-vocabulary output head, the cross-entropy loss (Q20 vocabulary probabilities/logits gradients, Q16 scalar mean loss), and the backward pass of all 24 layers to each layer's `dA`/`dB` (excluding the C4 SGD update). It uses 9 extended public lookup tables (no out-of-range lookups in the `S=64..512` scans; the full 24-layer end-to-end gate passed at `B=1, S=64`) and passed 2× byte-level determinism, 0 error against an independent int64 oracle, the floating-point error thresholds over all 25 layers, CPU-only zero-CUDA streaming verification, and rejection of 10 targeted 24-layer tampers. `compute-sanitizer` has only small-scale `sm_80` results on the S2/S3 multi-layer paths (scope in [Dynamic analysis status](#dynamic-analysis-status)).
- **`VLUNIT v1.2` blinded commitments and external commitment bindings (S3 gate passed)**: provides **hiding commitments and blinded zero-knowledge openings**, and binds four kinds of external commitments: base, dataset, starting state, and output gradient (`verilora-commit-ext` and `verilora-verify-unit` both have zero CUDA dependency). When `v1.2` is used on its own, Sumcheck round polynomials and claimed evaluations have no Libra masks, so the `v1.2` format itself remains "hiding commitments, non-zero-knowledge proof".
- **`VLUNIT v1.3` full zero knowledge and 7B scale (S4 gate reached)**: Libra Sumcheck masking, the Blind-Claim ZK-IPA, keyed `VLUDATA\x02`, and the private one-hot remove leakage of the witness and intermediate evaluations inside a unit proof. End-to-end GPU proving and CPU-only, zero-CUDA standalone verification passed on all 32 layers of the real `LLaMA-2-7B` weights (`B=1`, at both `S=64` and the protocol maximum `S=512`). The zero-knowledge argument holds under the standard BLS12-381 DLog and SHA-256 ROM assumptions and requires high-entropy secret keys isolated per run. The public specification, sample row indices, the reuse of commitments across units, and running time remain in the public view. `compute-sanitizer` has only small-scale `sm_80` results on the S2/S3/S4 multi-layer paths, with none for real weights or 32 layers (scope in [Dynamic analysis status](#dynamic-analysis-status)).
- **Legacy entry and legacy standalone components (kept for regression and comparison)**: most relations in `verilora-zk-training` are still checked in process. `verilora-verify-opening/linear/hadamard/lookup` use suite-1 safe generators and BLS12-381 canonical-encoding/curve/subgroup checks. In its default mode `verilora-replay-transcript` only recomputes the Fiat–Shamir transcript over opaque event bytes; it parses group elements and performs those point checks only with `--check-openings` (checks 12 basic openings and commitments, leaving the other update fields opaque) or `--check-update` (checks all 24 openings, the commitments, and the algebraic SGD update equations). These legacy components and the replayer still use the legacy multilinear opening protocol, which is not evaluation-binding (the prover submits cross terms after learning the opening point and can forge claimed evaluations).
- Challenge scalars are built by concatenating two SHA-256 blocks into a 512-bit integer and reducing it modulo the order of the BLS12-381 scalar field. This does not change domain constants, fixed-point scales, or lookup ranges.
- Keep the capability limits of each version strictly apart, as in the table above: only `VLUNIT v1.3` provides unit-level zero knowledge; `v1.2` has hiding commitments but non-zero-knowledge proofs; `v1.0` / `v1.1` are independently verifiable but not zero-knowledge.

For more detail on formats, security, numerics, relations, and scope, see [docs/UNIT_PROOF_FORMAT.md](docs/UNIT_PROOF_FORMAT.md), [docs/UNIT_PROOF_FORMAT_V1_1.md](docs/UNIT_PROOF_FORMAT_V1_1.md), [docs/UNIT_PROOF_FORMAT_V1_2.md](docs/UNIT_PROOF_FORMAT_V1_2.md), [docs/UNIT_PROOF_FORMAT_V1_3.md](docs/UNIT_PROOF_FORMAT_V1_3.md), [docs/ZK_ARGUMENT.md](docs/ZK_ARGUMENT.md), [docs/NUMERIC_SPEC.md](docs/NUMERIC_SPEC.md), [docs/S2_MODEL_SELECTION.md](docs/S2_MODEL_SELECTION.md), [docs/RELATION_INVENTORY.md](docs/RELATION_INVENTORY.md), and [docs/ZK_TRAINING_SCOPE.md](docs/ZK_TRAINING_SCOPE.md).

## License and acknowledgments

This project is released under the MIT License; see [LICENSE](LICENSE).

The CUDA proof components are derived from [zkLLM](https://github.com/jvhs0706/zkllm-ccs2024) (Haochen Sun, Jason Li, Hongyang Zhang, [arXiv:2404.16109](https://arxiv.org/abs/2404.16109)), also under the MIT License. Its original copyright notice is kept in LICENSE. We thank the authors for releasing their code.
