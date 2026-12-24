# AGENTS.md

Instructions for coding agents and human contributors working on `VeriLoRA-next`.

## Project & Active Mission

`VeriLoRA-next` is a CUDA research prototype over BLS12-381 (sumcheck, lookup
arguments, Hyrax-style multilinear commitments, derived from zkLLM). It
completes and upgrades the NDSS 2026 VeriLoRA public code.

**`main` is the VeriLoRA base:** an independently verifiable, zero-knowledge
**unit proof** for one micro-batch (embedding, full $L$-layer forward,
cross-entropy loss, and backward through per-layer LoRA gradients `dA`/`dB`),
VLUNIT v1.0–v1.3, external commitments (`verilora-commit-base`,
`verilora-commit-ext`) that bind a unit proof to training-time base, dataset
and LoRA state/gradient commitments, the pure-CPU verifier, and the numeric
spec. SGD parameter updates and cross-step linking do **not** enter unit
proofs (keep the legacy C4 code in `verilora-zk-training`; do not delete it).

**Unpublished research layers live on private branches and build on the base.**
Each layer branches from `main` and documents itself on its own branch. `main`
must not describe, link to, or claim features of a layer.

### Context pointers (read on demand)

- **Unit proof formats:** [docs/UNIT_PROOF_FORMAT.md](docs/UNIT_PROOF_FORMAT.md), [docs/UNIT_PROOF_FORMAT_V1_1.md](docs/UNIT_PROOF_FORMAT_V1_1.md), [docs/UNIT_PROOF_FORMAT_V1_2.md](docs/UNIT_PROOF_FORMAT_V1_2.md), [docs/UNIT_PROOF_FORMAT_V1_3.md](docs/UNIT_PROOF_FORMAT_V1_3.md).
- **Numeric spec and ZK argument:** [docs/NUMERIC_SPEC.md](docs/NUMERIC_SPEC.md), [docs/ZK_ARGUMENT.md](docs/ZK_ARGUMENT.md).
- **Current codebase relation map and standalone verifier status:** [docs/ZK_TRAINING_SCOPE.md](docs/ZK_TRAINING_SCOPE.md), [docs/WP2_INTEGRATION.md](docs/WP2_INTEGRATION.md), [docs/RELATION_INVENTORY.md](docs/RELATION_INVENTORY.md).
- **Existing standalone wire formats:** [docs/OPENING_FILE_FORMAT.md](docs/OPENING_FILE_FORMAT.md), [docs/HADAMARD_FILE_FORMAT.md](docs/HADAMARD_FILE_FORMAT.md), [docs/LOOKUP_FILE_FORMAT.md](docs/LOOKUP_FILE_FORMAT.md), [docs/TRANSCRIPT_TRACE_FORMAT.md](docs/TRANSCRIPT_TRACE_FORMAT.md).
- **Historical references:** [docs/ROADMAP.md](docs/ROADMAP.md), [docs/RESEARCH_PROTOTYPE_PLAN.md](docs/RESEARCH_PROTOTYPE_PLAN.md).

## Engineering Strategy & Branch Workflow

- **Where work goes:** base improvements (prover, verifier, formats, commitment
  tools, numeric spec, tests) land on `main`; layer work lands on its layer
  branch. Never put layer-specific code or design notes on `main`.
- **Merge direction is one-way:** merge `main` into layer branches regularly;
  never merge a layer branch into `main`. If a layer needs a base change, make
  it on `main` first, then merge it up. Snapshots are tags, not branches.
- **Spec first:** update the versioned format docs and `docs/NUMERIC_SPEC.md`
  before writing protocol code.
- **Clean CPU verifier:** `verilora-verify-unit` and `verilora-commit-ext` are
  CPU-only C++ with zero GPU kernel calls so they run on GPU-less machines.
- **Minimal GPU prover churn:** keep existing CUDA witness, sumcheck, and
  commitment kernels; redirect prover messages into typed proof records rather
  than refactoring GPU code into symmetric `prove`/`verify` pairs.
- **Modular layering:** single-layer prove/verify is reused $L$ times with one
  layer resident on GPU and intermediates in host RAM (no disk exchange).

## Build, Test, and Shared-GPU Discipline

Requires Linux x86-64, an NVIDIA GPU, CUDA/NVCC, GNU Make, Python 3, and `rg`.

```bash
make -j2 ARCH=sm_80                       # A100; use ARCH=sm_120 for sm_120 GPUs (CUDA >= 12.8)
./build/verilora-zk-training 1 64         # must print VERILORA_ZK_TRAINING_ACCEPT
ARCH=sm_80 scripts/run-tamper-tests.sh    # every case must reject (exit code 2)
scripts/check-release.sh                  # static checks, no GPU needed
```

Also run relevant `make ARCH=... test-*` targets (see `Makefile`); for changes
touching v1.2/v1.3 or external commitments run `make ARCH=... test-unit-ext-e2e`. Without a GPU,
edit files and run `scripts/check-release.sh` only; state that explicitly and do
not claim GPU tests passed.

On shared GPUs: inspect `nvidia-smi` before heavy runs, run at most one GPU job
at a time, use `nice`/`tmux` for long jobs, never record shared-load timings as
formal benchmarks, and never write host or server specifics into the repository.

## Hard Rules

1. **Transcript-derived challenges only.** Derive every verifier challenge from
   `src/proof-transcript.*` after absorbing all prior prover messages (round
   polynomials, lookup messages, commitments, claimed evaluations, openings).
   Never use `random_vec` or any local RNG for security-relevant values.
2. **Verifier reads public data only.** Any `verify_*` routine or standalone
   verifier reads only public inputs, commitments, and proof files; it must
   never access prover witness tensors or call GPU kernels.
3. **Every protocol change ships with tests:** completeness (`ACCEPT`),
   soundness (tampering a message/commitment/claim/proof byte gives `REJECT`
   and would fail before the change), and determinism (byte-identical proof and
   transcript digest on repeated runs).
4. **Numeric & curve discipline.** Document numeric impact and rerun all tests
   before accepting changes to field/curve constants, lookup domains, or
   fixed-point scales; keep `docs/NUMERIC_SPEC.md` in sync with the code.
5. **Honest capability claims.** Keep the capability table in `README.md`
   strictly factual. Only VLUNIT v1.3 is zero-knowledge; v1.2 has hiding
   commitments but non-ZK proofs; v1.0/v1.1 are neither. Do not claim
   features that live on another branch as part of `main`.
6. **Release hygiene & single-repo isolation.** Run `scripts/check-release.sh`
   before every commit. Write single-purpose English commit messages. Keep the
   repo free of excluded privacy-training/legacy components, absolute paths,
   host names, e-mail addresses, and personal or institution names (copyright
   notices in `LICENSE` and the README acknowledgment excepted). Work only
   inside `VeriLoRA-next`; do not read or import external directories or
   excluded prototypes.
7. **No large artifacts in git:** keep weights, proofs, traces, logs, and build
   outputs untracked (`build/` and `results/` are ignored).
8. **Stop-and-ask triggers:** pause for approval before changing T1.1 proof
   format, `docs/NUMERIC_SPEC.md`, field/curve constants, or protocol
   transcript absorptions/challenges; if a task exceeds its upper estimate by
   >30%; before merging any layer branch into `main`.

## Reporting

After each task state what changed, exact commands run with `ACCEPT`/`REJECT`
lines (and timing if measured), and what remains open. Never report unrun tests
as passing.
