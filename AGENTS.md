# AGENTS.md

Instructions for coding agents (and a checklist for human contributors).

## Project

VeriLoRA ZK Training: a CUDA research prototype that proves one LoRA
fine-tuning step of a Transformer (forward, backward, SGD update) with
sumcheck, lookup arguments and Hyrax-style multilinear commitments over
BLS12-381. It is built on the zkLLM code base.

The current phase brings the implementation in line with the protocol and
security statements of the NDSS 2026 VeriLoRA paper (Protocol 2 and Section V).
The ordered task list is in `docs/ROADMAP.md`; start there. `docs/ZK_TRAINING_SCOPE.md`
maps each claim to the code that implements it.

## Build and test

Requires Linux x86-64, an NVIDIA GPU, CUDA/NVCC, OpenSSL `libcrypto`, GNU Make
and ripgrep (`rg`).

```bash
make -j2 ARCH=sm_80            # A100; use sm_120 for RTX 6000 class GPUs (CUDA >= 12.8)
./build/verilora-zk-training 1 64        # must print VERILORA_ZK_TRAINING_ACCEPT
scripts/run-tamper-tests.sh              # every case must be rejected (exit code 2)
scripts/check-release.sh                 # static checks, no GPU needed
```

If you are on a machine without a GPU you can edit files and run
`scripts/check-release.sh` only. Say so explicitly and do not claim that
anything else passes.

## Hard rules

1. **Challenges come from the transcript.** Every verifier challenge must be
   derived from the Fiat-Shamir transcript (`src/proof-transcript.*`) after it
   has absorbed everything the prover has sent so far: sumcheck round
   polynomials, lookup messages, commitments, claimed evaluations, opening
   proofs. Do not add calls to `random_vec` or any other local random number
   generator for anything security relevant.
2. **Verifier code reads only public data.** A `verify_*` function takes public
   inputs, commitments and proof elements. It must not touch the prover's
   witness tensors.
3. **Every protocol change ships with tests:** a completeness test, at least
   one soundness test that fails on the code before the change (tamper a prover
   message, a commitment or a claimed value), and a determinism check (same
   input gives the same transcript digest).
4. **Do not change** field or curve constants, lookup-table domains or
   fixed-point scaling without documenting the numeric effect and re-running
   all tests.
5. **Do not claim what the code does not do.** Keep the capability table in
   `README.md` accurate. In particular, the commitments are not blinded and the
   sumchecks are not masked, so the system is verifiable but not
   zero-knowledge, until that is implemented and tested.
6. **Release hygiene.** Run `scripts/check-release.sh` before every commit.
   Do not add the excluded privacy-training components or legacy names that the
   script rejects. No absolute paths, host names, e-mail addresses, personal or
   institution names in any file, comment or commit message.
7. **No large files in git:** weights, proofs, logs and build outputs stay
   untracked (`build/` and `results/` are ignored).

## Reporting

After each task state what changed, which commands you ran and their output
(the ACCEPT or REJECT lines), and what is still open. Never report a test as
passing unless you ran it.
