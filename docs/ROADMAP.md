# Roadmap

> **Note:** this document is kept as the historical NDSS 2026 full-paper
> roadmap reference. See [README.md](../README.md) for the current status.

Goal: make the implementation match the protocol and security statements of the
NDSS 2026 VeriLoRA paper. This roadmap covers correctness and completeness;
performance work comes afterwards.

For a scoped, reproducible single-step research artifact, see
[RESEARCH_PROTOTYPE_PLAN.md](RESEARCH_PROTOTYPE_PLAN.md). It records a narrower
target and does not replace the full roadmap below.

## Current state

| Capability | Status |
|---|---|
| Single transformer layer (RMSNorm, attention with RoPE and causal softmax, SwiGLU), forward and backward | implemented; only layer 0 or synthetic weights of LLaMA-7B shape |
| LoRA `dA`/`dB`, SGD update with fixed-point rescaling | implemented |
| Fiat-Shamir transcript | **partial**: relation tensor digests, round polynomials, claims and current commitments are absorbed before their challenges; many tensors still lack independently checkable commitments (WP1) |
| Independent verifier | **partial**: standalone opening, linear equality, Hadamard and range lookup relations verify across processes; a training trace permits independent checks of its 12 original openings, SGD update, learning-rate multiplication and rescaling equality with 12 more openings, while remainder range and other relations still check prover witnesses (see `WP2_INTEGRATION.md`) |
| Multiple layers | **missing** |
| Zero-knowledge | **missing**: commitments have no blinding factor, sumchecks have no mask |
| Tamper tests | 6 cases, all rejected; they alter prover-side values, not proof bytes |

Observed problems:

- The softmax exponent table covers only [-0.125, 0.125] in real terms (q16
  range [-8191, 8191]); a row whose scores spread more than that is rejected.
  Synthetic tensors pass; real weights may not (WP6).
- Under heavy machine load a run was occasionally reported as an invalid proof.
  The root cause is unknown (WP4).

## Work packages

### P0: soundness

**WP1 Complete Fiat-Shamir.**
- Absorb every prover message at the moment it is produced: sumcheck round
  polynomial coefficients and final claims, lookup multiplicities and round
  messages, rescaling quotients and remainders, opening claims and proof
  elements, and the commitment to each tensor before any challenge on it.
- Remove the local-RNG fallback in `random_vec` (`src/fr-tensor.cu`): it must
  fail when no transcript is active.
- Derive challenges with a wide reduction (hash 512 bits and reduce modulo the
  field order) instead of truncating the top limb.
- Acceptance: flipping one bit of any prover message changes all later
  challenges; a "predicted challenge" attack (forging a sumcheck using
  challenges computed beforehand) is rejected; two runs on the same input give
  the same transcript digest.
- Files: `src/proof-transcript.*`, `src/zkfc.cu`, `src/tlookup.cu`,
  `src/rescaling.cu`, `src/zk-relations.cu`, `src/multilinear-opening.cu`,
  `src/proof.cu`, `src/verilora-zk-training.cu`.

**WP2 Separate prover and verifier; serialize proofs.**
- Split each protocol (sumcheck, Hadamard, lookup, rescaling, opening,
  transpose, RoPE, RMSNorm, softmax forward and backward) into `prove` that
  emits messages into a proof object and `verify` that reads only that proof,
  the public inputs and the commitments.
- Define a versioned proof file format and a separate executable
  `verilora-verify` that replays the transcript and prints ACCEPT or REJECT.
- Verification time is the wall-clock time from reading the file to the verdict.
- Tamper tests change bytes of the proof file.
- Acceptance: prover and verifier run in different processes (and on different
  machines) and agree; flipping one bit in any section of the proof file is
  rejected.

**WP3 Define the statement.** Public inputs of one training step: commitment to
the base weights, to `A_t`/`B_t`, to the batch data, the learning rate, and the
commitments to `A_{t+1}`/`B_{t+1}`. The verifier checks that the input
commitments of step `t+1` equal the output commitments of step `t`. The base
weight commitment is computed once and timed separately.

**WP4 Investigate intermittent invalid proofs under load.** Run
`compute-sanitizer` with memcheck, racecheck, initcheck and synccheck; look for
missing synchronization after asynchronous copies, atomics and uninitialized
device memory. Add a stress test: 50 repeated runs of the same input under
artificial CPU and GPU load must all be accepted with byte-identical proofs
(after WP1).

### P1: completeness

**WP5 Multiple layers.** Forward through L layers and the cross-entropy loss;
backward from layer L to 1; update proofs for all LoRA matrices. Stream one
layer at a time on the device, keep intermediate values in host memory, no disk
exchange. Make model, layer count, batch, sequence length and rank
configurable. Acceptance: LLaMA-2-7B, 32 layers, batch 1, sequence 64, accepted
by the independent verifier.

**WP6 Real weights and numeric fidelity.** Run all layers with real weights at
sequence lengths 64 to 512 and record where each lookup table first overflows;
adjust table domains or segment decomposition and document the limits. Compare
forward output, loss and `dA`/`dB` with a floating-point reference.

**WP7 Timing breakdown.** Report per phase (forward, backward, update) and per
category (witness generation, sumcheck, lookup, commitment, opening,
Fiat-Shamir hashing, data movement) as JSON. State in the README exactly what
"proving time" includes and excludes (one-off commitments, verification,
setup).

### P2: remaining claims and release

**WP8 Zero-knowledge.** Needs blinded commitments, masked sumchecks, a blinded
opening protocol and a zero-knowledge treatment of lookups. If it is not
implemented, the README must say plainly that the system is verifiable but not
zero-knowledge.

**WP9 Release engineering.** License check (original zkLLM license and MIT),
capability table in the README, one-command build, reproduction scripts,
continuous-integration compile check, tagged releases, citation text.

### P3: performance (after P0 and P1)

Resident process and no disk exchange, a mature MSM implementation, integer
witness generation, merged openings. Measure before replacing an
implementation: a bucketed MSM can be slower on small MSMs, where the number of
bucket groups is the main parameter.

## Gates

| Gate | Condition |
|---|---|
| G1 | WP1, WP3, WP4 done; Fiat-Shamir binding and predicted-challenge tests pass on a single layer |
| G2 | WP2 done; single-layer proofs verify across processes |
| G3 | WP5, WP6, WP7 done; 32-layer 7B step accepted and independently verified |
| G4 | WP9 done and WP8 decided and carried out; tag a release |
