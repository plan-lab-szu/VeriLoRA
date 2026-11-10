# Transcript trace, version 1

The optional training trace records each transcript absorption for replay. It
is a diagnostic artifact, not a proof of training correctness. The replayer
checks that recorded challenge responses follow from preceding absorptions and
that the final digest matches the footer. A party able to rewrite the whole
file can recompute those values, so replay acceptance does not establish
relation soundness.

With `--check-openings`, the replayer also reconstructs the three public
generator vectors from their recorded transcript challenges, matches each of
the twelve opening commitments to its earlier commitment record, derives each
opening point and checks its opening equation. It still does not verify the
matrix, lookup, rescaling or other training relations.

With `--check-update`, it performs those twelve checks and also checks the SGD
update at two transcript-derived points. For each LoRA matrix it verifies
openings of the old parameter, update step, new parameter, gradient and raw
learning-rate product against their recorded commitments. It checks
`new = old - step` and `raw = learning_rate * gradient` in the field. These
ten additional openings are recorded after the existing twelve. It does not
establish that `step = rescale(raw)`, and it remains subject to the commitment
binding limitation below.

The binary format starts with six ASCII bytes `VLTRCE`, version byte `1`, a
zero byte and a 64-byte lowercase hexadecimal initial transcript state. Each
event has kind byte `1`, little-endian `uint32` tag and value lengths, then
the exact tag and value bytes passed to the transcript. The file ends with
kind byte `255` and the 64-byte lowercase hexadecimal final state. No bytes
may follow the footer. Tags are limited to 1024 bytes and values to 1 MiB.

Challenge requests, lengths and responses are ordinary absorbed events. The
replayer recomputes each response using the same Fiat-Shamir function at the
recorded request point. It rejects reordered or missing responses, changed
messages, truncated records and mismatched final digests.

```bash
./build/verilora-zk-training 1 64 --trace results/training-b1.trace
./build/verilora-replay-transcript results/training-b1.trace
./build/verilora-replay-transcript results/training-b1.trace --check-openings
./build/verilora-replay-transcript results/training-b1.trace --check-update
make ARCH=sm_80 test-training-openings
make ARCH=sm_80 test-training-update TRAINING_UPDATE_TRACE=results/training-b1.trace
```

The trace may contain model metadata and tensor digests. It belongs under
`results/`, which is ignored by Git. The initial state is stored in the trace
and is not independently authenticated. A whole-step verifier must instead
start from a defined public statement and check every typed relation record.
The public generator scalars reveal their discrete-log relationships, so the
current commitments do not provide a computational binding guarantee.
