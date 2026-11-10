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
Lookup terminal scalars are recorded and checked inside the training process;
the replayer does not yet bind them to query and multiplicity commitments.

With `--check-update`, it performs those twelve checks and also checks the SGD
update at two transcript-derived points. For each LoRA matrix it verifies
openings of the old parameter, update step, new parameter, gradient, raw
learning-rate product and rescaling remainder against their recorded
commitments. It checks `new = old - step`, `raw = learning_rate * gradient`
and `raw = 65536 * step + remainder` in the field. These twelve additional
openings are recorded after the existing twelve. The replayer does not check
that the remainder lies in the rounding interval, so it does not establish
the full `step = rescale(raw)` relation. The commitment binding limitation
below also applies.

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
and must equal the verifier's own Fiat-Shamir domain state, including its
independently configured `VERILORA_FS_ROOT` when set. A whole-step verifier
must also start from a defined public statement and check every typed relation
record.
The public generator scalars reveal their discrete-log relationships, so the
current commitments do not provide a computational binding guarantee.
