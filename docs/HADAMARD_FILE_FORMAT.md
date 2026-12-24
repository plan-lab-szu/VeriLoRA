# Standalone Hadamard proof file, version 1

This format demonstrates one committed Hadamard relation across processes. It
is not the complete training-step proof. The verifier reads three public row
commitments, three opening proofs and the sumcheck rounds. It does not read
the tensors used by the prover.

The directory contains `output.public`, `left.public`, `right.public` and
corresponding `.proof` files using the format in
[OPENING_FILE_FORMAT.md](OPENING_FILE_FORMAT.md). It also contains
`rounds.proof`: the six-byte ASCII prefix `VLHADM`, version byte `1`, zero
byte, `size` and `round_count` as little-endian `uint32`, then three `Fr`
coefficients per round and one final `Fr` claim. Each `Fr` is eight
little-endian `uint32` limbs. The relation size must be a power of two, and
the number of rounds must equal `log2(size)`.
Readers reject non-canonical scalar and base-field encodings.

Both processes use the `verilora-hadamard-file-v1` transcript domain. After
absorbing the three commitments, they derive the output evaluation point.
Each round polynomial is absorbed before its challenge is derived. The
verifier checks the round sum identity, the final product claim and the three
commitment openings at the derived points.

```bash
make ARCH=sm_80 test-hadamard-file
./build/verilora-verify-hadamard results/hadamard-file/first
```

`verilora-verify-hadamard` runs purely on CPU (zero GPU kernels), derives
suite-1 (`sha256-tai-cofactor-v1`) safe generators, and enforces BLS12-381
canonical, canonical-infinity, on-curve, and prime-order subgroup checks on all
serialized points. However, because it still checks openings with the legacy v1
folding protocol (which lacks evaluation binding when cross terms are chosen
after the challenge point `u_in` is known; replaced by Bulletproofs/Hyrax IPA in
`VLUNIT v1.0`) and has no zero-knowledge blinding/masking, this standalone test
does not establish soundness for the full training statement.
