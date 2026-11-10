# Standalone opening file, version 1

This format exercises one multilinear opening across two processes. It is not
the training-step proof format. The public file supplies row commitments; the
proof file supplies a claimed evaluation and opening elements. The verifier
never receives the tensor used to create the commitment.

All integers are unsigned little-endian 32-bit values. An `Fr` has eight limbs.
A Jacobian `G1` point has `x`, `y`, and `z` coordinates, each with twelve limbs.
No structure padding is written. The verifier rejects truncated files, extra
bytes, unsupported versions and out-of-range section lengths.
It also rejects scalar and base-field coordinates that are not canonical
integers below their respective moduli.

| File | Bytes in order |
|---|---|
| Public | `VLOPUB`, version byte `1`, zero byte; `rows`, `cols`; `rows` G1 points |
| Proof | `VLOPRF`, version byte `1`, zero byte; claimed `Fr`; proof element count; that many G1 points |

Both processes initialize the Fiat-Shamir transcript with the
`verilora-opening-file-v1` program domain and derive the same public generator
vector. They absorb the dimensions and row commitments, derive the row and
column challenge coordinates, then absorb the claimed evaluation and all
proof elements. The verifier checks the opening equation against the public
commitments and its derived challenge point.

```bash
make ARCH=sm_80 test-opening-file
./build/verilora-verify-opening results/opening-file/first.public \
  results/opening-file/first.proof
```

The current generator construction exposes the discrete-log relationships
between generators, so this opening is not a computationally binding proof.
The format also does not validate serialized points for curve membership or
subgroup membership. These limitations must be resolved before treating the
standalone verifier as a sound training-step verifier.

The same two record types support a separate linear equality demonstration.
It uses the `verilora-linear-file-v1` program domain, absorbs two row
commitments, derives one challenge point, verifies both openings and compares
their claimed evaluations. Its verifier takes four files in left-public,
left-proof, right-public, right-proof order:

```bash
make ARCH=sm_80 test-linear-file
./build/verilora-verify-linear results/linear-file/first-left.public \
  results/linear-file/first-left.proof \
  results/linear-file/first-right.public \
  results/linear-file/first-right.proof
```
