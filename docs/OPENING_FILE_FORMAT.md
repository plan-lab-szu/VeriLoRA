# Standalone opening file, version 1

This format exercises one multilinear opening across two processes. It is not
the training-step proof format. The public file supplies row commitments; the
proof file supplies a claimed evaluation and opening elements. The verifier
never receives the tensor used to create the commitment.

All integers are unsigned little-endian 32-bit values. An `Fr` has eight limbs.
A Jacobian `G1` point has `x`, `y`, and `z` coordinates in BLS12-381 Montgomery
`Fp` form, each with twelve limbs; `(0, Fp_ONE_mont, 0)` is the unique canonical
encoding of the point at infinity. No structure padding is written. The verifier
rejects truncated files, extra bytes, unsupported versions, and out-of-range
section lengths. It also rejects non-canonical scalar/base-field integers,
malformed `z == 0` infinity encodings, off-curve points, and non-subgroup points
(via the BLS12-381 endomorphism check `[-x_0^2] P = (beta_endo * x, y)`).

| File | Bytes in order |
|---|---|
| Public | `VLOPUB`, version byte `1`, zero byte; `rows`, `cols`; `rows` G1 points |
| Proof | `VLOPRF`, version byte `1`, zero byte; claimed `Fr`; proof element count; that many G1 points |

Note: the wire magic remains `VLOPUB`/`VLOPRF` version `1`, while generator
derivation and transcript initialization changed to suite-1
(`sha256-tai-cofactor-v1`). Any pre-suite-1 fixtures must be regenerated.

Both processes initialize the Fiat-Shamir transcript with the
`verilora-opening-file-v1` program domain, absorb
`commitment.generator-suite = sha256-tai-cofactor-v1` and
`commitment.generator-width = cols`, and independently derive the same suite-1
safe generator vector (`hyrax-col[0..cols-1]`) via hash-to-curve with cofactor
clearing. They absorb the dimensions and row commitments, derive the row and
column challenge coordinates, then absorb the claimed evaluation and all
proof elements. The standalone `verilora-verify-opening` binary runs purely on
CPU (zero CUDA linkage or GPU kernels) and checks the opening equation against
the public commitments and its derived challenge point.

```bash
make ARCH=sm_80 test-opening-file
./build/verilora-verify-opening results/opening-file/first.public \
  results/opening-file/first.proof
```

While suite-1 safe generators and full BLS12-381 canonical/on-curve/subgroup
checks are now enforced at the file boundary, **this legacy v1 opening protocol
still lacks evaluation binding and is NOT sound against a malicious prover**:
the prover supplies the cross terms `(C00, C01, C10, C11)` after the challenge
point `u_in` is already known, and the verifier only enforces
`C00 + C11 == current` and the combined cross-term contribution
`u(1-u)(C01 + C10)` without binding individual cross terms to the committed
tensor, allowing a malicious prover to forge an arbitrary claimed evaluation.
In addition, commitments have no blinding factors (not zero-knowledge), and this
legacy v1 format is not wired into a full training-step unit proof. Treat
`verilora-verify-opening` and `verilora-verify-linear` strictly as legacy
cross-process regression checks; provably evaluation-binding openings use the
frozen `VLUNIT v1.0` Bulletproofs/Hyrax IPA module (`src/unit-ipa.*`).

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
