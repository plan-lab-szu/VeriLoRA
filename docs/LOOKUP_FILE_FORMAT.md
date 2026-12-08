# Standalone range lookup proof, version 1

`rounds.proof` starts with the six ASCII bytes `VLLOOK`, version byte `1`,
and a zero byte. Four little-endian 32-bit integers follow: query size,
table size, signed table lower bound, and round count. Each round stores four
field elements (constant through cubic coefficients), followed by the
multiplicity claim, final claim, and five terminal elements in order
`A, S, B, T, m`. A field element is eight little-endian 32-bit limbs.
The reader rejects invalid dimensions, versions, truncation, and trailing
bytes. Query and table sizes are powers of two, and the table is the public
contiguous range beginning at the lower bound. The verifier takes the expected
range from its caller (`EXPECTED_LOW EXPECTED_SIZE`) and rejects a proof whose
embedded range differs. The caller must obtain these parameters from the
statement it intends to check, rather than from the proof directory.
Readers reject non-canonical scalar and base-field encodings.

`query.public`, `inverse-query.public`, and `multiplicity.public` use the
versioned opening public format. Their matching `.proof` files contain the
claimed multilinear evaluations and opening elements. The verifier derives
the public range table and its inverse vector itself; no prover tensor is
read by the verifier.

The transcript absorbs the query and multiplicity commitments before deriving
`beta`. The prover then commits to `A = 1/(S + beta)`; the transcript absorbs
that commitment before deriving `alpha` and the sumcheck point. Each round
polynomial is absorbed before its challenge. The verifier checks all round
sum identities, the terminal identity, the public table evaluations, and
openings of `S`, `A`, and `m`. It reports wall-clock verification time from
file reading through the verdict.

```bash
make ARCH=sm_80 test-lookup-file
./build/verilora-verify-lookup results/lookup-file/first 0 4
```

This exercises one standalone range lookup on pure CPU (zero GPU kernels) using
suite-1 (`sha256-tai-cofactor-v1`) safe generators and full BLS12-381
canonical, on-curve, and prime-order subgroup validation. The training trace does
not yet contain these lookup commitments and openings, and the legacy v1 opening
folding protocol checked here still lacks evaluation binding against a malicious
prover because cross terms are supplied after `u_in` is known (replaced by
Bulletproofs/Hyrax IPA in `VLUNIT v1.0`).
