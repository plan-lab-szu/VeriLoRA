# Integrating relation proofs into one training-step proof

The standalone opening, linear equality, Hadamard and range lookup programs exercise
cross-process verification of individual relations. The training executable
does not yet write their files. It can write a diagnostic transcript trace
that a separate process replays, checks its twelve original commitment
openings, and checks the SGD update equality, learning-rate multiplication
and rescaling equality with twelve additional openings. Remainder range and
other training relations remain unchecked; see
[TRANSCRIPT_TRACE_FORMAT.md](TRANSCRIPT_TRACE_FORMAT.md).
Its sixteen curve commitments cover the old and new LoRA parameters,
gradients, raw learning-rate products, update steps, remainders and four selected
intermediates. The other relation operands currently enter the transcript as
in-process SHA-256 tensor digests. A verifier cannot use those digests to
check the claimed multilinear evaluations without receiving a commitment
opening or the tensor itself. The latter would violate the verifier's
public-data-only rule.
Lookup terminal scalars now enter the trace and satisfy an in-process
scalar-only terminal check. Their query and multiplicity values still lack
independently checkable openings.
The standalone range lookup uses a versioned proof file and places the
inverse-query commitment before the aggregation challenge. It has not yet
been connected to the training proof stream.

## Required training proof structure

1. Define the public statement: model and numeric configuration, base-weight
   commitments, batch commitment, old `A/B` commitments, learning rate and new
   `A/B` commitments. Give each commitment a stable identifier.
2. Register a commitment to every tensor used as a relation operand before
   the first challenge for that relation. Records refer to identifiers rather
   than prover-side tensor pointers. Reuse one identifier when the same tensor
   is consumed by later relations.
3. Emit typed proof records in protocol order. A relation record contains its
   kind, dimensions, operand commitment identifiers, round messages, claimed
   evaluations and the openings needed to check those claims. The existing
   twelve opening records become part of this stream.
4. The independent verifier reads the public statement and proof stream,
   absorbs each message before deriving the next challenge, validates record
   counts and field/curve encodings, and checks every relation using only
   commitments and proof elements. It rejects missing, repeated, reordered
   and trailing records.
5. Measure verification from opening the files to the verdict. Run the prover
   and verifier in separate processes and on different machines, then flip a
   bit in every section type and require rejection.

The existing relation programs can be reused as protocol-level tests when
their record types are connected to the training proof stream. They do not
yet satisfy the whole-step verifier acceptance gate.

## Security prerequisites

Suite-1 (`sha256-tai-cofactor-v1`) independent safe generators and full
BLS12-381 canonical, canonical-infinity, on-curve, and prime-order subgroup
checks are now enforced across all G1 file readers, mode-scoped semantic trace
verification (`verilora-replay-transcript --check-openings` validates the 12
base openings and commitments while leaving update-opening payloads opaque;
`--check-update` additionally validates the 12 update openings and SGD update
relations; plain replay recomputes Fiat–Shamir responses over opaque event
bytes without decoding points), and pure-CPU
standalone verifiers (`verilora-verify-opening`, `verilora-verify-linear`,
`verilora-verify-hadamard`, `verilora-verify-lookup`, and
`verilora-replay-transcript`). However, the legacy v1 opening folding protocol
used by those standalone tools still **lacks evaluation binding** (cross terms
are provided after `u_in` is known), and commitments/sumchecks have no
zero-knowledge blinding or masking. Provably evaluation-binding openings use the
frozen `VLUNIT v1.0` Bulletproofs/Hyrax IPA module (`src/unit-ipa.*`).
