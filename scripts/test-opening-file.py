#!/usr/bin/env python3
"""Cross-process opening completeness, tamper rejection and determinism."""

import pathlib
import re
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "opening-file"
OUTPUT.mkdir(parents=True, exist_ok=True)
WRITER = ROOT / "build" / "write-opening-fixture"
VERIFIER = ROOT / "build" / "verilora-verify-opening"
DIGEST = re.compile(r"transcript_digest=(0x[0-9a-f]{64})")


def invoke(executable, public, proof):
    return subprocess.run([str(executable), str(public), str(proof)],
                          cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=120)


public_a = OUTPUT / "first.public"
proof_a = OUTPUT / "first.proof"
public_b = OUTPUT / "second.public"
proof_b = OUTPUT / "second.proof"
first = invoke(WRITER, public_a, proof_a)
second = invoke(WRITER, public_b, proof_b)
assert first.returncode == second.returncode == 0, (first.stdout, second.stdout)
assert public_a.read_bytes() == public_b.read_bytes()
assert proof_a.read_bytes() == proof_b.read_bytes()
prover_digest = DIGEST.search(first.stdout)
assert prover_digest, first.stdout

accepted = invoke(VERIFIER, public_a, proof_a)
assert accepted.returncode == 0 and "OPENING_FILE_ACCEPT" in accepted.stdout, \
    accepted.stdout
verifier_digest = DIGEST.search(accepted.stdout)
assert verifier_digest and prover_digest.group(1) == verifier_digest.group(1)
print("OPENING_FILE_ACCEPT", verifier_digest.group(1))
print("OPENING_FILE_DETERMINISM_ACCEPT")

noncanonical_claim = bytearray(proof_a.read_bytes())
noncanonical_claim[8:40] = b"\xff" * 32
noncanonical_claim_file = OUTPUT / "noncanonical-claim.proof"
noncanonical_claim_file.write_bytes(noncanonical_claim)
rejected = invoke(VERIFIER, public_a, noncanonical_claim_file)
assert rejected.returncode == 2 and "non-canonical scalar field element" in rejected.stdout
print("OPENING_FILE_NONCANONICAL_SCALAR_REJECT")

noncanonical_point = bytearray(public_a.read_bytes())
noncanonical_point[16:64] = b"\xff" * 48
noncanonical_point_file = OUTPUT / "noncanonical-point.public"
noncanonical_point_file.write_bytes(noncanonical_point)
rejected = invoke(VERIFIER, noncanonical_point_file, proof_a)
assert rejected.returncode == 2 and "non-canonical base field element" in rejected.stdout
print("OPENING_FILE_NONCANONICAL_BASE_REJECT")

original = proof_a.read_bytes()
for label, offset in (("claim", 8), ("proof-element", len(original) - 144)):
    altered = bytearray(original)
    altered[offset] ^= 1
    tampered_file = OUTPUT / (label + ".proof")
    tampered_file.write_bytes(altered)
    rejected = invoke(VERIFIER, public_a, tampered_file)
    assert rejected.returncode == 2 and "OPENING_FILE_REJECT" in rejected.stdout, \
        (label, rejected.returncode, rejected.stdout)
    print("OPENING_FILE_TAMPER_REJECT", label)

altered_public = bytearray(public_a.read_bytes())
altered_public[16] ^= 1
tampered_public = OUTPUT / "commitment.public"
tampered_public.write_bytes(altered_public)
rejected = invoke(VERIFIER, tampered_public, proof_a)
assert rejected.returncode == 2 and "OPENING_FILE_REJECT" in rejected.stdout, \
    (rejected.returncode, rejected.stdout)
print("OPENING_FILE_TAMPER_REJECT commitment")

truncated = OUTPUT / "truncated.proof"
truncated.write_bytes(original[:-1])
rejected = invoke(VERIFIER, public_a, truncated)
assert rejected.returncode == 2 and "OPENING_FILE_REJECT" in rejected.stdout
print("OPENING_FILE_TRUNCATION_REJECT")
