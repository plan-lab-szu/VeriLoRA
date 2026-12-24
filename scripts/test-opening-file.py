#!/usr/bin/env python3
"""Cross-process opening completeness, tamper rejection and determinism."""

import os
import pathlib
import re
import struct
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "opening-file"
OUTPUT.mkdir(parents=True, exist_ok=True)
WRITER = ROOT / "build" / "write-opening-fixture"
VERIFIER = ROOT / "build" / "verilora-verify-opening"
DIGEST = re.compile(r"transcript_digest=(0x[0-9a-f]{64})")


def invoke(executable, public, proof, cpu_only=False):
    env = os.environ.copy()
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run([str(executable), str(public), str(proof)],
                          cwd=ROOT, env=env, stdout=subprocess.PIPE,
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

accepted = invoke(VERIFIER, public_a, proof_a, cpu_only=True)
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
rejected = invoke(VERIFIER, public_a, noncanonical_claim_file, cpu_only=True)
assert rejected.returncode == 2 and "non-canonical scalar field element" in rejected.stdout
print("OPENING_FILE_NONCANONICAL_SCALAR_REJECT")

noncanonical_point = bytearray(public_a.read_bytes())
noncanonical_point[16:64] = b"\xff" * 48
noncanonical_point_file = OUTPUT / "noncanonical-point.public"
noncanonical_point_file.write_bytes(noncanonical_point)
rejected = invoke(VERIFIER, noncanonical_point_file, proof_a, cpu_only=True)
assert rejected.returncode == 2 and "non-canonical base field element" in rejected.stdout
print("OPENING_FILE_NONCANONICAL_BASE_REJECT")

# Malformed Z=0 Jacobian infinity tuples (7, 9, 0) and (0, 0, 0) must be rejected.
for inf_label, x0, y0 in (("malformed-7-9-0", 7, 9), ("zero-0-0-0", 0, 0)):
    bad_inf = bytearray(public_a.read_bytes())
    bad_inf[16:160] = b"\x00" * 144
    struct.pack_into("<I", bad_inf, 16, x0)
    struct.pack_into("<I", bad_inf, 64, y0)
    bad_inf_file = OUTPUT / (inf_label + ".public")
    bad_inf_file.write_bytes(bad_inf)
    rejected = invoke(VERIFIER, bad_inf_file, proof_a, cpu_only=True)
    assert rejected.returncode == 2 and "OPENING_FILE_REJECT" in rejected.stdout, \
        (inf_label, rejected.returncode, rejected.stdout)
print("OPENING_FILE_MALFORMED_INFINITY_REJECT")

# On-curve order-3 non-subgroup point (0, 2, 1) in Montgomery form must be rejected.
FP_P = 0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab
FP_R = (1 << 384) % FP_P
MONT_2 = (2 * FP_R) % FP_P
order3_pub = bytearray(public_a.read_bytes())
order3_pub[16:64] = (0).to_bytes(48, "little")
order3_pub[64:112] = MONT_2.to_bytes(48, "little")
order3_pub[112:160] = FP_R.to_bytes(48, "little")
order3_pub_file = OUTPUT / "order3-point.public"
order3_pub_file.write_bytes(order3_pub)
rejected = invoke(VERIFIER, order3_pub_file, proof_a, cpu_only=True)
assert rejected.returncode == 2 and "ERR_POINT_NOT_IN_SUBGROUP" in rejected.stdout, \
    (rejected.returncode, rejected.stdout)
print("OPENING_FILE_ORDER3_SUBGROUP_REJECT")

original = proof_a.read_bytes()
for label, offset in (("claim", 8), ("proof-element", len(original) - 144)):
    altered = bytearray(original)
    altered[offset] ^= 1
    tampered_file = OUTPUT / (label + ".proof")
    tampered_file.write_bytes(altered)
    rejected = invoke(VERIFIER, public_a, tampered_file, cpu_only=True)
    assert rejected.returncode == 2 and "OPENING_FILE_REJECT" in rejected.stdout, \
        (label, rejected.returncode, rejected.stdout)
    print("OPENING_FILE_TAMPER_REJECT", label)

altered_public = bytearray(public_a.read_bytes())
altered_public[16] ^= 1
tampered_public = OUTPUT / "commitment.public"
tampered_public.write_bytes(altered_public)
rejected = invoke(VERIFIER, tampered_public, proof_a, cpu_only=True)
assert rejected.returncode == 2 and "OPENING_FILE_REJECT" in rejected.stdout, \
    (rejected.returncode, rejected.stdout)
print("OPENING_FILE_TAMPER_REJECT commitment")

truncated = OUTPUT / "truncated.proof"
truncated.write_bytes(original[:-1])
rejected = invoke(VERIFIER, public_a, truncated, cpu_only=True)
assert rejected.returncode == 2 and "OPENING_FILE_REJECT" in rejected.stdout
print("OPENING_FILE_TRUNCATION_REJECT")
