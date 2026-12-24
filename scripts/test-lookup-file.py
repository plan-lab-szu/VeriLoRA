#!/usr/bin/env python3
"""Cross-process range lookup sumcheck and opening regression."""

import os
import pathlib
import re
import shutil
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "lookup-file"
OUTPUT.mkdir(parents=True, exist_ok=True)
WRITER = ROOT / "build" / "write-lookup-fixture"
VERIFIER = ROOT / "build" / "verilora-verify-lookup"
DIGEST = re.compile(r"transcript_digest=(0x[0-9a-f]{64})")


def invoke(executable, directory, *arguments, cpu_only=False):
    env = os.environ.copy()
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run([str(executable), str(directory), *arguments], cwd=ROOT,
                          env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=120)


first_dir = OUTPUT / "first"
second_dir = OUTPUT / "second"
first_dir.mkdir(exist_ok=True)
second_dir.mkdir(exist_ok=True)
first = invoke(WRITER, first_dir)
second = invoke(WRITER, second_dir)
assert first.returncode == second.returncode == 0, (first.stdout, second.stdout)
filenames = ("rounds.proof", "query.public", "query.proof",
             "inverse-query.public", "inverse-query.proof",
             "multiplicity.public", "multiplicity.proof")
assert all((first_dir / name).read_bytes() == (second_dir / name).read_bytes()
           for name in filenames)
accepted = invoke(VERIFIER, first_dir, "0", "4", cpu_only=True)
assert accepted.returncode == 0 and "LOOKUP_FILE_ACCEPT" in accepted.stdout, \
    accepted.stdout
prover_digest = DIGEST.search(first.stdout)
verifier_digest = DIGEST.search(accepted.stdout)
assert prover_digest and verifier_digest
assert prover_digest.group(1) == verifier_digest.group(1)
print("LOOKUP_FILE_ACCEPT", verifier_digest.group(1))
print("LOOKUP_FILE_DETERMINISM_ACCEPT")

noncanonical_dir = OUTPUT / "noncanonical"
shutil.copytree(first_dir, noncanonical_dir, dirs_exist_ok=True)
rounds_path = noncanonical_dir / "rounds.proof"
invalid_rounds = bytearray(rounds_path.read_bytes())
invalid_rounds[24:56] = b"\xff" * 32
rounds_path.write_bytes(invalid_rounds)
rejected = invoke(VERIFIER, noncanonical_dir, "0", "4", cpu_only=True)
assert rejected.returncode == 2 and "non-canonical scalar field element" in rejected.stdout
print("LOOKUP_FILE_NONCANONICAL_REJECT")

for low, size in (("1", "4"), ("0", "8")):
    rejected = invoke(VERIFIER, first_dir, low, size, cpu_only=True)
    assert rejected.returncode == 2 and "LOOKUP_FILE_REJECT" in rejected.stdout
    print("LOOKUP_FILE_PUBLIC_RANGE_REJECT", low, size)

rounds_size = len((first_dir / "rounds.proof").read_bytes())
cases = (("range-low", "rounds.proof", 16),
         ("round", "rounds.proof", 24),
         ("multiplicity-claim", "rounds.proof", rounds_size - 224),
         ("final-claim", "rounds.proof", rounds_size - 192),
         ("terminal", "rounds.proof", rounds_size - 160),
         ("query-claim", "query.proof", 8),
         ("inverse-opening", "inverse-query.proof",
          len((first_dir / "inverse-query.proof").read_bytes()) - 144),
         ("multiplicity-opening", "multiplicity.proof",
          len((first_dir / "multiplicity.proof").read_bytes()) - 144),
         ("commitment", "query.public", 16))
for label, filename, offset in cases:
    tampered_dir = OUTPUT / ("tampered-" + label)
    shutil.copytree(first_dir, tampered_dir, dirs_exist_ok=True)
    target = tampered_dir / filename
    altered = bytearray(target.read_bytes())
    altered[offset] ^= 1
    target.write_bytes(altered)
    rejected = invoke(VERIFIER, tampered_dir, "0", "4", cpu_only=True)
    assert rejected.returncode == 2 and "LOOKUP_FILE_REJECT" in rejected.stdout, \
        (label, rejected.returncode, rejected.stdout)
    print("LOOKUP_FILE_TAMPER_REJECT", label)

truncated_dir = OUTPUT / "truncated"
shutil.copytree(first_dir, truncated_dir, dirs_exist_ok=True)
rounds_path = truncated_dir / "rounds.proof"
rounds_path.write_bytes(rounds_path.read_bytes()[:-1])
rejected = invoke(VERIFIER, truncated_dir, "0", "4", cpu_only=True)
assert rejected.returncode == 2 and "LOOKUP_FILE_REJECT" in rejected.stdout
print("LOOKUP_FILE_TRUNCATION_REJECT")
