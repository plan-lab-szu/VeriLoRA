#!/usr/bin/env python3
"""Cross-process committed linear equality regression."""

import os
import pathlib
import re
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "linear-file"
OUTPUT.mkdir(parents=True, exist_ok=True)
WRITER = ROOT / "build" / "write-linear-fixture"
VERIFIER = ROOT / "build" / "verilora-verify-linear"
DIGEST = re.compile(r"transcript_digest=(0x[0-9a-f]{64})")


def paths(label):
    return [OUTPUT / (label + suffix) for suffix in
            ("-left.public", "-left.proof", "-right.public", "-right.proof")]


def invoke(executable, files, *extra, cpu_only=False):
    env = os.environ.copy()
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run([str(executable), *(str(path) for path in files),
                           *extra], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=120)


first_files = paths("first")
second_files = paths("second")
first = invoke(WRITER, first_files)
second = invoke(WRITER, second_files)
assert first.returncode == second.returncode == 0, (first.stdout, second.stdout)
assert all(a.read_bytes() == b.read_bytes()
           for a, b in zip(first_files, second_files))
accepted = invoke(VERIFIER, first_files, cpu_only=True)
assert accepted.returncode == 0 and "LINEAR_FILE_ACCEPT" in accepted.stdout, \
    accepted.stdout
prover_digest = DIGEST.search(first.stdout)
verifier_digest = DIGEST.search(accepted.stdout)
assert prover_digest and verifier_digest
assert prover_digest.group(1) == verifier_digest.group(1)
print("LINEAR_FILE_ACCEPT", verifier_digest.group(1))
print("LINEAR_FILE_DETERMINISM_ACCEPT")

unequal_files = paths("unequal")
unequal = invoke(WRITER, unequal_files, "--unequal")
assert unequal.returncode == 0, unequal.stdout
rejected = invoke(VERIFIER, unequal_files, cpu_only=True)
assert rejected.returncode == 2 and "LINEAR_FILE_REJECT" in rejected.stdout, \
    rejected.stdout
print("LINEAR_FILE_UNEQUAL_REJECT")

for label, file_index, offset in (("claim", 3, 8),
                                  ("commitment", 2, 16),
                                  ("proof-element", 3,
                                   len(first_files[3].read_bytes()) - 144)):
    altered = bytearray(first_files[file_index].read_bytes())
    altered[offset] ^= 1
    tampered_file = OUTPUT / (label + first_files[file_index].suffix)
    tampered_file.write_bytes(altered)
    tampered_paths = list(first_files)
    tampered_paths[file_index] = tampered_file
    rejected = invoke(VERIFIER, tampered_paths, cpu_only=True)
    assert rejected.returncode == 2 and "LINEAR_FILE_REJECT" in rejected.stdout, \
        (label, rejected.returncode, rejected.stdout)
    print("LINEAR_FILE_TAMPER_REJECT", label)
