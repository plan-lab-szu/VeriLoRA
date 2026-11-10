#!/usr/bin/env python3
"""Versioned transcript trace replay, tamper rejection and determinism."""

import pathlib
import re
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "transcript-trace"
OUTPUT.mkdir(parents=True, exist_ok=True)
WRITER = ROOT / "build" / "write-transcript-trace"
REPLAYER = ROOT / "build" / "verilora-replay-transcript"
DIGEST = re.compile(r"transcript_digest=(0x[0-9a-f]{64})")


def invoke(executable, path):
    return subprocess.run([str(executable), str(path)], cwd=ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=120)


first_path = OUTPUT / "first.trace"
second_path = OUTPUT / "second.trace"
first = invoke(WRITER, first_path)
second = invoke(WRITER, second_path)
assert first.returncode == second.returncode == 0, (first.stdout, second.stdout)
original = first_path.read_bytes()
assert original == second_path.read_bytes()
replayed = invoke(REPLAYER, first_path)
assert replayed.returncode == 0 and "TRANSCRIPT_TRACE_ACCEPT" in replayed.stdout, \
    replayed.stdout
prover_digest = DIGEST.search(first.stdout)
replayer_digest = DIGEST.search(replayed.stdout)
assert prover_digest and replayer_digest
assert prover_digest.group(1) == replayer_digest.group(1)
print("TRANSCRIPT_TRACE_ACCEPT", replayer_digest.group(1))
print("TRANSCRIPT_TRACE_DETERMINISM_ACCEPT")

for label, offset in (("message", original.index(b"fixed")),
                      ("footer", len(original) - 64)):
    altered = bytearray(original)
    altered[offset] ^= 1
    path = OUTPUT / (label + ".trace")
    path.write_bytes(altered)
    rejected = invoke(REPLAYER, path)
    assert rejected.returncode == 2 and "TRANSCRIPT_TRACE_REJECT" in rejected.stdout, \
        (label, rejected.returncode, rejected.stdout)
    print("TRANSCRIPT_TRACE_TAMPER_REJECT", label)

truncated = OUTPUT / "truncated.trace"
truncated.write_bytes(original[:-1])
rejected = invoke(REPLAYER, truncated)
assert rejected.returncode == 2 and "TRANSCRIPT_TRACE_REJECT" in rejected.stdout
print("TRANSCRIPT_TRACE_TRUNCATION_REJECT")
