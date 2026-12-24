#!/usr/bin/env python3
"""GPU regression checks for Fiat-Shamir ordering and determinism."""

import os
import pathlib
import re
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = ROOT / "build" / "verilora-zk-training"
DIGEST = re.compile(r"\btranscript_digest=(0x[0-9a-f]{64})\b")


def run(extra=None):
    env = os.environ.copy()
    env.pop("VERILORA_FS_ROOT", None)
    env.pop("VERILORA_FS_MESSAGE_TAMPER", None)
    env.pop("VERILORA_PREDICTED_CHALLENGE_TAMPER", None)
    env.update(extra or {})
    result = subprocess.run([str(EXE), "1", "64"], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=3600)
    digest = DIGEST.search(result.stdout)
    return result.returncode, result.stdout, digest.group(1) if digest else None


first_code, first_output, first_digest = run()
assert first_code == 0 and "VERILORA_ZK_TRAINING_ACCEPT" in first_output
assert first_digest, first_output
second_code, second_output, second_digest = run()
assert second_code == 0 and "VERILORA_ZK_TRAINING_ACCEPT" in second_output
assert first_digest == second_digest, (first_digest, second_digest)
print("FS_DETERMINISM_ACCEPT", first_digest)

attack_code, attack_output, _ = run(
    {"VERILORA_PREDICTED_CHALLENGE_TAMPER": "1"})
assert attack_code == 2 and "VERILORA_ZK_TRAINING_REJECT" in attack_output, \
    attack_output
print("FS_PREDICTED_CHALLENGE_REJECT")

binding = subprocess.run([str(ROOT / "build" / "test-transcript-binding")],
                         cwd=ROOT, check=True, stdout=subprocess.PIPE,
                         text=True)
assert "FS_MESSAGE_BINDING_ACCEPT" in binding.stdout
print(binding.stdout.strip())
