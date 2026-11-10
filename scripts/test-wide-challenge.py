#!/usr/bin/env python3
"""Compare the transcript's 512-bit reduction with Python integers."""

import hashlib
import os
import pathlib
import re
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[1]
DOMAIN = "VeriLoRA-ZK-Training-FiatShamir-v1"
MODULUS = int(
    "73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001", 16
)


def sha(data):
    return hashlib.sha256(data.encode()).hexdigest()


state = sha(DOMAIN)
state = sha(state + "|absorb|domain|" + DOMAIN)
challenge_input = state + "|challenge|wide|0"
wide = b"".join(hashlib.sha256((challenge_input + "|wide|" + str(i))
                               .encode()).digest() for i in range(2))
expected = int.from_bytes(wide, "big") % MODULUS
env = os.environ.copy()
env.pop("VERILORA_FS_ROOT", None)
output = subprocess.run([str(ROOT / "build" / "test-transcript-binding")],
                        cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE,
                        text=True).stdout
match = re.search(r"FS_WIDE_CHALLENGE (0x[0-9a-f]{64})", output)
assert match, output
assert int(match.group(1), 16) == expected, (match.group(1), hex(expected))
print("FS_WIDE_CHALLENGE_ACCEPT")
