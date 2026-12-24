#!/usr/bin/env python3
"""Check the bundled SHA-256 against standard vectors and hashlib."""

import hashlib
import pathlib
import random
import subprocess


ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = ROOT / "build" / "sha256-selftest"
EXE.parent.mkdir(exist_ok=True)
subprocess.run(
    ["g++", "-std=c++14", "-O2", "-Isrc", "scripts/sha256-selftest.cpp",
     "-o", str(EXE)], cwd=ROOT, check=True,
)


def check(data, expected):
    actual = subprocess.run([str(EXE)], input=data, stdout=subprocess.PIPE,
                            cwd=ROOT, check=True).stdout.decode().strip()
    assert actual == expected, (len(data), actual, expected)


# FIPS 180-4 examples, including the long multi-block message.
check(b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
check(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
      "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
check(b"a" * 1000000,
      "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0")

rng = random.Random(2026)
for size in (0, 1, 55, 56, 63, 64, 65, 119, 120, 127, 128, 1024):
    data = bytes(rng.randrange(256) for _ in range(size))
    check(data, hashlib.sha256(data).hexdigest())
print("SHA256_SELFTEST_ACCEPT")
