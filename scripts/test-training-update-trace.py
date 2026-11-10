#!/usr/bin/env python3
"""A rewritten trace passes replay and old openings, but fails SGD update."""

import hashlib
import pathlib
import struct
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
REPLAYER = ROOT / "build" / "verilora-replay-transcript"


def invoke(path, option=None):
    command = [str(REPLAYER), str(path)]
    if option:
        command.append(option)
    return subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=120)


def records(data):
    offset = 72
    while offset < len(data):
        kind = data[offset]
        if kind == 255:
            return offset
        assert kind == 1
        tag_len, value_len = struct.unpack_from("<II", data, offset + 1)
        tag_start = offset + 9
        value_start = tag_start + tag_len
        end = value_start + value_len
        assert end <= len(data)
        yield bytes(data[tag_start:value_start]), value_start, end
        offset = end


if len(sys.argv) != 2:
    raise SystemExit("usage: test-training-update-trace.py TRACE")
source = pathlib.Path(sys.argv[1])
control = invoke(source, "--check-update")
assert control.returncode == 0 and \
    "TRANSCRIPT_UPDATE_ACCEPT openings=24 update=1" in control.stdout, \
    control.stdout
print("TRAINING_UPDATE_ACCEPT")

for role in ("B-step", "B-gradient", "B-remainder"):
    data = bytearray(source.read_bytes())
    last_element = None
    for tag, start, end in records(data):
        if tag == ("update.opening." + role + ".element").encode():
            last_element = start
    assert last_element is not None
    coordinate = last_element + 3
    data[coordinate] = ord("1") if data[coordinate] == ord("0") else ord("0")

    state = bytes(data[8:72])
    footer = None
    for tag, start, end in records(data):
        state = hashlib.sha256(state + b"|absorb|" + tag + b"|" +
                               bytes(data[start:end])).hexdigest().encode("ascii")
        footer = end
    assert footer is not None and data[footer] == 255
    data[footer + 1:footer + 65] = state
    tampered = source.with_name("training-update-tampered.trace")
    tampered.write_bytes(data)
    try:
        replayed = invoke(tampered)
        assert replayed.returncode == 0 and "TRANSCRIPT_TRACE_ACCEPT" \
            in replayed.stdout, replayed.stdout
        old_openings = invoke(tampered, "--check-openings")
        assert old_openings.returncode == 0 and \
            "TRANSCRIPT_OPENINGS_ACCEPT openings=12" \
            in old_openings.stdout, old_openings.stdout
        rejected = invoke(tampered, "--check-update")
        assert rejected.returncode == 2 and "TRANSCRIPT_TRACE_REJECT" \
            in rejected.stdout, (rejected.returncode, rejected.stdout)
        print("TRAINING_UPDATE_TAMPER_REJECT", role)
    finally:
        tampered.unlink(missing_ok=True)
