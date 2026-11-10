#!/usr/bin/env python3
"""A rewritten trace still replays, but its invalid opening is rejected."""

import hashlib
import pathlib
import struct
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
REPLAYER = ROOT / "build" / "verilora-replay-transcript"


def invoke(path, check_openings):
    command = [str(REPLAYER), str(path)]
    if check_openings:
        command.append("--check-openings")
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
    raise SystemExit("usage: test-training-opening-trace.py TRACE")
source = pathlib.Path(sys.argv[1])
control = invoke(source, True)
assert control.returncode == 0 and "TRANSCRIPT_OPENINGS_ACCEPT openings=12" \
    in control.stdout, control.stdout
print("TRAINING_OPENINGS_ACCEPT")

data = bytearray(source.read_bytes())
last_element = None
for tag, start, end in records(data):
    if tag == b"opening.proof-element":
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
tampered = source.with_name("training-opening-tampered.trace")
tampered.write_bytes(data)
try:
    replayed = invoke(tampered, False)
    assert replayed.returncode == 0 and "TRANSCRIPT_TRACE_ACCEPT" \
        in replayed.stdout, replayed.stdout
    rejected = invoke(tampered, True)
    assert rejected.returncode == 2 and "TRANSCRIPT_TRACE_REJECT" \
        in rejected.stdout, (rejected.returncode, rejected.stdout)
    print("TRAINING_OPENING_TAMPER_REJECT")
finally:
    tampered.unlink(missing_ok=True)
