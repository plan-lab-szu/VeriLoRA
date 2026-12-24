#!/usr/bin/env python3
"""End-to-end 1-bit flip and structural tamper suite for VLUNIT v1.0 unit proofs (T1.6).

Runs strictly against the pure-CPU standalone verifier (`verilora-verify-unit`)
with `CUDA_VISIBLE_DEVICES=""` and verifies:
  1. Honest control passes (`UNIT_PROOF_ACCEPT`, exit 0, exact single raw LF-terminated Section 8.4 line).
  2. Random 1-bit flips across EVERY section and ALL 17 boundary declarations of `VLUSTM\x01\x00` reject (exit 2).
  3. Random 1-bit flips across EVERY section of `VLUPRF\x01\x00` (header, frame
     headers, early/mid/tail payload regions of ALL 9 S1 record types, and
     `VLUEOF` footer magic + digest) reject (exit 2).
  4. Structural mutations (missing record, duplicate record, swapped adjacent
     records raw & renumbered, reserved record types 0x02/0x04/0x0B, truncation,
     trailing bytes) all reject (exit 2).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time


ACCEPT_RE = re.compile(
    r"^UNIT_PROOF_ACCEPT verify_s=\d+\.\d{6} records=(\d+) transcript_digest=0x([0-9a-f]{64})$"
)

REJECT_RE = re.compile(r"^UNIT_PROOF_REJECT (ERR_[A-Z0-9_]+) (.+)$")

SECTION_8_4_ERROR_CODES = frozenset({
    "ERR_IO",
    "ERR_MAGIC_OR_VERSION",
    "ERR_BOUNDS",
    "ERR_UNSUPPORTED_FLAGS",
    "ERR_UNSUPPORTED_SCOPE",
    "ERR_UNSUPPORTED_GENERATOR_SUITE",
    "ERR_STATEMENT_SCHEMA",
    "ERR_STATEMENT_HASH_MISMATCH",
    "ERR_NONCANONICAL_FR",
    "ERR_NONCANONICAL_FP",
    "ERR_POINT_NOT_ON_CURVE",
    "ERR_POINT_NOT_IN_SUBGROUP",
    "ERR_GENERATOR_DERIVATION",
    "ERR_DEGENERATE_CHALLENGE",
    "ERR_RECORD_FRAMING",
    "ERR_UNEXPECTED_RECORD",
    "ERR_TRAILING_BYTES",
    "ERR_UNKNOWN_TENSOR_ID",
    "ERR_VIEW_MISMATCH",
    "ERR_SUMCHECK_ROUND",
    "ERR_SUMCHECK_TERMINAL",
    "ERR_LOOKUP_RANGE_MISMATCH",
    "ERR_LOOKUP_ZERO_DENOM",
    "ERR_LOOKUP_TABLE_EVAL",
    "ERR_AFFINE_MISMATCH",
    "ERR_PERM_MISMATCH",
    "ERR_OPENING_REJECTED",
    "ERR_TRANSCRIPT_DIGEST",
})


def parse_and_validate_reject(label: str, rc: int, raw_out: bytes, err: str, expect_codes=()) -> str:
    if rc != 2:
        raise RuntimeError(
            f"FAIL [{label}]: expected exit code 2, got rc={rc} stdout={raw_out!r} stderr={err!r}"
        )
    if not raw_out.endswith(b"\n") or b"\n" in raw_out[:-1] or b"\r" in raw_out[:-1]:
        raise RuntimeError(
            f"FAIL [{label}]: reject stdout must be a single raw LF-terminated line, got {raw_out!r}"
        )
    try:
        out_m = raw_out[:-1].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"FAIL [{label}]: non-UTF-8 reject stdout: {exc}") from exc
    m = REJECT_RE.match(out_m)
    if not m:
        raise RuntimeError(
            f"FAIL [{label}]: reject line violates Section 8.4 'UNIT_PROOF_REJECT <code> <detail>': {out_m!r}"
        )
    code, detail = m.group(1), m.group(2)
    if code not in SECTION_8_4_ERROR_CODES:
        raise RuntimeError(
            f"FAIL [{label}]: unknown Section 8.4 reason code {code!r} in {out_m!r}"
        )
    if not detail.strip():
        raise RuntimeError(
            f"FAIL [{label}]: empty detail in Section 8.4 reject line: {out_m!r}"
        )
    if expect_codes and code not in expect_codes:
        raise RuntimeError(
            f"FAIL [{label}]: expected code in {expect_codes}, got {code!r} ({out_m!r})"
        )
    return out_m

S1_RECORD_TYPES = {
    0x01: "REC_COMMIT_TENSOR",
    0x03: "REC_AFFINE_EQUAL",
    0x05: "REC_ROPE_PAIR_PERM",
    0x06: "REC_HADAMARD",
    0x07: "REC_MATMUL",
    0x08: "REC_LOOKUP_RANGE",
    0x09: "REC_LOOKUP_MAPPING",
    0x0A: "REC_RESCALE",
    0x0C: "REC_MASK_ZERO",
}


def run_verifier(verifier: str, stmt_path: str, proof_path: str, extra_args=None, timeout_s: float = 600.0):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [verifier, stmt_path, proof_path]
    if extra_args:
        cmd.extend(extra_args)
    # Capture raw bytes (text=False) so CR/CRLF cannot be silently normalized.
    proc = subprocess.run(cmd, env=env, capture_output=True, timeout=timeout_s)
    return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", errors="replace").strip()


def parse_vlustm_sections(stmt: bytes):
    if len(stmt) < 120 or stmt[:8] != b"VLUSTM\x01\x00":
        raise RuntimeError("invalid honest VLUSTM file")
    rev_len = struct.unpack_from("<I", stmt, 108)[0]
    ext_off = 112 + rev_len
    ext_len = struct.unpack_from("<I", stmt, ext_off)[0]
    bc_off = ext_off + 4 + ext_len
    b_count = struct.unpack_from("<I", stmt, bc_off)[0]
    if b_count != 17:
        raise RuntimeError(f"expected 17 boundaries, got {b_count}")

    boundaries = []
    cur = bc_off + 4
    for idx in range(b_count):
        tid, role, layer, layout = struct.unpack_from("<IHHB", stmt, cur)
        log_r, log_c, phys_r, phys_c = struct.unpack_from("<IIII", stmt, cur + 12)
        decl_size = 28 + 96 * phys_r
        boundaries.append((idx, tid, layout, cur, cur + 28, cur + decl_size))
        cur += decl_size
    if cur != len(stmt):
        raise RuntimeError(f"VLUSTM boundary walk ended at {cur} != {len(stmt)}")
    return rev_len, ext_off, bc_off, boundaries


def parse_vluprf_frames(proof: bytes):
    if len(proof) < 96 or proof[:8] != b"VLUPRF\x01\x00":
        raise RuntimeError("invalid honest VLUPRF file")
    rec_count = struct.unpack_from("<I", proof, 44)[0]
    body_len = struct.unpack_from("<Q", proof, 48)[0]
    if 56 + body_len + 40 != len(proof):
        raise RuntimeError("VLUPRF body_byte_length mismatch")
    footer_off = 56 + body_len
    if proof[footer_off:footer_off + 8] != b"VLUEOF\x01\x00":
        raise RuntimeError("missing VLUEOF footer magic")

    frames = []
    cur = 56
    for idx in range(rec_count):
        rtype, rflags, seq_idx, plen = struct.unpack_from("<HHII", proof, cur)
        if seq_idx != idx or rflags != 0:
            raise RuntimeError(f"unexpected honest frame header at idx={idx}")
        frames.append((idx, rtype, cur, cur + 12, cur + 12 + plen))
        cur += 12 + plen
    if cur != footer_off:
        raise RuntimeError(f"frame walk ended at {cur} != {footer_off}")
    return rec_count, body_len, footer_off, frames


def flip_bit(data: bytes, byte_off: int, bit_idx: int) -> bytes:
    arr = bytearray(data)
    arr[byte_off] ^= (1 << bit_idx)
    return bytes(arr)


def main():
    ap = argparse.ArgumentParser(description="T1.6 end-to-end 1-bit flip & structural tamper suite")
    ap.add_argument("--verifier", default="./build/verilora-verify-unit")
    ap.add_argument("--statement", required=True)
    ap.add_argument("--proof", required=True)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.jobs < 1:
        raise RuntimeError("--jobs must be >= 1")

    rng = random.Random(args.seed)
    t_start = time.monotonic()

    with open(args.statement, "rb") as f:
        honest_stmt = f.read()
    with open(args.proof, "rb") as f:
        honest_proof = f.read()

    # 1. Honest control (must ACCEPT with exact single raw LF-terminated Section 8.4 line)
    rc, raw_out, err = run_verifier(args.verifier, args.statement, args.proof)
    if rc != 0 or not raw_out.endswith(b"\n") or b"\n" in raw_out[:-1] or b"\r" in raw_out[:-1]:
        print(
            f"TAMPER_SUITE_FAIL honest control failed rc={rc} stdout={raw_out!r} stderr={err!r}",
            file=sys.stderr,
        )
        return 1
    out = raw_out[:-1].decode("utf-8")
    if not ACCEPT_RE.match(out):
        print(
            f"TAMPER_SUITE_FAIL honest stdout format mismatch: {out!r}",
            file=sys.stderr,
        )
        return 1
    honest_line = out

    rev_len, ext_off, bc_off, boundaries = parse_vlustm_sections(honest_stmt)
    rec_count, body_len, footer_off, frames = parse_vluprf_frames(honest_proof)

    by_type = {}
    for fr in frames:
        by_type.setdefault(fr[1], []).append(fr)
    missing_types = sorted(set(S1_RECORD_TYPES.keys()) - set(by_type.keys()))
    if missing_types:
        print(f"TAMPER_SUITE_FAIL missing expected S1 record types: {missing_types}", file=sys.stderr)
        return 1

    work = []

    def add_case(label: str, stmt_mut, proof_mut, expect_codes=()):
        if isinstance(expect_codes, str):
            codes = (expect_codes,) if expect_codes else ()
        else:
            codes = tuple(expect_codes)
        work.append((len(work), label, stmt_mut, proof_mut, codes))

    # 2. VLUSTM section-by-section random 1-bit flips
    vlustm_fields = [
        ("vlustm.magic", 0, 8),
        ("vlustm.flags", 8, 4),
        ("vlustm.scope_kind", 12, 2),
        ("vlustm.generator_suite_id", 14, 2),
        ("vlustm.scope_flags", 16, 4),
        ("vlustm.num_layers", 20, 4),
        ("vlustm.layer_start", 24, 4),
        ("vlustm.batch_size", 28, 4),
        ("vlustm.seq_len", 32, 4),
        ("vlustm.hidden_dim", 36, 4),
        ("vlustm.ffn_dim", 40, 4),
        ("vlustm.num_heads", 44, 4),
        ("vlustm.head_dim", 48, 4),
        ("vlustm.lora_rank", 52, 4),
        ("vlustm.vocab_size", 56, 4),
        ("vlustm.numeric_spec_version", 60, 4),
        ("vlustm.fixed_point_q", 64, 4),
        ("vlustm.rms_eps_den_raw", 68, 8),
        ("vlustm.model_digest", 76, 32),
        ("vlustm.model_revision_len", 108, 4),
        ("vlustm.external_ext_len", ext_off, 4),
        ("vlustm.boundary_count", bc_off, 4),
    ]
    if rev_len > 0:
        vlustm_fields.append(("vlustm.model_revision", 112, rev_len))

    for name, off, length in vlustm_fields:
        pos = off + rng.randrange(length)
        bit = rng.randrange(8)
        add_case(f"{name}@{pos}:b{bit}", flip_bit(honest_stmt, pos, bit), None)

    # All 17 boundary TensorDecls (both 28-byte metadata and committed G1 points)
    for bidx, tid, _, b_start, b_pts, b_end in boundaries:
        pos_meta = b_start + rng.randrange(28)
        add_case(
            f"vlustm.boundary[{tid}].meta@{pos_meta}",
            flip_bit(honest_stmt, pos_meta, rng.randrange(8)),
            None,
        )
        pos_g1 = b_pts + rng.randrange(b_end - b_pts)
        add_case(
            f"vlustm.boundary[{tid}].g1@{pos_g1}",
            flip_bit(honest_stmt, pos_g1, rng.randrange(8)),
            None,
        )

    add_case("vlustm.truncated", honest_stmt[:-1], None, "ERR_RECORD_FRAMING")
    add_case("vlustm.trailing_byte", honest_stmt + b"\x00", None, "ERR_TRAILING_BYTES")

    # 3. VLUPRF header random 1-bit flips
    vluprf_hdr_fields = [
        ("vluprf.magic", 0, 8, ("ERR_MAGIC_OR_VERSION",)),
        ("vluprf.flags", 8, 4, ("ERR_UNSUPPORTED_FLAGS",)),
        ("vluprf.statement_sha256", 12, 32, ("ERR_STATEMENT_HASH_MISMATCH",)),
        ("vluprf.record_count", 44, 4, ("ERR_UNEXPECTED_RECORD", "ERR_BOUNDS")),
        ("vluprf.body_byte_length", 48, 8, ("ERR_RECORD_FRAMING", "ERR_TRAILING_BYTES")),
    ]
    for name, off, length, code in vluprf_hdr_fields:
        pos = off + rng.randrange(length)
        bit = rng.randrange(8)
        add_case(f"{name}@{pos}:b{bit}", None, flip_bit(honest_proof, pos, bit), code)

    # 4. Frame header & early/mid/tail payload 1-bit flips across ALL 9 S1 record types
    for rtype, rname in sorted(S1_RECORD_TYPES.items()):
        flist = by_type[rtype]
        picks = [flist[0]] if len(flist) == 1 else [flist[0], flist[-1]]
        for seq, _, f_hdr, f_pay, f_end in picks:
            plen = f_end - f_pay
            if seq == flist[0][0]:
                add_case(
                    f"{rname}[seq={seq}].hdr.type",
                    None,
                    flip_bit(honest_proof, f_hdr + 0, 0),
                )
                add_case(
                    f"{rname}[seq={seq}].hdr.flags",
                    None,
                    flip_bit(honest_proof, f_hdr + 2, 0),
                    "ERR_UNSUPPORTED_FLAGS",
                )
                add_case(
                    f"{rname}[seq={seq}].hdr.seq",
                    None,
                    flip_bit(honest_proof, f_hdr + 4, 0),
                    "ERR_RECORD_FRAMING",
                )
                add_case(
                    f"{rname}[seq={seq}].hdr.plen",
                    None,
                    flip_bit(honest_proof, f_hdr + 8, 0),
                )
            thirds = [
                (0, max(1, plen // 3)),
                (plen // 3, max(plen // 3 + 1, (2 * plen) // 3)),
                ((2 * plen) // 3, plen),
            ]
            for part_idx, (lo, hi) in enumerate(thirds):
                pos = f_pay + rng.randrange(lo, hi)
                bit = rng.randrange(8)
                add_case(
                    f"{rname}[seq={seq}].payload_p{part_idx}@{pos - f_pay}:b{bit}",
                    None,
                    flip_bit(honest_proof, pos, bit),
                )

    # 5. Explicitly mutate frame record_type to unused/reserved types 0x02, 0x04, 0x0B
    first_rel_hdr = by_type[0x06][0][2]
    for bad_rt in (0x02, 0x04, 0x0B):
        mut = bytearray(honest_proof)
        struct.pack_into("<H", mut, first_rel_hdr, bad_rt)
        add_case(f"vluprf.frame_type_0x{bad_rt:02x}", None, bytes(mut), "ERR_UNEXPECTED_RECORD")

    # 6. Structural mutations (missing, duplicate, reordered raw & renumbered, truncated, trailing)
    last_f_hdr = frames[-1][2]
    new_body_missing = honest_proof[56:last_f_hdr]
    mut_missing = bytearray(honest_proof[:56])
    struct.pack_into("<I", mut_missing, 44, rec_count - 1)
    struct.pack_into("<Q", mut_missing, 48, len(new_body_missing))
    add_case(
        "vluprf.missing_record",
        None,
        bytes(mut_missing) + new_body_missing + honest_proof[footer_off:],
        "ERR_UNEXPECTED_RECORD",
    )

    f0_bytes = honest_proof[frames[0][2]:frames[0][4]]
    new_body_dup = f0_bytes + honest_proof[56:footer_off]
    mut_dup = bytearray(honest_proof[:56])
    struct.pack_into("<I", mut_dup, 44, rec_count + 1)
    struct.pack_into("<Q", mut_dup, 48, len(new_body_dup))
    add_case(
        "vluprf.duplicate_record",
        None,
        bytes(mut_dup) + new_body_dup + honest_proof[footer_off:],
        "ERR_UNEXPECTED_RECORD",
    )

    f0 = honest_proof[frames[0][2]:frames[0][4]]
    f1 = honest_proof[frames[1][2]:frames[1][4]]
    rest = honest_proof[frames[1][4]:footer_off]
    add_case(
        "vluprf.reordered_raw",
        None,
        honest_proof[:56] + f1 + f0 + rest + honest_proof[footer_off:],
        "ERR_RECORD_FRAMING",
    )
    f1_renum = bytearray(f1)
    f0_renum = bytearray(f0)
    struct.pack_into("<I", f1_renum, 4, 0)
    struct.pack_into("<I", f0_renum, 4, 1)
    add_case(
        "vluprf.reordered_renumbered_seq",
        None,
        honest_proof[:56] + bytes(f1_renum) + bytes(f0_renum) + rest + honest_proof[footer_off:],
        "ERR_UNEXPECTED_RECORD",
    )

    add_case("vluprf.truncated", None, honest_proof[:-1], "ERR_RECORD_FRAMING")
    add_case("vluprf.trailing_byte", None, honest_proof + b"\x00", "ERR_TRAILING_BYTES")

    # 7. Footer random 1-bit flips (eof_magic & transcript_digest)
    pos_eof = footer_off + rng.randrange(8)
    add_case(
        f"vluprf.footer_magic@{pos_eof}",
        None,
        flip_bit(honest_proof, pos_eof, rng.randrange(8)),
        "ERR_MAGIC_OR_VERSION",
    )
    pos_dig = footer_off + 8 + rng.randrange(32)
    add_case(
        f"vluprf.footer_digest@{pos_dig}",
        None,
        flip_bit(honest_proof, pos_dig, rng.randrange(8)),
        "ERR_TRANSCRIPT_DIGEST",
    )

    with tempfile.TemporaryDirectory(prefix="verilora-t16-tamper-") as tmpdir:
        def run_case(item):
            idx, label, stmt_mut, proof_mut, expect_codes = item
            sp = args.statement
            pp = args.proof
            created = []
            try:
                if stmt_mut is not None:
                    sp = os.path.join(tmpdir, f"s_{idx}.vlustm")
                    with open(sp, "wb") as f:
                        f.write(stmt_mut)
                    created.append(sp)
                if proof_mut is not None:
                    pp = os.path.join(tmpdir, f"p_{idx}.vluprf")
                    with open(pp, "wb") as f:
                        f.write(proof_mut)
                    created.append(pp)
                rc_m, raw_out_m, err_m = run_verifier(args.verifier, sp, pp)
                out_m = parse_and_validate_reject(label, rc_m, raw_out_m, err_m, expect_codes)
                return idx, label, out_m
            finally:
                for p in created:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

        results = [None] * len(work)
        if args.jobs == 1:
            for item in work:
                idx, label, out_m = run_case(item)
                results[idx] = (label, out_m)
                if args.verbose:
                    print(f"PASS [{idx + 1}/{len(work)}] {label}: {out_m}", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=args.jobs) as ex:
                futs = [ex.submit(run_case, item) for item in work]
                for fut in as_completed(futs):
                    idx, label, out_m = fut.result()
                    results[idx] = (label, out_m)
                    if args.verbose:
                        print(f"PASS [{idx + 1}/{len(work)}] {label}: {out_m}", flush=True)

    elapsed_s = time.monotonic() - t_start
    print(f"HONEST_CONTROL {honest_line}")
    if not args.verbose:
        for idx, (label, out_m) in enumerate(results):
            print(f"PASS [{idx + 1}/{len(work)}] {label}: {out_m}")
    print(
        f"UNIT_PROOF_TAMPER_ACCEPT cases={len(work)} s1_record_types={len(S1_RECORD_TYPES)}"
        f" boundaries={len(boundaries)} seed={args.seed} elapsed_s={elapsed_s:.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
