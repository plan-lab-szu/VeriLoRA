#!/usr/bin/env python3
"""Standalone pure-CPU verifier CLI & structural rejection tests (T1.5).

Validates `build/verilora-verify-unit` strictly under `CUDA_VISIBLE_DEVICES=""`
against frozen VLUNIT v1.0 Section 8.4 output format, exit codes, and error
codes (honest accept, CLI validation, missing/duplicate/reordered records,
truncation, trailing bytes, non-canonical Fr/Fp, off-curve G1, footer checks,
and `--no-batch-ipa` flag handling).
"""

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile


ACCEPT_RE = re.compile(
    r"^UNIT_PROOF_ACCEPT verify_s=\d+\.\d{6} records=(\d+) transcript_digest=0x([0-9a-f]{64})$"
)


def run_verify(verifier: str, args, timeout_s: float = 600.0):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    # Capture raw bytes (text=False) so universal-newline translation cannot hide CR/CRLF.
    proc = subprocess.run(
        [verifier] + list(args),
        env=env,
        capture_output=True,
        timeout=timeout_s,
    )
    return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", errors="replace").strip()


def parse_vluprf_frames(proof: bytes):
    assert len(proof) >= 96 and proof[:8] == b"VLUPRF\x01\x00"
    rec_count = struct.unpack_from("<I", proof, 44)[0]
    body_len = struct.unpack_from("<Q", proof, 48)[0]
    footer_off = 56 + body_len
    assert footer_off + 40 == len(proof)
    assert proof[footer_off:footer_off + 8] == b"VLUEOF\x01\x00"
    frames = []
    cur = 56
    for idx in range(rec_count):
        rtype, rflags, seq_idx, plen = struct.unpack_from("<HHII", proof, cur)
        assert seq_idx == idx and rflags == 0
        frames.append((idx, rtype, cur, cur + 12, cur + 12 + plen))
        cur += 12 + plen
    assert cur == footer_off
    return rec_count, body_len, footer_off, frames


def main():
    ap = argparse.ArgumentParser(description="T1.5 standalone verifier CLI & structural tests")
    ap.add_argument("--verifier", default="./build/verilora-verify-unit")
    ap.add_argument("--statement", required=True)
    ap.add_argument("--proof", required=True)
    args = ap.parse_args()

    with open(args.statement, "rb") as f:
        honest_stmt = f.read()
    with open(args.proof, "rb") as f:
        honest_proof = f.read()

    # 1. Honest control (default batched IPA)
    rc, raw_out, err = run_verify(args.verifier, [args.statement, args.proof])
    if rc != 0:
        raise RuntimeError(f"honest verify failed: rc={rc} stdout={raw_out!r} stderr={err!r}")
    if not raw_out.endswith(b"\n") or b"\n" in raw_out[:-1] or b"\r" in raw_out[:-1]:
        raise RuntimeError(f"honest stdout is not a single raw LF-terminated line: {raw_out!r}")
    out = raw_out[:-1].decode("utf-8")
    m = ACCEPT_RE.match(out)
    if not m:
        raise RuntimeError(f"honest stdout does not match Section 8.4 format: {out!r}")
    honest_records = int(m.group(1))
    honest_digest = m.group(2)
    print(f"PASS honest_accept: {out}")

    rec_count, body_len, footer_off, frames = parse_vluprf_frames(honest_proof)
    assert honest_records == rec_count

    cases = 0

    def assert_reject_cli(label: str, cli_args, expect_code: str, timeout_s: float = 600.0):
        nonlocal cases
        rc_c, raw_out_c, err_c = run_verify(args.verifier, cli_args, timeout_s=timeout_s)
        if rc_c != 2:
            raise RuntimeError(f"FAIL [{label}]: expected rc=2 got rc={rc_c} stdout={raw_out_c!r} stderr={err_c!r}")
        if not raw_out_c.endswith(b"\n") or b"\n" in raw_out_c[:-1] or b"\r" in raw_out_c[:-1]:
            raise RuntimeError(
                f"FAIL [{label}]: reject stdout must be a single raw LF-terminated line, got {raw_out_c!r}"
            )
        out_c = raw_out_c[:-1].decode("utf-8")
        if not out_c.startswith(f"UNIT_PROOF_REJECT {expect_code} "):
            raise RuntimeError(
                f"FAIL [{label}]: expected 'UNIT_PROOF_REJECT {expect_code} ...', got {out_c!r}"
            )
        cases += 1
        print(f"PASS {label}: {out_c}")

    with tempfile.TemporaryDirectory(prefix="verilora-t15-cli-") as td:
        tmp_stmt = os.path.join(td, "mut.vlustm")
        tmp_proof = os.path.join(td, "mut.vluprf")

        def assert_reject_bytes(label: str, stmt_b: bytes, proof_b: bytes, expect_code: str, extra=None):
            sp = args.statement if stmt_b is honest_stmt else tmp_stmt
            pp = args.proof if proof_b is honest_proof else tmp_proof
            if stmt_b is not honest_stmt:
                with open(tmp_stmt, "wb") as f:
                    f.write(stmt_b)
            if proof_b is not honest_proof:
                with open(tmp_proof, "wb") as f:
                    f.write(proof_b)
            cli = [sp, pp] + (list(extra) if extra else [])
            assert_reject_cli(label, cli, expect_code)

        # 2. CLI argument & I/O validation
        assert_reject_cli("cli_no_args", [], "ERR_IO")
        assert_reject_cli("cli_one_arg", [args.statement], "ERR_IO")
        assert_reject_cli("cli_extra_positional", [args.statement, args.proof, args.proof], "ERR_IO")
        assert_reject_cli("cli_unknown_long_flag", [args.statement, args.proof, "--bogus"], "ERR_IO")
        assert_reject_cli("cli_unknown_short_flag", [args.statement, args.proof, "-x"], "ERR_IO")
        assert_reject_cli(
            "cli_dup_no_batch",
            [args.statement, args.proof, "--no-batch-ipa", "--no-batch-ipa"],
            "ERR_IO",
        )
        assert_reject_cli("cli_empty_stmt", ["", args.proof], "ERR_IO")
        assert_reject_cli("cli_empty_proof", [args.statement, ""], "ERR_IO")
        assert_reject_cli("cli_missing_stmt", [os.path.join(td, "nope.vlustm"), args.proof], "ERR_IO")
        assert_reject_cli("cli_missing_proof", [args.statement, os.path.join(td, "nope.vluprf")], "ERR_IO")
        assert_reject_cli("cli_dir_as_stmt", [td, args.proof], "ERR_IO")
        assert_reject_cli("cli_dir_as_proof", [args.statement, td], "ERR_IO")
        assert_reject_cli("cli_devnull_as_stmt", ["/dev/null", args.proof], "ERR_IO")
        fifo_path = os.path.join(td, "test.fifo")
        os.mkfifo(fifo_path)
        assert_reject_cli("cli_fifo_nonblocking", [fifo_path, args.proof], "ERR_IO", timeout_s=5.0)
        assert_reject_cli(
            "cli_newline_path_single_line",
            [os.path.join(td, "bad\nline\rpath.vlustm"), args.proof],
            "ERR_IO",
        )
        assert_reject_cli(
            "cli_newline_option_single_line",
            ["--bad\nopt", args.statement, args.proof],
            "ERR_IO",
        )
        empty_file = os.path.join(td, "empty.bin")
        with open(empty_file, "wb") as f:
            pass
        assert_reject_cli("cli_empty_0byte_stmt", [empty_file, args.proof], "ERR_MAGIC_OR_VERSION")
        assert_reject_cli("cli_empty_0byte_proof", [args.statement, empty_file], "ERR_MAGIC_OR_VERSION")
        assert_reject_cli("cli_swapped_stmt_proof", [args.proof, args.statement], "ERR_MAGIC_OR_VERSION")

        # 3. VLUSTM schema, bounds, canonicality, curve checks
        mut = bytearray(honest_stmt); mut[0] ^= 1
        assert_reject_bytes("stmt_bad_magic", bytes(mut), honest_proof, "ERR_MAGIC_OR_VERSION")

        mut = bytearray(honest_stmt); mut[8] ^= 1
        assert_reject_bytes("stmt_nonzero_flags", bytes(mut), honest_proof, "ERR_UNSUPPORTED_FLAGS")

        mut = bytearray(honest_stmt); mut[12] ^= 2
        assert_reject_bytes("stmt_bad_scope", bytes(mut), honest_proof, "ERR_UNSUPPORTED_SCOPE")

        mut = bytearray(honest_stmt); mut[14] ^= 2
        assert_reject_bytes("stmt_bad_gen_suite", bytes(mut), honest_proof, "ERR_UNSUPPORTED_GENERATOR_SUITE")

        assert_reject_bytes("stmt_truncated_header", honest_stmt[:100], honest_proof, "ERR_STATEMENT_SCHEMA")
        assert_reject_bytes("stmt_truncated_g1", honest_stmt[:-1], honest_proof, "ERR_RECORD_FRAMING")
        assert_reject_bytes("stmt_trailing_byte", honest_stmt + b"\x00", honest_proof, "ERR_TRAILING_BYTES")

        # Locate first boundary G1 point (offset: 112 + rev_len + 4 + ext_len + 4 + 28)
        rev_len = struct.unpack_from("<I", honest_stmt, 108)[0]
        ext_off = 112 + rev_len
        ext_len = struct.unpack_from("<I", honest_stmt, ext_off)[0]
        first_g1_off = ext_off + 4 + ext_len + 4 + 28

        mut = bytearray(honest_stmt)
        mut[first_g1_off:first_g1_off + 48] = b"\xff" * 48
        assert_reject_bytes("stmt_noncanonical_fp", bytes(mut), honest_proof, "ERR_NONCANONICAL_FP")

        mut = bytearray(honest_stmt)
        mut[first_g1_off] ^= 1
        assert_reject_bytes("stmt_off_curve_g1", bytes(mut), honest_proof, "ERR_POINT_NOT_ON_CURVE")

        # 4. VLUPRF header, framing, missing/duplicate/reordered, trailing, footer checks
        mut = bytearray(honest_proof); mut[0] ^= 1
        assert_reject_bytes("proof_bad_magic", honest_stmt, bytes(mut), "ERR_MAGIC_OR_VERSION")

        mut = bytearray(honest_proof); mut[8] ^= 1
        assert_reject_bytes("proof_nonzero_flags", honest_stmt, bytes(mut), "ERR_UNSUPPORTED_FLAGS")

        mut = bytearray(honest_proof); mut[12] ^= 1
        assert_reject_bytes("proof_bad_stmt_sha", honest_stmt, bytes(mut), "ERR_STATEMENT_HASH_MISMATCH")

        # Missing last record (header adjusted cleanly)
        last_hdr = frames[-1][2]
        body_missing = honest_proof[56:last_hdr]
        hdr_missing = bytearray(honest_proof[:56])
        struct.pack_into("<I", hdr_missing, 44, rec_count - 1)
        struct.pack_into("<Q", hdr_missing, 48, len(body_missing))
        assert_reject_bytes(
            "proof_missing_record_hdr_adj",
            honest_stmt,
            bytes(hdr_missing) + body_missing + honest_proof[footer_off:],
            "ERR_UNEXPECTED_RECORD",
        )

        # Missing last record (header record_count kept = rec_count, body_byte_length shrunk)
        hdr_missing2 = bytearray(honest_proof[:56])
        struct.pack_into("<Q", hdr_missing2, 48, len(body_missing))
        assert_reject_bytes(
            "proof_missing_record_unadj_cnt",
            honest_stmt,
            bytes(hdr_missing2) + body_missing + honest_proof[footer_off:],
            "ERR_RECORD_FRAMING",
        )

        # Duplicate frame 0 (header record_count & body_byte_length adjusted)
        f0 = honest_proof[frames[0][2]:frames[0][4]]
        body_dup = f0 + honest_proof[56:footer_off]
        hdr_dup = bytearray(honest_proof[:56])
        struct.pack_into("<I", hdr_dup, 44, rec_count + 1)
        struct.pack_into("<Q", hdr_dup, 48, len(body_dup))
        assert_reject_bytes(
            "proof_duplicate_record_hdr_adj",
            honest_stmt,
            bytes(hdr_dup) + body_dup + honest_proof[footer_off:],
            "ERR_UNEXPECTED_RECORD",
        )

        # Duplicate frame 0 replacing frame 1 (same count & valid framing, seq mismatch)
        f1 = honest_proof[frames[1][2]:frames[1][4]]
        rest = honest_proof[frames[1][4]:footer_off]
        body_dup_rep = f0 + f0 + rest
        hdr_dup_rep = bytearray(honest_proof[:56])
        struct.pack_into("<Q", hdr_dup_rep, 48, len(body_dup_rep))
        assert_reject_bytes(
            "proof_duplicate_record_same_cnt",
            honest_stmt,
            bytes(hdr_dup_rep) + body_dup_rep + honest_proof[footer_off:],
            "ERR_RECORD_FRAMING",
        )

        # Reordered adjacent frames (raw swap -> ERR_RECORD_FRAMING)
        assert_reject_bytes(
            "proof_reordered_raw",
            honest_stmt,
            honest_proof[:56] + f1 + f0 + rest + honest_proof[footer_off:],
            "ERR_RECORD_FRAMING",
        )

        # Reordered adjacent frames with renumbered seq_idx -> ERR_UNEXPECTED_RECORD
        f1_r = bytearray(f1); struct.pack_into("<I", f1_r, 4, 0)
        f0_r = bytearray(f0); struct.pack_into("<I", f0_r, 4, 1)
        assert_reject_bytes(
            "proof_reordered_renumbered",
            honest_stmt,
            honest_proof[:56] + bytes(f1_r) + bytes(f0_r) + rest + honest_proof[footer_off:],
            "ERR_UNEXPECTED_RECORD",
        )

        # body_byte_length overflow / +1 / -1
        mut = bytearray(honest_proof)
        struct.pack_into("<Q", mut, 48, (1 << 64) - 1)
        assert_reject_bytes("proof_body_len_u64_max", honest_stmt, bytes(mut), "ERR_RECORD_FRAMING")

        mut = bytearray(honest_proof)
        struct.pack_into("<Q", mut, 48, body_len + 1)
        assert_reject_bytes("proof_body_len_plus1", honest_stmt, bytes(mut), "ERR_RECORD_FRAMING")

        mut = bytearray(honest_proof)
        struct.pack_into("<Q", mut, 48, body_len - 1)
        assert_reject_bytes("proof_body_len_minus1", honest_stmt, bytes(mut), "ERR_TRAILING_BYTES")

        # Truncated & trailing bytes
        assert_reject_bytes("proof_truncated_1b", honest_stmt, honest_proof[:-1], "ERR_RECORD_FRAMING")
        assert_reject_bytes("proof_trailing_1b", honest_stmt, honest_proof + b"\x00", "ERR_TRAILING_BYTES")

        # Footer VLUEOF magic & transcript_digest
        mut = bytearray(honest_proof); mut[footer_off] ^= 1
        assert_reject_bytes("proof_bad_eof_magic", honest_stmt, bytes(mut), "ERR_MAGIC_OR_VERSION")

        mut = bytearray(honest_proof); mut[footer_off + 39] ^= 1
        assert_reject_bytes("proof_bad_transcript_digest", honest_stmt, bytes(mut), "ERR_TRANSCRIPT_DIGEST")

        # Record 0 payload non-canonical Fp & off-curve G1 (REC_COMMIT_TENSOR: 28-byte meta + G1 points)
        r0_g1_off = frames[0][3] + 28
        mut = bytearray(honest_proof)
        mut[r0_g1_off:r0_g1_off + 48] = b"\xff" * 48
        assert_reject_bytes("proof_rec0_noncanonical_fp", honest_stmt, bytes(mut), "ERR_NONCANONICAL_FP")

        mut = bytearray(honest_proof)
        mut[r0_g1_off] ^= 1
        assert_reject_bytes("proof_rec0_off_curve_g1", honest_stmt, bytes(mut), "ERR_POINT_NOT_ON_CURVE")

        # Non-canonical Fr in first REC_HADAMARD (type 0x06) claim field (payload starts with 2x48 views + u32 M + u32 N + Fr claim)
        had_frames = [fr for fr in frames if fr[1] == 0x06]
        assert had_frames
        # REC_HADAMARD layout: M(4) N(4) viewA(48) viewB(48) viewC(48) -> offset 152 is first sumcheck round Fr!
        had_fr_off = had_frames[0][3] + 152
        mut = bytearray(honest_proof)
        mut[had_fr_off:had_fr_off + 32] = b"\xff" * 32
        assert_reject_bytes("proof_had_noncanonical_fr", honest_stmt, bytes(mut), "ERR_NONCANONICAL_FR")

        # Verify --no-batch-ipa CLI option parses cleanly and rejects mutated inputs with exact codes
        mut = bytearray(honest_proof); mut[r0_g1_off] ^= 1
        assert_reject_bytes(
            "proof_no_batch_ipa_flag_order_after",
            honest_stmt,
            bytes(mut),
            "ERR_POINT_NOT_ON_CURVE",
            extra=["--no-batch-ipa"],
        )
        assert_reject_cli(
            "proof_no_batch_ipa_flag_order_before",
            ["--no-batch-ipa", args.statement, tmp_proof],
            "ERR_POINT_NOT_ON_CURVE",
        )
        # Flipping bit 0 of a_final on the very first REC_HADAMARD frame exercises eager
        # per-opening unit_ipa_verify under --no-batch-ipa -> immediate ERR_OPENING_REJECTED.
        first_had_end = had_frames[0][4]
        mut = bytearray(honest_proof)
        mut[first_had_end - 32] ^= 1
        assert_reject_bytes(
            "proof_no_batch_ipa_eager_opening_reject",
            honest_stmt,
            bytes(mut),
            "ERR_OPENING_REJECTED",
            extra=["--no-batch-ipa"],
        )

    print(f"UNIT_VERIFY_CLI_TEST_ACCEPT honest_records={honest_records} digest=0x{honest_digest} reject_cases={cases}")


if __name__ == "__main__":
    main()
