#!/usr/bin/env python3
"""Base-layer end-to-end test for VLUNIT v1.2/v1.3 unit proofs with external commitments.

Runs a small synthetic model through the base tools only:
  1. verilora-commit-base          -> VLUBASE (frozen base weights)
  2. verilora-commit-ext dataset   -> VLUDATA (training dataset)
  3. verilora-prove-unit --oracle  -> one micro-batch's LoRA gradients
  4. verilora-commit-ext lora      -> VLULORA state (step 0) and scaled gradient (step 1)
  5. verilora-commit-ext bundle    -> VLUBND binding the unit to those commitments
  6. verilora-prove-unit           -> unit proof bound to VLUBASE/VLUDATA/VLUBND
  7. verilora-verify-unit          -> pure-CPU verification (batched and unbatched IPA)
plus a same-input determinism check, a standalone (no external commitment) proof,
and rejection checks for a forged gradient commitment, wrong sample indices, a
foreign dataset commitment, a mismatched bundle pairing and a flipped proof byte.

Prints BASE_EXT_E2E_ACCEPT on success. No host names, personal identifiers or
absolute paths are embedded.
"""

import argparse
import filecmp
import hashlib
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, env, expect_rc=0, label=""):
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if expect_rc is not None and p.returncode != expect_rc:
        raise RuntimeError(
            f"[{label}] expected rc={expect_rc}, got rc={p.returncode}\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def make_env(gpu_id):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu_id is None else str(gpu_id)
    return env


def write_i32_file(path: Path, vals):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack(f"<{len(vals)}i", *vals))


def write_i64_file(path: Path, vals):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack(f"<{len(vals)}q", *vals))


def read_i32_file(path: Path):
    data = path.read_bytes()
    return list(struct.unpack(f"<{len(data) // 4}i", data))


def read_i64_file(path: Path):
    data = path.read_bytes()
    return list(struct.unpack(f"<{len(data) // 8}q", data))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def gen_synth_weight_dir(wdir: Path, L: int, D: int, FF: int, R: int, V: int) -> str:
    wdir.mkdir(parents=True, exist_ok=True)

    def fill(tag, count, amp, is_gamma):
        span = 2 * amp + 1
        out = []
        for i in range(count):
            delta = (splitmix64(((tag << 32) ^ i) & 0xFFFFFFFFFFFFFFFF) % span) - amp
            out.append((65536 + delta) if is_gamma else delta)
        return out

    files = [
        ("embed_tokens.weight-int.bin", fill(1, V * D, 4096, False)),
        ("model.norm.weight-int.bin", fill(2, D, 1024, True)),
        ("lm_head.weight-int.bin", fill(3, V * D, 1024, False)),
    ]
    for l in range(L):
        bt = 100 + l * 16
        p = f"layer-{l}-"
        files.extend([
            (p + "input_layernorm.weight-int.bin", fill(bt + 0, D, 1024, True)),
            (p + "post_attention_layernorm.weight-int.bin", fill(bt + 1, D, 1024, True)),
            (p + "self_attn.q_proj.weight-int.bin", fill(bt + 2, D * D, 1024, False)),
            (p + "self_attn.k_proj.weight-int.bin", fill(bt + 3, D * D, 1024, False)),
            (p + "self_attn.v_proj.weight-int.bin", fill(bt + 4, D * D, 1024, False)),
            (p + "self_attn.o_proj.weight-int.bin", fill(bt + 5, D * D, 1024, False)),
            (p + "mlp.up_proj.weight-int.bin", fill(bt + 6, FF * D, 1024, False)),
            (p + "mlp.gate_proj.weight-int.bin", fill(bt + 7, FF * D, 1024, False)),
            (p + "mlp.down_proj.weight-int.bin", fill(bt + 8, D * FF, 1024, False)),
            (p + "lora_a-int.bin", fill(bt + 9, R * D, 512, False)),
            (p + "lora_b-int.bin", fill(bt + 10, D * R, 512, False)),
        ])
    digest = hashlib.sha256()
    for name, vals in files:
        fp = wdir / name
        write_i32_file(fp, vals)
        digest.update(name.encode("ascii"))
        digest.update(fp.read_bytes())
    return digest.hexdigest()


def reject_code(proc) -> str:
    for line in ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith("_REJECT"):
            return parts[1]
    return "UNKNOWN"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=4)
    ap.add_argument("--v12", action="store_true", help="test VLUNIT v1.2 instead of v1.3")
    ap.add_argument("--state-shift", type=int, default=0,
                    help="v1.3 only: committed LoRA state is Q(16+e); circuit uses centered_div(S, 2^e)")
    args = ap.parse_args()
    v13 = not args.v12
    e = args.state_shift
    if e and not v13:
        raise SystemExit("--state-shift requires v1.3")
    ver_flag = "--v13" if v13 else "--v12"

    work = Path(args.work_dir).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    bdir = Path(args.build_dir).resolve()
    prove_bin = str(bdir / "verilora-prove-unit")
    verify_bin = str(bdir / "verilora-verify-unit")
    commit_base_bin = str(bdir / "verilora-commit-base")
    commit_ext_bin = str(bdir / "verilora-commit-ext")
    env_gpu = make_env(args.gpu)
    env_cpu = make_env(None)

    L, S, B = args.num_layers, args.seq_len, 1
    D, FF, H, HD, R, V = 16, 20, 2, 8, 2, 6
    weight_dir = work / "synth_weights"
    model_digest = gen_synth_weight_dir(weight_dir, L, D, FF, R, V)
    model_rev = "synthetic-base-ext-e2e"
    shape_args = ["--num-layers", str(L), "--batch-size", str(B), "--seq-len", str(S),
                  "--hidden-dim", str(D), "--ffn-dim", str(FF), "--num-heads", str(H),
                  "--head-dim", str(HD), "--lora-rank", str(R), "--vocab-size", str(V)]
    if e:
        shape_args += ["--state-shift", str(e)]
    base_shape_args = ["--num-layers", str(L), "--hidden-dim", str(D), "--ffn-dim", str(FF),
                       "--num-heads", str(H), "--head-dim", str(HD), "--vocab-size", str(V)]
    lora_shape = ["--num-layers", str(L), "--lora-rank", str(R), "--hidden-dim", str(D)]

    sk_prover = work / "sk_prover.bin"
    sk_data = work / "sk_data.bin"
    sk_other = work / "sk_other.bin"
    sk_prover.write_bytes(b"VeriLoRA-Base-Prover-Secret-Key1")
    sk_data.write_bytes(b"VeriLoRA-Base-Dataset-SecretKey1")
    sk_other.write_bytes(b"VeriLoRA-Base-Other-Data-Key-001")

    # 1. Base weight commitment.
    c_base = work / "c_base.vlubase"
    p = run_cmd([commit_base_bin, "--out", str(c_base), "--blinding-key-file", str(sk_prover),
                 "--weight-dir", str(weight_dir), "--model-digest", model_digest,
                 "--model-revision", model_rev] + (["--v13"] if v13 else []) + base_shape_args,
                env_gpu, label="commit-base")
    print(p.stdout.strip(), flush=True)

    # 2. Dataset commitment (8 samples).
    N_ds = 8
    toks = [[((u + 1) * 131 + t * 17 + 5) % V for t in range(S)] for u in range(N_ds)]
    tgts = [[((u + 1) * 131 + (t + 1) * 17 + 5) % V for t in range(S)] for u in range(N_ds)]
    ds_tok, ds_tgt = work / "dataset_tokens.txt", work / "dataset_targets.txt"
    ds_tok.write_text("\n".join(" ".join(map(str, r)) for r in toks) + "\n")
    ds_tgt.write_text("\n".join(" ".join(map(str, r)) for r in tgts) + "\n")

    def commit_dataset(out, key):
        return run_cmd([commit_ext_bin, "commit-dataset", "--tokens-file", str(ds_tok),
                        "--targets-file", str(ds_tgt), "--num-samples", str(N_ds),
                        "--seq-len", str(S), "--vocab-size", str(V),
                        "--blinding-key-file", str(key), "--out", str(out)]
                       + (["--v2"] if v13 else []), env_cpu, label="commit-dataset")

    c_data = work / "c_data.vludata"
    print(commit_dataset(c_data, sk_data).stdout.strip(), flush=True)
    c_data_other = work / "c_data_other.vludata"
    commit_dataset(c_data_other, sk_other)

    # 3. Step-0 LoRA state and the gradient of unit (step 1, unit 0) on sample 3.
    step_id, unit_id, kappa, sample_idx = 1, 0, 2, 3
    s0_dir = work / "state_step0"
    def to_state(vals, tag):
        # Q(16+e) state: S = A * 2^e + residue, residue in [0, 2^e) so that rounding is non-trivial.
        if not e:
            return list(vals)
        return [v * (1 << e) + (splitmix64(((tag << 32) ^ i) & 0xFFFFFFFFFFFFFFFF) % (1 << e))
                for i, v in enumerate(vals)]

    def centered_div(x, s):
        return (x + s // 2) // s  # floor((x + s/2)/s): remainder in [-s/2, s/2)

    for l in range(L):
        write_i64_file(s0_dir / f"layer-{l}-lora_a.i64",
                       to_state(read_i32_file(weight_dir / f"layer-{l}-lora_a-int.bin"), 900 + 2 * l))
        write_i64_file(s0_dir / f"layer-{l}-lora_b.i64",
                       to_state(read_i32_file(weight_dir / f"layer-{l}-lora_b-int.bin"), 901 + 2 * l))
    tok_f, tgt_f = work / "unit_tokens.txt", work / "unit_targets.txt"
    tok_f.write_text(" ".join(map(str, toks[sample_idx])) + "\n")
    tgt_f.write_text(" ".join(map(str, tgts[sample_idx])) + "\n")
    odir = work / "oracle"
    run_cmd([prove_bin, ver_flag, "--oracle-only", "--weight-dir", str(weight_dir),
             "--model-digest", model_digest, "--model-revision", model_rev,
             "--lora-state-dir", str(s0_dir), "--tokens-file", str(tok_f),
             "--targets-file", str(tgt_f), "--dump-oracle-dir", str(odir)] + shape_args,
            env_gpu, label="oracle")

    # 4. LoRA commitments.
    def commit_lora(kind, src_dir, out, sid, uid=0, kap=1):
        return run_cmd([commit_ext_bin, "commit-lora", "--kind", kind, "--dir", str(src_dir)]
                       + lora_shape + ["--step-id", str(sid), "--unit-id", str(uid),
                                       "--kappa", str(kap), "--blinding-key-file", str(sk_prover),
                                       "--out", str(out)], env_cpu, label=f"commit-lora-{kind}")

    c_state0 = work / "state0.vlulora"
    c_grad = work / "grad_s1_u0.vlulora"
    print(commit_lora("state", s0_dir, c_state0, 0).stdout.strip(), flush=True)
    print(commit_lora("scaled-grad", odir, c_grad, step_id, unit_id, kappa).stdout.strip(), flush=True)

    # 5. Binding bundle.
    sigma_id = hashlib.sha256(
        f"VeriLoRA-Base-Ext-E2E|{L},{S},{D},{sha256_file(c_base)},{sha256_file(c_data)}".encode()
    ).hexdigest()
    chain_root = hashlib.sha256(b"VeriLoRA-Base-Ext-E2E|external-context-digest").hexdigest()

    def make_bundle(state, grad, out, indices=(sample_idx,), expect_rc=0):
        return run_cmd([commit_ext_bin, "make-bundle", "--state", str(state),
                        "--scaled-grad", str(grad),
                        "--sample-indices", ",".join(map(str, indices)),
                        "--sigma-id", sigma_id, "--chain-root", chain_root, "--out", str(out)],
                       env_cpu, expect_rc, label="make-bundle")

    bundle = work / "unit.vlubnd"
    print(make_bundle(c_state0, c_grad, bundle).stdout.strip(), flush=True)

    # 6. Bound unit proof.
    def prove(stmt, prf):
        return run_cmd([prove_bin, ver_flag, "--blinding-key-file", str(sk_prover),
                        "--step-id", str(step_id), "--unit-id", str(unit_id), "--kappa", str(kappa),
                        "--sigma-id", sigma_id, "--seal-chain-root", chain_root,
                        "--base-commit", str(c_base), "--dataset-commit", str(c_data),
                        "--dataset-key-file", str(sk_data), "--sample-indices", str(sample_idx),
                        "--weight-dir", str(weight_dir), "--model-digest", model_digest,
                        "--model-revision", model_rev, "--lora-state-dir", str(s0_dir),
                        "--tokens-file", str(tok_f), "--targets-file", str(tgt_f),
                        "--statement", str(stmt), "--proof", str(prf)] + shape_args,
                       env_gpu, label="prove")

    stmt, prf = work / "unit.vlustm", work / "unit.vluprf"
    p = prove(stmt, prf)
    print(p.stdout.strip(), flush=True)

    # 7. Pure-CPU verification.
    def verify(stmt_p, prf_p, data_p=c_data, bnd_p=bundle, extra=(), expect_rc=0, label="verify"):
        return run_cmd([verify_bin, str(stmt_p), str(prf_p), "--base-commit", str(c_base),
                        "--dataset-commit", str(data_p), "--audit-bundle", str(bnd_p)] + list(extra),
                       env_cpu, expect_rc, label)

    for extra in ((), ("--no-batch-ipa",)):
        out = verify(stmt, prf, extra=extra).stdout.strip()
        if not out.startswith("UNIT_PROOF_ACCEPT"):
            raise RuntimeError(out)
        print(out, flush=True)

    # Determinism.
    stmt2, prf2 = work / "repeat.vlustm", work / "repeat.vluprf"
    prove(stmt2, prf2)
    if not (filecmp.cmp(stmt, stmt2, shallow=False) and filecmp.cmp(prf, prf2, shallow=False)):
        raise RuntimeError("same-input statement or proof differs")
    print("BASE_EXT_DETERMINISM_ACCEPT", flush=True)

    # Rejections.
    rejects = []

    def expect_reject(proc, label, want=None):
        code = reject_code(proc)
        if want is not None and code != want:
            raise RuntimeError(f"[{label}] expected {want}, got {code}\n{proc.stdout}\n{proc.stderr}")
        rejects.append((label, code))
        print(f"BASE_EXT_REJECT_OK case={label} code={code}", flush=True)

    forged_dir = work / "forged_grad"
    shutil.copytree(odir, forged_dir)
    da0 = read_i64_file(forged_dir / "dA_0.i64")
    da0[0] += 11
    write_i64_file(forged_dir / "dA_0.i64", da0)
    c_forged = work / "forged.vlulora"
    commit_lora("scaled-grad", forged_dir, c_forged, step_id, unit_id, kappa)
    forged_bnd = work / "forged.vlubnd"
    make_bundle(c_state0, c_forged, forged_bnd)
    expect_reject(verify(stmt, prf, bnd_p=forged_bnd, expect_rc=2, label="forged-grad"),
                  "forged-grad", "ERR_EXT_GRAD_MISMATCH")

    wrong_idx_bnd = work / "wrong_index.vlubnd"
    make_bundle(c_state0, c_grad, wrong_idx_bnd, indices=(sample_idx + 1,))
    expect_reject(verify(stmt, prf, bnd_p=wrong_idx_bnd, expect_rc=2, label="wrong-index"),
                  "wrong-sample-index")

    expect_reject(verify(stmt, prf, data_p=c_data_other, expect_rc=2, label="foreign-dataset"),
                  "foreign-dataset")

    expect_reject(make_bundle(c_grad, c_state0, work / "swapped.vlubnd", expect_rc=2),
                  "bundle-pairing", "ERR_EXT_STATE_MISMATCH")

    if e:
        # A bundle that commits the rounded Q16 state A_q instead of S must be rejected: the
        # circuit's LORA_A/LORA_B boundary commits S.
        rq_dir = work / "state_rounded"
        for l in range(L):
            for nm in ("a", "b"):
                sv = read_i64_file(s0_dir / f"layer-{l}-lora_{nm}.i64")
                write_i64_file(rq_dir / f"layer-{l}-lora_{nm}.i64",
                               [centered_div(x, 1 << e) for x in sv])
        c_state_q = work / "state0_rounded.vlulora"
        commit_lora("state", rq_dir, c_state_q, 0)
        rq_bnd = work / "rounded.vlubnd"
        make_bundle(c_state_q, c_grad, rq_bnd)
        expect_reject(verify(stmt, prf, bnd_p=rq_bnd, expect_rc=2, label="rounded-state"),
                      "committed-rounded-state-not-S", "ERR_EXT_STATE_MISMATCH")
        # The public shift e is bound by the statement hash: changing it must reject.
        sraw = bytearray(stmt.read_bytes())
        flags_v = struct.unpack_from("<I", sraw, 8)[0]
        if not flags_v & 0x10:
            raise RuntimeError("state-rescale flag missing in statement")
        shift_off = 88  # magic 8, flags 4, scope 2+2+4, 10 shape u32, 3 spec u32, u64, 2 u32
        if struct.unpack_from("<I", sraw, shift_off)[0] != e:
            raise RuntimeError("state_shift field not at expected statement offset")
        struct.pack_into("<I", sraw, shift_off, e - 1)
        bad_stmt = work / "shift_tampered.vlustm"
        bad_stmt.write_bytes(bytes(sraw))
        expect_reject(verify(bad_stmt, prf, expect_rc=2, label="shift-tampered"),
                      "state-shift-tampered")

    bad_prf = work / "flipped.vluprf"
    raw = bytearray(prf.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    bad_prf.write_bytes(bytes(raw))
    expect_reject(verify(stmt, bad_prf, expect_rc=2, label="flipped-proof"), "flipped-proof-byte")

    # Standalone proof without external commitments.
    st_stmt, st_prf = work / "standalone.vlustm", work / "standalone.vluprf"
    run_cmd([prove_bin, ver_flag, "--blinding-key-file", str(sk_prover), "--step-id", "1",
             "--weight-dir", str(weight_dir), "--model-digest", model_digest,
             "--model-revision", model_rev, "--lora-state-dir", str(s0_dir),
             "--tokens-file", str(tok_f), "--targets-file", str(tgt_f),
             "--statement", str(st_stmt), "--proof", str(st_prf)] + shape_args,
            env_gpu, label="prove-standalone")
    out = run_cmd([verify_bin, str(st_stmt), str(st_prf)], env_cpu, label="verify-standalone").stdout
    if not out.startswith("UNIT_PROOF_ACCEPT"):
        raise RuntimeError(out)
    print("standalone: " + out.strip(), flush=True)

    print(f"BASE_EXT_E2E_ACCEPT format={'1.3' if v13 else '1.2'} layers={L} seq_len={S} "
          f"state_shift={e} rejects={len(rejects)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
