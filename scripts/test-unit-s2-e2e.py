#!/usr/bin/env python3
"""
End-to-end Tier-1 exact-integer oracle, pure-CPU verification, determinism,
and targeted tamper test suite for VLUNIT v1.1 (Stage S2 multi-layer unit proofs).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

Q = 65536
Q_F = float(Q)
QP = 1048576
ROPE_THETA = 10000.0


def c_llround_np(arr: np.ndarray) -> np.ndarray:
    return np.where(arr >= 0.0, np.floor(arr + 0.5), np.ceil(arr - 0.5)).astype(np.int64)


def c_llround_scalar(x: float) -> int:
    return int(math.floor(x + 0.5) if x >= 0.0 else math.ceil(x - 0.5))


def centered_div(arr: np.ndarray, scale: int) -> np.ndarray:
    return (arr + (scale // 2)) // scale


def build_s2_tables() -> Dict[str, np.ndarray]:
    d0 = np.arange(4096, dtype=np.float64)
    exp_lo = c_llround_np(Q_F * np.exp(-d0 / Q_F))
    d1_4k = np.arange(4096, dtype=np.float64)
    exp_hi_4k = c_llround_np(Q_F * np.exp(-4096.0 * d1_4k / Q_F))
    d1_16k = np.arange(16384, dtype=np.float64)
    exp_hi_16k = c_llround_np(Q_F * np.exp(-4096.0 * d1_16k / Q_F))

    q_idx = np.arange(32768, dtype=np.float64)
    xm = (-8388608.0 + 512.0 * q_idx + 256.0) / Q_F
    sig = 1.0 / (1.0 + np.exp(-xm))
    silu_mid = c_llround_np(Q_F * xm * sig)
    silu_grad = c_llround_np(Q_F * sig * (1.0 + xm * (1.0 - sig)))
    silu_hess = c_llround_np(512.0 * sig * (1.0 - sig) * (2.0 + xm * (1.0 - 2.0 * sig)))

    e_idx = np.arange(16, dtype=np.float64)
    log_exp = c_llround_np(Q_F * e_idx * math.log(2.0))
    m_idx = np.arange(32768, dtype=np.float64)
    log_mant = c_llround_np(Q_F * np.log((32768.0 + m_idx + 0.5) / 32768.0))
    return {
        "exp_lo": exp_lo,
        "exp_hi_4k": exp_hi_4k,
        "exp_hi_16k": exp_hi_16k,
        "silu_mid": silu_mid,
        "silu_grad": silu_grad,
        "silu_hess": silu_hess,
        "log_exp": log_exp,
        "log_mant": log_mant,
    }


def build_rope_i64(S: int, HD: int) -> Tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
    pos = np.arange(S, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    return c_llround_np(np.cos(ang) * Q_F), c_llround_np(np.sin(ang) * Q_F)


def op_rope(x: np.ndarray, cos_q: np.ndarray, sin_q: np.ndarray, B: int, S: int, H: int, HD: int, fwd: bool) -> np.ndarray:
    half = HD // 2
    x4 = x.reshape(B, S, H, HD)
    x0 = x4[..., :half]
    x1 = x4[..., half:]
    c = cos_q[None, :, None, :]
    s = sin_q[None, :, None, :]
    if fwd:
        o0 = centered_div(x0 * c - x1 * s, Q)
        o1 = centered_div(x1 * c + x0 * s, Q)
    else:
        o0 = centered_div(x0 * c + x1 * s, Q)
        o1 = centered_div(x1 * c - x0 * s, Q)
    return np.concatenate([o0, o1], axis=-1).reshape(B * S, H * HD)


def op_rms_fwd(x: np.ndarray, gamma: np.ndarray, D: int, rms_eps_den_raw: int) -> Tuple[np.ndarray, np.ndarray]:
    T = x.shape[0]
    target = 4 * D * (Q ** 4)
    invs = np.empty(T, dtype=np.int64)
    for t in range(T):
        sq_sum = sum(int(v) * int(v) for v in x[t].tolist())
        den = sq_sum + rms_eps_den_raw
        rinv = max(1, c_llround_scalar((Q_F * Q_F * math.sqrt(float(D))) / math.sqrt(float(den))))
        while rinv > 1 and ((2 * rinv - 1) ** 2) * den > target:
            rinv -= 1
        while ((2 * rinv + 1) ** 2) * den < target:
            rinv += 1
        assert ((2 * rinv - 1) ** 2) * den <= target <= ((2 * rinv + 1) ** 2) * den
        invs[t] = rinv
    norm = centered_div(x * invs[:, None], Q)
    out = centered_div(norm * gamma[None, :], Q)
    return out, invs


def op_rms_bwd(x: np.ndarray, gamma: np.ndarray, inv: np.ndarray, dy: np.ndarray, D: int) -> np.ndarray:
    gw = centered_div(dy * gamma[None, :], Q)
    dt = centered_div(gw * x, Q)
    dot = dt.sum(axis=-1)
    dm = centered_div(dot, D)
    first = centered_div(gw * inv[:, None], Q)
    inv2 = centered_div(inv * inv, Q)
    inv3 = centered_div(inv2 * inv, Q)
    xinv = centered_div(x * inv3[:, None], Q)
    second = centered_div(xinv * dm[:, None], Q)
    return first - second


def generate_test_weights(wdir: Path, cfg: dict, seed: int) -> str:
    rng = np.random.default_rng(seed)
    L = cfg["L"]
    D = cfg["D"]
    FF = cfg["FF"]
    R = cfg["R"]
    V = cfg["V"]
    h = hashlib.sha256()

    def write_arr(name: str, arr: np.ndarray):
        a = arr.astype("<i4")
        raw = a.tobytes()
        (wdir / name).write_bytes(raw)
        h.update(name.encode("utf-8"))
        h.update(raw)

    write_arr("embed_tokens.weight-int.bin", rng.integers(-6000, 6001, size=(V, D), dtype=np.int32))
    write_arr("model.norm.weight-int.bin", 65536 + rng.integers(-2000, 2001, size=(D,), dtype=np.int32))
    write_arr("lm_head.weight-int.bin", rng.integers(-3000, 3001, size=(V, D), dtype=np.int32))

    for l in range(L):
        p = f"layer-{l}-"
        write_arr(p + "input_layernorm.weight-int.bin", 65536 + rng.integers(-2000, 2001, size=(D,), dtype=np.int32))
        write_arr(p + "post_attention_layernorm.weight-int.bin", 65536 + rng.integers(-2000, 2001, size=(D,), dtype=np.int32))
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            write_arr(p + f"self_attn.{nm}.weight-int.bin", rng.integers(-2500, 2501, size=(D, D), dtype=np.int32))
        write_arr(p + "mlp.up_proj.weight-int.bin", rng.integers(-2500, 2501, size=(FF, D), dtype=np.int32))
        write_arr(p + "mlp.gate_proj.weight-int.bin", rng.integers(-2500, 2501, size=(FF, D), dtype=np.int32))
        write_arr(p + "mlp.down_proj.weight-int.bin", rng.integers(-2500, 2501, size=(D, FF), dtype=np.int32))
        write_arr(p + "lora_a-int.bin", rng.integers(-1500, 1501, size=(R, D), dtype=np.int32))
        write_arr(p + "lora_b-int.bin", rng.integers(-1500, 1501, size=(D, R), dtype=np.int32))
    return h.hexdigest()


def run_exact_int_oracle(wdir: Path, cfg: dict, token_ids: List[int], targets: List[int]) -> dict:
    L, B, S, D, FF, H, HD, R, V = (
        cfg["L"], cfg["B"], cfg["S"], cfg["D"], cfg["FF"], cfg["H"], cfg["HD"], cfg["R"], cfg["V"]
    )
    T = B * S
    rms_eps = c_llround_scalar(float(D) * Q_F * Q_F * 1e-5)
    attn_scale = c_llround_scalar(Q_F / math.sqrt(float(HD)))
    tables = build_s2_tables()
    cos_q, sin_q = build_rope_i64(S, HD)

    def rd(name: str, shape: Tuple[int, ...], tr: bool = False) -> np.ndarray:
        a = np.fromfile(wdir / name, dtype="<i4").astype(np.int64).reshape(shape)
        return a.T.copy() if tr else a

    w_emb = rd("embed_tokens.weight-int.bin", (V, D))
    w_gf = rd("model.norm.weight-int.bin", (D,))
    w_lm = rd("lm_head.weight-int.bin", (V, D))

    layers = []
    for l in range(L):
        p = f"layer-{l}-"
        layers.append({
            "g1": rd(p + "input_layernorm.weight-int.bin", (D,)),
            "g2": rd(p + "post_attention_layernorm.weight-int.bin", (D,)),
            "wq": rd(p + "self_attn.q_proj.weight-int.bin", (D, D), True),
            "wk": rd(p + "self_attn.k_proj.weight-int.bin", (D, D), True),
            "wv": rd(p + "self_attn.v_proj.weight-int.bin", (D, D), True),
            "wo": rd(p + "self_attn.o_proj.weight-int.bin", (D, D), True),
            "wup": rd(p + "mlp.up_proj.weight-int.bin", (FF, D), True),
            "wgate": rd(p + "mlp.gate_proj.weight-int.bin", (FF, D), True),
            "wdown": rd(p + "mlp.down_proj.weight-int.bin", (D, FF), True),
            "A": rd(p + "lora_a-int.bin", (R, D)),
            "B": rd(p + "lora_b-int.bin", (D, R)),
        })

    def mm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # Exact Python object matmul for guaranteed zero int64 overflow even for large K
        return (a.astype(object) @ b.astype(object)).astype(np.int64)

    H_list = [w_emb[np.array(token_ids, dtype=np.int64)]]
    caches = []
    causal_lower = np.tril(np.ones((S, S), dtype=bool))

    for l in range(L):
        lw = layers[l]
        x = H_list[l]
        n1, inv1 = op_rms_fwd(x, lw["g1"], D, rms_eps)
        q = centered_div(mm(n1, lw["wq"]), Q)
        k = centered_div(mm(n1, lw["wk"]), Q)
        vbase = centered_div(mm(n1, lw["wv"]), Q)
        low = centered_div(mm(n1, lw["A"].T), Q)
        delta = centered_div(mm(low, lw["B"].T), Q)
        v = vbase + delta
        qr = op_rope(q, cos_q, sin_q, B, S, H, HD, True)
        kr = op_rope(k, cos_q, sin_q, B, S, H, HD, True)

        p_all = np.zeros((B, H, S, S), dtype=np.int64)
        ctx_all = np.zeros((B, S, H, HD), dtype=np.int64)
        for b in range(B):
            for h_idx in range(H):
                q_sl = qr[b * S:(b + 1) * S, h_idx * HD:(h_idx + 1) * HD]
                k_sl = kr[b * S:(b + 1) * S, h_idx * HD:(h_idx + 1) * HD]
                v_sl = v[b * S:(b + 1) * S, h_idx * HD:(h_idx + 1) * HD]
                sc = centered_div(mm(q_sl, k_sl.T), Q)
                sc_s = centered_div(sc * attn_scale, Q)
                p = np.zeros((S, S), dtype=np.int64)
                for r in range(S):
                    rmax = int(sc_s[r, :r + 1].max())
                    nsh = np.zeros(S, dtype=np.int64)
                    nsh[:r + 1] = rmax - sc_s[r, :r + 1]
                    d0 = nsh & 4095
                    d1 = nsh >> 12
                    ev = centered_div(tables["exp_lo"][d0] * tables["exp_hi_4k"][d1], Q)
                    ev[r + 1:] = 0
                    den = int(ev.sum())
                    p[r, :] = (ev * Q + (den // 2)) // den
                p_all[b, h_idx] = p
                ctx_all[b, :, h_idx, :] = centered_div(mm(p, v_sl), Q)
        ctx_2d = ctx_all.reshape(T, D)
        attn_out = centered_div(mm(ctx_2d, lw["wo"]), Q)
        r1 = x + attn_out
        n2, inv2 = op_rms_fwd(r1, lw["g2"], D, rms_eps)
        up = centered_div(mm(n2, lw["wup"]), Q)
        gate = centered_div(mm(n2, lw["wgate"]), Q)
        u_s = gate + 8388608
        sq = u_s >> 9
        sr = u_s & 511
        s0 = tables["silu_mid"][sq]
        g0 = tables["silu_grad"][sq]
        act = s0 + centered_div(g0 * (sr - 256), Q)
        hidden = centered_div(act * up, Q)
        mlp = centered_div(mm(hidden, lw["wdown"]), Q)
        H_list.append(r1 + mlp)
        caches.append((n1, inv1, low, qr, kr, v, p_all, r1, inv2, up, sq, sr, g0, act))

    # HEAD_CE
    hf, invf = op_rms_fwd(H_list[L], w_gf, D, rms_eps)
    logits = centered_div(mm(hf, w_lm.T), Q)
    row_max = logits.max(axis=-1, keepdims=True)
    shifted = logits - row_max
    neg_sh = -shifted
    d0 = neg_sh & 4095
    d1 = neg_sh >> 12
    exp_ce = centered_div(tables["exp_lo"][d0] * tables["exp_hi_16k"][d1], Q)
    den_ce = exp_ce.sum(axis=-1)
    log_den = np.empty(T, dtype=np.int64)
    for t in range(T):
        du = int(den_ce[t])
        e = du.bit_length() - 17
        m = du >> (e + 1)
        log_den[t] = int(tables["log_exp"][e]) + int(tables["log_mant"][m - 32768])
    tgt_sh = np.array([shifted[t, targets[t]] for t in range(T)], dtype=np.int64)
    loss_rows = log_den - tgt_sh
    loss_mean_q = int((int(loss_rows.sum()) + (T // 2)) // T)

    p_ce = (exp_ce * QP + (den_ce[:, None] // 2)) // den_ce[:, None]
    d_logits = p_ce.copy()
    for t in range(T):
        d_logits[t, targets[t]] -= QP
    d_hf = centered_div(mm(d_logits, w_lm), QP)
    gh_cur = op_rms_bwd(H_list[L], w_gf, invf, d_hf, D)

    GH_list = [None] * (L + 1)
    GH_list[L] = gh_cur
    dA_list = [None] * L
    dB_list = [None] * L

    for l in range(L - 1, -1, -1):
        lw = layers[l]
        n1, inv1, low, qr, kr, v, p_all, r1, inv2, up, sq, sr, g0, act = caches[l]
        dy = GH_list[l + 1]
        ghidden = centered_div(mm(dy, lw["wdown"].T), Q)
        gact = centered_div(ghidden * up, Q)
        gup = centered_div(ghidden * act, Q)
        h0 = tables["silu_hess"][sq]
        silu_deriv = g0 + centered_div(h0 * (sr - 256), 512)
        ggate = centered_div(gact * silu_deriv, Q)
        gn2 = centered_div(mm(gup, lw["wup"].T), Q) + centered_div(mm(ggate, lw["wgate"].T), Q)
        gr1 = dy + op_rms_bwd(r1, lw["g2"], inv2, gn2, D)
        gctx = centered_div(mm(gr1, lw["wo"].T), Q)

        gv = np.zeros((T, D), dtype=np.int64)
        gqr = np.zeros((T, D), dtype=np.int64)
        gkr = np.zeros((T, D), dtype=np.int64)
        for b in range(B):
            for h_idx in range(H):
                p = p_all[b, h_idx]
                gc = gctx[b * S:(b + 1) * S, h_idx * HD:(h_idx + 1) * HD]
                v_sl = v[b * S:(b + 1) * S, h_idx * HD:(h_idx + 1) * HD]
                q_sl = qr[b * S:(b + 1) * S, h_idx * HD:(h_idx + 1) * HD]
                k_sl = kr[b * S:(b + 1) * S, h_idx * HD:(h_idx + 1) * HD]
                gv[b * S:(b + 1) * S, h_idx * HD:(h_idx + 1) * HD] = centered_div(mm(p.T, gc), Q)
                gp = centered_div(mm(gc, v_sl.T), Q)
                dot_gp = centered_div((gp * p).sum(axis=-1, keepdims=True), Q)
                gs = centered_div(p * (gp - dot_gp), Q)
                gs_pre = centered_div(gs * attn_scale, Q)
                gqr[b * S:(b + 1) * S, h_idx * HD:(h_idx + 1) * HD] = centered_div(mm(gs_pre, k_sl), Q)
                gkr[b * S:(b + 1) * S, h_idx * HD:(h_idx + 1) * HD] = centered_div(mm(gs_pre.T, q_sl), Q)
        gq = op_rope(gqr, cos_q, sin_q, B, S, H, HD, False)
        gk = op_rope(gkr, cos_q, sin_q, B, S, H, HD, False)

        dB_list[l] = centered_div(centered_div(mm(gv.T, low), Q), T)
        dl = centered_div(mm(gv, lw["B"]), Q)
        dA_list[l] = centered_div(centered_div(mm(dl.T, n1), Q), T)

        gn1 = (
            centered_div(mm(gq, lw["wq"].T), Q)
            + centered_div(mm(gk, lw["wk"].T), Q)
            + centered_div(mm(gv, lw["wv"].T), Q)
            + centered_div(mm(dl, lw["A"]), Q)
        )
        GH_list[l] = gr1 + op_rms_bwd(H_list[l], lw["g1"], inv1, gn1, D)

    return {
        "H": H_list,
        "GH": GH_list,
        "dA": dA_list,
        "dB": dB_list,
        "loss_mean_q": loss_mean_q,
    }


def run_cmd(cmd: List[str], env: dict = None, expect_rc: int = 0, label: str = "") -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != expect_rc:
        raise RuntimeError(
            f"[{label}] expected rc={expect_rc}, got rc={proc.returncode}\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def verify_cpu(verifier: str, stmt_path: Path, proof_path: Path, no_batch: bool = False, expect_rc: int = 0, label: str = "") -> str:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [verifier, str(stmt_path), str(proof_path)]
    if no_batch:
        cmd.append("--no-batch-ipa")
    proc = run_cmd(cmd, env=env, expect_rc=expect_rc, label=label)
    if expect_rc == 0:
        if "UNIT_PROOF_ACCEPT" not in proc.stdout:
            raise RuntimeError(f"[{label}] missing UNIT_PROOF_ACCEPT:\n{proc.stdout}")
        return proc.stdout.strip()
    if "UNIT_PROOF_REJECT" not in proc.stderr and "UNIT_PROOF_REJECT" not in proc.stdout:
        raise RuntimeError(f"[{label}] missing UNIT_PROOF_REJECT:\n{proc.stdout}\n{proc.stderr}")
    return (proc.stderr + proc.stdout).strip()


def parse_v11_frames(proof_bytes: bytes) -> List[Tuple[int, int, int, int]]:
    """Return list of (frame_offset, rec_type, seq_idx, payload_len)."""
    assert proof_bytes[:8] == b"VLUPRF\x01\x01"
    record_count = struct.unpack_from("<I", proof_bytes, 44)[0]
    body_len = struct.unpack_from("<Q", proof_bytes, 48)[0]
    assert len(proof_bytes) == 56 + body_len + 40
    frames = []
    pos = 56
    end = 56 + body_len
    while pos < end:
        rec_type, _flags, seq_idx, plen = struct.unpack_from("<HHII", proof_bytes, pos)
        frames.append((pos, rec_type, seq_idx, plen))
        pos += 12 + plen
    assert pos == end and len(frames) == record_count
    return frames


def parse_v11_statement_offsets(stmt_bytes: bytes) -> dict:
    """Locate byte offsets of token_ids, targets, loss_mean_q, and boundary decls in VLUSTM v1.1."""
    assert stmt_bytes[:8] == b"VLUSTM\x01\x01"
    pos = 8 + 4 + 2 + 2 + 4
    L, _ls, B, S, D, FF, H, HD, R, V = struct.unpack_from("<10I", stmt_bytes, pos)
    pos += 40
    pos += 12 + 8 + 8 + 32  # numeric_spec, Q, QP, rms_eps, attn_scale, rope_theta, model_digest
    rev_len = struct.unpack_from("<I", stmt_bytes, pos)[0]
    pos += 4 + rev_len
    T = B * S
    tok_off = pos
    pos += 4 * T
    tgt_off = pos
    pos += 4 * T
    loss_off = pos
    pos += 8
    bcount = struct.unpack_from("<I", stmt_bytes, pos)[0]
    pos += 4
    boundaries = []
    for _ in range(bcount):
        bstart = pos
        tid, role, layer, layout, lr, lc, pr, pc = struct.unpack_from("<IHHB3xIIII", stmt_bytes, pos)
        # TensorMeta serialized size: u32+u16+u16+u8+3pad+4*u32 = 28 bytes;
        # followed immediately by pr (= phys_rows) 96-byte affine G1 points.
        rcount = pr
        rows_off = pos + 28
        pos = rows_off + 96 * rcount
        boundaries.append((tid, role, bstart, rows_off, rcount, pos))
    assert pos == len(stmt_bytes)
    return {
        "tok_off": tok_off,
        "tgt_off": tgt_off,
        "loss_off": loss_off,
        "boundaries": boundaries,
        "L": L,
        "V": V,
    }


def run_tamper_suite(verifier: str, stmt_bytes: bytes, proof_bytes: bytes, tmp: Path) -> int:
    sinfo = parse_v11_statement_offsets(stmt_bytes)
    frames = parse_v11_frames(proof_bytes)
    base_stmt = tmp / "tamper_base.vlustm"
    base_proof = tmp / "tamper_base.vluprf"
    base_stmt.write_bytes(stmt_bytes)
    base_proof.write_bytes(proof_bytes)

    pending_cases = []

    def check_reject(name: str, s_b: bytes, p_b: bytes):
        pending_cases.append((name, s_b, p_b))

    # 1. Statement-level semantic tampers
    # 1a. Mutate token_id[0]
    sb = bytearray(stmt_bytes)
    tok0 = struct.unpack_from("<I", sb, sinfo["tok_off"])[0]
    struct.pack_into("<I", sb, sinfo["tok_off"], (tok0 + 1) % sinfo["V"])
    check_reject("stmt_token_id", bytes(sb), proof_bytes)

    # 1b. Mutate target[0]
    sb = bytearray(stmt_bytes)
    tgt0 = struct.unpack_from("<I", sb, sinfo["tgt_off"])[0]
    struct.pack_into("<I", sb, sinfo["tgt_off"], (tgt0 + 1) % sinfo["V"])
    check_reject("stmt_target", bytes(sb), proof_bytes)

    # 1c. Mutate loss_mean_q
    sb = bytearray(stmt_bytes)
    lq = struct.unpack_from("<q", sb, sinfo["loss_off"])[0]
    struct.pack_into("<q", sb, sinfo["loss_off"], lq + 1)
    check_reject("stmt_loss_mean_q", bytes(sb), proof_bytes)

    # 1d. Swap H[0] and H[1] row commitments (same size), plus W_EMBED/W_LM_HEAD/GH[1]/dA[0]/dB[1]
    by_tid = {b[0]: b for b in sinfo["boundaries"]}
    L = sinfo["L"]
    for label, tid in [
        ("stmt_W_EMBED", 0),
        ("stmt_W_LM_HEAD", 2),
        ("stmt_H0", 3),
        ("stmt_H1", 4),
        ("stmt_GH1", 4 + L + 1),
        ("stmt_LOSS_MEAN", 5 + 2 * L),
        ("stmt_dA0", 6 + 2 * L + 11),
        ("stmt_dB1", 6 + 2 * L + 13 + 12),
    ]:
        sb = bytearray(stmt_bytes)
        _, _, _, roff, rcount, _ = by_tid[tid]
        # Flip LSB of first row commitment x-coord
        sb[roff + 47] ^= 0x01
        check_reject(label, bytes(sb), proof_bytes)

    # 2. Proof header, footer, truncation, trailing byte
    pb = bytearray(proof_bytes)
    pb[4] ^= 0x01
    check_reject("proof_header_magic", stmt_bytes, bytes(pb))

    pb = bytearray(proof_bytes)
    pb[20] ^= 0x01
    check_reject("proof_header_stmt_sha", stmt_bytes, bytes(pb))

    pb = bytearray(proof_bytes)
    pb[-40] ^= 0x01
    check_reject("proof_footer_magic", stmt_bytes, bytes(pb))

    pb = bytearray(proof_bytes)
    pb[-1] ^= 0x01
    check_reject("proof_footer_digest", stmt_bytes, bytes(pb))

    check_reject("proof_truncated_1b", stmt_bytes, proof_bytes[:-1])
    check_reject("proof_trailing_1b", stmt_bytes, proof_bytes + b"\x00")

    # 3. Structural framing tampers (missing frame, duplicate frame, reordered frames)
    f0_off, _, _, f0_len = frames[0]
    f1_off, _, _, f1_len = frames[1]
    f2_off, _, _, f2_len = frames[2]
    f0_bytes = proof_bytes[f0_off:f0_off + 12 + f0_len]
    f1_bytes = proof_bytes[f1_off:f1_off + 12 + f1_len]
    f2_bytes = proof_bytes[f2_off:f2_off + 12 + f2_len]

    def rebuild_proof(new_body: bytes, new_rc: int) -> bytes:
        hdr = bytearray(proof_bytes[:56])
        struct.pack_into("<I", hdr, 44, new_rc)
        struct.pack_into("<Q", hdr, 48, len(new_body))
        return bytes(hdr) + new_body + proof_bytes[-40:]

    # Missing last frame
    last_off = frames[-1][0]
    check_reject("missing_last_frame", stmt_bytes, rebuild_proof(proof_bytes[56:last_off], len(frames) - 1))
    # Duplicate first frame
    check_reject("duplicate_first_frame", stmt_bytes, rebuild_proof(f0_bytes + proof_bytes[56:-40], len(frames) + 1))
    # Swap frame 1 and frame 2
    swapped_body = f0_bytes + f2_bytes + f1_bytes + proof_bytes[f2_off + 12 + f2_len:-40]
    check_reject("reordered_frames_1_2", stmt_bytes, rebuild_proof(swapped_body, len(frames)))

    # 4. 1-bit flip in EVERY distinct record type (including single-limb AND two-limb 0x0A!)
    seen_tags = set()
    for foff, rtype, seq, plen in frames:
        tag = f"rec_0x{rtype:02x}"
        if rtype == 0x0A:
            scale_s = struct.unpack_from("<I", proof_bytes, foff + 12 + 8)[0]
            tag = f"rec_0x0a_scale{scale_s}"
        if tag in seen_tags:
            continue
        seen_tags.add(tag)
        pb = bytearray(proof_bytes)
        mid = foff + 12 + (plen // 2)
        pb[mid] ^= 0x01
        check_reject(f"flip_{tag}_seq{seq}", stmt_bytes, bytes(pb))

    # Confirm we hit every v1.1 record type present in S2 (including 0x0B, 0x0D, and 2-limb 0x0A)!
    expected_tags = {
        "rec_0x01", "rec_0x03", "rec_0x05", "rec_0x06", "rec_0x07",
        "rec_0x08", "rec_0x09", "rec_0x0a_scale65536", "rec_0x0a_scale1048576",
        "rec_0x0b", "rec_0x0c", "rec_0x0d",
    }
    missing = expected_tags - seen_tags
    if missing:
        raise RuntimeError(f"Tamper suite did not observe record types: {sorted(missing)}")

    def run_one(idx_item):
        idx, (cname, s_b, p_b) = idx_item
        sp = tmp / f"t_{idx}.vlustm"
        pp = tmp / f"t_{idx}.vluprf"
        sp.write_bytes(s_b)
        pp.write_bytes(p_b)
        try:
            verify_cpu(verifier, sp, pp, no_batch=False, expect_rc=2, label=f"tamper:{cname}")
        finally:
            sp.unlink(missing_ok=True)
            pp.unlink(missing_ok=True)
        return cname

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, item) for item in enumerate(pending_cases)]
        for fut in as_completed(futs):
            fut.result()
    return len(pending_cases)


def run_case(prover: str, verifier: str, name: str, cfg: dict, token_ids: List[int], targets: List[int],
             run_tamper: bool, run_determinism: bool, run_synth: bool) -> None:
    with tempfile.TemporaryDirectory(prefix=f"verilora_s2_{name}_") as td:
        tmp = Path(td)
        wdir = tmp / "weights"
        wdir.mkdir()
        digest = generate_test_weights(wdir, cfg, seed=20261211 + cfg["D"])

        odir = tmp / "oracle"
        stmt1 = tmp / f"{name}_1.vlustm"
        proof1 = tmp / f"{name}_1.vluprf"
        tjson1 = tmp / f"{name}_1.json"

        tok_csv = ",".join(str(x) for x in token_ids)
        tgt_csv = ",".join(str(x) for x in targets)

        base_cmd = [
            prover, "--v11",
            "--num-layers", str(cfg["L"]),
            "--batch-size", str(cfg["B"]),
            "--seq-len", str(cfg["S"]),
            "--hidden-dim", str(cfg["D"]),
            "--ffn-dim", str(cfg["FF"]),
            "--num-heads", str(cfg["H"]),
            "--head-dim", str(cfg["HD"]),
            "--lora-rank", str(cfg["R"]),
            "--vocab-size", str(cfg["V"]),
            "--tokens", tok_csv,
            "--targets", tgt_csv,
            "--weight-dir", str(wdir),
            "--model-digest", digest,
            "--model-revision", f"e2e-{name}",
        ]
        p1 = run_cmd(
            base_cmd + ["--statement", str(stmt1), "--proof", str(proof1),
                        "--timing-json", str(tjson1), "--dump-oracle-dir", str(odir)],
            expect_rc=0, label=f"prove_{name}_1"
        )
        print(p1.stdout.strip(), flush=True)

        # Tier-1 exact 0-diff integer oracle check
        oracle = run_exact_int_oracle(wdir, cfg, token_ids, targets)
        ometa = json.loads((odir / "oracle_meta.json").read_text())
        if int(ometa["loss_mean_q"]) != oracle["loss_mean_q"]:
            raise RuntimeError(f"[{name}] loss_mean_q mismatch: gpu={ometa['loss_mean_q']} oracle={oracle['loss_mean_q']}")
        for l in range(cfg["L"] + 1):
            g_h = np.fromfile(odir / f"H_{l}.i64", dtype="<i8").reshape(oracle["H"][l].shape)
            g_gh = np.fromfile(odir / f"GH_{l}.i64", dtype="<i8").reshape(oracle["GH"][l].shape)
            if not np.array_equal(g_h, oracle["H"][l]):
                raise RuntimeError(f"[{name}] H[{l}] max_abs_diff={np.max(np.abs(g_h - oracle['H'][l]))}")
            if not np.array_equal(g_gh, oracle["GH"][l]):
                raise RuntimeError(f"[{name}] GH[{l}] max_abs_diff={np.max(np.abs(g_gh - oracle['GH'][l]))}")
        for l in range(cfg["L"]):
            g_da = np.fromfile(odir / f"dA_{l}.i64", dtype="<i8").reshape(oracle["dA"][l].shape)
            g_db = np.fromfile(odir / f"dB_{l}.i64", dtype="<i8").reshape(oracle["dB"][l].shape)
            if not np.array_equal(g_da, oracle["dA"][l]):
                raise RuntimeError(f"[{name}] dA[{l}] max_abs_diff={np.max(np.abs(g_da - oracle['dA'][l]))}")
            if not np.array_equal(g_db, oracle["dB"][l]):
                raise RuntimeError(f"[{name}] dB[{l}] max_abs_diff={np.max(np.abs(g_db - oracle['dB'][l]))}")
        print(f"S2_ORACLE_0DIFF_ACCEPT case={name} loss_mean_q={oracle['loss_mean_q']}", flush=True)

        # Pure-CPU verify (both batched and --no-batch-ipa)
        v_batch = verify_cpu(verifier, stmt1, proof1, no_batch=False, expect_rc=0, label=f"verify_{name}_batch")
        print(v_batch, flush=True)
        v_nobatch = verify_cpu(verifier, stmt1, proof1, no_batch=True, expect_rc=0, label=f"verify_{name}_nobatch")
        print(v_nobatch, flush=True)

        if run_determinism:
            stmt2 = tmp / f"{name}_2.vlustm"
            proof2 = tmp / f"{name}_2.vluprf"
            run_cmd(base_cmd + ["--statement", str(stmt2), "--proof", str(proof2)],
                    expect_rc=0, label=f"prove_{name}_2")
            if stmt1.read_bytes() != stmt2.read_bytes() or proof1.read_bytes() != proof2.read_bytes():
                raise RuntimeError(f"[{name}] 2x determinism byte mismatch!")
            print(f"S2_DETERMINISM_2X_ACCEPT case={name}", flush=True)

        if run_synth:
            stmt_s = tmp / f"{name}_synth.vlustm"
            proof_s = tmp / f"{name}_synth.vluprf"
            synth_cmd = [
                prover, "--v11",
                "--num-layers", str(cfg["L"]),
                "--batch-size", str(cfg["B"]),
                "--seq-len", str(cfg["S"]),
                "--hidden-dim", str(cfg["D"]),
                "--ffn-dim", str(cfg["FF"]),
                "--num-heads", str(cfg["H"]),
                "--head-dim", str(cfg["HD"]),
                "--lora-rank", str(cfg["R"]),
                "--vocab-size", str(cfg["V"]),
                "--tokens", tok_csv,
                "--targets", tgt_csv,
                "--statement", str(stmt_s),
                "--proof", str(proof_s),
            ]
            run_cmd(synth_cmd, expect_rc=0, label=f"prove_{name}_synth")
            verify_cpu(verifier, stmt_s, proof_s, no_batch=False, expect_rc=0, label=f"verify_{name}_synth")
            print(f"S2_SYNTH_MODE_ACCEPT case={name}", flush=True)

        if run_tamper:
            # Verify CLI output-path aliasing rejections (zero GPU work; fails before init),
            # including non-existent multi-level parent directory spellings (`./` and `..`).
            ne_dir = tmp / "not_yet_created" / "oracle"
            sym_real = tmp / "sym_target_root" / "deep"
            sym_real.mkdir(parents=True, exist_ok=True)
            sym_link = tmp / "link_to_deep"
            if not sym_link.exists() and not sym_link.is_symlink():
                sym_link.symlink_to(sym_real)
            hardlink_weight = tmp / "hl_embed.bin"
            if not hardlink_weight.exists():
                os.link(wdir / "embed_tokens.weight-int.bin", hardlink_weight)
            for alias_name, stmt_arg, proof_arg, extra, expect_substr in [
                ("timing_aliases_stmt", str(stmt1), str(proof1), ["--timing-json", str(stmt1)], "distinct"),
                ("timing_aliases_proof", str(stmt1), str(proof1), ["--timing-json", str(proof1)], "distinct"),
                ("nonexistent_dot_alias",
                 str(stmt1), str(ne_dir / "proof.vluprf"),
                 ["--timing-json", f"{tmp}/not_yet_created/./oracle/proof.vluprf"], "distinct"),
                ("nonexistent_dotdot_alias",
                 str(ne_dir / "stmt.vlustm"), str(proof1),
                 ["--timing-json", f"{tmp}/not_yet_created/sub/../oracle/stmt.vlustm"], "distinct"),
                ("symlink_then_dotdot_stmt_proof",
                 str(tmp / "sym_target_root" / "oracle_new" / "shared.bin"),
                 f"{sym_link}/../oracle_new/shared.bin",
                 [], "distinct"),
                ("symlink_then_dotdot_timing",
                 str(stmt1),
                 str(tmp / "sym_target_root" / "oracle_new" / "p.vluprf"),
                 ["--timing-json", f"{sym_link}/../oracle_new/p.vluprf"], "distinct"),
                ("oracle_collides_timing",
                 str(stmt1), str(proof1),
                 ["--dump-oracle-dir", str(tmp / "oc"),
                  "--timing-json", f"{tmp}/./oc/oracle_meta.json"], "collides"),
                ("timing_collides_weight_dir",
                 str(stmt1), str(proof1),
                 ["--weight-dir", str(wdir), "--model-digest", "11" * 32,
                  "--timing-json", str(wdir / "embed_tokens.weight-int.bin")], "weight-dir"),
                ("timing_collides_weight_hardlink",
                 str(stmt1), str(proof1),
                 ["--weight-dir", str(wdir), "--model-digest", "11" * 32,
                  "--timing-json", str(hardlink_weight)], "weight-dir"),
            ]:
                bad_cmd = [
                    prover, "--v11",
                    "--num-layers", str(cfg["L"]), "--batch-size", str(cfg["B"]), "--seq-len", str(cfg["S"]),
                    "--hidden-dim", str(cfg["D"]), "--ffn-dim", str(cfg["FF"]), "--num-heads", str(cfg["H"]),
                    "--head-dim", str(cfg["HD"]), "--lora-rank", str(cfg["R"]), "--vocab-size", str(cfg["V"]),
                    "--statement", stmt_arg, "--proof", proof_arg,
                ] + extra
                proc = run_cmd(bad_cmd, expect_rc=2, label=f"cli_alias:{alias_name}")
                if "ERR_IO" not in proc.stderr or expect_substr not in proc.stderr:
                    raise RuntimeError(
                        f"[cli_alias:{alias_name}] expected ERR_IO + '{expect_substr}', got: {proc.stderr}"
                    )
            n_cases = run_tamper_suite(verifier, stmt1.read_bytes(), proof1.read_bytes(), tmp)
            print(f"S2_TAMPER_SUITE_ACCEPT case={name} cases={n_cases}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prover", default="build/verilora-prove-unit")
    ap.add_argument("--verifier", default="build/verilora-verify-unit")
    ap.add_argument("--tiny-only", action="store_true")
    ap.add_argument("--mid-only", action="store_true")
    args = ap.parse_args()

    if not args.mid_only:
        tiny_cfg = dict(L=2, B=1, S=8, D=64, FF=176, H=2, HD=32, R=4, V=200)
        # Explicit repeated token_ids (5, 42) and boundary token (199 = V-1)
        tiny_toks = [5, 199, 5, 0, 42, 42, 128, 7]
        tiny_tgts = [199, 5, 0, 42, 42, 128, 7, 13]
        run_case(args.prover, args.verifier, "tiny2", tiny_cfg, tiny_toks, tiny_tgts,
                 run_tamper=True, run_determinism=True, run_synth=True)

    if not args.tiny_only:
        mid_cfg = dict(L=2, B=1, S=64, D=256, FF=688, H=4, HD=64, R=8, V=1000)
        mid_toks = [(i * 17 + 5) % 1000 for i in range(64)]
        mid_toks[3] = mid_toks[0]  # explicit repeat
        mid_tgts = [(i * 23 + 11) % 1000 for i in range(64)]
        run_case(args.prover, args.verifier, "mid2", mid_cfg, mid_toks, mid_tgts,
                 run_tamper=False, run_determinism=False, run_synth=False)

    print("UNIT_S2_E2E_ALL_ACCEPT")


if __name__ == "__main__":
    main()
