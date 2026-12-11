#!/usr/bin/env python3
"""
Stage S2 Real-Weight Range Scanner (T2.3) & PyTorch FP64/FP32/BF16 Reference Comparator (T2.6)
for princeton-nlp/Sheared-LLaMA-1.3B (24 layers, D=2048, FF=5504, H=H_kv=16, HD=128, V=32000).

Uses bit-exact split-FP64 int64 matmul on A100 GPU (verified 0-diff against exact Python ints)
to scan S in {64, 128, 256, 512} across all 24 real layers + 32k lm_head + cross-entropy loss.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

Q = 65536
Q_F = float(Q)
D_MODEL = 2048
FF_DIM = 5504
NUM_LAYERS = 24
NUM_HEADS = 16
HEAD_DIM = 128
VOCAB_SIZE = 32000
LORA_RANK = 8
RMS_EPS = 1e-5
ROPE_THETA = 10000.0
RMS_EPS_DEN_RAW = int(round(D_MODEL * (Q ** 2) * RMS_EPS))  # 87960930
PUB_RMS_TARGET = 4 * D_MODEL * (Q ** 4)
ATTN_SCALE_Q = int(round(Q / math.sqrt(HEAD_DIM)))  # 5793
EXPECTED_CKPT_SHA256 = "46bb5014c44a4273f86e9c5f6166c29719ad4ec1bcd935575d9c696dc2505673"

SAMPLE_TEXT = (
    "Zero-knowledge proofs for verifiable fine-tuning enable an auditor to verify "
    "that a service provider executed the agreed low-rank adaptation updates on a "
    "committed base model and committed training dataset without revealing proprietary "
    "base weights or private user data. In the unit-proof architecture, each model "
    "weight, activation, and gradient tensor is committed row by row with Hyrax style "
    "Pedersen commitments over BLS12-381. After all operands of a relation have been "
    "absorbed into the transcript, the verifier challenges are derived by hashing, and "
    "every claimed evaluation is opened with an inner product argument that a small "
    "standalone program can check on an ordinary processor.\n\n"
    "During each unit proof, the prover demonstrates exact fixed-point execution of "
    "token embedding lookup, twenty-four transformer layers with root-mean-square "
    "normalization, rotary positional embeddings, causal multi-head self-attention, "
    "SwiGLU feed-forward blocks, final normalization, vocabulary projection, and "
    "cross-entropy loss, followed by complete backpropagation down to per-layer LoRA "
    "gradients dA and dB. Matrix relations use multilinear sumcheck, elementwise "
    "products use Hadamard sumcheck, fixed-point divisions use quotient-remainder "
    "rescaling with bounded remainders, and nonlinear operators such as softmax "
    "exponentials, SiLU activations, SiLU derivatives, and log-sum-exp denominators "
    "use segmented lookup tables with proven domain coverage and tight error bounds.\n\n"
    "Evaluating real pretrained weights across sequence lengths 64, 128, 256, and 512 "
    "is essential because real attention logit spreads, MLP gate activations, and "
    "vocabulary logit ranges can vastly exceed synthetic unit-test bounds. Recording "
    "every operator minimum, maximum, overflow count, and first out-of-domain coordinate "
    "under deterministic integer execution ensures that both the training kernel and "
    "the proof backend share a single bit-exact numeric specification whose forward "
    "activations, scalar loss, and LoRA gradients closely track double-precision "
    "floating-point ground truth.\n\n"
) * 8


def c_llround_np(arr: np.ndarray) -> np.ndarray:
    """Exact C99 llround (half-away-from-zero) for float64 arrays -> int64."""
    return np.where(arr >= 0.0, np.floor(arr + 0.5), np.ceil(arr - 0.5)).astype(np.int64)


def c_llround_scalar(x: float) -> int:
    return int(math.floor(x + 0.5) if x >= 0.0 else math.ceil(x - 0.5))


def centered_div_t(x: torch.Tensor, scale: int) -> torch.Tensor:
    """Exact floor((x + scale//2) / scale) for signed int64 tensor."""
    return torch.div(x + (scale // 2), scale, rounding_mode="floor")


def exact_int64_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    100% bit-exact signed int64 matmul on CUDA via 16-bit split IEEE-754 float64.
    Explicitly raises RuntimeError (never skipped under -O) if any partial dot product reaches 2^52.
    """
    if a.dtype != torch.int64 or b.dtype != torch.int64:
        raise TypeError(f"exact_int64_matmul requires int64 tensors, got {a.dtype}, {b.dtype}")
    K = a.shape[-1]
    a_hi = a >> 16
    a_lo = a - (a_hi << 16)
    b_hi = b >> 16
    b_lo = b - (b_hi << 16)

    max_ah = int(a_hi.abs().max().item()) if a.numel() else 0
    max_bh = int(b_hi.abs().max().item()) if b.numel() else 0
    max_al = 65535
    max_bl = 65535
    limit = 1 << 52
    if (K * max_ah * max_bh >= limit or
        K * max_ah * max_bl >= limit or
        K * max_al * max_bh >= limit or
        K * max_al * max_bl >= limit):
        # Fallback to 3-limb split (16-bit each) on float64 if inputs are unusually huge
        a0 = a & 0xFFFF
        a1 = (a >> 16) & 0xFFFF
        a2 = a >> 32
        b0 = b & 0xFFFF
        b1 = (b >> 16) & 0xFFFF
        b2 = b >> 32
        af = [a0.to(torch.float64), a1.to(torch.float64), a2.to(torch.float64)]
        bf = [b0.to(torch.float64), b1.to(torch.float64), b2.to(torch.float64)]
        out = torch.zeros(a.shape[:-1] + (b.shape[-1],), dtype=torch.int64, device=a.device)
        for i in range(3):
            for j in range(3):
                if i + j >= 4:
                    continue
                p = torch.matmul(af[i], bf[j])
                if p.numel() != 0 and float(p.abs().max().item()) >= float(limit):
                    raise OverflowError(
                        f"3-limb split exceeded exact fp64 bound at ({i},{j})"
                    )
                out = out + (p.to(torch.int64) << (16 * (i + j)))
        return out

    ah_f = a_hi.to(torch.float64)
    al_f = a_lo.to(torch.float64)
    bh_f = b_hi.to(torch.float64)
    bl_f = b_lo.to(torch.float64)

    p_hh = torch.matmul(ah_f, bh_f).to(torch.int64)
    p_hl = torch.matmul(ah_f, bl_f).to(torch.int64)
    p_lh = torch.matmul(al_f, bh_f).to(torch.int64)
    p_ll = torch.matmul(al_f, bl_f).to(torch.int64)
    return (p_hh << 32) + ((p_hl + p_lh) << 16) + p_ll


def selftest_exact_matmul(device: torch.device) -> None:
    rng = np.random.default_rng(12345)
    a_np = rng.integers(-(1 << 26), 1 << 26, size=(17, 513), dtype=np.int64)
    b_np = rng.integers(-(1 << 19), 1 << 19, size=(513, 19), dtype=np.int64)
    ref = a_np @ b_np
    got = exact_int64_matmul(
        torch.from_numpy(a_np).to(device),
        torch.from_numpy(b_np).to(device),
    ).cpu().numpy()
    if not np.array_equal(ref, got):
        raise RuntimeError(f"exact_int64_matmul mismatch! max diff={np.max(np.abs(ref - got))}")


def build_tables(device: torch.device) -> Dict[str, torch.Tensor]:
    # 2-segment exp tables
    d0 = np.arange(4096, dtype=np.float64)
    exp_lo = c_llround_np(Q_F * np.exp(-d0 / Q_F))
    d1_16k = np.arange(16384, dtype=np.float64)
    exp_hi_16k = c_llround_np(Q_F * np.exp(-4096.0 * d1_16k / Q_F))

    # Midpoint SiLU / SiLU_GRAD / Q8 SiLU_HESS covering [-128, +128) with N=32768, h=512 (dx = 2^-7)
    q_idx = np.arange(32768, dtype=np.float64)
    xm = (-8388608.0 + 512.0 * q_idx + 256.0) / Q_F
    sig = 1.0 / (1.0 + np.exp(-xm))
    silu_mid = c_llround_np(Q_F * xm * sig)
    silu_grad_mid = c_llround_np(Q_F * sig * (1.0 + xm * (1.0 - sig)))
    silu_hess_mid = c_llround_np(512.0 * sig * (1.0 - sig) * (2.0 + xm * (1.0 - 2.0 * sig)))

    # Unique floor + midpoint log(den) tables
    e_idx = np.arange(16, dtype=np.float64)
    log_exp_16 = c_llround_np(Q_F * e_idx * math.log(2.0))
    m_idx = np.arange(32768, dtype=np.float64)
    log_mant_mid = c_llround_np(Q_F * np.log((32768.0 + m_idx + 0.5) / 32768.0))
    log_mant_floor = c_llround_np(Q_F * np.log((32768.0 + m_idx) / 32768.0))

    raw = {
        "exp_lo_4096": exp_lo,
        "exp_hi_16384": exp_hi_16k,
        "silu_mid_32768": silu_mid,
        "silu_grad_mid_32768": silu_grad_mid,
        "silu_hess_mid_32768": silu_hess_mid,
        "log_exp_16": log_exp_16,
        "log_mant_mid_32768": log_mant_mid,
        "log_mant_floor_32768": log_mant_floor,
    }
    hashes = {
        k: hashlib.sha256(v.astype("<i4").tobytes()).hexdigest()
        for k, v in raw.items()
    }
    tensors = {k: torch.from_numpy(v).to(device) for k, v in raw.items()}
    return tensors, hashes


def build_rope(S: int, device: torch.device):
    half = HEAD_DIM // 2
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM))
    pos = np.arange(S, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    cos_f = np.cos(ang)
    sin_f = np.sin(ang)
    cos_q = torch.from_numpy(c_llround_np(cos_f * Q_F)).to(device)
    sin_q = torch.from_numpy(c_llround_np(sin_f * Q_F)).to(device)
    return cos_f, sin_f, cos_q, sin_q


def op_rope_q16(x_td: torch.Tensor, cos_q: torch.Tensor, sin_q: torch.Tensor, S: int, fwd: bool) -> torch.Tensor:
    half = HEAD_DIM // 2
    x4 = x_td.view(1, S, NUM_HEADS, HEAD_DIM)
    x0 = x4[..., :half]
    x1 = x4[..., half:]
    c = cos_q[None, :, None, :]
    s = sin_q[None, :, None, :]
    if fwd:
        o0 = centered_div_t(x0 * c - x1 * s, Q)
        o1 = centered_div_t(x1 * c + x0 * s, Q)
    else:
        o0 = centered_div_t(x0 * c + x1 * s, Q)
        o1 = centered_div_t(x1 * c - x0 * s, Q)
    return torch.cat([o0, o1], dim=-1).view(S, D_MODEL)


def op_rms_inv_sqrt_batch(x_td: torch.Tensor, tracker: dict, tag: str) -> torch.Tensor:
    """Exact algebraic quadratic-bracket RMSNorm inverse-sqrt per row (matches C++ & Python exact oracle)."""
    # Compute exact sum of squares per row in Python int to guarantee zero int64 overflow
    x_cpu = x_td.cpu().numpy()
    T = x_cpu.shape[0]
    invs = np.empty(T, dtype=np.int64)
    max_den = 0
    min_den = (1 << 128)
    max_uinv = 0
    for t in range(T):
        row = x_cpu[t]
        sq_sum = sum(int(v) * int(v) for v in row.tolist())
        den = sq_sum + RMS_EPS_DEN_RAW
        if den > max_den:
            max_den = den
        if den < min_den:
            min_den = den
        if not (0 < den < (1 << 64)):
            raise OverflowError(f"RMSNorm den overflow at {tag} t={t}: {den}")
        inv_f = (Q_F * Q_F * math.sqrt(float(D_MODEL))) / math.sqrt(float(den))
        rinv = max(1, c_llround_scalar(inv_f))
        while rinv > 1 and ((2 * rinv - 1) ** 2) * den > PUB_RMS_TARGET:
            rinv -= 1
        while ((2 * rinv + 1) ** 2) * den < PUB_RMS_TARGET:
            rinv += 1
        if not (rinv < (1 << 32)):
            raise OverflowError(f"RMSNorm uinv overflow at {tag} t={t}: {rinv}")
        if not (((2 * rinv - 1) ** 2) * den <= PUB_RMS_TARGET <= ((2 * rinv + 1) ** 2) * den):
            raise RuntimeError(f"RMSNorm bracket violated at {tag} t={t}")
        invs[t] = rinv
        if rinv > max_uinv:
            max_uinv = rinv
    tracker[tag] = {
        "min_den": int(min_den),
        "max_den": int(max_den),
        "max_den_bits": int(max_den).bit_length(),
        "max_uinv": int(max_uinv),
        "max_uinv_bits": int(max_uinv).bit_length(),
    }
    return torch.from_numpy(invs).to(x_td.device)


def op_rms_fwd_q16(x: torch.Tensor, gamma: torch.Tensor, tracker: dict, tag: str):
    inv = op_rms_inv_sqrt_batch(x, tracker, tag)
    x_inv = centered_div_t(x * inv[:, None], Q)
    y = centered_div_t(x_inv * gamma[None, :], Q)
    return y, inv


def op_rms_bwd_q16(x: torch.Tensor, gamma: torch.Tensor, inv: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    gw = centered_div_t(dy * gamma[None, :], Q)
    dt = centered_div_t(gw * x, Q)
    dot = dt.sum(dim=-1)
    dm = centered_div_t(dot, D_MODEL)
    first = centered_div_t(gw * inv[:, None], Q)
    inv2 = centered_div_t(inv * inv, Q)
    inv3 = centered_div_t(inv2 * inv, Q)
    x_inv3 = centered_div_t(x * inv3[:, None], Q)
    second = centered_div_t(x_inv3 * dm[:, None], Q)
    return first - second


def op_exp_2seg_q16(neg_sh: torch.Tensor, tables: Dict[str, torch.Tensor], max_d1: int) -> Tuple[torch.Tensor, dict]:
    mn = int(neg_sh.min().item())
    mx = int(neg_sh.max().item())
    v1_ovf = int((neg_sh > 8191).sum().item())
    s2_4k_ovf = int((neg_sh >= 4096 * 4096).sum().item())
    s2_16k_ovf = int((neg_sh >= 4096 * 16384).sum().item())
    stats = {
        "min_neg_sh": mn,
        "max_neg_sh": mx,
        "max_real_spread": mx / Q_F,
        "v1_0_overflows": v1_ovf,
        "s2_4k_overflows": s2_4k_ovf,
        "s2_16k_overflows": s2_16k_ovf,
        "count": int(neg_sh.numel()),
    }
    if not (mn >= 0 and mx < 4096 * max_d1):
        raise ValueError(f"EXP 2seg out of domain: [{mn}, {mx}] vs {4096 * max_d1}")
    d0 = neg_sh & 4095
    d1 = neg_sh >> 12
    e0 = tables["exp_lo_4096"][d0]
    e1 = tables["exp_hi_16384"][d1]
    return centered_div_t(e0 * e1, Q), stats


def op_log_den_unique_mid(den_vec: torch.Tensor, tables: Dict[str, torch.Tensor], mode: str = "mid") -> Tuple[torch.Tensor, dict]:
    """Unique floor decomposition den = 2^(e+1)*m + r, r in [0, 2^(e+1)-1], with midpoint or floor table."""
    den_cpu = den_vec.cpu().numpy().tolist()
    tbl_exp = tables["log_exp_16"].cpu().numpy()
    tbl_mant = (tables["log_mant_mid_32768"] if mode == "mid" else tables["log_mant_floor_32768"]).cpu().numpy()
    out = []
    max_ulp = 0.0
    max_e = 0
    for d in den_cpu:
        if not (Q <= d < (1 << 32)):
            raise ValueError(f"CE log den out of range: {d}")
        e = int(d).bit_length() - 17
        shift = e + 1
        m = int(d) >> shift
        r = int(d) - (m << shift)
        if not (0 <= e <= 15 and 32768 <= m <= 65535 and 0 <= r < (1 << shift)):
            raise RuntimeError(f"CE log decomposition invariant failed: d={d} e={e} m={m} r={r}")
        val = int(tbl_exp[e]) + int(tbl_mant[m - 32768])
        exact = Q_F * math.log(float(d) / Q_F)
        ulp = abs(val - exact)
        if ulp > max_ulp:
            max_ulp = ulp
        if e > max_e:
            max_e = e
        out.append(val)
    return torch.tensor(out, dtype=torch.int64, device=den_vec.device), {
        "min_den": int(min(den_cpu)),
        "max_den": int(max(den_cpu)),
        "max_e": max_e,
        "max_ulp_vs_fp64": max_ulp,
    }


def make_deterministic_lora(device: torch.device):
    """Deterministic non-zero LoRA A (R, D) and B (D, R) on v_proj for all 24 layers."""
    rng = np.random.default_rng(20261211)
    lora_q = []
    for _ in range(NUM_LAYERS):
        a_f = rng.normal(0.0, 0.02, size=(LORA_RANK, D_MODEL))
        b_f = rng.normal(0.0, 0.01, size=(D_MODEL, LORA_RANK))
        lora_q.append((
            torch.from_numpy(c_llround_np(a_f * Q_F)).to(device),
            torch.from_numpy(c_llround_np(b_f * Q_F)).to(device),
        ))
    return lora_q


def run_q16_full_model(
    weights_q: dict,
    lora_q: list,
    tables: Dict[str, torch.Tensor],
    token_ids: np.ndarray,
    targets: np.ndarray,
    S: int,
    device: torch.device,
    p_scale_bits: int = 16,
):
    T = S
    _, _, cos_q, sin_q = build_rope(S, device)
    causal_lower = torch.tril(torch.ones((S, S), dtype=torch.bool, device=device))

    rms_stats = {}
    attn_exp_layers = []
    silu_layers = []
    max_abs_act = 0

    tok_t = torch.from_numpy(token_ids.astype(np.int64)).to(device)
    tgt_t = torch.from_numpy(targets.astype(np.int64)).to(device)

    h = weights_q["embed"][tok_t]  # (T, D)
    H_snapshots = {0: h.detach().cpu().numpy().astype(np.float64) / Q_F}

    caches = []
    for l in range(NUM_LAYERS):
        lw = weights_q["layers"][l]
        A_q, B_q = lora_q[l]
        n1, inv1 = op_rms_fwd_q16(h, lw["g1"], rms_stats, f"L{l}.rms1")
        q = centered_div_t(exact_int64_matmul(n1, lw["wq"]), Q)
        k = centered_div_t(exact_int64_matmul(n1, lw["wk"]), Q)
        vbase = centered_div_t(exact_int64_matmul(n1, lw["wv"]), Q)
        low = centered_div_t(exact_int64_matmul(n1, A_q.t()), Q)
        delta = centered_div_t(exact_int64_matmul(low, B_q.t()), Q)
        v = vbase + delta

        qr = op_rope_q16(q, cos_q, sin_q, S, fwd=True)
        kr = op_rope_q16(k, cos_q, sin_q, S, fwd=True)

        qr_h = qr.view(S, NUM_HEADS, HEAD_DIM).permute(1, 0, 2).contiguous()  # (H, S, HD)
        kr_ht = kr.view(S, NUM_HEADS, HEAD_DIM).permute(1, 2, 0).contiguous()  # (H, HD, S)
        v_h = v.view(S, NUM_HEADS, HEAD_DIM).permute(1, 0, 2).contiguous()

        scores_raw = exact_int64_matmul(qr_h, kr_ht)
        scores = centered_div_t(scores_raw, Q)
        scores_s = centered_div_t(scores * ATTN_SCALE_Q, Q)

        # Causal max over valid entries only
        masked_s = scores_s.masked_fill(~causal_lower[None, :, :], -(1 << 60))
        row_max = masked_s.max(dim=-1, keepdim=True).values
        neg_sh_full = (row_max - scores_s).masked_fill(~causal_lower[None, :, :], 0)
        valid_neg_sh = (row_max - scores_s)[:, causal_lower]
        _, a_stats = op_exp_2seg_q16(valid_neg_sh, tables, max_d1=4096)
        attn_exp_layers.append(a_stats)

        d0 = neg_sh_full & 4095
        d1 = neg_sh_full >> 12
        exp_all = centered_div_t(tables["exp_lo_4096"][d0] * tables["exp_hi_16384"][d1], Q)
        exp_all = exp_all.masked_fill(~causal_lower[None, :, :], 0)
        den = exp_all.sum(dim=-1, keepdim=True)
        p = torch.div(exp_all * Q + (den >> 1), den, rounding_mode="floor")

        ctx_h = centered_div_t(exact_int64_matmul(p, v_h), Q)
        ctx = ctx_h.permute(1, 0, 2).contiguous().view(T, D_MODEL)
        attn_out = centered_div_t(exact_int64_matmul(ctx, lw["wo"]), Q)
        r1 = h + attn_out

        n2, inv2 = op_rms_fwd_q16(r1, lw["g2"], rms_stats, f"L{l}.rms2")
        up = centered_div_t(exact_int64_matmul(n2, lw["wup"]), Q)
        gate = centered_div_t(exact_int64_matmul(n2, lw["wgate"]), Q)

        g_min = int(gate.min().item())
        g_max = int(gate.max().item())
        silu_layers.append({
            "min_x_q": g_min,
            "max_x_q": g_max,
            "min_real": g_min / Q_F,
            "max_real": g_max / Q_F,
            "v1_0_overflows": int(((gate < -262144) | (gate >= 262144)).sum().item()),
            "s2_64_overflows": int(((gate < -4194304) | (gate >= 4194304)).sum().item()),
            "s2_128_overflows": int(((gate < -8388608) | (gate >= 8388608)).sum().item()),
            "count": int(gate.numel()),
        })
        if not (-8388608 <= g_min and g_max < 8388608):
            raise ValueError(f"SiLU overflow at L{l}: [{g_min}, {g_max}]")
        u_silu = gate + 8388608
        sq = u_silu >> 9
        sr = u_silu & 511
        s0 = tables["silu_mid_32768"][sq]
        g0 = tables["silu_grad_mid_32768"][sq]
        act = s0 + centered_div_t(g0 * (sr - 256), Q)

        hidden = centered_div_t(act * up, Q)
        mlp = centered_div_t(exact_int64_matmul(hidden, lw["wdown"]), Q)
        h_next = r1 + mlp

        cur_max = int(h_next.abs().max().item())
        if cur_max > max_abs_act:
            max_abs_act = cur_max

        caches.append((
            h.cpu(), n1.cpu(), inv1.cpu(), low.cpu(), qr_h.cpu(), kr_ht.cpu(),
            v_h.cpu(), p.cpu(), r1.cpu(), n2.cpu(), inv2.cpu(), up.cpu(),
            gate.cpu(), act.cpu(), hidden.cpu(),
        ))
        h = h_next
        if l + 1 in (1, 12, NUM_LAYERS):
            H_snapshots[l + 1] = h.detach().cpu().numpy().astype(np.float64) / Q_F

    # Final RMSNorm + 32k LM head + Cross-Entropy
    hf, invf = op_rms_fwd_q16(h, weights_q["norm_f"], rms_stats, "final.rms")
    logits = centered_div_t(exact_int64_matmul(hf, weights_q["lm_head"].t()), Q)  # (T, V)
    row_max_ce = logits.max(dim=-1, keepdim=True).values
    neg_sh_ce = row_max_ce - logits
    exp_ce, ce_exp_stats = op_exp_2seg_q16(neg_sh_ce, tables, max_d1=16384)
    den_ce = exp_ce.sum(dim=-1)  # (T,)
    log_den_mid, log_mid_stats = op_log_den_unique_mid(den_ce, tables, mode="mid")
    _, log_floor_stats = op_log_den_unique_mid(den_ce, tables, mode="floor")

    target_shifted = logits[torch.arange(T, device=device), tgt_t] - row_max_ce.squeeze(-1)
    loss_rows = log_den_mid - target_shifted
    loss_mean_q = int(centered_div_t(loss_rows.sum(), T).item())

    # CE backward (deferred 1/T): P_vocab at p_scale_bits (16 or 20)
    P_SCALE = 1 << p_scale_bits
    den_col = den_ce[:, None]
    p_ce = torch.div(exp_ce * P_SCALE + (den_col >> 1), den_col, rounding_mode="floor")
    one_hot = torch.zeros_like(p_ce)
    one_hot[torch.arange(T, device=device), tgt_t] = P_SCALE
    d_logits = p_ce - one_hot  # scaled by P_SCALE (unscaled by 1/T)

    # Backprop through lm_head & final RMSNorm -> gh in Q16 (unscaled by 1/T)
    d_hf = centered_div_t(exact_int64_matmul(d_logits, weights_q["lm_head"]), P_SCALE)
    gh = op_rms_bwd_q16(h, weights_q["norm_f"], invf, d_hf)

    dA_list = [None] * NUM_LAYERS
    dB_list = [None] * NUM_LAYERS
    max_abs_grad = int(gh.abs().max().item())

    for l in range(NUM_LAYERS - 1, -1, -1):
        lw = weights_q["layers"][l]
        A_q, B_q = lora_q[l]
        (h_c, n1_c, inv1_c, low_c, qr_h_c, kr_ht_c, v_h_c, p_c,
         r1_c, n2_c, inv2_c, up_c, gate_c, act_c, hidden_c) = caches[l]
        h_l = h_c.to(device)
        n1_l = n1_c.to(device)
        inv1_l = inv1_c.to(device)
        low_l = low_c.to(device)
        qr_h_l = qr_h_c.to(device)
        kr_ht_l = kr_ht_c.to(device)
        v_h_l = v_h_c.to(device)
        p_l = p_c.to(device)
        r1_l = r1_c.to(device)
        n2_l = n2_c.to(device)
        inv2_l = inv2_c.to(device)
        up_l = up_c.to(device)
        gate_l = gate_c.to(device)
        act_l = act_c.to(device)
        hidden_l = hidden_c.to(device)

        # MLP backward
        g_hidden = centered_div_t(exact_int64_matmul(gh, lw["wdown"].t()), Q)
        g_up = centered_div_t(g_hidden * act_l, Q)
        g_act = centered_div_t(g_hidden * up_l, Q)

        u_silu = gate_l + 8388608
        sq = u_silu >> 9
        sr = u_silu & 511
        g0 = tables["silu_grad_mid_32768"][sq]
        h0 = tables["silu_hess_mid_32768"][sq]
        silu_grad = g0 + centered_div_t(h0 * (sr - 256), 512)
        g_gate = centered_div_t(g_act * silu_grad, Q)

        g_n2 = (centered_div_t(exact_int64_matmul(g_up, lw["wup"].t()), Q) +
                centered_div_t(exact_int64_matmul(g_gate, lw["wgate"].t()), Q))
        g_r1_from_mlp = op_rms_bwd_q16(r1_l, lw["g2"], inv2_l, g_n2)
        g_r1 = gh + g_r1_from_mlp

        # Attention backward
        g_ctx = centered_div_t(exact_int64_matmul(g_r1, lw["wo"].t()), Q)
        g_ctx_h = g_ctx.view(S, NUM_HEADS, HEAD_DIM).permute(1, 0, 2).contiguous()

        g_p = centered_div_t(exact_int64_matmul(g_ctx_h, v_h_l.transpose(-1, -2)), Q)
        g_vh = centered_div_t(exact_int64_matmul(p_l.transpose(-1, -2), g_ctx_h), Q)
        dot_gp = centered_div_t((g_p * p_l).sum(dim=-1, keepdim=True), Q)
        g_scores_s = centered_div_t(p_l * (g_p - dot_gp), Q)
        g_scores = centered_div_t(g_scores_s * ATTN_SCALE_Q, Q)

        g_qrh = centered_div_t(exact_int64_matmul(g_scores, kr_ht_l.transpose(-1, -2)), Q)
        g_krht = centered_div_t(exact_int64_matmul(qr_h_l.transpose(-1, -2), g_scores), Q)

        g_qr = g_qrh.permute(1, 0, 2).contiguous().view(T, D_MODEL)
        g_kr = g_krht.permute(2, 0, 1).contiguous().view(T, D_MODEL)
        g_v = g_vh.permute(1, 0, 2).contiguous().view(T, D_MODEL)

        g_q = op_rope_q16(g_qr, cos_q, sin_q, S, fwd=False)
        g_k = op_rope_q16(g_kr, cos_q, sin_q, S, fwd=False)

        # LoRA gradients with deferred 1/T (two-stage centered_div: /Q then /T)
        dB_unscaled = centered_div_t(exact_int64_matmul(g_v.t(), low_l), Q)
        dB_q = centered_div_t(dB_unscaled, T)
        g_low = centered_div_t(exact_int64_matmul(g_v, B_q), Q)
        dA_unscaled = centered_div_t(exact_int64_matmul(g_low.t(), n1_l), Q)
        dA_q = centered_div_t(dA_unscaled, T)

        dA_list[l] = dA_q.cpu().numpy().astype(np.float64) / Q_F
        dB_list[l] = dB_q.cpu().numpy().astype(np.float64) / Q_F

        g_n1 = (centered_div_t(exact_int64_matmul(g_q, lw["wq"].t()), Q) +
                centered_div_t(exact_int64_matmul(g_k, lw["wk"].t()), Q) +
                centered_div_t(exact_int64_matmul(g_v, lw["wv"].t()), Q) +
                centered_div_t(exact_int64_matmul(g_low, A_q), Q))
        g_x_from_attn = op_rms_bwd_q16(h_l, lw["g1"], inv1_l, g_n1)
        gh = g_r1 + g_x_from_attn
        cur_g = int(gh.abs().max().item())
        if cur_g > max_abs_grad:
            max_abs_grad = cur_g

    return {
        "H": H_snapshots,
        "loss": loss_mean_q / Q_F,
        "loss_q": loss_mean_q,
        "dA": dA_list,
        "dB": dB_list,
        "stats": {
            "max_abs_act_real": max_abs_act / Q_F,
            "max_abs_grad_real": max_abs_grad / Q_F,
            "attn_exp_summary": {
                "global_max_neg_sh": max(x["max_neg_sh"] for x in attn_exp_layers),
                "global_max_real_spread": max(x["max_real_spread"] for x in attn_exp_layers),
                "total_v1_0_overflows": sum(x["v1_0_overflows"] for x in attn_exp_layers),
                "total_s2_4k_overflows": sum(x["s2_4k_overflows"] for x in attn_exp_layers),
                "total_s2_16k_overflows": sum(x["s2_16k_overflows"] for x in attn_exp_layers),
                "worst_layer": int(np.argmax([x["max_neg_sh"] for x in attn_exp_layers])),
            },
            "silu_summary": {
                "global_min_real": min(x["min_real"] for x in silu_layers),
                "global_max_real": max(x["max_real"] for x in silu_layers),
                "total_v1_0_overflows": sum(x["v1_0_overflows"] for x in silu_layers),
                "total_s2_64_overflows": sum(x["s2_64_overflows"] for x in silu_layers),
                "total_s2_128_overflows": sum(x["s2_128_overflows"] for x in silu_layers),
                "worst_layer": int(np.argmax([max(abs(x["min_real"]), abs(x["max_real"])) for x in silu_layers])),
            },
            "ce_exp": ce_exp_stats,
            "ce_log_mid": log_mid_stats,
            "ce_log_floor": log_floor_stats,
            "rms_max_den_bits": max(v["max_den_bits"] for v in rms_stats.values()),
            "rms_max_uinv_bits": max(v["max_uinv_bits"] for v in rms_stats.values()),
        },
    }


def run_torch_ref(
    weights_f: dict,
    lora_f: list,
    token_ids: np.ndarray,
    targets: np.ndarray,
    S: int,
    dtype: torch.dtype,
    device: torch.device,
    all_layers: bool = False,
):
    T = S
    cos_f, sin_f, _, _ = build_rope(S, device)
    cos_t = torch.tensor(cos_f, dtype=dtype, device=device)
    sin_t = torch.tensor(sin_f, dtype=dtype, device=device)
    cos_full = torch.cat([cos_t, cos_t], dim=-1)[None, :, None, :]
    sin_fwd = torch.cat([-sin_t, sin_t], dim=-1)[None, :, None, :]
    half = HEAD_DIM // 2

    def apply_rope(x_td):
        x4 = x_td.view(1, S, NUM_HEADS, HEAD_DIM)
        paired = torch.cat([x4[..., half:], x4[..., :half]], dim=-1)
        return (x4 * cos_full + paired * sin_fwd).view(T, D_MODEL)

    def rms_norm(x, g):
        var = torch.mean(x * x, dim=-1, keepdim=True)
        return (x * torch.rsqrt(var + torch.tensor(RMS_EPS, dtype=dtype, device=device))) * g

    tok_t = torch.from_numpy(token_ids.astype(np.int64)).to(device)
    tgt_t = torch.from_numpy(targets.astype(np.int64)).to(device)
    causal_mask = torch.triu(torch.ones((S, S), dtype=torch.bool, device=device), diagonal=1)
    attn_scale = torch.tensor(1.0 / math.sqrt(float(HEAD_DIM)), dtype=dtype, device=device)

    h = weights_f["embed"].to(dtype=dtype, device=device)[tok_t]
    H_snapshots = {0: h.detach().to(torch.float64).cpu().numpy()}
    A_params = []
    B_params = []

    for l in range(NUM_LAYERS):
        lw = weights_f["layers"][l]
        A = lora_f[l][0].to(dtype=dtype, device=device).detach().requires_grad_(True)
        B_w = lora_f[l][1].to(dtype=dtype, device=device).detach().requires_grad_(True)
        A_params.append(A)
        B_params.append(B_w)

        n1 = rms_norm(h, lw["g1"].to(dtype=dtype, device=device))
        q = n1 @ lw["wq"].to(dtype=dtype, device=device)
        k = n1 @ lw["wk"].to(dtype=dtype, device=device)
        v = (n1 @ lw["wv"].to(dtype=dtype, device=device)) + ((n1 @ A.t()) @ B_w.t())

        qr = apply_rope(q).view(1, S, NUM_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        kr = apply_rope(k).view(1, S, NUM_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        vh = v.view(1, S, NUM_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        scores = (qr @ kr.transpose(-1, -2)) * attn_scale
        scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))
        p = torch.softmax(scores, dim=-1)
        ctx = (p @ vh).permute(0, 2, 1, 3).contiguous().view(T, D_MODEL)
        r1 = h + (ctx @ lw["wo"].to(dtype=dtype, device=device))

        n2 = rms_norm(r1, lw["g2"].to(dtype=dtype, device=device))
        up = n2 @ lw["wup"].to(dtype=dtype, device=device)
        gate = n2 @ lw["wgate"].to(dtype=dtype, device=device)
        h = r1 + ((F.silu(gate) * up) @ lw["wdown"].to(dtype=dtype, device=device))
        if all_layers or (l + 1 in (1, 12, NUM_LAYERS)):
            H_snapshots[l + 1] = h.detach().to(torch.float64).cpu().numpy()

    hf = rms_norm(h, weights_f["norm_f"].to(dtype=dtype, device=device))
    logits = hf @ weights_f["lm_head"].to(dtype=dtype, device=device).t()
    loss = F.cross_entropy(logits, tgt_t, reduction="mean")
    loss.backward()

    return {
        "H": H_snapshots,
        "loss": float(loss.detach().to(torch.float64).item()),
        "dA": [a.grad.detach().to(torch.float64).cpu().numpy() for a in A_params],
        "dB": [b.grad.detach().to(torch.float64).cpu().numpy() for b in B_params],
    }


def metrics(cand: np.ndarray, ref: np.ndarray) -> dict:
    diff = cand - ref
    rn = float(np.linalg.norm(ref))
    cn = float(np.linalg.norm(cand))
    dn = float(np.linalg.norm(diff))
    rel_l2 = dn / rn if rn > 0 else dn
    cos = float(np.sum(cand * ref) / (cn * rn)) if (cn > 0 and rn > 0) else 1.0
    return {"rel_l2": rel_l2, "cos": cos, "max_abs": float(np.max(np.abs(diff)))}


def compare_runs(cand: dict, ref: dict) -> dict:
    h_cmp = {f"H[{k}]": metrics(cand["H"][k], ref["H"][k]) for k in sorted(ref["H"])}
    da_m = [metrics(cand["dA"][l], ref["dA"][l]) for l in range(NUM_LAYERS)]
    db_m = [metrics(cand["dB"][l], ref["dB"][l]) for l in range(NUM_LAYERS)]
    loss_abs = abs(cand["loss"] - ref["loss"])
    loss_rel = loss_abs / abs(ref["loss"]) if ref["loss"] != 0 else loss_abs
    return {
        "loss_cand": cand["loss"],
        "loss_ref": ref["loss"],
        "loss_abs_err": loss_abs,
        "loss_rel_err": loss_rel,
        "H": h_cmp,
        "dA_worst_rel_l2": max(x["rel_l2"] for x in da_m),
        "dA_median_rel_l2": float(np.median([x["rel_l2"] for x in da_m])),
        "dA_min_cos": min(x["cos"] for x in da_m),
        "dA_worst_layer": int(np.argmax([x["rel_l2"] for x in da_m])),
        "dA_per_layer_rel_l2": [x["rel_l2"] for x in da_m],
        "dA_per_layer_cos": [x["cos"] for x in da_m],
        "dB_worst_rel_l2": max(x["rel_l2"] for x in db_m),
        "dB_median_rel_l2": float(np.median([x["rel_l2"] for x in db_m])),
        "dB_min_cos": min(x["cos"] for x in db_m),
        "dB_worst_layer": int(np.argmax([x["rel_l2"] for x in db_m])),
        "dB_per_layer_rel_l2": [x["rel_l2"] for x in db_m],
        "dB_per_layer_cos": [x["cos"] for x in db_m],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[64, 128, 256, 512])
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")
    selftest_exact_matmul(device)
    print("SELFTEST_EXACT_INT64_MATMUL=PASS")

    # Verify tokenizer & build deterministic real token stream
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), use_fast=True)
    ids = tok.encode(SAMPLE_TEXT, add_special_tokens=True)
    if len(ids) < max(args.seq_lens) + 1:
        raise RuntimeError(f"Not enough tokens: {len(ids)}")
    print(f"Tokenized real text: total_tokens={len(ids)}, first_10={ids[:10]}")

    # Load checkpoint (verify pinned SHA-256 first) & quantize to Q16
    t0 = time.time()
    ckpt_path = args.model_dir / "pytorch_model.bin"
    h_ckpt = hashlib.sha256()
    with ckpt_path.open("rb") as f_ck:
        for chunk in iter(lambda: f_ck.read(1 << 20), b""):
            h_ckpt.update(chunk)
    actual_sha = h_ckpt.hexdigest()
    if actual_sha != EXPECTED_CKPT_SHA256:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch: expected {EXPECTED_CKPT_SHA256}, got {actual_sha}"
        )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    print(f"Verified SHA-256 and loaded checkpoint ({len(state)} tensors) in {time.time() - t0:.2f}s")

    def to_q16_t(tensor: torch.Tensor, transpose: bool = False) -> torch.Tensor:
        arr = tensor.to(torch.float64).numpy()
        if transpose:
            arr = arr.T.copy()
        return torch.from_numpy(c_llround_np(arr * Q_F)).to(device)

    def to_fp64_cpu(tensor: torch.Tensor, transpose: bool = False) -> torch.Tensor:
        t = tensor.to(torch.float64)
        return t.t().contiguous() if transpose else t.contiguous()

    weights_q = {
        "embed": to_q16_t(state["model.embed_tokens.weight"], False),
        "norm_f": to_q16_t(state["model.norm.weight"], False),
        "lm_head": to_q16_t(state["lm_head.weight"], False),
        "layers": [],
    }
    weights_f_orig = {
        "embed": to_fp64_cpu(state["model.embed_tokens.weight"], False),
        "norm_f": to_fp64_cpu(state["model.norm.weight"], False),
        "lm_head": to_fp64_cpu(state["lm_head.weight"], False),
        "layers": [],
    }
    weights_f_from_q = {
        "embed": weights_q["embed"].cpu().to(torch.float64) / Q_F,
        "norm_f": weights_q["norm_f"].cpu().to(torch.float64) / Q_F,
        "lm_head": weights_q["lm_head"].cpu().to(torch.float64) / Q_F,
        "layers": [],
    }
    for l in range(NUM_LAYERS):
        p = f"model.layers.{l}."
        lq = {
            "g1": to_q16_t(state[p + "input_layernorm.weight"], False),
            "g2": to_q16_t(state[p + "post_attention_layernorm.weight"], False),
            "wq": to_q16_t(state[p + "self_attn.q_proj.weight"], True),
            "wk": to_q16_t(state[p + "self_attn.k_proj.weight"], True),
            "wv": to_q16_t(state[p + "self_attn.v_proj.weight"], True),
            "wo": to_q16_t(state[p + "self_attn.o_proj.weight"], True),
            "wup": to_q16_t(state[p + "mlp.up_proj.weight"], True),
            "wgate": to_q16_t(state[p + "mlp.gate_proj.weight"], True),
            "wdown": to_q16_t(state[p + "mlp.down_proj.weight"], True),
        }
        weights_q["layers"].append(lq)
        weights_f_orig["layers"].append({
            "g1": to_fp64_cpu(state[p + "input_layernorm.weight"], False),
            "g2": to_fp64_cpu(state[p + "post_attention_layernorm.weight"], False),
            "wq": to_fp64_cpu(state[p + "self_attn.q_proj.weight"], True),
            "wk": to_fp64_cpu(state[p + "self_attn.k_proj.weight"], True),
            "wv": to_fp64_cpu(state[p + "self_attn.v_proj.weight"], True),
            "wo": to_fp64_cpu(state[p + "self_attn.o_proj.weight"], True),
            "wup": to_fp64_cpu(state[p + "mlp.up_proj.weight"], True),
            "wgate": to_fp64_cpu(state[p + "mlp.gate_proj.weight"], True),
            "wdown": to_fp64_cpu(state[p + "mlp.down_proj.weight"], True),
        })
        weights_f_from_q["layers"].append({k: v.cpu().to(torch.float64) / Q_F for k, v in lq.items()})
    del state

    lora_q = make_deterministic_lora(device)
    lora_f = [(a.cpu().to(torch.float64) / Q_F, b.cpu().to(torch.float64) / Q_F) for a, b in lora_q]
    tables, table_hashes = build_tables(device)

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {
        "model": "princeton-nlp/Sheared-LLaMA-1.3B",
        "revision": "a4b76938edbf571ea7d7d9904861cbdca08809b4",
        "ckpt_sha256": EXPECTED_CKPT_SHA256,
        "script_sha256": script_sha,
        "python_optimize": (not __debug__),
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "table_sha256": table_hashes,
        "results": {},
    }

    for S in args.seq_lens:
        ts = time.time()
        token_ids = np.array(ids[:S], dtype=np.int64)
        targets = np.array(ids[1:S + 1], dtype=np.int64)
        print(f"\n=== Scanning S={S} (B=1, L=24, V=32000) ===")
        q16_res = run_q16_full_model(weights_q, lora_q, tables, token_ids, targets, S, device, p_scale_bits=16)
        q20p_res = run_q16_full_model(weights_q, lora_q, tables, token_ids, targets, S, device, p_scale_bits=20)
        fp64_q_res = run_torch_ref(weights_f_from_q, lora_f, token_ids, targets, S, torch.float64, device)
        fp64_orig_res = run_torch_ref(weights_f_orig, lora_f, token_ids, targets, S, torch.float64, device)
        bf16_orig_res = run_torch_ref(weights_f_orig, lora_f, token_ids, targets, S, torch.bfloat16, device)

        s_rep = {
            "elapsed_s": time.time() - ts,
            "stats": q16_res["stats"],
            "q16_vs_fp64_quantized_weights": compare_runs(q16_res, fp64_q_res),
            "q16_vs_fp64_original_weights": compare_runs(q16_res, fp64_orig_res),
            "q20p_vs_fp64_quantized_weights": compare_runs(q20p_res, fp64_q_res),
            "q20p_vs_fp64_original_weights": compare_runs(q20p_res, fp64_orig_res),
            "bf16_vs_fp64_original_weights": compare_runs(bf16_orig_res, fp64_orig_res),
        }
        report["results"][str(S)] = s_rep
        st = q16_res["stats"]
        cmp_q = s_rep["q16_vs_fp64_quantized_weights"]
        cmp_o = s_rep["q16_vs_fp64_original_weights"]
        cmp_20 = s_rep["q20p_vs_fp64_quantized_weights"]
        cmp_20_o = s_rep["q20p_vs_fp64_original_weights"]
        cmp_bf = s_rep["bf16_vs_fp64_original_weights"]
        print(
            f"S={S} ({s_rep['elapsed_s']:.1f}s) | "
            f"attn_max_spread={st['attn_exp_summary']['global_max_real_spread']:.2f} "
            f"(v1_ovf={st['attn_exp_summary']['total_v1_0_overflows']}, s2_4k_ovf={st['attn_exp_summary']['total_s2_4k_overflows']}) | "
            f"silu=[{st['silu_summary']['global_min_real']:.2f}, {st['silu_summary']['global_max_real']:.2f}] "
            f"(v1_ovf={st['silu_summary']['total_v1_0_overflows']}, s2_64_ovf={st['silu_summary']['total_s2_64_overflows']}, s2_128_ovf={st['silu_summary']['total_s2_128_overflows']}) | "
            f"ce_max_spread={st['ce_exp']['max_real_spread']:.2f} "
            f"(s2_4k_ovf={st['ce_exp']['s2_4k_overflows']}, s2_16k_ovf={st['ce_exp']['s2_16k_overflows']}) | "
            f"log_mid_ulp={st['ce_log_mid']['max_ulp_vs_fp64']:.3f}"
        )
        print(
            f"  Q16 vs FP64(q-w):   loss_abs={cmp_q['loss_abs_err']:.2e} H[24]_rel={cmp_q['H']['H[24]']['rel_l2']:.2e} "
            f"worst_dA={cmp_q['dA_worst_rel_l2']:.2e}(cos={cmp_q['dA_min_cos']:.6f}) worst_dB={cmp_q['dB_worst_rel_l2']:.2e}(cos={cmp_q['dB_min_cos']:.6f})"
        )
        print(
            f"  Q16 vs FP64(orig):  loss_abs={cmp_o['loss_abs_err']:.2e} H[24]_rel={cmp_o['H']['H[24]']['rel_l2']:.2e} "
            f"worst_dA={cmp_o['dA_worst_rel_l2']:.2e}(cos={cmp_o['dA_min_cos']:.6f}) worst_dB={cmp_o['dB_worst_rel_l2']:.2e}(cos={cmp_o['dB_min_cos']:.6f})"
        )
        print(
            f"  Q20P vs FP64(q-w):  loss_abs={cmp_20['loss_abs_err']:.2e} H[24]_rel={cmp_20['H']['H[24]']['rel_l2']:.2e} "
            f"worst_dA={cmp_20['dA_worst_rel_l2']:.2e}(cos={cmp_20['dA_min_cos']:.6f}) worst_dB={cmp_20['dB_worst_rel_l2']:.2e}(cos={cmp_20['dB_min_cos']:.6f})"
        )
        print(
            f"  Q20P vs FP64(orig): loss_abs={cmp_20_o['loss_abs_err']:.2e} H[24]_rel={cmp_20_o['H']['H[24]']['rel_l2']:.2e} "
            f"worst_dA={cmp_20_o['dA_worst_rel_l2']:.2e}(cos={cmp_20_o['dA_min_cos']:.6f}) worst_dB={cmp_20_o['dB_worst_rel_l2']:.2e}(cos={cmp_20_o['dB_min_cos']:.6f})"
        )
        print(
            f"  BF16 vs FP64(orig): loss_abs={cmp_bf['loss_abs_err']:.2e} H[24]_rel={cmp_bf['H']['H[24]']['rel_l2']:.2e} "
            f"worst_dA={cmp_bf['dA_worst_rel_l2']:.2e}(cos={cmp_bf['dA_min_cos']:.6f}) worst_dB={cmp_bf['dB_worst_rel_l2']:.2e}(cos={cmp_bf['dB_min_cos']:.6f})"
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2))
    print(f"\nSCAN_COMPLETE output={args.output_json}")


if __name__ == "__main__":
    main()
