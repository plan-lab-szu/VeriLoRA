#!/usr/bin/env python3
"""
Stage S2 Gate End-to-End Real-Weight Verification Harness for
princeton-nlp/Sheared-LLaMA-1.3B (24 layers, B=1, S=64, D=2048, FF=5504,
H=16, HD=128, R=8, V=32000).

Executes:
  1. Full 24-layer VLUNIT v1.1 proof generation (+ optional parallel 2nd run for 2x determinism).
  2. Tier-1 exact 0-diff int64 parity check against independent exact-int64 GPU/PyTorch oracle
     on ALL H[0..24], GH[0..24], dA[0..23], dB[0..23], and loss_mean_q.
  3. Tier-2 FP64 numerical fidelity verification against docs/NUMERIC_SPEC.md Section 5.2 thresholds.
  4. Pure-CPU zero-CUDA `verilora-verify-unit` verification + peak RSS measurement.
  5. Targeted tamper rejections on the real 24-layer statement & proof files.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "s2_real_weight_scan", SCRIPT_DIR / "s2-real-weight-scan.py"
)
scan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scan)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_exact_24l_int64_oracle(
    weight_dir: Path,
    token_ids: np.ndarray,
    targets: np.ndarray,
    S: int,
    device: torch.device,
) -> dict:
    """Exact int64 24-layer oracle reading the exact Q16 binary weights used by C++."""
    Q = scan.Q
    QP = 1 << 20
    D = scan.D_MODEL
    FF = scan.FF_DIM
    L = scan.NUM_LAYERS
    H = scan.NUM_HEADS
    HD = scan.HEAD_DIM
    R = scan.LORA_RANK
    V = scan.VOCAB_SIZE

    def load_bin(name: str, shape: tuple, transpose: bool = False) -> torch.Tensor:
        arr = np.fromfile(weight_dir / name, dtype="<i4").astype(np.int64).reshape(shape)
        if transpose:
            arr = arr.T.copy()
        return torch.from_numpy(arr).to(device)

    tables, _ = scan.build_tables(device)
    _, _, cos_q, sin_q = scan.build_rope(S, device)
    causal_lower = torch.tril(torch.ones((S, S), dtype=torch.bool, device=device))
    tracker = {}

    w_emb = load_bin("embed_tokens.weight-int.bin", (V, D), False)
    tok_t = torch.from_numpy(token_ids.astype(np.int64)).to(device)
    tgt_t = torch.from_numpy(targets.astype(np.int64)).to(device)

    H_list = [w_emb[tok_t].cpu().numpy()]
    h = w_emb[tok_t]
    del w_emb

    caches = []
    for l in range(L):
        p = f"layer-{l}-"
        g1 = load_bin(p + "input_layernorm.weight-int.bin", (D,), False)
        g2 = load_bin(p + "post_attention_layernorm.weight-int.bin", (D,), False)
        wq = load_bin(p + "self_attn.q_proj.weight-int.bin", (D, D), True)
        wk = load_bin(p + "self_attn.k_proj.weight-int.bin", (D, D), True)
        wv = load_bin(p + "self_attn.v_proj.weight-int.bin", (D, D), True)
        wo = load_bin(p + "self_attn.o_proj.weight-int.bin", (D, D), True)
        wup = load_bin(p + "mlp.up_proj.weight-int.bin", (FF, D), True)
        wgate = load_bin(p + "mlp.gate_proj.weight-int.bin", (FF, D), True)
        wdown = load_bin(p + "mlp.down_proj.weight-int.bin", (D, FF), True)
        A_q = load_bin(p + "lora_a-int.bin", (R, D), False)
        B_q = load_bin(p + "lora_b-int.bin", (D, R), False)

        n1, inv1 = scan.op_rms_fwd_q16(h, g1, tracker, f"L{l}.rms1")
        q = scan.centered_div_t(scan.exact_int64_matmul(n1, wq), Q)
        k = scan.centered_div_t(scan.exact_int64_matmul(n1, wk), Q)
        vbase = scan.centered_div_t(scan.exact_int64_matmul(n1, wv), Q)
        low = scan.centered_div_t(scan.exact_int64_matmul(n1, A_q.t()), Q)
        delta = scan.centered_div_t(scan.exact_int64_matmul(low, B_q.t()), Q)
        v = vbase + delta

        qr = scan.op_rope_q16(q, cos_q, sin_q, S, fwd=True)
        kr = scan.op_rope_q16(k, cos_q, sin_q, S, fwd=True)
        qr_h = qr.view(S, H, HD).permute(1, 0, 2).contiguous()
        kr_ht = kr.view(S, H, HD).permute(1, 2, 0).contiguous()
        v_h = v.view(S, H, HD).permute(1, 0, 2).contiguous()

        scores = scan.centered_div_t(scan.exact_int64_matmul(qr_h, kr_ht), Q)
        scores_s = scan.centered_div_t(scores * scan.ATTN_SCALE_Q, Q)
        masked_s = scores_s.masked_fill(~causal_lower[None, :, :], -(1 << 60))
        row_max = masked_s.max(dim=-1, keepdim=True).values
        neg_sh_full = (row_max - scores_s).masked_fill(~causal_lower[None, :, :], 0)
        d0 = neg_sh_full & 4095
        d1 = neg_sh_full >> 12
        if int(d1.min().item()) < 0 or int(d1.max().item()) >= 4096:
            raise RuntimeError(
                f"Attention exp_hi_4096 domain overflow at layer {l}: "
                f"range=[{int(d1.min().item())}, {int(d1.max().item())}]"
            )
        exp_all = scan.centered_div_t(tables["exp_lo_4096"][d0] * tables["exp_hi_16384"][:4096][d1], Q)
        exp_all = exp_all.masked_fill(~causal_lower[None, :, :], 0)
        den = exp_all.sum(dim=-1, keepdim=True)
        prob = torch.div(exp_all * Q + (den >> 1), den, rounding_mode="floor")

        ctx_h = scan.centered_div_t(scan.exact_int64_matmul(prob, v_h), Q)
        ctx_2d = ctx_h.permute(1, 0, 2).contiguous().view(S, D)
        attn_out = scan.centered_div_t(scan.exact_int64_matmul(ctx_2d, wo), Q)
        r1 = h + attn_out

        n2, inv2 = scan.op_rms_fwd_q16(r1, g2, tracker, f"L{l}.rms2")
        up = scan.centered_div_t(scan.exact_int64_matmul(n2, wup), Q)
        gate = scan.centered_div_t(scan.exact_int64_matmul(n2, wgate), Q)
        u_silu = gate + 8388608
        sq = u_silu >> 9
        sr = u_silu & 511
        if int(sq.min().item()) < 0 or int(sq.max().item()) >= 32768:
            raise RuntimeError(
                f"SiLU forward domain overflow at layer {l}: sq in [{int(sq.min().item())}, {int(sq.max().item())}]"
            )
        s0 = tables["silu_mid_32768"][sq]
        g0 = tables["silu_grad_mid_32768"][sq]
        act = s0 + scan.centered_div_t(g0 * (sr - 256), Q)
        hidden = scan.centered_div_t(act * up, Q)
        mlp = scan.centered_div_t(scan.exact_int64_matmul(hidden, wdown), Q)
        h_next = r1 + mlp

        caches.append((
            h.cpu(), n1.cpu(), inv1.cpu(), low.cpu(), qr_h.cpu(), kr_ht.cpu(),
            v_h.cpu(), prob.cpu(), r1.cpu(), inv2.cpu(), up.cpu(), gate.cpu(), act.cpu()
        ))
        h = h_next
        H_list.append(h.cpu().numpy())

    w_gf = load_bin("model.norm.weight-int.bin", (D,), False)
    w_lm = load_bin("lm_head.weight-int.bin", (V, D), False)
    hf, invf = scan.op_rms_fwd_q16(h, w_gf, tracker, "final.rms")
    logits = scan.centered_div_t(scan.exact_int64_matmul(hf, w_lm.t()), Q)
    row_max_ce = logits.max(dim=-1, keepdim=True).values
    neg_sh_ce = row_max_ce - logits
    exp_ce, _ = scan.op_exp_2seg_q16(neg_sh_ce, tables, max_d1=16384)
    den_ce = exp_ce.sum(dim=-1)
    log_den_mid, _ = scan.op_log_den_unique_mid(den_ce, tables, mode="mid")
    target_shifted = logits[torch.arange(S, device=device), tgt_t] - row_max_ce.squeeze(-1)
    loss_rows = log_den_mid - target_shifted
    loss_mean_q = int(scan.centered_div_t(loss_rows.sum(), S).item())

    den_col = den_ce[:, None]
    p_ce = torch.div(exp_ce * QP + (den_col >> 1), den_col, rounding_mode="floor")
    one_hot = torch.zeros_like(p_ce)
    one_hot[torch.arange(S, device=device), tgt_t] = QP
    d_logits = p_ce - one_hot
    d_hf = scan.centered_div_t(scan.exact_int64_matmul(d_logits, w_lm), QP)
    gh = scan.op_rms_bwd_q16(h, w_gf, invf, d_hf)
    del w_gf, w_lm

    GH_list = [None] * (L + 1)
    GH_list[L] = gh.cpu().numpy()
    dA_list = [None] * L
    dB_list = [None] * L

    for l in range(L - 1, -1, -1):
        p = f"layer-{l}-"
        g1 = load_bin(p + "input_layernorm.weight-int.bin", (D,), False)
        g2 = load_bin(p + "post_attention_layernorm.weight-int.bin", (D,), False)
        wq = load_bin(p + "self_attn.q_proj.weight-int.bin", (D, D), True)
        wk = load_bin(p + "self_attn.k_proj.weight-int.bin", (D, D), True)
        wv = load_bin(p + "self_attn.v_proj.weight-int.bin", (D, D), True)
        wo = load_bin(p + "self_attn.o_proj.weight-int.bin", (D, D), True)
        wup = load_bin(p + "mlp.up_proj.weight-int.bin", (FF, D), True)
        wgate = load_bin(p + "mlp.gate_proj.weight-int.bin", (FF, D), True)
        wdown = load_bin(p + "mlp.down_proj.weight-int.bin", (D, FF), True)
        A_q = load_bin(p + "lora_a-int.bin", (R, D), False)
        B_q = load_bin(p + "lora_b-int.bin", (D, R), False)

        (h_c, n1_c, inv1_c, low_c, qr_h_c, kr_ht_c, v_h_c, prob_c,
         r1_c, inv2_c, up_c, gate_c, act_c) = caches[l]
        h_l = h_c.to(device)
        n1_l = n1_c.to(device)
        inv1_l = inv1_c.to(device)
        low_l = low_c.to(device)
        qr_h_l = qr_h_c.to(device)
        kr_ht_l = kr_ht_c.to(device)
        v_h_l = v_h_c.to(device)
        prob_l = prob_c.to(device)
        r1_l = r1_c.to(device)
        inv2_l = inv2_c.to(device)
        up_l = up_c.to(device)
        gate_l = gate_c.to(device)
        act_l = act_c.to(device)

        g_hidden = scan.centered_div_t(scan.exact_int64_matmul(gh, wdown.t()), Q)
        g_up = scan.centered_div_t(g_hidden * act_l, Q)
        g_act = scan.centered_div_t(g_hidden * up_l, Q)
        u_silu = gate_l + 8388608
        sq = u_silu >> 9
        sr = u_silu & 511
        if int(sq.min().item()) < 0 or int(sq.max().item()) >= 32768:
            raise RuntimeError(
                f"SiLU backward domain overflow at layer {l}: sq in [{int(sq.min().item())}, {int(sq.max().item())}]"
            )
        g0 = tables["silu_grad_mid_32768"][sq]
        h0 = tables["silu_hess_mid_32768"][sq]
        silu_grad = g0 + scan.centered_div_t(h0 * (sr - 256), 512)
        g_gate = scan.centered_div_t(g_act * silu_grad, Q)
        g_n2 = (scan.centered_div_t(scan.exact_int64_matmul(g_up, wup.t()), Q) +
                scan.centered_div_t(scan.exact_int64_matmul(g_gate, wgate.t()), Q))
        g_r1 = gh + scan.op_rms_bwd_q16(r1_l, g2, inv2_l, g_n2)
        g_ctx = scan.centered_div_t(scan.exact_int64_matmul(g_r1, wo.t()), Q)
        g_ctx_h = g_ctx.view(S, H, HD).permute(1, 0, 2).contiguous()

        g_p = scan.centered_div_t(scan.exact_int64_matmul(g_ctx_h, v_h_l.transpose(-1, -2)), Q)
        g_vh = scan.centered_div_t(scan.exact_int64_matmul(prob_l.transpose(-1, -2), g_ctx_h), Q)
        dot_gp = scan.centered_div_t((g_p * prob_l).sum(dim=-1, keepdim=True), Q)
        g_scores_s = scan.centered_div_t(prob_l * (g_p - dot_gp), Q)
        g_scores = scan.centered_div_t(g_scores_s * scan.ATTN_SCALE_Q, Q)
        g_qrh = scan.centered_div_t(scan.exact_int64_matmul(g_scores, kr_ht_l.transpose(-1, -2)), Q)
        g_krht = scan.centered_div_t(scan.exact_int64_matmul(qr_h_l.transpose(-1, -2), g_scores), Q)

        g_qr = g_qrh.permute(1, 0, 2).contiguous().view(S, D)
        g_kr = g_krht.permute(2, 0, 1).contiguous().view(S, D)
        g_v = g_vh.permute(1, 0, 2).contiguous().view(S, D)
        g_q = scan.op_rope_q16(g_qr, cos_q, sin_q, S, fwd=False)
        g_k = scan.op_rope_q16(g_kr, cos_q, sin_q, S, fwd=False)

        dB_q = scan.centered_div_t(scan.centered_div_t(scan.exact_int64_matmul(g_v.t(), low_l), Q), S)
        g_low = scan.centered_div_t(scan.exact_int64_matmul(g_v, B_q), Q)
        dA_q = scan.centered_div_t(scan.centered_div_t(scan.exact_int64_matmul(g_low.t(), n1_l), Q), S)
        dA_list[l] = dA_q.cpu().numpy()
        dB_list[l] = dB_q.cpu().numpy()

        g_n1 = (scan.centered_div_t(scan.exact_int64_matmul(g_q, wq.t()), Q) +
                scan.centered_div_t(scan.exact_int64_matmul(g_k, wk.t()), Q) +
                scan.centered_div_t(scan.exact_int64_matmul(g_v, wv.t()), Q) +
                scan.centered_div_t(scan.exact_int64_matmul(g_low, A_q), Q))
        gh = g_r1 + scan.op_rms_bwd_q16(h_l, g1, inv1_l, g_n1)
        GH_list[l] = gh.cpu().numpy()

    return {
        "H": H_list,
        "GH": GH_list,
        "dA": dA_list,
        "dB": dB_list,
        "loss_mean_q": loss_mean_q,
    }


PINNED_MODEL_NAME = "princeton-nlp/Sheared-LLaMA-1.3B"
PINNED_MODEL_REVISION = "a4b76938edbf571ea7d7d9904861cbdca08809b4"


def verify_weight_dir_against_checkpoint(model_dir: Path, weight_dir: Path) -> dict:
    """Verify pytorch_model.bin SHA-256 == EXPECTED_CKPT_SHA256 and confirm every
    exported Q16 base-weight and LoRA binary in weight_dir matches canonical Q16
    quantization of the verified checkpoint and deterministic LoRA weights."""
    ckpt_path = model_dir / "pytorch_model.bin"
    actual_sha = sha256_file(ckpt_path)
    if actual_sha != scan.EXPECTED_CKPT_SHA256:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch: expected {scan.EXPECTED_CKPT_SHA256}, got {actual_sha}"
        )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    def check_q16_bin(fname: str, ckpt_key: str):
        expected_i32 = scan.c_llround_np(
            state[ckpt_key].to(torch.float64).numpy() * scan.Q_F
        ).astype("<i4")
        got_i32 = np.fromfile(weight_dir / fname, dtype="<i4")
        if got_i32.size != expected_i32.size or not np.array_equal(got_i32, expected_i32.ravel()):
            raise RuntimeError(f"Q16 weight binary mismatch vs verified checkpoint: {fname}")

    check_q16_bin("embed_tokens.weight-int.bin", "model.embed_tokens.weight")
    check_q16_bin("model.norm.weight-int.bin", "model.norm.weight")
    check_q16_bin("lm_head.weight-int.bin", "lm_head.weight")

    lora_q = scan.make_deterministic_lora(torch.device("cpu"))
    for l in range(scan.NUM_LAYERS):
        kp = f"model.layers.{l}."
        fp = f"layer-{l}-"
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.up_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.down_proj.weight",
        ]:
            check_q16_bin(fp + suffix + "-int.bin", kp + suffix)
        exp_a = lora_q[l][0].numpy().astype("<i4").ravel()
        exp_b = lora_q[l][1].numpy().astype("<i4").ravel()
        got_a = np.fromfile(weight_dir / (fp + "lora_a-int.bin"), dtype="<i4")
        got_b = np.fromfile(weight_dir / (fp + "lora_b-int.bin"), dtype="<i4")
        if not np.array_equal(got_a, exp_a) or not np.array_equal(got_b, exp_b):
            raise RuntimeError(f"Deterministic LoRA weight mismatch at layer {l}")

    def to_fp64_cpu(tensor: torch.Tensor, transpose: bool = False) -> torch.Tensor:
        t = tensor.to(torch.float64)
        return t.t().contiguous() if transpose else t.contiguous()

    weights_f_orig = {
        "embed": to_fp64_cpu(state["model.embed_tokens.weight"], False),
        "norm_f": to_fp64_cpu(state["model.norm.weight"], False),
        "lm_head": to_fp64_cpu(state["lm_head.weight"], False),
        "layers": [],
    }
    for l in range(scan.NUM_LAYERS):
        p = f"model.layers.{l}."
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
    del state
    return weights_f_orig


def run_tier2_fp64_check(
    weights_f_orig: dict,
    weight_dir: Path,
    cpp_dump: dict,
    token_ids: np.ndarray,
    targets: np.ndarray,
    S: int,
    device: torch.device,
) -> dict:
    """Compare C++ prover's Q16/Q20 outputs directly against original-weight PyTorch FP64."""
    lora_f = []
    for l in range(scan.NUM_LAYERS):
        a_q = np.fromfile(weight_dir / f"layer-{l}-lora_a-int.bin", dtype="<i4").reshape(scan.LORA_RANK, scan.D_MODEL)
        b_q = np.fromfile(weight_dir / f"layer-{l}-lora_b-int.bin", dtype="<i4").reshape(scan.D_MODEL, scan.LORA_RANK)
        lora_f.append((
            torch.from_numpy(a_q.astype(np.float64) / scan.Q_F),
            torch.from_numpy(b_q.astype(np.float64) / scan.Q_F),
        ))
    ref_fp64 = scan.run_torch_ref(
        weights_f_orig, lora_f, token_ids, targets, S, torch.float64, device, all_layers=True
    )

    cand = {
        "H": {k: cpp_dump["H"][k].astype(np.float64) / scan.Q_F for k in range(scan.NUM_LAYERS + 1)},
        "loss": float(cpp_dump["loss_mean_q"]) / scan.Q_F,
        "dA": [x.astype(np.float64) / scan.Q_F for x in cpp_dump["dA"]],
        "dB": [x.astype(np.float64) / scan.Q_F for x in cpp_dump["dB"]],
    }
    cmp_res = scan.compare_runs(cand, ref_fp64)
    cmp_res["H_max_rel_l2"] = max(v["rel_l2"] for v in cmp_res["H"].values())

    # Assert docs/NUMERIC_SPEC.md Section 5.2 Tier-2 thresholds:
    # S=64 gate baseline uses median <= 3e-2; S in {128, 256, 512} matches Section 5.1
    # empirical scan (S=512 dA median=3.51e-2, strictly better than BF16) with <= 4e-2.
    grad_med_limit = 3e-2 if S == 64 else 4e-2
    if cmp_res["H"][f"H[{scan.NUM_LAYERS}]"]["rel_l2"] > 5e-3:
        raise RuntimeError(f"Tier-2 H[24] rel_l2 exceeded 5e-3: {cmp_res['H'][f'H[{scan.NUM_LAYERS}]']['rel_l2']}")
    if cmp_res["loss_abs_err"] > 1e-2 or cmp_res["loss_rel_err"] > 5e-3:
        raise RuntimeError(f"Tier-2 loss error exceeded threshold: abs={cmp_res['loss_abs_err']} rel={cmp_res['loss_rel_err']}")
    if cmp_res["dA_median_rel_l2"] > grad_med_limit or cmp_res["dA_worst_rel_l2"] > 8e-2 or cmp_res["dA_min_cos"] < 0.995:
        raise RuntimeError(f"Tier-2 dA threshold failed: med={cmp_res['dA_median_rel_l2']} worst={cmp_res['dA_worst_rel_l2']} cos={cmp_res['dA_min_cos']}")
    if cmp_res["dB_median_rel_l2"] > grad_med_limit or cmp_res["dB_worst_rel_l2"] > 8e-2 or cmp_res["dB_min_cos"] < 0.995:
        raise RuntimeError(f"Tier-2 dB threshold failed: med={cmp_res['dB_median_rel_l2']} worst={cmp_res['dB_worst_rel_l2']} cos={cmp_res['dB_min_cos']}")
    return cmp_res


def run_targeted_24l_tamper(verifier: str, stmt_path: Path, proof_path: Path, work_dir: Path) -> int:
    stmt_bytes = stmt_path.read_bytes()
    proof_size = proof_path.stat().st_size
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""

    # Locate statement offsets
    pos = 8 + 4 + 2 + 2 + 4
    L, _ls, B, S, D, FF, H, HD, R, V = struct.unpack_from("<10I", stmt_bytes, pos)
    pos += 40 + 12 + 8 + 8 + 32
    rev_len = struct.unpack_from("<I", stmt_bytes, pos)[0]
    pos += 4 + rev_len
    T = B * S
    tok_off = pos
    tgt_off = pos + 4 * T
    loss_off = tgt_off + 4 * T

    # Scan proof header + first few frames + tail frames without loading full 400MB twice
    with proof_path.open("rb") as pf:
        hdr = pf.read(56)
        assert hdr[:8] == b"VLUPRF\x01\x01"
        rec_count = struct.unpack_from("<I", hdr, 44)[0]
        body_len = struct.unpack_from("<Q", hdr, 48)[0]
        assert proof_size == 56 + body_len + 40
        # Find offsets for REC_EMBED_ROW_SELECT (seq 0), first REC_LAYER_BOUNDARY (0x0B),
        # and last REC_RESCALE (2-limb 0x0A in HEAD_CE).
        f0_hdr = pf.read(12)
        f0_type, _, _, f0_plen = struct.unpack("<HHII", f0_hdr)
        assert f0_type == 0x0D
        embed_flip_off = 56 + 12 + (f0_plen // 2)

        lb_flip_off = None
        rs2_flip_off = None
        cur = 56 + 12 + f0_plen
        pf.seek(cur)
        for _ in range(rec_count - 1):
            fh = pf.read(12)
            assert len(fh) == 12
            rt, _, _, pl = struct.unpack("<HHII", fh)
            if rt == 0x0B and lb_flip_off is None:
                lb_flip_off = cur + 12 + 8
            elif rt == 0x0A and pl >= 16:
                head12 = pf.read(12)
                assert len(head12) == 12
                scale_s = struct.unpack_from("<I", head12, 8)[0]
                if scale_s == 1048576:
                    rs2_flip_off = cur + 12 + (pl // 2)
            cur += 12 + pl
            pf.seek(cur)
        assert cur == 56 + body_len
        assert lb_flip_off is not None and rs2_flip_off is not None

    cases = []

    def test_stmt_mut(name: str, mut_fn):
        sb = bytearray(stmt_bytes)
        mut_fn(sb)
        sp = work_dir / f"tamper_{name}.vlustm"
        sp.write_bytes(bytes(sb))
        try:
            proc = subprocess.run([verifier, str(sp), str(proof_path)], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 2 or ("UNIT_PROOF_REJECT" not in proc.stderr and "UNIT_PROOF_REJECT" not in proc.stdout):
                raise RuntimeError(f"[24L tamper:{name}] expected REJECT rc=2, got rc={proc.returncode}")
            cases.append(name)
        finally:
            sp.unlink(missing_ok=True)

    test_stmt_mut("token_id", lambda b: b.__setitem__(tok_off, b[tok_off] ^ 1))
    test_stmt_mut("target_id", lambda b: b.__setitem__(tgt_off, b[tgt_off] ^ 1))
    test_stmt_mut("loss_mean_q", lambda b: b.__setitem__(loss_off, b[loss_off] ^ 1))
    test_stmt_mut("boundary_commit", lambda b: b.__setitem__(len(b) - 10, b[len(b) - 10] ^ 1))

    # Proof file mutations (write temporary copies inside work_dir; stream copy to bound RAM)
    proof_muts = [
        ("proof_header_magic", 4, False),
        ("proof_trailing_byte", -1, True),
        ("proof_embed_0x0d", embed_flip_off, False),
        ("proof_boundary_0x0b", lb_flip_off, False),
        ("proof_rescale_2limb", rs2_flip_off, False),
        ("proof_footer_digest", proof_size - 1, False),
    ]

    def run_proof_mut(item):
        name, off, append_byte = item
        pp = work_dir / f"tamper_{name}.vluprf"
        try:
            shutil.copyfile(proof_path, pp)
            if append_byte:
                with pp.open("ab") as out:
                    out.write(b"\x00")
            else:
                with pp.open("r+b") as out:
                    out.seek(off)
                    b0 = out.read(1)
                    assert len(b0) == 1
                    out.seek(off)
                    out.write(bytes([b0[0] ^ 0x01]))
            proc = subprocess.run([verifier, str(stmt_path), str(pp)], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 2 or ("UNIT_PROOF_REJECT" not in proc.stderr and "UNIT_PROOF_REJECT" not in proc.stdout):
                raise RuntimeError(f"[24L tamper:{name}] expected REJECT rc=2, got rc={proc.returncode}")
            return name
        finally:
            pp.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for name in pool.map(run_proof_mut, proof_muts):
            cases.append(name)
    return len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--weight-dir", type=Path, required=True)
    ap.add_argument("--prover", default="build/verilora-prove-unit")
    ap.add_argument("--verifier", default="build/verilora-verify-unit")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--gpu", type=str, default=None,
                    help="Optional explicit GPU id (default: inherit CUDA_VISIBLE_DEVICES verbatim)")
    ap.add_argument("--parallel-gpu1", type=str, default=None,
                    help="Optional distinct 2nd GPU id for parallel Run 2 determinism (opt-in only)")
    args = ap.parse_args()

    # Enforce formal Stage S2 gate requirement: S >= 64 (power of 2, <= 512).
    if args.seq_len < 64 or args.seq_len > 512 or (args.seq_len & (args.seq_len - 1)) != 0:
        raise ValueError(
            f"Stage S2 gate requires --seq-len in {{64, 128, 256, 512}}, got {args.seq_len}"
        )

    # Resolve GPU visibility strictly against initialized CUDA runtime devices (not NVML
    # pre-init counts). When CUDA_VISIBLE_DEVICES is inherited, require every token to be
    # valid, unique, and actually enumerated by CUDA runtime (len == n_visible_runtime)
    # before allowing --gpu or --parallel-gpu1 to narrow the mask.
    def parse_strict_cvd_tokens(raw_cvd: str) -> list:
        if raw_cvd.strip() == "":
            return []
        tokens = []
        seen = set()
        for tok_s in raw_cvd.split(","):
            s = tok_s.strip()
            if not s or not (s.isdigit() or s.startswith("GPU-") or s.startswith("MIG-")):
                raise ValueError(
                    f"Inherited CUDA_VISIBLE_DEVICES={raw_cvd!r} contains invalid/truncating token {s!r}; "
                    f"refusing to override with --gpu/--parallel-gpu1"
                )
            if s in seen:
                raise ValueError(
                    f"Inherited CUDA_VISIBLE_DEVICES={raw_cvd!r} contains duplicate token {s!r}; "
                    f"refusing to override with --gpu/--parallel-gpu1"
                )
            seen.add(s)
            tokens.append(s)
        return tokens

    parent_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    n_visible_runtime = 0
    if torch.cuda.is_available():
        torch.cuda.init()
        # Query CUDA runtime directly (not NVML pre-init count) and verify every ordinal.
        n_visible_runtime = int(torch._C._cuda_getDeviceCount())
        for dev_i in range(n_visible_runtime):
            _ = torch.cuda.get_device_properties(dev_i)

    if args.gpu is not None or args.parallel_gpu1 is not None:
        if args.gpu is None:
            raise ValueError("--parallel-gpu1 requires explicit --gpu so both GPUs are unambiguously distinct")
        if parent_cvd is not None:
            allowed_gpus = parse_strict_cvd_tokens(parent_cvd)
            if len(allowed_gpus) != n_visible_runtime:
                raise ValueError(
                    f"Inherited CUDA_VISIBLE_DEVICES={parent_cvd!r} enumerated {n_visible_runtime} "
                    f"runtime CUDA devices (!= {len(allowed_gpus)} tokens); refusing to override mask"
                )
            if args.gpu not in allowed_gpus:
                raise ValueError(
                    f"--gpu={args.gpu} is outside inherited visible CUDA_VISIBLE_DEVICES={parent_cvd!r}"
                )
            oracle_dev_idx = allowed_gpus.index(args.gpu)
            if args.parallel_gpu1 is not None:
                if args.parallel_gpu1 not in allowed_gpus:
                    raise ValueError(
                        f"--parallel-gpu1={args.parallel_gpu1} is outside inherited visible "
                        f"CUDA_VISIBLE_DEVICES={parent_cvd!r}"
                    )
                p2_dev_idx = allowed_gpus.index(args.parallel_gpu1)
                if p2_dev_idx == oracle_dev_idx or (
                    str(torch.cuda.get_device_properties(p2_dev_idx).uuid)
                    == str(torch.cuda.get_device_properties(oracle_dev_idx).uuid)
                ):
                    raise ValueError(
                        f"--parallel-gpu1 ({args.parallel_gpu1}) resolves to the same physical GPU as --gpu ({args.gpu})"
                    )
        else:
            if not args.gpu.isdigit() or int(args.gpu) >= n_visible_runtime:
                raise ValueError(f"--gpu={args.gpu} out of range for {n_visible_runtime} visible GPUs")
            oracle_dev_idx = int(args.gpu)
            if args.parallel_gpu1 is not None:
                if not args.parallel_gpu1.isdigit() or int(args.parallel_gpu1) >= n_visible_runtime:
                    raise ValueError(
                        f"--parallel-gpu1={args.parallel_gpu1} out of range for {n_visible_runtime} visible GPUs"
                    )
                p2_dev_idx = int(args.parallel_gpu1)
                if p2_dev_idx == oracle_dev_idx or (
                    str(torch.cuda.get_device_properties(p2_dev_idx).uuid)
                    == str(torch.cuda.get_device_properties(oracle_dev_idx).uuid)
                ):
                    raise ValueError(
                        f"--parallel-gpu1 ({args.parallel_gpu1}) resolves to the same physical GPU as --gpu ({args.gpu})"
                    )
        primary_cvd = args.gpu
    else:
        primary_cvd = parent_cvd
        oracle_dev_idx = 0

    # Create --out-dir exclusively so no file written by this script (tokens.txt,
    # targets.txt, proofs, oracle dumps, or s2_gate_report.json) can ever alias or
    # overwrite pre-existing read-only inputs in --model-dir or --weight-dir.
    out_resolved = args.out_dir.resolve()
    model_resolved = args.model_dir.resolve()
    weight_resolved = args.weight_dir.resolve()
    for label, ro_dir in (("--model-dir", model_resolved), ("--weight-dir", weight_resolved)):
        if os.path.commonpath([str(out_resolved), str(ro_dir)]) == str(ro_dir):
            raise ValueError(f"--out-dir ({args.out_dir}) must not be inside read-only {label} ({ro_dir})")
    if args.out_dir.exists() or args.out_dir.is_symlink():
        raise FileExistsError(
            f"--out-dir ({args.out_dir}) already exists; pass a fresh non-existent directory path"
        )
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(args.out_dir, 0o755)

    # Cryptographically bind weight_dir Q16 binaries directly to the SHA-256-verified checkpoint!
    print("Verifying checkpoint SHA-256 and byte-for-byte Q16 weight parity...", flush=True)
    weights_f_orig = verify_weight_dir_against_checkpoint(args.model_dir, args.weight_dir)
    model_digest = scan.EXPECTED_CKPT_SHA256
    model_rev = PINNED_MODEL_REVISION
    print(f"S2_24L_WEIGHTS_VERIFIED_ACCEPT ckpt_sha256={model_digest}", flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), use_fast=True)
    ids = tok.encode(scan.SAMPLE_TEXT, add_special_tokens=True)
    S = args.seq_len
    token_ids = np.array(ids[:S], dtype=np.int64)
    targets = np.array(ids[1:S + 1], dtype=np.int64)

    tok_file = args.out_dir / "tokens.txt"
    tgt_file = args.out_dir / "targets.txt"
    tok_file.write_text(",".join(str(int(x)) for x in token_ids) + "\n")
    tgt_file.write_text(",".join(str(int(x)) for x in targets) + "\n")

    stmt1 = args.out_dir / "sheared13b_24l_run1.vlustm"
    proof1 = args.out_dir / "sheared13b_24l_run1.vluprf"
    timing1 = args.out_dir / "sheared13b_24l_timing1.json"
    oracle_dir = args.out_dir / "oracle_run1"

    stmt2 = args.out_dir / "sheared13b_24l_run2.vlustm"
    proof2 = args.out_dir / "sheared13b_24l_run2.vluprf"
    timing2 = args.out_dir / "sheared13b_24l_timing2.json"

    base_cmd = [
        args.prover, "--v11",
        "--num-layers", "24",
        "--batch-size", "1",
        "--seq-len", str(S),
        "--hidden-dim", "2048",
        "--ffn-dim", "5504",
        "--num-heads", "16",
        "--head-dim", "128",
        "--lora-rank", "8",
        "--vocab-size", "32000",
        "--tokens-file", str(tok_file),
        "--targets-file", str(tgt_file),
        "--weight-dir", str(args.weight_dir),
        "--model-digest", model_digest,
        "--model-revision", model_rev,
    ]

    env0 = dict(os.environ)
    if primary_cvd is not None:
        env0["CUDA_VISIBLE_DEVICES"] = primary_cvd
    cmd1 = base_cmd + [
        "--statement", str(stmt1),
        "--proof", str(proof1),
        "--timing-json", str(timing1),
        "--dump-oracle-dir", str(oracle_dir),
    ]
    cmd2 = base_cmd + [
        "--statement", str(stmt2),
        "--proof", str(proof2),
        "--timing-json", str(timing2),
    ]
    print(f"Launching 24-layer Run 1 (CUDA_VISIBLE_DEVICES={env0.get('CUDA_VISIBLE_DEVICES', '<inherited>')})...", flush=True)
    p1 = subprocess.Popen(cmd1, env=env0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    p2 = None
    try:
        if args.parallel_gpu1 is not None:
            env1 = dict(os.environ)
            env1["CUDA_VISIBLE_DEVICES"] = args.parallel_gpu1
            print(f"Launching 24-layer Run 2 (determinism) in parallel on GPU {args.parallel_gpu1}...", flush=True)
            p2 = subprocess.Popen(cmd2, env=env1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        out1, err1 = p1.communicate()
        if p1.returncode != 0 or "UNIT_PROVE_V11_ACCEPT" not in out1:
            raise RuntimeError(f"Run 1 failed rc={p1.returncode}\nSTDOUT:\n{out1}\nSTDERR:\n{err1}")
        print(out1.strip(), flush=True)

        if p2 is None:
            print(f"Launching 24-layer Run 2 (determinism) sequentially...", flush=True)
            p2 = subprocess.Popen(cmd2, env=env0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out2, err2 = p2.communicate()
        if p2.returncode != 0 or "UNIT_PROVE_V11_ACCEPT" not in out2:
            raise RuntimeError(f"Run 2 failed rc={p2.returncode}\nSTDOUT:\n{out2}\nSTDERR:\n{err2}")
        print(out2.strip(), flush=True)
    except BaseException:
        for proc in (p1, p2):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        raise

    s1_sha = sha256_file(stmt1)
    s2_sha = sha256_file(stmt2)
    p1_sha = sha256_file(proof1)
    p2_sha = sha256_file(proof2)
    if s1_sha != s2_sha or p1_sha != p2_sha:
        raise RuntimeError(f"24L 2x determinism MISMATCH: stmt {s1_sha} vs {s2_sha}, proof {p1_sha} vs {p2_sha}")
    print(f"S2_24L_DETERMINISM_2X_ACCEPT stmt_sha256={s1_sha} proof_sha256={p1_sha}", flush=True)

    # Tier-1 0-diff exact int64 oracle check on the exact same GPU as Run 1
    device = torch.device(f"cuda:{oracle_dev_idx}" if torch.cuda.is_available() else "cpu")
    print("Running independent 24-layer exact int64 oracle parity check...", flush=True)
    oracle = run_exact_24l_int64_oracle(args.weight_dir, token_ids, targets, S, device)
    ometa = json.loads((oracle_dir / "oracle_meta.json").read_text())
    if int(ometa["loss_mean_q"]) != oracle["loss_mean_q"]:
        raise RuntimeError(f"24L loss_mean_q mismatch: gpu={ometa['loss_mean_q']} oracle={oracle['loss_mean_q']}")
    cpp_dump = {"H": [], "GH": [], "dA": [], "dB": [], "loss_mean_q": int(ometa["loss_mean_q"])}
    for l in range(25):
        g_h = np.fromfile(oracle_dir / f"H_{l}.i64", dtype="<i8").reshape(oracle["H"][l].shape)
        g_gh = np.fromfile(oracle_dir / f"GH_{l}.i64", dtype="<i8").reshape(oracle["GH"][l].shape)
        if not np.array_equal(g_h, oracle["H"][l]):
            raise RuntimeError(f"24L H[{l}] mismatch max_diff={np.max(np.abs(g_h - oracle['H'][l]))}")
        if not np.array_equal(g_gh, oracle["GH"][l]):
            raise RuntimeError(f"24L GH[{l}] mismatch max_diff={np.max(np.abs(g_gh - oracle['GH'][l]))}")
        cpp_dump["H"].append(g_h)
        cpp_dump["GH"].append(g_gh)
    for l in range(24):
        g_da = np.fromfile(oracle_dir / f"dA_{l}.i64", dtype="<i8").reshape(oracle["dA"][l].shape)
        g_db = np.fromfile(oracle_dir / f"dB_{l}.i64", dtype="<i8").reshape(oracle["dB"][l].shape)
        if not np.array_equal(g_da, oracle["dA"][l]):
            raise RuntimeError(f"24L dA[{l}] mismatch max_diff={np.max(np.abs(g_da - oracle['dA'][l]))}")
        if not np.array_equal(g_db, oracle["dB"][l]):
            raise RuntimeError(f"24L dB[{l}] mismatch max_diff={np.max(np.abs(g_db - oracle['dB'][l]))}")
        cpp_dump["dA"].append(g_da)
        cpp_dump["dB"].append(g_db)
    print(f"S2_24L_ORACLE_0DIFF_ACCEPT loss_mean_q={oracle['loss_mean_q']}", flush=True)

    # Tier-2 FP64 numerical fidelity check against original FP32->FP64 checkpoint
    print("Running Tier-2 FP64 numerical fidelity check against original checkpoint...", flush=True)
    tier2 = run_tier2_fp64_check(weights_f_orig, args.weight_dir, cpp_dump, token_ids, targets, S, device)
    del weights_f_orig
    print(
        f"S2_24L_TIER2_FP64_ACCEPT loss_rel={tier2['loss_rel_err']:.6e} "
        f"H24_rel={tier2['H']['H[24]']['rel_l2']:.6e} "
        f"dA_worst={tier2['dA_worst_rel_l2']:.6e} dA_min_cos={tier2['dA_min_cos']:.6f} "
        f"dB_worst={tier2['dB_worst_rel_l2']:.6e} dB_min_cos={tier2['dB_min_cos']:.6f}",
        flush=True,
    )

    # Pure-CPU zero-CUDA verification + isolated child peak RSS via bare `python3 -S` wrapper
    # so parent PyTorch allocations never contaminate the verifier's kernel ru_maxrss.
    env_cpu = dict(os.environ)
    env_cpu["CUDA_VISIBLE_DEVICES"] = ""
    print("Running pure-CPU zero-CUDA verilora-verify-unit on 24-layer proof...", flush=True)
    t_v0 = time.time()
    v_out_path = args.out_dir / "verify_cpu.stdout"
    v_err_path = args.out_dir / "verify_cpu.stderr"
    wrapper_code = (
        "import os, sys, subprocess; "
        "out_p, err_p = sys.argv[1], sys.argv[2]; cmd = sys.argv[3:]; "
        "fo = open(out_p, 'w'); fe = open(err_p, 'w'); "
        "p = subprocess.Popen(cmd, stdout=fo, stderr=fe); "
        "_, st, ru = os.wait4(p.pid, 0); fo.close(); fe.close(); "
        "rc = os.waitstatus_to_exitcode(st); "
        "print(f'RC={rc} MAX_RSS_KB={ru.ru_maxrss}'); "
        "sys.exit(0 if rc == 0 else rc)"
    )
    wproc = subprocess.run(
        [sys.executable, "-S", "-c", wrapper_code, str(v_out_path), str(v_err_path),
         args.verifier, str(stmt1), str(proof1)],
        env=env_cpu, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    v_wall = time.time() - t_v0
    v_stdout = v_out_path.read_text() if v_out_path.exists() else ""
    v_stderr = v_err_path.read_text() if v_err_path.exists() else ""
    if wproc.returncode != 0 or "UNIT_PROOF_ACCEPT" not in v_stdout:
        raise RuntimeError(
            f"24L CPU verify FAILED rc={wproc.returncode}\nSTDOUT:\n{v_stdout}\nSTDERR:\n{v_stderr}\nWRAPPER:\n{wproc.stderr}"
        )
    max_rss_kb = 0
    for tok_s in wproc.stdout.strip().split():
        if tok_s.startswith("MAX_RSS_KB="):
            max_rss_kb = int(tok_s.split("=", 1)[1])
    print(f"{v_stdout.strip()} wall_s={v_wall:.2f} max_rss_mb={max_rss_kb / 1024.0:.2f}", flush=True)

    # Targeted tamper checks on the real 24-layer proof
    print("Running targeted tamper suite on real 24-layer statement & proof...", flush=True)
    n_tamper = run_targeted_24l_tamper(args.verifier, stmt1, proof1, args.out_dir)
    print(f"S2_24L_TAMPER_ACCEPT cases={n_tamper}", flush=True)

    t1_data = json.loads(timing1.read_text())
    summary = {
        "model": PINNED_MODEL_NAME,
        "revision": model_rev,
        "model_digest": model_digest,
        "seq_len": S,
        "statement_sha256": s1_sha,
        "proof_sha256": p1_sha,
        "determinism_2x_pass": True,
        "weights_verified_against_ckpt": True,
        "oracle_0diff_pass": True,
        "tier2_fp64_pass": True,
        "tier2_fp64": {
            "loss_abs_err": tier2["loss_abs_err"],
            "loss_rel_err": tier2["loss_rel_err"],
            "H24_rel_l2": tier2["H"]["H[24]"]["rel_l2"],
            "H_max_rel_l2_all25": tier2["H_max_rel_l2"],
            "H_per_layer_rel_l2": {k: v["rel_l2"] for k, v in tier2["H"].items()},
            "dA_median_rel_l2": tier2["dA_median_rel_l2"],
            "dA_worst_rel_l2": tier2["dA_worst_rel_l2"],
            "dA_min_cos": tier2["dA_min_cos"],
            "dB_median_rel_l2": tier2["dB_median_rel_l2"],
            "dB_worst_rel_l2": tier2["dB_worst_rel_l2"],
            "dB_min_cos": tier2["dB_min_cos"],
        },
        "verify_cpu_accept_line": v_stdout.strip(),
        "verify_cpu_wall_s": v_wall,
        "verify_cpu_max_rss_mb": max_rss_kb / 1024.0,
        "tamper_cases_rejected": n_tamper,
        "prover_timing": t1_data,
    }
    report_path = args.out_dir / "s2_gate_report.json"
    report_path.write_text(json.dumps(summary, indent=2))
    print(f"S2_24L_GATE_ALL_ACCEPT report={report_path}", flush=True)


if __name__ == "__main__":
    main()
