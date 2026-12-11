#include "unit-schedule.hpp"

#include <algorithm>

namespace verilora_unit {

UnitTensorView unit_make_lookup_query_view(const UnitTensorMeta& src_meta,
                                           std::uint32_t table_N,
                                           const UnitFr& pad_const,
                                           std::uint32_t& query_D_out) {
    if (!unit_is_pow2(table_N) || table_N < 2U) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "table_N must be pow2 >= 2");
    }
    const std::uint64_t e_src =
        static_cast<std::uint64_t>(src_meta.phys_rows) *
        static_cast<std::uint64_t>(src_meta.phys_cols);
    const std::uint64_t qd = std::max<std::uint64_t>(e_src, table_N);
    if (!unit_is_pow2(qd) || qd > kUnitMaxPhysElems) {
        throw UnitProofError("ERR_BOUNDS", "lookup query_D exceeds 2^26");
    }
    query_D_out = static_cast<std::uint32_t>(qd);
    const bool has_2d_pad =
        (src_meta.logical_rows < src_meta.phys_rows) ||
        (src_meta.logical_cols < src_meta.phys_cols);
    if (e_src < table_N || has_2d_pad) {
        const std::uint32_t K = unit_log2_pow2(qd);
        return view_const_pad(src_meta.tensor_id, K, pad_const);
    }
    return view_direct(src_meta.tensor_id, false);
}

namespace {

class ScheduleBuilder {
   public:
    ScheduleBuilder(std::uint32_t batch_size, std::uint32_t layer_start)
        : tables_(UnitPublicTables::get()),
          batch_(batch_size),
          layer_(static_cast<std::uint16_t>(layer_start)),
          T_(batch_size * kUnitS1SeqLen) {
        sched_.batch_size = batch_size;
        sched_.layer_start = layer_start;
        sched_.tensors = unit_expected_s1_boundaries(batch_size, layer_start);
    }

    UnitSchedule build() {
        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const UnitFr neg_attn_scale = fr_neg(fr_from_u64(kUnitS1AttnScale));

        // ---- Stage 1: Forward Backbone ----
        cur_stage_ = 1;
        auto rms1 = emit_rms_norm_fwd(kTidLayerInputX, kTidWGamma1);
        const std::uint32_t inv1 = rms1.first;
        const std::uint32_t n1 = rms1.second;

        const std::uint32_t q = emit_matmul_rescaled_new(
            view_direct(n1), view_direct(kTidWQ),
            T_, kUnitS1HiddenDim, kUnitS1HiddenDim, kRoleAct);
        const std::uint32_t k = emit_matmul_rescaled_new(
            view_direct(n1), view_direct(kTidWK),
            T_, kUnitS1HiddenDim, kUnitS1HiddenDim, kRoleAct);
        const std::uint32_t vbase = emit_matmul_rescaled_new(
            view_direct(n1), view_direct(kTidWV),
            T_, kUnitS1HiddenDim, kUnitS1HiddenDim, kRoleAct);
        const std::uint32_t l = emit_matmul_rescaled_new(
            view_direct(n1), view_direct(kTidLoraA, true),
            T_, kUnitS1HiddenDim, kUnitS1LoraRank, kRoleAct);
        const std::uint32_t delta = emit_matmul_rescaled_new(
            view_direct(l), view_direct(kTidLoraB, true),
            T_, kUnitS1LoraRank, kUnitS1HiddenDim, kRoleAct);
        const std::uint32_t v = emit_commit(kRoleAct, T_, kUnitS1HiddenDim, false);
        emit_affine(T_, kUnitS1HiddenDim, fr_zero(), {
            {one, view_direct(v)},
            {neg_one, view_direct(vbase)},
            {neg_one, view_direct(delta)},
        });
        const std::uint32_t qr = emit_rope(q, true);
        const std::uint32_t kr = emit_rope(k, true);

        // ---- Stage 2: Forward Multi-Head Attention ----
        cur_stage_ = 2;
        const std::uint32_t P_ALL = emit_commit(
            kRoleAct, batch_ * kUnitS1NumHeads * kUnitS1SeqLen, kUnitS1SeqLen, false);
        const std::uint32_t CONTEXT = emit_commit(kRoleAct, T_, kUnitS1HiddenDim, false);
        for (std::uint32_t b = 0; b < batch_; ++b) {
            for (std::uint32_t h = 0; h < kUnitS1NumHeads; ++h) {
                const std::uint32_t score = emit_matmul_rescaled_new(
                    view_head_slice(qr, b, h, false),
                    view_head_slice(kr, b, h, true),
                    kUnitS1SeqLen, kUnitS1HeadDim, kUnitS1SeqLen, kRoleAct);
                const std::uint32_t score_sraw =
                    emit_commit(kRoleRaw, kUnitS1SeqLen, kUnitS1SeqLen, false);
                const std::uint32_t score_s =
                    emit_commit(kRoleAct, kUnitS1SeqLen, kUnitS1SeqLen, false);
                emit_affine(kUnitS1SeqLen, kUnitS1SeqLen, fr_zero(), {
                    {one, view_direct(score_sraw)},
                    {neg_attn_scale, view_direct(score)},
                });
                emit_rescale(view_direct(score_sraw), view_direct(score_s),
                             kUnitS1SeqLen, kUnitS1SeqLen, kUnitS1FixedPointQ, 4);
                emit_causal_softmax(score_s, view_bhs_slice(P_ALL, b, h, false));
                emit_matmul_rescaled_into(
                    view_bhs_slice(P_ALL, b, h, false),
                    view_head_slice(v, b, h, false),
                    view_head_slice(CONTEXT, b, h, false),
                    kUnitS1SeqLen, kUnitS1SeqLen, kUnitS1HeadDim);
            }
        }

        // ---- Stage 3: Forward O-proj, Residual, RMSNorm2 & SwiGLU MLP ----
        cur_stage_ = 3;
        const std::uint32_t attn_out = emit_matmul_rescaled_new(
            view_direct(CONTEXT), view_direct(kTidWO),
            T_, kUnitS1HiddenDim, kUnitS1HiddenDim, kRoleAct);
        const std::uint32_t r1 = emit_commit(kRoleAct, T_, kUnitS1HiddenDim, false);
        emit_affine(T_, kUnitS1HiddenDim, fr_zero(), {
            {one, view_direct(r1)},
            {neg_one, view_direct(kTidLayerInputX)},
            {neg_one, view_direct(attn_out)},
        });
        auto rms2 = emit_rms_norm_fwd(r1, kTidWGamma2);
        const std::uint32_t inv2 = rms2.first;
        const std::uint32_t n2 = rms2.second;

        const std::uint32_t up = emit_matmul_rescaled_new(
            view_direct(n2), view_direct(kTidWUp),
            T_, kUnitS1HiddenDim, kUnitS1FfnDim, kRoleAct);
        const std::uint32_t gate = emit_matmul_rescaled_new(
            view_direct(n2), view_direct(kTidWGate),
            T_, kUnitS1HiddenDim, kUnitS1FfnDim, kRoleAct);
        const std::uint32_t act = emit_commit_zp(kRoleAct, T_, kUnitS1FfnDim);
        emit_lookup_mapping(gate, act, kTableSilu, 524288U);
        const std::uint32_t hidden = emit_hadamard_rescaled_new(
            view_direct(act), view_direct(up), T_, kUnitS1FfnDim, kRoleAct);
        const std::uint32_t mlp = emit_matmul_rescaled_new(
            view_direct(hidden), view_direct(kTidWDown),
            T_, kUnitS1FfnDim, kUnitS1HiddenDim, kRoleAct);
        emit_affine(T_, kUnitS1HiddenDim, fr_zero(), {
            {one, view_direct(kTidLayerOutputY)},
            {neg_one, view_direct(r1)},
            {neg_one, view_direct(mlp)},
        });

        // ---- Stage 4: Backward MLP & RMSNorm2 ----
        cur_stage_ = 4;
        const std::uint32_t ghidden = emit_matmul_rescaled_new(
            view_direct(kTidUpstreamGradDY), view_direct(kTidWDown, true),
            T_, kUnitS1HiddenDim, kUnitS1FfnDim, kRoleGradAux);
        const std::uint32_t gact = emit_hadamard_rescaled_new(
            view_direct(ghidden), view_direct(up), T_, kUnitS1FfnDim, kRoleGradAux);
        const std::uint32_t gup = emit_hadamard_rescaled_new(
            view_direct(ghidden), view_direct(act), T_, kUnitS1FfnDim, kRoleGradAux);
        const std::uint32_t silu_deriv = emit_commit_zp(kRoleGradAux, T_, kUnitS1FfnDim);
        emit_lookup_mapping(gate, silu_deriv, kTableSiluGrad, 524288U);
        const std::uint32_t ggate = emit_hadamard_rescaled_new(
            view_direct(gact), view_direct(silu_deriv), T_, kUnitS1FfnDim, kRoleGradAux);
        const std::uint32_t gn2_up = emit_matmul_rescaled_new(
            view_direct(gup), view_direct(kTidWUp, true),
            T_, kUnitS1FfnDim, kUnitS1HiddenDim, kRoleGradAux);
        const std::uint32_t gn2_gate = emit_matmul_rescaled_new(
            view_direct(ggate), view_direct(kTidWGate, true),
            T_, kUnitS1FfnDim, kUnitS1HiddenDim, kRoleGradAux);
        const std::uint32_t gn2 = emit_commit(kRoleGradAux, T_, kUnitS1HiddenDim, false);
        emit_affine(T_, kUnitS1HiddenDim, fr_zero(), {
            {one, view_direct(gn2)},
            {neg_one, view_direct(gn2_up)},
            {neg_one, view_direct(gn2_gate)},
        });
        const std::uint32_t gr1_norm = emit_rms_norm_bwd(r1, kTidWGamma2, gn2, inv2);
        const std::uint32_t gr1 = emit_commit(kRoleGradAux, T_, kUnitS1HiddenDim, false);
        emit_affine(T_, kUnitS1HiddenDim, fr_zero(), {
            {one, view_direct(gr1)},
            {neg_one, view_direct(kTidUpstreamGradDY)},
            {neg_one, view_direct(gr1_norm)},
        });
        const std::uint32_t gcontext = emit_matmul_rescaled_new(
            view_direct(gr1), view_direct(kTidWO, true),
            T_, kUnitS1HiddenDim, kUnitS1HiddenDim, kRoleGradAux);

        // ---- Stage 5: Backward Multi-Head Attention ----
        cur_stage_ = 5;
        const std::uint32_t GV = emit_commit(kRoleGradAux, T_, kUnitS1HiddenDim, false);
        const std::uint32_t GQR = emit_commit(kRoleGradAux, T_, kUnitS1HiddenDim, false);
        const std::uint32_t GKR = emit_commit(kRoleGradAux, T_, kUnitS1HiddenDim, false);
        for (std::uint32_t b = 0; b < batch_; ++b) {
            for (std::uint32_t h = 0; h < kUnitS1NumHeads; ++h) {
                emit_matmul_rescaled_into(
                    view_bhs_slice(P_ALL, b, h, true),
                    view_head_slice(gcontext, b, h, false),
                    view_head_slice(GV, b, h, false),
                    kUnitS1SeqLen, kUnitS1SeqLen, kUnitS1HeadDim);
                const std::uint32_t gp = emit_matmul_rescaled_new(
                    view_head_slice(gcontext, b, h, false),
                    view_head_slice(v, b, h, true),
                    kUnitS1SeqLen, kUnitS1HeadDim, kUnitS1SeqLen, kRoleGradAux);
                const std::uint32_t gs =
                    emit_softmax_bwd(view_bhs_slice(P_ALL, b, h, false), gp);
                const std::uint32_t gs_sraw =
                    emit_commit(kRoleRaw, kUnitS1SeqLen, kUnitS1SeqLen, false);
                const std::uint32_t gs_pre =
                    emit_commit(kRoleGradAux, kUnitS1SeqLen, kUnitS1SeqLen, false);
                emit_affine(kUnitS1SeqLen, kUnitS1SeqLen, fr_zero(), {
                    {one, view_direct(gs_sraw)},
                    {neg_attn_scale, view_direct(gs)},
                });
                emit_rescale(view_direct(gs_sraw), view_direct(gs_pre),
                             kUnitS1SeqLen, kUnitS1SeqLen, kUnitS1FixedPointQ, 4);
                emit_matmul_rescaled_into(
                    view_direct(gs_pre),
                    view_head_slice(kr, b, h, false),
                    view_head_slice(GQR, b, h, false),
                    kUnitS1SeqLen, kUnitS1SeqLen, kUnitS1HeadDim);
                emit_matmul_rescaled_into(
                    view_direct(gs_pre, true),
                    view_head_slice(qr, b, h, false),
                    view_head_slice(GKR, b, h, false),
                    kUnitS1SeqLen, kUnitS1SeqLen, kUnitS1HeadDim);
            }
        }

        // ---- Stage 6: Backward RoPE, LoRA dB/dA & Downstream DX ----
        cur_stage_ = 6;
        const std::uint32_t gq = emit_rope(GQR, false);
        const std::uint32_t gk = emit_rope(GKR, false);
        emit_matmul_rescaled_into(
            view_direct(GV, true), view_direct(l), view_direct(kTidLoraDB),
            kUnitS1HiddenDim, T_, kUnitS1LoraRank);
        const std::uint32_t dl = emit_matmul_rescaled_new(
            view_direct(GV), view_direct(kTidLoraB),
            T_, kUnitS1HiddenDim, kUnitS1LoraRank, kRoleGradAux);
        emit_matmul_rescaled_into(
            view_direct(dl, true), view_direct(n1), view_direct(kTidLoraDA),
            kUnitS1LoraRank, T_, kUnitS1HiddenDim);
        const std::uint32_t gn1_q = emit_matmul_rescaled_new(
            view_direct(gq), view_direct(kTidWQ, true),
            T_, kUnitS1HiddenDim, kUnitS1HiddenDim, kRoleGradAux);
        const std::uint32_t gn1_k = emit_matmul_rescaled_new(
            view_direct(gk), view_direct(kTidWK, true),
            T_, kUnitS1HiddenDim, kUnitS1HiddenDim, kRoleGradAux);
        const std::uint32_t gn1_v = emit_matmul_rescaled_new(
            view_direct(GV), view_direct(kTidWV, true),
            T_, kUnitS1HiddenDim, kUnitS1HiddenDim, kRoleGradAux);
        const std::uint32_t gn1_lora = emit_matmul_rescaled_new(
            view_direct(dl), view_direct(kTidLoraA),
            T_, kUnitS1LoraRank, kUnitS1HiddenDim, kRoleGradAux);
        const std::uint32_t gn1 = emit_commit(kRoleGradAux, T_, kUnitS1HiddenDim, false);
        emit_affine(T_, kUnitS1HiddenDim, fr_zero(), {
            {one, view_direct(gn1)},
            {neg_one, view_direct(gn1_q)},
            {neg_one, view_direct(gn1_k)},
            {neg_one, view_direct(gn1_v)},
            {neg_one, view_direct(gn1_lora)},
        });
        const std::uint32_t gx_norm = emit_rms_norm_bwd(kTidLayerInputX, kTidWGamma1, gn1, inv1);
        emit_affine(T_, kUnitS1HiddenDim, fr_zero(), {
            {one, view_direct(kTidDownstreamGradDX)},
            {neg_one, view_direct(gr1)},
            {neg_one, view_direct(gx_norm)},
        });

        verify_frozen_counts();
        return sched_;
    }

   private:
    const UnitPublicTables& tables_;
    std::uint32_t batch_;
    std::uint16_t layer_;
    std::uint32_t T_;
    std::uint8_t cur_stage_ = 1;
    UnitSchedule sched_;

    void require_registered_view(const UnitTensorView& v) const {
        v.validate_syntax();
        if (v.is_public_sentinel()) return;
        if (v.tensor_id >= sched_.tensors.size()) {
            throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                                 "schedule referenced unregistered tensor_id");
        }
    }

    UnitScheduledRecord& push_record(std::uint16_t type) {
        UnitScheduledRecord rec{};
        rec.seq_idx = static_cast<std::uint32_t>(sched_.records.size());
        rec.record_type = type;
        rec.stage = cur_stage_;
        sched_.stage_counts[cur_stage_ - 1U] += 1U;
        sched_.records.push_back(std::move(rec));
        return sched_.records.back();
    }

    std::uint32_t emit_commit(std::uint16_t role_id,
                              std::uint32_t rows,
                              std::uint32_t cols,
                              bool folded) {
        const UnitLayoutKind layout =
            folded ? UnitLayoutKind::FlatFolded : UnitLayoutKind::Padded2D;
        UnitTensorMeta m{};
        m.tensor_id = static_cast<std::uint32_t>(sched_.tensors.size());
        m.role_id = role_id;
        m.layer_idx = layer_;
        m.layout_kind = static_cast<std::uint8_t>(layout);
        m.logical_rows = rows;
        m.logical_cols = cols;
        unit_compute_phys_shape(layout, rows, cols, m.phys_rows, m.phys_cols);
        sched_.tensors.push_back(m);

        UnitScheduledRecord& rec = push_record(kRecCommitTensor);
        rec.commit_meta = m;
        return m.tensor_id;
    }

    std::uint32_t emit_commit_zp(std::uint16_t role_id,
                                 std::uint32_t rows,
                                 std::uint32_t cols) {
        const std::uint32_t tid = emit_commit(role_id, rows, cols, false);
        const UnitTensorMeta& m = sched_.tensors[tid];
        if (m.logical_rows < m.phys_rows || m.logical_cols < m.phys_cols) {
            UnitScheduledRecord& mz = push_record(kRecMaskZero);
            mz.rows = rows;
            mz.cols = cols;
            mz.had_out = view_direct(tid);
        }
        return tid;
    }

    void emit_affine(std::uint32_t rows,
                     std::uint32_t cols,
                     const UnitFr& const_term,
                     std::vector<UnitAffineTermSpec> terms) {
        for (const auto& t : terms) require_registered_view(t.view);
        UnitScheduledRecord& rec = push_record(kRecAffineEqual);
        rec.rows = rows;
        rec.cols = cols;
        rec.const_term = const_term;
        rec.affine_terms = std::move(terms);
    }

    void emit_rope_pair_perm(std::uint32_t num_th,
                             std::uint32_t half_hd,
                             const UnitTensorView& in_v,
                             const UnitTensorView& paired_v) {
        require_registered_view(in_v);
        require_registered_view(paired_v);
        UnitScheduledRecord& rec = push_record(kRecRopePairPerm);
        rec.num_tokens_heads = num_th;
        rec.half_hd = half_hd;
        rec.perm_in = in_v;
        rec.perm_paired = paired_v;
    }

    void emit_hadamard(std::uint32_t rows,
                       std::uint32_t cols,
                       const UnitTensorView& out_v,
                       const UnitTensorView& left_v,
                       const UnitTensorView& right_v) {
        require_registered_view(out_v);
        require_registered_view(left_v);
        require_registered_view(right_v);
        UnitScheduledRecord& rec = push_record(kRecHadamard);
        rec.rows = rows;
        rec.cols = cols;
        rec.had_out = out_v;
        rec.had_left = left_v;
        rec.had_right = right_v;
    }

    void emit_matmul(std::uint32_t m,
                     std::uint32_t k,
                     std::uint32_t n,
                     const UnitTensorView& a_v,
                     const UnitTensorView& b_v,
                     const UnitTensorView& c_v) {
        require_registered_view(a_v);
        require_registered_view(b_v);
        require_registered_view(c_v);
        UnitScheduledRecord& rec = push_record(kRecMatmul);
        rec.mm_m = m;
        rec.mm_k = k;
        rec.mm_n = n;
        rec.mm_a = a_v;
        rec.mm_b = b_v;
        rec.mm_c = c_v;
    }

    void emit_lookup_range(std::uint32_t q_tid,
                           std::int32_t low,
                           std::uint32_t table_N) {
        const std::uint32_t mult_tid =
            emit_commit(kRoleMult, 1U, table_N, table_N > kUnitMaxPhysCols);
        std::uint32_t qd = 0;
        const UnitTensorView q_view =
            unit_make_lookup_query_view(sched_.tensors[q_tid], table_N, fr_zero(), qd);
        require_registered_view(q_view);
        UnitScheduledRecord& rec = push_record(kRecLookupRange);
        rec.lu_query_D = qd;
        rec.lu_table_N = table_N;
        rec.lu_table_low = low;
        rec.lu_query_in = q_view;
        rec.lu_mult = view_direct(mult_tid);
    }

    void emit_lookup_mapping(std::uint32_t in_tid,
                             std::uint32_t out_tid,
                             std::uint16_t table_id,
                             std::uint32_t table_N) {
        const std::uint32_t mult_tid =
            emit_commit(kRoleMult, 1U, table_N, table_N > kUnitMaxPhysCols);
        const UnitFr pad_in = unit_fr_from_i64(tables_.table_low(table_id));
        const UnitFr pad_out = unit_fr_from_i64(tables_.table_output_at0(table_id));
        std::uint32_t qd_in = 0;
        std::uint32_t qd_out = 0;
        const UnitTensorView in_view =
            unit_make_lookup_query_view(sched_.tensors[in_tid], table_N, pad_in, qd_in);
        const UnitTensorView out_view =
            unit_make_lookup_query_view(sched_.tensors[out_tid], table_N, pad_out, qd_out);
        if (qd_in != qd_out) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "LookupMapping in/out query_D mismatch");
        }
        require_registered_view(in_view);
        require_registered_view(out_view);
        UnitScheduledRecord& rec = push_record(kRecLookupMapping);
        rec.lu_query_D = qd_in;
        rec.lu_table_N = table_N;
        rec.lu_table_low = tables_.table_low(table_id);
        rec.lu_table_id = table_id;
        rec.lu_query_in = in_view;
        rec.lu_query_out = out_view;
        rec.lu_mult = view_direct(mult_tid);
    }

    void emit_radix16_range(const UnitTensorView& val_view,
                            std::uint32_t M,
                            std::uint32_t N,
                            const UnitFr& offset,
                            std::uint32_t L) {
        require_registered_view(val_view);
        const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
        const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
        const std::uint32_t limbs = emit_commit(kRoleLimbs, L * Mp, Np, false);
        std::vector<UnitAffineTermSpec> terms;
        terms.reserve(1U + L);
        terms.push_back({fr_one(), val_view});
        const UnitFr base = fr_from_u64(65536ULL);
        UnitFr pow_val = fr_one();
        for (std::uint32_t l = 0; l < L; ++l) {
            terms.push_back({fr_neg(pow_val), view_row_select(limbs, l, Mp)});
            pow_val = fr_mul(pow_val, base);
        }
        emit_affine(M, N, offset, std::move(terms));
        emit_lookup_range(limbs, 0, 65536U);
    }

    void emit_rescale(const UnitTensorView& in_view,
                      const UnitTensorView& out_view,
                      std::uint32_t M,
                      std::uint32_t N,
                      std::uint32_t scale_s,
                      std::uint16_t L) {
        require_registered_view(in_view);
        require_registered_view(out_view);
        const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
        const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
        const std::uint32_t rem = emit_commit(kRoleRem, M, N, false);
        const std::uint32_t rem_mult =
            emit_commit(kRoleMult, 1U, scale_s, scale_s > kUnitMaxPhysCols);
        const std::uint32_t q_limbs = emit_commit(kRoleLimbs, L * Mp, Np, false);
        const std::uint32_t ql_mult = emit_commit(kRoleMult, 1U, 65536U, true);

        std::uint32_t rem_qd = 0;
        std::uint32_t ql_qd = 0;
        const UnitTensorView rem_qv =
            unit_make_lookup_query_view(sched_.tensors[rem], scale_s, fr_zero(), rem_qd);
        const UnitTensorView ql_qv =
            unit_make_lookup_query_view(sched_.tensors[q_limbs], 65536U, fr_zero(), ql_qd);

        UnitScheduledRecord& rec = push_record(kRecRescale);
        rec.rows = M;
        rec.cols = N;
        rec.rs_scale_s = scale_s;
        rec.rs_quotient_limbs = L;
        rec.rs_input = in_view;
        rec.rs_quotient = out_view;
        rec.rs_remainder = view_direct(rem);
        rec.rs_q_limbs = view_direct(q_limbs);
        rec.rs_rem_mult_tid = rem_mult;
        rec.rs_ql_mult_tid = ql_mult;
        rec.rs_rem_query_view = rem_qv;
        rec.rs_ql_query_view = ql_qv;
        rec.rs_rem_query_D = rem_qd;
        rec.rs_ql_query_D = ql_qd;
    }

    std::uint32_t emit_matmul_rescaled_new(const UnitTensorView& A,
                                           const UnitTensorView& B,
                                           std::uint32_t M,
                                           std::uint32_t K,
                                           std::uint32_t N,
                                           std::uint16_t out_role) {
        const std::uint32_t raw = emit_commit_zp(kRoleRaw, M, N);
        const std::uint32_t out = emit_commit_zp(out_role, M, N);
        emit_matmul(M, K, N, A, B, view_direct(raw));
        emit_rescale(view_direct(raw), view_direct(out), M, N, kUnitS1FixedPointQ, 4);
        return out;
    }

    void emit_matmul_rescaled_into(const UnitTensorView& A,
                                   const UnitTensorView& B,
                                   const UnitTensorView& target_view,
                                   std::uint32_t M,
                                   std::uint32_t K,
                                   std::uint32_t N) {
        const std::uint32_t raw = emit_commit_zp(kRoleRaw, M, N);
        emit_matmul(M, K, N, A, B, view_direct(raw));
        emit_rescale(view_direct(raw), target_view, M, N, kUnitS1FixedPointQ, 4);
    }

    std::uint32_t emit_hadamard_rescaled_new(const UnitTensorView& A,
                                             const UnitTensorView& B,
                                             std::uint32_t M,
                                             std::uint32_t N,
                                             std::uint16_t out_role) {
        const std::uint32_t raw = emit_commit_zp(kRoleRaw, M, N);
        const std::uint32_t out = emit_commit_zp(out_role, M, N);
        emit_hadamard(M, N, view_direct(raw), A, B);
        emit_rescale(view_direct(raw), view_direct(out), M, N, kUnitS1FixedPointQ, 4);
        return out;
    }

    std::pair<std::uint32_t, std::uint32_t> emit_rms_norm_fwd(
        std::uint32_t x_tid,
        std::uint32_t gamma_tid) {
        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const UnitFr neg_two = fr_neg(fr_from_u64(2ULL));
        const UnitFr neg_eps = fr_neg(fr_from_u64(kUnitS1RmsEpsDenRaw));

        const std::uint32_t squares = emit_commit(kRoleRmsAux, T_, kUnitS1HiddenDim, false);
        const std::uint32_t sums = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t den = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t inv = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t lo_f = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t hi_f = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t lo_sq = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t hi_sq = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t lo_p = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t hi_p = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t lo_sl = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t hi_sl = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t raw1 = emit_commit(kRoleRaw, T_, kUnitS1HiddenDim, false);
        const std::uint32_t norm = emit_commit(kRoleRmsAux, T_, kUnitS1HiddenDim, false);
        const std::uint32_t raw2 = emit_commit(kRoleRaw, T_, kUnitS1HiddenDim, false);
        const std::uint32_t out = emit_commit(kRoleAct, T_, kUnitS1HiddenDim, false);

        emit_hadamard(T_, kUnitS1HiddenDim, view_direct(squares),
                      view_direct(x_tid), view_direct(x_tid));
        emit_matmul(T_, kUnitS1HiddenDim, 1U, view_direct(squares),
                    view_public(kPubOnes), view_direct(sums));
        emit_affine(1U, T_, neg_eps, {
            {one, view_direct(den)},
            {neg_one, view_direct(sums)},
        });
        emit_radix16_range(view_direct(inv), 1U, T_, fr_zero(), 2U);
        emit_radix16_range(view_direct(den), 1U, T_, fr_zero(), 4U);
        emit_affine(1U, T_, one, {
            {one, view_direct(lo_f)},
            {neg_two, view_direct(inv)},
        });
        emit_affine(1U, T_, neg_one, {
            {one, view_direct(hi_f)},
            {neg_two, view_direct(inv)},
        });
        emit_hadamard(1U, T_, view_direct(lo_sq), view_direct(lo_f), view_direct(lo_f));
        emit_hadamard(1U, T_, view_direct(hi_sq), view_direct(hi_f), view_direct(hi_f));
        emit_hadamard(1U, T_, view_direct(lo_p), view_direct(lo_sq), view_direct(den));
        emit_hadamard(1U, T_, view_direct(hi_p), view_direct(hi_sq), view_direct(den));
        emit_affine(1U, T_, fr_zero(), {
            {one, view_direct(lo_p)},
            {one, view_direct(lo_sl)},
            {neg_one, view_public(kPubRmsTarget)},
        });
        emit_affine(1U, T_, fr_zero(), {
            {one, view_direct(hi_p)},
            {neg_one, view_direct(hi_sl)},
            {neg_one, view_public(kPubRmsTarget)},
        });
        emit_radix16_range(view_direct(lo_sl), 1U, T_, fr_zero(), 8U);
        emit_radix16_range(view_direct(hi_sl), 1U, T_, fr_zero(), 8U);
        emit_hadamard(T_, kUnitS1HiddenDim, view_direct(raw1),
                      view_direct(x_tid),
                      view_row_broadcast(inv, T_, kUnitS1HiddenDim));
        emit_rescale(view_direct(raw1), view_direct(norm),
                     T_, kUnitS1HiddenDim, kUnitS1FixedPointQ, 4);
        emit_hadamard(T_, kUnitS1HiddenDim, view_direct(raw2),
                      view_direct(norm),
                      view_col_broadcast(gamma_tid, T_, kUnitS1HiddenDim));
        emit_rescale(view_direct(raw2), view_direct(out),
                     T_, kUnitS1HiddenDim, kUnitS1FixedPointQ, 4);
        return {inv, out};
    }

    std::uint32_t emit_rope(std::uint32_t in_tid, bool forward) {
        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const std::uint32_t paired = emit_commit(kRoleRopeAux, T_, kUnitS1HiddenDim, false);
        const std::uint32_t left = emit_commit(kRoleRopeAux, T_, kUnitS1HiddenDim, false);
        const std::uint32_t right = emit_commit(kRoleRopeAux, T_, kUnitS1HiddenDim, false);
        const std::uint32_t raw = emit_commit(kRoleRopeAux, T_, kUnitS1HiddenDim, false);
        const std::uint32_t out = emit_commit(
            forward ? kRoleAct : kRoleGradAux, T_, kUnitS1HiddenDim, false);
        const std::uint32_t sin_pub = forward ? kPubRopeSinFwd : kPubRopeSinInv;

        emit_rope_pair_perm(T_ * kUnitS1NumHeads, kUnitS1HeadDim / 2U,
                            view_direct(in_tid), view_direct(paired));
        emit_hadamard(T_, kUnitS1HiddenDim, view_direct(left),
                      view_direct(in_tid), view_public(kPubRopeCos));
        emit_hadamard(T_, kUnitS1HiddenDim, view_direct(right),
                      view_direct(paired), view_public(sin_pub));
        emit_affine(T_, kUnitS1HiddenDim, fr_zero(), {
            {one, view_direct(raw)},
            {neg_one, view_direct(left)},
            {neg_one, view_direct(right)},
        });
        emit_rescale(view_direct(raw), view_direct(out),
                     T_, kUnitS1HiddenDim, kUnitS1FixedPointQ, 4);
        return out;
    }

    void emit_causal_softmax(std::uint32_t score_tid, const UnitTensorView& p_view) {
        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const UnitFr neg_two = fr_neg(fr_from_u64(2ULL));
        const UnitFr q_fr = fr_from_u64(kUnitS1FixedPointQ);
        const std::uint32_t S = kUnitS1SeqLen;

        const std::uint32_t sel = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t diff = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t shifted = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t neg_sh = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t mapped = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t exp_v = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t q_prod = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t rem = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t rem_sl = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t max_v = emit_commit(kRoleSoftmaxAux, 1U, S, false);
        const std::uint32_t den = emit_commit(kRoleSoftmaxAux, 1U, S, false);
        const std::uint32_t half = emit_commit(kRoleSoftmaxAux, 1U, S, false);
        const std::uint32_t parity = emit_commit(kRoleSoftmaxAux, 1U, S, false);

        emit_hadamard(S, S, view_direct(sel), view_direct(sel), view_direct(sel));
        emit_hadamard(S, S, view_direct(sel), view_direct(sel), view_public(kPubCausalMask));
        emit_affine(S, S, fr_zero(), {
            {one, view_direct(diff)},
            {neg_one, view_direct(score_tid)},
            {one, view_row_broadcast(max_v, S, S)},
        });
        emit_hadamard(S, S, view_direct(shifted), view_direct(diff),
                      view_public(kPubCausalMask));
        emit_affine(S, S, fr_zero(), {
            {one, view_direct(neg_sh)},
            {one, view_direct(shifted)},
        });
        emit_lookup_range(neg_sh, 0, 8192U);
        emit_hadamard(S, S, view_public(kPubZero), view_direct(sel), view_direct(neg_sh));
        emit_matmul(S, S, 1U, view_direct(sel),
                    view_public(kPubOnesS), view_public(kPubOnesS));
        emit_lookup_mapping(shifted, mapped, kTableExp, 8192U);
        emit_hadamard(S, S, view_direct(exp_v), view_direct(mapped),
                      view_public(kPubCausalMask));
        emit_matmul(S, S, 1U, view_direct(exp_v),
                    view_public(kPubOnesS), view_direct(den));
        emit_hadamard(1U, S, view_direct(parity), view_direct(parity), view_direct(parity));
        emit_affine(1U, S, fr_zero(), {
            {one, view_direct(den)},
            {neg_two, view_direct(half)},
            {neg_one, view_direct(parity)},
        });
        emit_radix16_range(view_direct(half), 1U, S, fr_zero(), 2U);
        emit_radix16_range(p_view, S, S, fr_zero(), 2U);
        emit_hadamard(S, S, view_direct(q_prod), p_view, view_row_broadcast(den, S, S));
        emit_affine(S, S, fr_zero(), {
            {q_fr, view_direct(exp_v)},
            {one, view_row_broadcast(half, S, S)},
            {neg_one, view_direct(q_prod)},
            {neg_one, view_direct(rem)},
        });
        emit_radix16_range(view_direct(rem), S, S, fr_zero(), 2U);
        emit_radix16_range(view_direct(rem_sl), S, S, fr_zero(), 2U);
        emit_affine(S, S, one, {
            {one, view_direct(rem)},
            {one, view_direct(rem_sl)},
            {neg_one, view_row_broadcast(den, S, S)},
        });
    }

    std::uint32_t emit_softmax_bwd(const UnitTensorView& p_view, std::uint32_t gp_tid) {
        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const std::uint32_t S = kUnitS1SeqLen;

        const std::uint32_t prods = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t diff = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t raw = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t gs = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t dot_raw = emit_commit(kRoleSoftmaxAux, 1U, S, false);
        const std::uint32_t dot = emit_commit(kRoleSoftmaxAux, 1U, S, false);

        emit_hadamard(S, S, view_direct(prods), p_view, view_direct(gp_tid));
        emit_matmul(S, S, 1U, view_direct(prods),
                    view_public(kPubOnesS), view_direct(dot_raw));
        emit_rescale(view_direct(dot_raw), view_direct(dot), 1U, S, kUnitS1FixedPointQ, 4);
        emit_affine(S, S, fr_zero(), {
            {one, view_direct(diff)},
            {neg_one, view_direct(gp_tid)},
            {one, view_row_broadcast(dot, S, S)},
        });
        emit_hadamard(S, S, view_direct(raw), p_view, view_direct(diff));
        emit_rescale(view_direct(raw), view_direct(gs), S, S, kUnitS1FixedPointQ, 4);
        return gs;
    }

    std::uint32_t emit_rms_norm_bwd(std::uint32_t x_tid,
                                    std::uint32_t gamma_tid,
                                    std::uint32_t gy_tid,
                                    std::uint32_t inv_tid) {
        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const std::uint32_t D = kUnitS1HiddenDim;

        const std::uint32_t gw_raw = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t gw = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t dt_raw = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t dt = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t f_raw = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t first = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t xinv_raw = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t xinv = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t s_raw = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t second = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t gx_out = emit_commit(kRoleRmsAux, T_, D, false);

        const std::uint32_t dot = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t dot_mean = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t inv2_raw = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t inv2 = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t inv3_raw = emit_commit(kRoleRmsAux, 1U, T_, false);
        const std::uint32_t inv3 = emit_commit(kRoleRmsAux, 1U, T_, false);

        emit_hadamard(T_, D, view_direct(gw_raw), view_direct(gy_tid),
                      view_col_broadcast(gamma_tid, T_, D));
        emit_rescale(view_direct(gw_raw), view_direct(gw), T_, D, kUnitS1FixedPointQ, 4);
        emit_hadamard(T_, D, view_direct(dt_raw), view_direct(gw), view_direct(x_tid));
        emit_rescale(view_direct(dt_raw), view_direct(dt), T_, D, kUnitS1FixedPointQ, 4);
        emit_matmul(T_, D, 1U, view_direct(dt), view_public(kPubOnes), view_direct(dot));
        emit_rescale(view_direct(dot), view_direct(dot_mean), 1U, T_, D, 4);
        emit_hadamard(T_, D, view_direct(f_raw), view_row_broadcast(inv_tid, T_, D),
                      view_direct(gw));
        emit_rescale(view_direct(f_raw), view_direct(first), T_, D, kUnitS1FixedPointQ, 4);
        emit_hadamard(1U, T_, view_direct(inv2_raw), view_direct(inv_tid),
                      view_direct(inv_tid));
        emit_rescale(view_direct(inv2_raw), view_direct(inv2), 1U, T_, kUnitS1FixedPointQ, 4);
        emit_hadamard(1U, T_, view_direct(inv3_raw), view_direct(inv2),
                      view_direct(inv_tid));
        emit_rescale(view_direct(inv3_raw), view_direct(inv3), 1U, T_, kUnitS1FixedPointQ, 4);
        emit_hadamard(T_, D, view_direct(xinv_raw), view_direct(x_tid),
                      view_row_broadcast(inv3, T_, D));
        emit_rescale(view_direct(xinv_raw), view_direct(xinv), T_, D, kUnitS1FixedPointQ, 4);
        emit_hadamard(T_, D, view_direct(s_raw), view_direct(xinv),
                      view_row_broadcast(dot_mean, T_, D));
        emit_rescale(view_direct(s_raw), view_direct(second), T_, D, kUnitS1FixedPointQ, 4);
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(gx_out)},
            {neg_one, view_direct(first)},
            {one, view_direct(second)},
        });
        return gx_out;
    }

    void verify_frozen_counts() const {
        const std::size_t exp_tensors = (batch_ == 1U) ? 2963U : 5555U;
        const std::array<std::uint32_t, 6> exp_stages =
            (batch_ == 1U)
                ? std::array<std::uint32_t, 6>{125U, 2242U, 108U, 138U, 1827U, 151U}
                : std::array<std::uint32_t, 6>{125U, 4482U, 108U, 138U, 3651U, 151U};
        const std::size_t exp_records = (batch_ == 1U) ? 4591U : 8655U;
        if (sched_.tensors.size() != exp_tensors ||
            sched_.stage_counts != exp_stages ||
            sched_.records.size() != exp_records) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "S1 schedule expansion diverged from frozen Section 8.3 counts");
        }
    }
};

}  // namespace

UnitSchedule build_s1_schedule(std::uint32_t batch_size, std::uint32_t layer_start) {
    if (batch_size != 1U && batch_size != 2U) {
        throw UnitProofError("ERR_UNSUPPORTED_SCOPE",
                             "S1 schedule supports only batch_size in {1, 2}");
    }
    if (layer_start > 65535U) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA", "layer_start exceeds uint16");
    }
    ScheduleBuilder builder(batch_size, layer_start);
    return builder.build();
}

std::vector<UnitTensorView> unit_scheduled_relation_operands(
    const UnitScheduledRecord& srec) {
    std::vector<UnitTensorView> views;
    switch (srec.record_type) {
        case kRecMaskZero:
            views.push_back(srec.had_out);
            break;
        case kRecAffineEqual:
            views.reserve(srec.affine_terms.size());
            for (const auto& t : srec.affine_terms) views.push_back(t.view);
            break;
        case kRecRopePairPerm:
            views.push_back(srec.perm_in);
            views.push_back(srec.perm_paired);
            break;
        case kRecHadamard:
            views.push_back(srec.had_out);
            views.push_back(srec.had_left);
            views.push_back(srec.had_right);
            break;
        case kRecMatmul:
            views.push_back(srec.mm_a);
            views.push_back(srec.mm_b);
            views.push_back(srec.mm_c);
            break;
        case kRecLookupRange:
            views.push_back(srec.lu_query_in);
            views.push_back(srec.lu_mult);
            break;
        case kRecLookupMapping:
            views.push_back(srec.lu_query_in);
            views.push_back(srec.lu_query_out);
            views.push_back(srec.lu_mult);
            break;
        case kRecRescale:
            views.push_back(srec.rs_input);
            views.push_back(srec.rs_quotient);
            views.push_back(srec.rs_remainder);
            if (srec.rs_scale_s == kUnitS2ProbScaleP) {
                views.push_back(srec.rs_r_lo);
                views.push_back(srec.rs_r_hi);
                views.push_back(srec.rs_q_limbs);
                views.push_back(view_direct(srec.rs_r_lo_mult_tid));
                views.push_back(view_direct(srec.rs_r_hi_mult_tid));
                views.push_back(view_direct(srec.rs_ql_mult_tid));
            } else {
                views.push_back(srec.rs_q_limbs);
                views.push_back(view_direct(srec.rs_rem_mult_tid));
                views.push_back(view_direct(srec.rs_ql_mult_tid));
            }
            break;
        case kRecLayerBoundary:
            views.push_back(view_direct(srec.lb_fwd_tid));
            views.push_back(view_direct(srec.lb_bwd_tid));
            break;
        case kRecEmbedRowSelect:
            views.push_back(view_direct(srec.emb_tid));
            views.push_back(view_direct(srec.emb_out_tid));
            break;
        default:
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "unexpected record_type in unit_scheduled_relation_operands");
    }
    return views;
}

}  // namespace verilora_unit
