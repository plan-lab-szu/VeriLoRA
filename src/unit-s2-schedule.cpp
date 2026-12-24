#include "unit-schedule.hpp"

#include <algorithm>
#include <utility>

namespace verilora_unit {
namespace {

class S2StageBuilder {
   public:
    S2StageBuilder(const UnitS2Config& cfg,
                   std::uint32_t stage_idx,
                   std::uint16_t commit_layer_idx,
                   std::uint32_t start_tid,
                   std::uint32_t start_seq)
        : tables_(UnitPublicTables::get()),
          cfg_(cfg),
          boundaries_(unit_expected_v11_boundaries(cfg)),
          commit_layer_(commit_layer_idx),
          T_(cfg.total_tokens()),
          next_tid_(start_tid),
          next_seq_(start_seq) {
        if (start_tid < boundaries_.size()) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "S2 stage start_tid overlaps global boundaries");
        }
        out_.stage_idx = stage_idx;
        out_.start_tid = start_tid;
        out_.start_seq = start_seq;
    }

    const UnitTensorMeta& meta_of(std::uint32_t tid) const {
        if (tid < boundaries_.size()) return boundaries_[tid];
        if (tid >= out_.start_tid && tid < next_tid_) {
            return out_.new_tensors[tid - out_.start_tid];
        }
        throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                             "S2 stage referenced unregistered or evicted tensor_id=" +
                                 std::to_string(tid));
    }

    void require_view(const UnitTensorView& v) const {
        v.validate_syntax();
        if (v.is_public_sentinel()) return;
        (void)meta_of(v.tensor_id);
    }

    UnitScheduledRecord& push_record(std::uint16_t type) {
        if (next_seq_ >= kUnitMaxRecordCount) {
            throw UnitProofError("ERR_BOUNDS", "S2 record count exceeds kUnitMaxRecordCount");
        }
        UnitScheduledRecord rec{};
        rec.seq_idx = next_seq_++;
        rec.record_type = type;
        rec.stage = static_cast<std::uint8_t>(std::min<std::uint32_t>(out_.stage_idx, 255U));
        out_.records.push_back(std::move(rec));
        return out_.records.back();
    }

    std::uint32_t emit_commit(std::uint16_t role_id,
                              std::uint32_t rows,
                              std::uint32_t cols,
                              bool folded) {
        const UnitLayoutKind layout =
            folded ? UnitLayoutKind::FlatFolded : UnitLayoutKind::Padded2D;
        UnitTensorMeta m{};
        m.tensor_id = next_tid_++;
        m.role_id = role_id;
        m.layer_idx = commit_layer_;
        m.layout_kind = static_cast<std::uint8_t>(layout);
        m.logical_rows = rows;
        m.logical_cols = cols;
        unit_compute_phys_shape(layout, rows, cols, m.phys_rows, m.phys_cols);
        out_.new_tensors.push_back(m);

        UnitScheduledRecord& rec = push_record(kRecCommitTensor);
        rec.commit_meta = m;
        return m.tensor_id;
    }

    std::uint32_t emit_commit_zp(std::uint16_t role_id,
                                 std::uint32_t rows,
                                 std::uint32_t cols) {
        const std::uint32_t tid = emit_commit(role_id, rows, cols, false);
        const UnitTensorMeta& m = meta_of(tid);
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
        for (const auto& t : terms) require_view(t.view);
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
        require_view(in_v);
        require_view(paired_v);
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
        require_view(out_v);
        require_view(left_v);
        require_view(right_v);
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
        require_view(a_v);
        require_view(b_v);
        require_view(c_v);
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
            unit_make_lookup_query_view(meta_of(q_tid), table_N, fr_zero(), qd);
        require_view(q_view);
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
        if (tables_.table_size(table_id) != table_N) {
            throw UnitProofError("ERR_LOOKUP_TABLE_EVAL",
                                 "S2 schedule LookupMapping table_N mismatch");
        }
        const std::uint32_t mult_tid =
            emit_commit(kRoleMult, 1U, table_N, table_N > kUnitMaxPhysCols);
        const UnitFr pad_in = unit_fr_from_i64(tables_.table_low(table_id));
        const UnitFr pad_out = unit_fr_from_i64(tables_.table_output_at0(table_id));
        std::uint32_t qd_in = 0;
        std::uint32_t qd_out = 0;
        const UnitTensorView in_view =
            unit_make_lookup_query_view(meta_of(in_tid), table_N, pad_in, qd_in);
        const UnitTensorView out_view =
            unit_make_lookup_query_view(meta_of(out_tid), table_N, pad_out, qd_out);
        if (qd_in != qd_out) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "S2 LookupMapping in/out query_D mismatch");
        }
        require_view(in_view);
        require_view(out_view);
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
        require_view(val_view);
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
        require_view(in_view);
        require_view(out_view);
        const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
        const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));

        if (scale_s == kUnitS2ProbScaleP) {
            // Two-limb remainder rescale (UNIT_PROOF_FORMAT_V1_1.md Section 3.4):
            // 7 pre-committed aux tensors in fixed order:
            // rem, r_lo, r_hi, r_lo_mult(65536 folded), r_hi_mult(16), q_limbs, ql_mult.
            const std::uint32_t rem = emit_commit(kRoleRem, M, N, false);
            const std::uint32_t r_lo = emit_commit(kRoleRem, M, N, false);
            const std::uint32_t r_hi = emit_commit(kRoleRem, M, N, false);
            const std::uint32_t r_lo_mult = emit_commit(kRoleMult, 1U, 65536U, true);
            const std::uint32_t r_hi_mult = emit_commit(kRoleMult, 1U, 16U, false);
            const std::uint32_t q_limbs = emit_commit(kRoleLimbs, L * Mp, Np, false);
            const std::uint32_t ql_mult = emit_commit(kRoleMult, 1U, 65536U, true);

            std::uint32_t rlo_qd = 0, rhi_qd = 0, ql_qd = 0;
            const UnitTensorView rlo_qv =
                unit_make_lookup_query_view(meta_of(r_lo), 65536U, fr_zero(), rlo_qd);
            const UnitTensorView rhi_qv =
                unit_make_lookup_query_view(meta_of(r_hi), 16U, fr_zero(), rhi_qd);
            const UnitTensorView ql_qv =
                unit_make_lookup_query_view(meta_of(q_limbs), 65536U, fr_zero(), ql_qd);

            UnitScheduledRecord& rec = push_record(kRecRescale);
            rec.rows = M;
            rec.cols = N;
            rec.rs_scale_s = scale_s;
            rec.rs_quotient_limbs = L;
            rec.rs_input = in_view;
            rec.rs_quotient = out_view;
            rec.rs_remainder = view_direct(rem);
            rec.rs_r_lo = view_direct(r_lo);
            rec.rs_r_hi = view_direct(r_hi);
            rec.rs_q_limbs = view_direct(q_limbs);
            rec.rs_r_lo_mult_tid = r_lo_mult;
            rec.rs_r_hi_mult_tid = r_hi_mult;
            rec.rs_ql_mult_tid = ql_mult;
            rec.rs_r_lo_query_view = rlo_qv;
            rec.rs_r_hi_query_view = rhi_qv;
            rec.rs_ql_query_view = ql_qv;
            rec.rs_r_lo_query_D = rlo_qd;
            rec.rs_r_hi_query_D = rhi_qd;
            rec.rs_ql_query_D = ql_qd;
            return;
        }

        const std::uint32_t rem = emit_commit(kRoleRem, M, N, false);
        const std::uint32_t rem_mult =
            emit_commit(kRoleMult, 1U, scale_s, scale_s > kUnitMaxPhysCols);
        const std::uint32_t q_limbs = emit_commit(kRoleLimbs, L * Mp, Np, false);
        const std::uint32_t ql_mult = emit_commit(kRoleMult, 1U, 65536U, true);

        std::uint32_t rem_qd = 0;
        std::uint32_t ql_qd = 0;
        const UnitTensorView rem_qv =
            unit_make_lookup_query_view(meta_of(rem), scale_s, fr_zero(), rem_qd);
        const UnitTensorView ql_qv =
            unit_make_lookup_query_view(meta_of(q_limbs), 65536U, fr_zero(), ql_qd);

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
                                           std::uint16_t out_role,
                                           std::uint32_t scale_s = kUnitS1FixedPointQ) {
        const std::uint32_t raw = emit_commit_zp(kRoleRaw, M, N);
        const std::uint32_t out = emit_commit_zp(out_role, M, N);
        emit_matmul(M, K, N, A, B, view_direct(raw));
        emit_rescale(view_direct(raw), view_direct(out), M, N, scale_s, 4);
        return out;
    }

    void emit_matmul_rescaled_into(const UnitTensorView& A,
                                   const UnitTensorView& B,
                                   const UnitTensorView& target_view,
                                   std::uint32_t M,
                                   std::uint32_t K,
                                   std::uint32_t N,
                                   std::uint32_t scale_s = kUnitS1FixedPointQ) {
        const std::uint32_t raw = emit_commit_zp(kRoleRaw, M, N);
        emit_matmul(M, K, N, A, B, view_direct(raw));
        emit_rescale(view_direct(raw), target_view, M, N, scale_s, 4);
    }

    std::uint32_t emit_hadamard_rescaled_new(const UnitTensorView& A,
                                             const UnitTensorView& B,
                                             std::uint32_t M,
                                             std::uint32_t N,
                                             std::uint16_t out_role,
                                             std::uint32_t scale_s = kUnitS1FixedPointQ) {
        const std::uint32_t raw = emit_commit_zp(kRoleRaw, M, N);
        const std::uint32_t out = emit_commit_zp(out_role, M, N);
        emit_hadamard(M, N, view_direct(raw), A, B);
        emit_rescale(view_direct(raw), view_direct(out), M, N, scale_s, 4);
        return out;
    }

    std::pair<std::uint32_t, std::uint32_t> emit_rms_norm_fwd(
        std::uint32_t x_tid,
        std::uint32_t gamma_tid) {
        const std::uint32_t D = cfg_.hidden_dim;
        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const UnitFr neg_two = fr_neg(fr_from_u64(2ULL));
        const UnitFr neg_eps = fr_neg(fr_from_u64(cfg_.rms_eps_den_raw));

        const std::uint32_t squares = emit_commit(kRoleRmsAux, T_, D, false);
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
        const std::uint32_t raw1 = emit_commit(kRoleRaw, T_, D, false);
        const std::uint32_t norm = emit_commit(kRoleRmsAux, T_, D, false);
        const std::uint32_t raw2 = emit_commit(kRoleRaw, T_, D, false);
        const std::uint32_t out = emit_commit(kRoleAct, T_, D, false);

        emit_hadamard(T_, D, view_direct(squares), view_direct(x_tid), view_direct(x_tid));
        emit_matmul(T_, D, 1U, view_direct(squares), view_public(kPubOnes), view_direct(sums));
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
        emit_hadamard(T_, D, view_direct(raw1), view_direct(x_tid),
                      view_row_broadcast(inv, T_, D));
        emit_rescale(view_direct(raw1), view_direct(norm), T_, D, cfg_.fixed_point_q, 4);
        emit_hadamard(T_, D, view_direct(raw2), view_direct(norm),
                      view_col_broadcast(gamma_tid, T_, D));
        emit_rescale(view_direct(raw2), view_direct(out), T_, D, cfg_.fixed_point_q, 4);
        return {inv, out};
    }

    std::uint32_t emit_rms_norm_bwd(std::uint32_t x_tid,
                                    std::uint32_t gamma_tid,
                                    std::uint32_t gy_tid,
                                    std::uint32_t inv_tid) {
        const std::uint32_t D = cfg_.hidden_dim;
        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);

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
        emit_rescale(view_direct(gw_raw), view_direct(gw), T_, D, cfg_.fixed_point_q, 4);
        emit_hadamard(T_, D, view_direct(dt_raw), view_direct(gw), view_direct(x_tid));
        emit_rescale(view_direct(dt_raw), view_direct(dt), T_, D, cfg_.fixed_point_q, 4);
        emit_matmul(T_, D, 1U, view_direct(dt), view_public(kPubOnes), view_direct(dot));
        emit_rescale(view_direct(dot), view_direct(dot_mean), 1U, T_, D, 4);
        emit_hadamard(T_, D, view_direct(f_raw), view_row_broadcast(inv_tid, T_, D),
                      view_direct(gw));
        emit_rescale(view_direct(f_raw), view_direct(first), T_, D, cfg_.fixed_point_q, 4);
        emit_hadamard(1U, T_, view_direct(inv2_raw), view_direct(inv_tid),
                      view_direct(inv_tid));
        emit_rescale(view_direct(inv2_raw), view_direct(inv2), 1U, T_, cfg_.fixed_point_q, 4);
        emit_hadamard(1U, T_, view_direct(inv3_raw), view_direct(inv2),
                      view_direct(inv_tid));
        emit_rescale(view_direct(inv3_raw), view_direct(inv3), 1U, T_, cfg_.fixed_point_q, 4);
        emit_hadamard(T_, D, view_direct(xinv_raw), view_direct(x_tid),
                      view_row_broadcast(inv3, T_, D));
        emit_rescale(view_direct(xinv_raw), view_direct(xinv), T_, D, cfg_.fixed_point_q, 4);
        emit_hadamard(T_, D, view_direct(s_raw), view_direct(xinv),
                      view_row_broadcast(dot_mean, T_, D));
        emit_rescale(view_direct(s_raw), view_direct(second), T_, D, cfg_.fixed_point_q, 4);
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(gx_out)},
            {neg_one, view_direct(first)},
            {one, view_direct(second)},
        });
        return gx_out;
    }

    std::uint32_t emit_rope(std::uint32_t in_tid, bool forward) {
        const std::uint32_t D = cfg_.hidden_dim;
        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const std::uint32_t paired = emit_commit(kRoleRopeAux, T_, D, false);
        const std::uint32_t left = emit_commit(kRoleRopeAux, T_, D, false);
        const std::uint32_t right = emit_commit(kRoleRopeAux, T_, D, false);
        const std::uint32_t raw = emit_commit(kRoleRopeAux, T_, D, false);
        const std::uint32_t out =
            emit_commit(forward ? kRoleAct : kRoleGradAux, T_, D, false);
        const std::uint32_t sin_pub = forward ? kPubRopeSinFwd : kPubRopeSinInv;

        emit_rope_pair_perm(T_ * cfg_.num_heads, cfg_.head_dim / 2U,
                            view_direct(in_tid), view_direct(paired));
        emit_hadamard(T_, D, view_direct(left), view_direct(in_tid),
                      view_public(kPubRopeCos));
        emit_hadamard(T_, D, view_direct(right), view_direct(paired),
                      view_public(sin_pub));
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(raw)},
            {neg_one, view_direct(left)},
            {neg_one, view_direct(right)},
        });
        emit_rescale(view_direct(raw), view_direct(out), T_, D, cfg_.fixed_point_q, 4);
        return out;
    }

    void emit_s2_causal_softmax(std::uint32_t score_tid, const UnitTensorView& p_view) {
        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const UnitFr neg_two = fr_neg(fr_from_u64(2ULL));
        const UnitFr neg_4096 = fr_neg(fr_from_u64(4096ULL));
        const UnitFr q_fr = fr_from_u64(cfg_.fixed_point_q);
        const std::uint32_t S = cfg_.seq_len;

        const std::uint32_t sel = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t diff = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t shifted = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t neg_sh = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t d0 = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t d1 = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t e0 = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t e1 = emit_commit(kRoleSoftmaxAux, S, S, false);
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
        emit_hadamard(S, S, view_public(kPubZero), view_direct(sel), view_direct(neg_sh));
        emit_matmul(S, S, 1U, view_direct(sel),
                    view_public(kPubOnesS), view_public(kPubOnesS));
        // Two-segment exp: neg_sh = d0 + 4096 * d1, d0 in [0,4095], d1 in [0,4095].
        emit_affine(S, S, fr_zero(), {
            {one, view_direct(neg_sh)},
            {neg_one, view_direct(d0)},
            {neg_4096, view_direct(d1)},
        });
        emit_lookup_mapping(d0, e0, kTableExpLo4096, 4096U);
        emit_lookup_mapping(d1, e1, kTableExpHi4096, 4096U);
        const std::uint32_t mapped = emit_hadamard_rescaled_new(
            view_direct(e0), view_direct(e1), S, S, kRoleSoftmaxAux, cfg_.fixed_point_q);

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
        const std::uint32_t S = cfg_.seq_len;

        const std::uint32_t prods = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t diff = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t raw = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t gs = emit_commit(kRoleSoftmaxAux, S, S, false);
        const std::uint32_t dot_raw = emit_commit(kRoleSoftmaxAux, 1U, S, false);
        const std::uint32_t dot = emit_commit(kRoleSoftmaxAux, 1U, S, false);

        emit_hadamard(S, S, view_direct(prods), p_view, view_direct(gp_tid));
        emit_matmul(S, S, 1U, view_direct(prods),
                    view_public(kPubOnesS), view_direct(dot_raw));
        emit_rescale(view_direct(dot_raw), view_direct(dot), 1U, S, cfg_.fixed_point_q, 4);
        emit_affine(S, S, fr_zero(), {
            {one, view_direct(diff)},
            {neg_one, view_direct(gp_tid)},
            {one, view_row_broadcast(dot, S, S)},
        });
        emit_hadamard(S, S, view_direct(raw), p_view, view_direct(diff));
        emit_rescale(view_direct(raw), view_direct(gs), S, S, cfg_.fixed_point_q, 4);
        return gs;
    }

    void build_embed(bool include_dataset_row_select) {
        if (!cfg_.is_v13) {
            if (include_dataset_row_select) {
                UnitScheduledRecord& drec = push_record(kRecDatasetRowSelect);
                drec.ds_batch_size = cfg_.batch_size;
                drec.ds_seq_len = cfg_.seq_len;
            }
            UnitScheduledRecord& rec = push_record(kRecEmbedRowSelect);
            rec.emb_tid = cfg_.tid_w_embed();
            rec.emb_out_tid = cfg_.tid_h(0U);
            rec.emb_T = T_;
            rec.emb_D = cfg_.hidden_dim;
            rec.emb_V = cfg_.vocab_size;
            return;
        }

        // VLUNIT v1.3 Stage 0: private one-hot token & target indicator validation,
        // optional private dataset row-select binding, and private embedding lookup.
        const std::uint32_t V = cfg_.vocab_size;
        const std::uint32_t Vp = unit_next_pow2_u32(V);
        const std::uint32_t D = cfg_.hidden_dim;
        const std::uint32_t oh_tok = cfg_.tid_onehot_tokens();
        const std::uint32_t oh_tgt = cfg_.tid_onehot_targets();
        const std::uint32_t h0 = cfg_.tid_h(0U);

        auto constrain_onehot = [&](std::uint32_t oh_tid) {
            if (V < Vp) {
                UnitScheduledRecord& mz = push_record(kRecMaskZero);
                mz.rows = T_;
                mz.cols = V;
                mz.had_out = view_direct(oh_tid);
            }
            emit_hadamard(T_, V, view_direct(oh_tid), view_direct(oh_tid), view_direct(oh_tid));
            emit_matmul(T_, V, 1U, view_direct(oh_tid),
                        view_public(kPubOnesV), view_public(kPubOnesT));
        };
        constrain_onehot(oh_tok);
        constrain_onehot(oh_tgt);

        if (include_dataset_row_select) {
            const std::uint32_t tok_idx = emit_commit(kRoleAct, 1U, T_, false);
            const std::uint32_t tgt_idx = emit_commit(kRoleAct, 1U, T_, false);
            emit_matmul(T_, V, 1U, view_direct(oh_tok),
                        view_public(kPubColIndexV), view_direct(tok_idx));
            emit_matmul(T_, V, 1U, view_direct(oh_tgt),
                        view_public(kPubColIndexV), view_direct(tgt_idx));
            UnitScheduledRecord& drec = push_record(kRecDatasetRowSelect);
            drec.ds_batch_size = cfg_.batch_size;
            drec.ds_seq_len = cfg_.seq_len;
            drec.ds_tok_idx_tid = tok_idx;
            drec.ds_tgt_idx_tid = tgt_idx;
        }

        if (!cfg_.vocab_sharded2()) {
            emit_matmul(T_, V, D, view_direct(oh_tok),
                        view_direct(cfg_.tid_w_embed()), view_direct(h0));
        } else {
            const std::uint32_t V0 = cfg_.vocab_shard0_rows();
            const std::uint32_t V1 = cfg_.vocab_shard1_rows();
            const std::uint32_t h0_s0 = emit_commit(kRoleAct, T_, D, false);
            const std::uint32_t h0_s1 = emit_commit(kRoleAct, T_, D, false);
            emit_matmul(T_, V0, D, view_col_select(oh_tok, 0U, V0),
                        view_direct(cfg_.tid_w_embed()), view_direct(h0_s0));
            emit_matmul(T_, V1, D, view_col_select(oh_tok, 1U, V0),
                        view_direct(cfg_.tid_w_embed_s1()), view_direct(h0_s1));
            const UnitFr one = fr_one();
            const UnitFr neg_one = fr_neg(one);
            emit_affine(T_, D, fr_zero(), {
                {one, view_direct(h0)},
                {neg_one, view_direct(h0_s0)},
                {neg_one, view_direct(h0_s1)},
            });
        }
    }

    void build_layer(std::uint32_t l) {
        const std::uint32_t D = cfg_.hidden_dim;
        const std::uint32_t FF = cfg_.ffn_dim;
        const std::uint32_t S = cfg_.seq_len;
        const std::uint32_t H = cfg_.num_heads;
        const std::uint32_t HD = cfg_.head_dim;
        const std::uint32_t R = cfg_.lora_rank;
        const std::uint32_t Q = cfg_.fixed_point_q;

        const std::uint32_t x_tid = cfg_.tid_h(l);
        const std::uint32_t y_tid = cfg_.tid_h(l + 1U);
        const std::uint32_t dy_tid = cfg_.tid_gh(l + 1U);
        const std::uint32_t dx_tid = cfg_.tid_gh(l);
        const std::uint32_t base = cfg_.layer_base_tid(l);
        const std::uint32_t w_g1 = base + 0U;
        const std::uint32_t w_g2 = base + 1U;
        const std::uint32_t w_q = base + 2U;
        const std::uint32_t w_k = base + 3U;
        const std::uint32_t w_v = base + 4U;
        const std::uint32_t w_o = base + 5U;
        const std::uint32_t w_up = base + 6U;
        const std::uint32_t w_gate = base + 7U;
        const std::uint32_t w_down = base + 8U;
        const std::uint32_t lora_a_state = base + 9U;
        const std::uint32_t lora_b_state = base + 10U;
        const std::uint32_t lora_da = base + 11U;
        const std::uint32_t lora_db = base + 12U;

        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const UnitFr neg_attn_scale = fr_neg(fr_from_u64(cfg_.attn_scale_q));
        const UnitFr neg_512 = fr_neg(fr_from_u64(512ULL));
        const UnitFr silu_off = fr_from_u64(8388608ULL);
        const UnitFr neg_256 = fr_neg(fr_from_u64(256ULL));

        // State rescale bridge (kUnitFlagStateRescale): the boundary LORA_A/LORA_B hold the
        // Q(16+e) state S; the circuit uses A_q = centered_div(S, 2^e).
        std::uint32_t lora_a = lora_a_state;
        std::uint32_t lora_b = lora_b_state;
        if (cfg_.state_shift != 0U) {
            const std::uint32_t s_e = 1U << cfg_.state_shift;
            lora_a = emit_commit(kRoleAct, R, D, true);
            emit_rescale(view_direct(lora_a_state), view_direct(lora_a), R, D, s_e, 4);
            lora_b = emit_commit(kRoleAct, D, R, true);
            emit_rescale(view_direct(lora_b_state), view_direct(lora_b), D, R, s_e, 4);
        }

        // ---- Sub-stage 1: Forward Backbone ----
        auto rms1 = emit_rms_norm_fwd(x_tid, w_g1);
        const std::uint32_t inv1 = rms1.first;
        const std::uint32_t n1 = rms1.second;

        const std::uint32_t q = emit_matmul_rescaled_new(view_direct(n1), view_direct(w_q), T_, D, D, kRoleAct);
        const std::uint32_t k = emit_matmul_rescaled_new(view_direct(n1), view_direct(w_k), T_, D, D, kRoleAct);
        const std::uint32_t vbase = emit_matmul_rescaled_new(view_direct(n1), view_direct(w_v), T_, D, D, kRoleAct);
        const std::uint32_t low = emit_matmul_rescaled_new(view_direct(n1), view_direct(lora_a, true), T_, D, R, kRoleAct);
        const std::uint32_t delta = emit_matmul_rescaled_new(view_direct(low), view_direct(lora_b, true), T_, R, D, kRoleAct);
        const std::uint32_t v = emit_commit(kRoleAct, T_, D, false);
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(v)},
            {neg_one, view_direct(vbase)},
            {neg_one, view_direct(delta)},
        });
        const std::uint32_t qr = emit_rope(q, true);
        const std::uint32_t kr = emit_rope(k, true);

        // ---- Sub-stage 2: Forward Multi-Head Attention ----
        const std::uint32_t P_ALL = emit_commit(kRoleAct, cfg_.batch_size * H * S, S, false);
        const std::uint32_t CONTEXT = emit_commit(kRoleAct, T_, D, false);
        for (std::uint32_t b = 0; b < cfg_.batch_size; ++b) {
            for (std::uint32_t h = 0; h < H; ++h) {
                const std::uint32_t score = emit_matmul_rescaled_new(
                    view_head_slice(qr, b, h, false),
                    view_head_slice(kr, b, h, true),
                    S, HD, S, kRoleAct);
                const std::uint32_t score_sraw = emit_commit(kRoleRaw, S, S, false);
                const std::uint32_t score_s = emit_commit(kRoleAct, S, S, false);
                emit_affine(S, S, fr_zero(), {
                    {one, view_direct(score_sraw)},
                    {neg_attn_scale, view_direct(score)},
                });
                emit_rescale(view_direct(score_sraw), view_direct(score_s), S, S, Q, 4);
                emit_s2_causal_softmax(score_s, view_bhs_slice(P_ALL, b, h, false));
                emit_matmul_rescaled_into(
                    view_bhs_slice(P_ALL, b, h, false),
                    view_head_slice(v, b, h, false),
                    view_head_slice(CONTEXT, b, h, false),
                    S, S, HD);
            }
        }

        // ---- Sub-stage 3: Forward O-proj, Residual, RMSNorm2 & S2 1st-Order SwiGLU ----
        const std::uint32_t attn_out = emit_matmul_rescaled_new(
            view_direct(CONTEXT), view_direct(w_o), T_, D, D, kRoleAct);
        const std::uint32_t r1 = emit_commit(kRoleAct, T_, D, false);
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(r1)},
            {neg_one, view_direct(x_tid)},
            {neg_one, view_direct(attn_out)},
        });
        auto rms2 = emit_rms_norm_fwd(r1, w_g2);
        const std::uint32_t inv2 = rms2.first;
        const std::uint32_t n2 = rms2.second;

        const std::uint32_t up = emit_matmul_rescaled_new(view_direct(n2), view_direct(w_up), T_, D, FF, kRoleAct);
        const std::uint32_t gate = emit_matmul_rescaled_new(view_direct(n2), view_direct(w_gate), T_, D, FF, kRoleAct);

        // S2 1st-order [-128, +128) SiLU forward:
        // gate + 8388608 = 512*sq + sr, sr in [0, 512), r_off = sr - 256.
        const std::uint32_t sq = emit_commit_zp(kRoleAct, T_, FF);
        const std::uint32_t sr = emit_commit_zp(kRoleAct, T_, FF);
        const std::uint32_t r_off = emit_commit_zp(kRoleAct, T_, FF);
        emit_affine(T_, FF, silu_off, {
            {one, view_direct(gate)},
            {neg_512, view_direct(sq)},
            {neg_one, view_direct(sr)},
        });
        emit_lookup_range(sr, 0, 512U);
        emit_affine(T_, FF, neg_256, {
            {one, view_direct(sr)},
            {neg_one, view_direct(r_off)},
        });
        const std::uint32_t s0 = emit_commit_zp(kRoleAct, T_, FF);
        emit_lookup_mapping(sq, s0, kTableSiluMid128, 32768U);
        const std::uint32_t g0 = emit_commit_zp(kRoleAct, T_, FF);
        emit_lookup_mapping(sq, g0, kTableSiluGradMid128, 32768U);
        const std::uint32_t delta_act = emit_hadamard_rescaled_new(
            view_direct(g0), view_direct(r_off), T_, FF, kRoleAct, Q);
        const std::uint32_t act = emit_commit_zp(kRoleAct, T_, FF);
        emit_affine(T_, FF, fr_zero(), {
            {one, view_direct(act)},
            {neg_one, view_direct(s0)},
            {neg_one, view_direct(delta_act)},
        });

        const std::uint32_t hidden = emit_hadamard_rescaled_new(
            view_direct(act), view_direct(up), T_, FF, kRoleAct, Q);
        const std::uint32_t mlp = emit_matmul_rescaled_new(
            view_direct(hidden), view_direct(w_down), T_, FF, D, kRoleAct);
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(y_tid)},
            {neg_one, view_direct(r1)},
            {neg_one, view_direct(mlp)},
        });

        // ---- Sub-stage 4: Backward MLP & RMSNorm2 ----
        const std::uint32_t ghidden = emit_matmul_rescaled_new(
            view_direct(dy_tid), view_direct(w_down, true), T_, D, FF, kRoleGradAux);
        const std::uint32_t gact = emit_hadamard_rescaled_new(
            view_direct(ghidden), view_direct(up), T_, FF, kRoleGradAux, Q);
        const std::uint32_t gup = emit_hadamard_rescaled_new(
            view_direct(ghidden), view_direct(act), T_, FF, kRoleGradAux, Q);

        // S2 1st-order SiLU_GRAD reusing (sq, r_off, g0).
        const std::uint32_t h0 = emit_commit_zp(kRoleGradAux, T_, FF);
        emit_lookup_mapping(sq, h0, kTableSiluHessMid128, 32768U);
        const std::uint32_t delta_deriv = emit_hadamard_rescaled_new(
            view_direct(h0), view_direct(r_off), T_, FF, kRoleGradAux, 512U);
        const std::uint32_t silu_deriv = emit_commit_zp(kRoleGradAux, T_, FF);
        emit_affine(T_, FF, fr_zero(), {
            {one, view_direct(silu_deriv)},
            {neg_one, view_direct(g0)},
            {neg_one, view_direct(delta_deriv)},
        });

        const std::uint32_t ggate = emit_hadamard_rescaled_new(
            view_direct(gact), view_direct(silu_deriv), T_, FF, kRoleGradAux, Q);
        const std::uint32_t gn2_up = emit_matmul_rescaled_new(
            view_direct(gup), view_direct(w_up, true), T_, FF, D, kRoleGradAux);
        const std::uint32_t gn2_gate = emit_matmul_rescaled_new(
            view_direct(ggate), view_direct(w_gate, true), T_, FF, D, kRoleGradAux);
        const std::uint32_t gn2 = emit_commit(kRoleGradAux, T_, D, false);
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(gn2)},
            {neg_one, view_direct(gn2_up)},
            {neg_one, view_direct(gn2_gate)},
        });
        const std::uint32_t gr1_norm = emit_rms_norm_bwd(r1, w_g2, gn2, inv2);
        const std::uint32_t gr1 = emit_commit(kRoleGradAux, T_, D, false);
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(gr1)},
            {neg_one, view_direct(dy_tid)},
            {neg_one, view_direct(gr1_norm)},
        });
        const std::uint32_t gcontext = emit_matmul_rescaled_new(
            view_direct(gr1), view_direct(w_o, true), T_, D, D, kRoleGradAux);

        // ---- Sub-stage 5: Backward Multi-Head Attention ----
        const std::uint32_t GV = emit_commit(kRoleGradAux, T_, D, false);
        const std::uint32_t GQR = emit_commit(kRoleGradAux, T_, D, false);
        const std::uint32_t GKR = emit_commit(kRoleGradAux, T_, D, false);
        for (std::uint32_t b = 0; b < cfg_.batch_size; ++b) {
            for (std::uint32_t h = 0; h < H; ++h) {
                emit_matmul_rescaled_into(
                    view_bhs_slice(P_ALL, b, h, true),
                    view_head_slice(gcontext, b, h, false),
                    view_head_slice(GV, b, h, false),
                    S, S, HD);
                const std::uint32_t gp = emit_matmul_rescaled_new(
                    view_head_slice(gcontext, b, h, false),
                    view_head_slice(v, b, h, true),
                    S, HD, S, kRoleGradAux);
                const std::uint32_t gs =
                    emit_softmax_bwd(view_bhs_slice(P_ALL, b, h, false), gp);
                const std::uint32_t gs_sraw = emit_commit(kRoleRaw, S, S, false);
                const std::uint32_t gs_pre = emit_commit(kRoleGradAux, S, S, false);
                emit_affine(S, S, fr_zero(), {
                    {one, view_direct(gs_sraw)},
                    {neg_attn_scale, view_direct(gs)},
                });
                emit_rescale(view_direct(gs_sraw), view_direct(gs_pre), S, S, Q, 4);
                emit_matmul_rescaled_into(
                    view_direct(gs_pre),
                    view_head_slice(kr, b, h, false),
                    view_head_slice(GQR, b, h, false),
                    S, S, HD);
                emit_matmul_rescaled_into(
                    view_direct(gs_pre, true),
                    view_head_slice(qr, b, h, false),
                    view_head_slice(GKR, b, h, false),
                    S, S, HD);
            }
        }

        // ---- Sub-stage 6: Backward RoPE, Deferred 1/T LoRA dB/dA & Downstream GH[l] ----
        const std::uint32_t gq = emit_rope(GQR, false);
        const std::uint32_t gk = emit_rope(GKR, false);

        const std::uint32_t dB_unscaled = emit_matmul_rescaled_new(
            view_direct(GV, true), view_direct(low), D, T_, R, kRoleGradAux);
        emit_rescale(view_direct(dB_unscaled), view_direct(lora_db), D, R, T_, 4);

        const std::uint32_t dl = emit_matmul_rescaled_new(
            view_direct(GV), view_direct(lora_b), T_, D, R, kRoleGradAux);
        const std::uint32_t dA_unscaled = emit_matmul_rescaled_new(
            view_direct(dl, true), view_direct(n1), R, T_, D, kRoleGradAux);
        emit_rescale(view_direct(dA_unscaled), view_direct(lora_da), R, D, T_, 4);

        const std::uint32_t gn1_q = emit_matmul_rescaled_new(
            view_direct(gq), view_direct(w_q, true), T_, D, D, kRoleGradAux);
        const std::uint32_t gn1_k = emit_matmul_rescaled_new(
            view_direct(gk), view_direct(w_k, true), T_, D, D, kRoleGradAux);
        const std::uint32_t gn1_v = emit_matmul_rescaled_new(
            view_direct(GV), view_direct(w_v, true), T_, D, D, kRoleGradAux);
        const std::uint32_t gn1_lora = emit_matmul_rescaled_new(
            view_direct(dl), view_direct(lora_a), T_, R, D, kRoleGradAux);
        const std::uint32_t gn1 = emit_commit(kRoleGradAux, T_, D, false);
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(gn1)},
            {neg_one, view_direct(gn1_q)},
            {neg_one, view_direct(gn1_k)},
            {neg_one, view_direct(gn1_v)},
            {neg_one, view_direct(gn1_lora)},
        });
        const std::uint32_t gx_norm = emit_rms_norm_bwd(x_tid, w_g1, gn1, inv1);
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(dx_tid)},
            {neg_one, view_direct(gr1)},
            {neg_one, view_direct(gx_norm)},
        });

        // Adjacent layer boundary commitment link (l < L - 1).
        if (l + 1U < cfg_.num_layers) {
            UnitScheduledRecord& lb = push_record(kRecLayerBoundary);
            lb.lb_left_layer = l;
            lb.lb_right_layer = l + 1U;
            lb.lb_fwd_tid = cfg_.tid_h(l + 1U);
            lb.lb_bwd_tid = cfg_.tid_gh(l + 1U);
        }
    }

    void build_head_ce(std::int64_t loss_mean_q) {
        const std::uint32_t D = cfg_.hidden_dim;
        const std::uint32_t V = cfg_.vocab_size;
        const std::uint32_t Q = cfg_.fixed_point_q;
        const std::uint32_t QP = cfg_.prob_scale_p;
        const std::uint32_t L = cfg_.num_layers;

        const std::uint32_t h_final = cfg_.tid_h(L);
        const std::uint32_t gh_final = cfg_.tid_gh(L);
        const std::uint32_t w_gf = cfg_.tid_w_gamma_final();
        const std::uint32_t w_lm = cfg_.tid_w_lm_head();
        const std::uint32_t loss_mean_tid = cfg_.tid_loss_mean();

        const UnitFr one = fr_one();
        const UnitFr neg_one = fr_neg(one);
        const UnitFr neg_two = fr_neg(fr_from_u64(2ULL));
        const UnitFr neg_4096 = fr_neg(fr_from_u64(4096ULL));
        const UnitFr qp_fr = fr_from_u64(QP);
        const UnitFr neg_32768 = fr_neg(fr_from_u64(32768ULL));

        // 1. Final RMSNorm
        auto rms_f = emit_rms_norm_fwd(h_final, w_gf);
        const std::uint32_t inv_f = rms_f.first;
        const std::uint32_t hf = rms_f.second;

        // 2. Output head: logits = hf @ W_LM_HEAD^T / Q (logical (T, V), phys (T, V_p))
        std::uint32_t logits = 0U;
        if (!cfg_.vocab_sharded2()) {
            logits = emit_matmul_rescaled_new(
                view_direct(hf), view_direct(w_lm, true), T_, D, V, kRoleAct, Q);
        } else {
            const std::uint32_t V0 = cfg_.vocab_shard0_rows();
            const std::uint32_t V1 = cfg_.vocab_shard1_rows();
            const std::uint32_t w_lm_s1 = cfg_.tid_w_lm_head_s1();
            const std::uint32_t logits_raw = emit_commit_zp(kRoleRaw, T_, V);
            logits = emit_commit_zp(kRoleAct, T_, V);
            emit_matmul(T_, D, V0, view_direct(hf), view_direct(w_lm, true),
                        view_col_select(logits_raw, 0U, V0));
            emit_matmul(T_, D, V1, view_direct(hf), view_direct(w_lm_s1, true),
                        view_col_select(logits_raw, 1U, V0));
            emit_rescale(view_direct(logits_raw), view_direct(logits), T_, V, Q, 4);
        }

        // 3. VocabSoftmaxCE (all vocab matrices Padded2D logical (T, V), phys (T, V_p))
        const std::uint32_t sel = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t shifted = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t neg_sh = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t d0 = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t d1 = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t e0 = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t e1 = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t q_prod = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t rem = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t rem_sl = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t p_ce = emit_commit_zp(kRoleSoftmaxAux, T_, V);

        const std::uint32_t max_v = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t den_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t half_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t parity_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);

        emit_hadamard(T_, V, view_direct(sel), view_direct(sel), view_direct(sel));
        emit_matmul(T_, V, 1U, view_direct(sel),
                    view_public(kPubOnesV), view_public(kPubOnesT));
        emit_affine(T_, V, fr_zero(), {
            {one, view_direct(shifted)},
            {neg_one, view_direct(logits)},
            {one, view_row_broadcast(max_v, T_, V)},
        });
        emit_affine(T_, V, fr_zero(), {
            {one, view_direct(neg_sh)},
            {one, view_direct(shifted)},
        });
        emit_hadamard(T_, V, view_public(kPubZero), view_direct(sel), view_direct(neg_sh));

        emit_affine(T_, V, fr_zero(), {
            {one, view_direct(neg_sh)},
            {neg_one, view_direct(d0)},
            {neg_4096, view_direct(d1)},
        });
        emit_lookup_mapping(d0, e0, kTableExpLo4096, 4096U);
        emit_lookup_mapping(d1, e1, kTableExpHi16384, 16384U);
        const std::uint32_t exp_v = emit_hadamard_rescaled_new(
            view_direct(e0), view_direct(e1), T_, V, kRoleSoftmaxAux, Q);

        emit_matmul(T_, V, 1U, view_direct(exp_v), view_public(kPubOnesV), view_direct(den_ce));
        emit_hadamard(1U, T_, view_direct(parity_ce), view_direct(parity_ce), view_direct(parity_ce));
        emit_affine(1U, T_, fr_zero(), {
            {one, view_direct(den_ce)},
            {neg_two, view_direct(half_ce)},
            {neg_one, view_direct(parity_ce)},
        });
        emit_radix16_range(view_direct(half_ce), 1U, T_, fr_zero(), 2U);
        emit_radix16_range(view_direct(p_ce), T_, V, fr_zero(), 2U);
        emit_hadamard(T_, V, view_direct(q_prod), view_direct(p_ce),
                      view_row_broadcast(den_ce, T_, V));
        emit_affine(T_, V, fr_zero(), {
            {qp_fr, view_direct(exp_v)},
            {one, view_row_broadcast(half_ce, T_, V)},
            {neg_one, view_direct(q_prod)},
            {neg_one, view_direct(rem)},
        });
        emit_radix16_range(view_direct(rem), T_, V, fr_zero(), 2U);
        emit_radix16_range(view_direct(rem_sl), T_, V, fr_zero(), 2U);
        emit_affine(T_, V, one, {
            {one, view_direct(rem)},
            {one, view_direct(rem_sl)},
            {neg_one, view_row_broadcast(den_ce, T_, V)},
        });

        // 4. LogDenUniqueMid(den_ce -> log_den)
        const std::uint32_t e_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t pow2_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t log_e_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t m_idx_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t m_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t log_m_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t prod_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t r_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t r_sl_ce = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t log_den = emit_commit(kRoleSoftmaxAux, 1U, T_, false);

        emit_lookup_mapping(e_ce, pow2_ce, kTablePow2_16, 16U);
        emit_lookup_mapping(e_ce, log_e_ce, kTableLogExp16, 16U);
        emit_lookup_mapping(m_idx_ce, log_m_ce, kTableLogMantMid32768, 32768U);
        emit_affine(1U, T_, neg_32768, {
            {one, view_direct(m_ce)},
            {neg_one, view_direct(m_idx_ce)},
        });
        emit_hadamard(1U, T_, view_direct(prod_ce), view_direct(pow2_ce), view_direct(m_ce));
        emit_affine(1U, T_, fr_zero(), {
            {one, view_direct(den_ce)},
            {neg_two, view_direct(prod_ce)},
            {neg_one, view_direct(r_ce)},
        });
        emit_affine(1U, T_, one, {
            {one, view_direct(r_sl_ce)},
            {one, view_direct(r_ce)},
            {neg_two, view_direct(pow2_ce)},
        });
        emit_lookup_range(r_ce, 0, 65536U);
        emit_lookup_range(r_sl_ce, 0, 65536U);
        emit_affine(1U, T_, fr_zero(), {
            {one, view_direct(log_den)},
            {neg_one, view_direct(log_e_ce)},
            {neg_one, view_direct(log_m_ce)},
        });

        // 5. Target loss & scalar LOSS_MEAN (1, 2) binding
        const UnitTensorView onehot_tgt_view =
            cfg_.is_v13 ? view_direct(cfg_.tid_onehot_targets())
                        : view_public(kPubOneHotTargets);
        const std::uint32_t tgt_prod = emit_commit_zp(kRoleSoftmaxAux, T_, V);
        const std::uint32_t tgt_shifted = emit_commit(kRoleSoftmaxAux, 1U, T_, false);
        const std::uint32_t loss_rows = emit_commit(kRoleAct, 1U, T_, false);
        const std::uint32_t loss_sum = emit_commit(kRoleRaw, 1U, 2U, false);

        emit_hadamard(T_, V, view_direct(tgt_prod), view_direct(shifted),
                      onehot_tgt_view);
        emit_matmul(T_, V, 1U, view_direct(tgt_prod),
                    view_public(kPubOnesV), view_direct(tgt_shifted));
        emit_affine(1U, T_, fr_zero(), {
            {one, view_direct(loss_rows)},
            {neg_one, view_direct(log_den)},
            {one, view_direct(tgt_shifted)},
        });
        emit_matmul(1U, T_, 2U, view_direct(loss_rows),
                    view_public(kPubOnesTCol0), view_direct(loss_sum));
        emit_rescale(view_direct(loss_sum), view_direct(loss_mean_tid), 1U, 2U, T_, 4);
        if (!cfg_.is_v13) {
            emit_affine(1U, 2U, fr_zero(), {
                {one, view_direct(loss_mean_tid)},
                {fr_neg(unit_fr_from_i64(loss_mean_q)), view_public(kPubOneCol0)},
            });
        } else {
            // Keep LOSS_MEAN[0] private while enforcing LOSS_MEAN[1] == 0.
            emit_hadamard(1U, 2U, view_direct(loss_mean_tid),
                          view_direct(loss_mean_tid), view_public(kPubOneCol0));
        }

        // 6. Output head & final RMSNorm backward -> GH[L]
        const std::uint32_t d_logits = emit_commit_zp(kRoleGradAux, T_, V);
        emit_affine(T_, V, fr_zero(), {
            {one, view_direct(d_logits)},
            {neg_one, view_direct(p_ce)},
            {qp_fr, onehot_tgt_view},
        });
        std::uint32_t d_hf = 0U;
        if (!cfg_.vocab_sharded2()) {
            d_hf = emit_matmul_rescaled_new(
                view_direct(d_logits), view_direct(w_lm), T_, V, D, kRoleGradAux, QP);
        } else {
            const std::uint32_t V0 = cfg_.vocab_shard0_rows();
            const std::uint32_t V1 = cfg_.vocab_shard1_rows();
            const std::uint32_t w_lm_s1 = cfg_.tid_w_lm_head_s1();
            const std::uint32_t d_hf_s0 = emit_commit(kRoleRaw, T_, D, false);
            const std::uint32_t d_hf_s1 = emit_commit(kRoleRaw, T_, D, false);
            const std::uint32_t d_hf_raw = emit_commit(kRoleRaw, T_, D, false);
            d_hf = emit_commit(kRoleGradAux, T_, D, false);
            emit_matmul(T_, V0, D, view_col_select(d_logits, 0U, V0),
                        view_direct(w_lm), view_direct(d_hf_s0));
            emit_matmul(T_, V1, D, view_col_select(d_logits, 1U, V0),
                        view_direct(w_lm_s1), view_direct(d_hf_s1));
            emit_affine(T_, D, fr_zero(), {
                {one, view_direct(d_hf_raw)},
                {neg_one, view_direct(d_hf_s0)},
                {neg_one, view_direct(d_hf_s1)},
            });
            emit_rescale(view_direct(d_hf_raw), view_direct(d_hf), T_, D, QP, 4);
        }
        const std::uint32_t gh_f = emit_rms_norm_bwd(h_final, w_gf, d_hf, inv_f);
        emit_affine(T_, D, fr_zero(), {
            {one, view_direct(gh_final)},
            {neg_one, view_direct(gh_f)},
        });
    }

    UnitS2StageSchedule finish(std::uint32_t& next_tid_inout,
                               std::uint32_t& next_seq_inout) {
        out_.end_tid = next_tid_;
        out_.end_seq = next_seq_;
        next_tid_inout = next_tid_;
        next_seq_inout = next_seq_;
        return std::move(out_);
    }

   private:
    const UnitPublicTables& tables_;
    UnitS2Config cfg_;
    std::vector<UnitTensorMeta> boundaries_;
    std::uint16_t commit_layer_ = kUnitLayerGlobal;
    std::uint32_t T_ = 0;
    std::uint32_t next_tid_ = 0;
    std::uint32_t next_seq_ = 0;
    UnitS2StageSchedule out_{};
};

}  // namespace

UnitS2StageSchedule build_s2_embed_schedule(const UnitS2Config& cfg,
                                            std::uint32_t& next_tid_inout,
                                            std::uint32_t& next_seq_inout,
                                            bool include_dataset_row_select) {
    cfg.validate_bounds();
    S2StageBuilder b(cfg, 0U, kUnitLayerGlobal, next_tid_inout, next_seq_inout);
    b.build_embed(include_dataset_row_select);
    return b.finish(next_tid_inout, next_seq_inout);
}

UnitS2StageSchedule build_s2_layer_schedule(const UnitS2Config& cfg,
                                            std::uint32_t layer_idx,
                                            std::uint32_t& next_tid_inout,
                                            std::uint32_t& next_seq_inout) {
    cfg.validate_bounds();
    if (layer_idx >= cfg.num_layers) {
        throw UnitProofError("ERR_BOUNDS", "layer_idx >= num_layers in build_s2_layer_schedule");
    }
    S2StageBuilder b(cfg, 1U + layer_idx, static_cast<std::uint16_t>(layer_idx),
                     next_tid_inout, next_seq_inout);
    b.build_layer(layer_idx);
    return b.finish(next_tid_inout, next_seq_inout);
}

UnitS2StageSchedule build_s2_head_ce_schedule(const UnitS2Config& cfg,
                                              std::int64_t loss_mean_q,
                                              std::uint32_t& next_tid_inout,
                                              std::uint32_t& next_seq_inout) {
    cfg.validate_bounds();
    S2StageBuilder b(cfg, 1U + cfg.num_layers, kUnitLayerGlobal,
                     next_tid_inout, next_seq_inout);
    b.build_head_ce(loss_mean_q);
    return b.finish(next_tid_inout, next_seq_inout);
}

std::uint32_t count_s2_unit_records(const UnitS2Config& cfg,
                                    bool include_dataset_row_select) {
    cfg.validate_bounds();
    std::uint32_t tid = cfg.boundary_count();
    std::uint32_t seq = 0U;
    (void)build_s2_embed_schedule(cfg, tid, seq, include_dataset_row_select);
    const std::uint32_t seq_after_embed = seq;

    // Layer 0 (has REC_LAYER_BOUNDARY iff L > 1) gives exact per-layer count.
    std::uint32_t layer_tid = tid;
    std::uint32_t layer_seq = seq;
    (void)build_s2_layer_schedule(cfg, 0U, layer_tid, layer_seq);
    const std::uint64_t layer0_recs = layer_seq - seq_after_embed;
    const std::uint64_t per_layer_base =
        (cfg.num_layers > 1U) ? (layer0_recs - 1ULL) : layer0_recs;
    const std::uint64_t all_layers_recs =
        per_layer_base * cfg.num_layers + (cfg.num_layers - 1U);

    std::uint32_t head_tid = tid;
    std::uint32_t head_seq = 0U;
    (void)build_s2_head_ce_schedule(cfg, 0LL, head_tid, head_seq);

    const std::uint64_t total =
        static_cast<std::uint64_t>(seq_after_embed) + all_layers_recs +
        static_cast<std::uint64_t>(head_seq);
    if (total > kUnitMaxRecordCount) {
        throw UnitProofError("ERR_BOUNDS", "S2 total record count exceeds kUnitMaxRecordCount");
    }
    return static_cast<std::uint32_t>(total);
}

}  // namespace verilora_unit
