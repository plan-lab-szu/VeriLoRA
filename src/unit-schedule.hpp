#ifndef VERILORA_UNIT_SCHEDULE_HPP
#define VERILORA_UNIT_SCHEDULE_HPP

#include "unit-format.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_unit {

struct UnitAffineTermSpec {
    UnitFr coeff{};
    UnitTensorView view{};

    bool operator==(const UnitAffineTermSpec& o) const noexcept {
        return coeff == o.coeff && view == o.view;
    }
};

// Complete expected record entry in the deterministic S1 schedule (Section 8.3).
struct UnitScheduledRecord {
    std::uint32_t seq_idx = 0;
    std::uint16_t record_type = 0;
    std::uint8_t stage = 0;  // 1..6

    // Populated for REC_COMMIT_TENSOR (0x01).
    UnitTensorMeta commit_meta{};

    // Populated for REC_AFFINE_EQUAL (0x03).
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    UnitFr const_term{};
    std::vector<UnitAffineTermSpec> affine_terms;

    // Populated for REC_ROPE_PAIR_PERM (0x05).
    std::uint32_t num_tokens_heads = 0;
    std::uint32_t half_hd = 0;
    UnitTensorView perm_in{};
    UnitTensorView perm_paired{};

    // Populated for REC_HADAMARD (0x06) and REC_MASK_ZERO (0x0C).
    UnitTensorView had_out{};
    UnitTensorView had_left{};
    UnitTensorView had_right{};

    // Populated for REC_MATMUL (0x07).
    std::uint32_t mm_m = 0;
    std::uint32_t mm_k = 0;
    std::uint32_t mm_n = 0;
    UnitTensorView mm_a{};
    UnitTensorView mm_b{};
    UnitTensorView mm_c{};

    // Populated for REC_LOOKUP_RANGE (0x08) and REC_LOOKUP_MAPPING (0x09).
    std::uint32_t lu_query_D = 0;
    std::uint32_t lu_table_N = 0;
    std::int32_t lu_table_low = 0;
    std::uint16_t lu_table_id = 0;
    UnitTensorView lu_query_in{};
    UnitTensorView lu_query_out{};
    UnitTensorView lu_mult{};

    // Populated for REC_RESCALE (0x0A) — single-segment (scale_s <= 65536) and
    // VLUNIT v1.1 two-limb mode (scale_s == 1048576).
    std::uint32_t rs_scale_s = 0;
    std::uint16_t rs_quotient_limbs = 0;
    UnitTensorView rs_input{};
    UnitTensorView rs_quotient{};
    UnitTensorView rs_remainder{};
    UnitTensorView rs_r_lo{};
    UnitTensorView rs_r_hi{};
    UnitTensorView rs_q_limbs{};
    std::uint32_t rs_rem_mult_tid = 0;
    std::uint32_t rs_r_lo_mult_tid = 0;
    std::uint32_t rs_r_hi_mult_tid = 0;
    std::uint32_t rs_ql_mult_tid = 0;
    UnitTensorView rs_rem_query_view{};
    UnitTensorView rs_r_lo_query_view{};
    UnitTensorView rs_r_hi_query_view{};
    UnitTensorView rs_ql_query_view{};
    std::uint32_t rs_rem_query_D = 0;
    std::uint32_t rs_r_lo_query_D = 0;
    std::uint32_t rs_r_hi_query_D = 0;
    std::uint32_t rs_ql_query_D = 0;

    // Populated for REC_LAYER_BOUNDARY (0x0B).
    std::uint32_t lb_left_layer = 0;
    std::uint32_t lb_right_layer = 0;
    std::uint32_t lb_fwd_tid = 0;
    std::uint32_t lb_bwd_tid = 0;

    // Populated for REC_EMBED_ROW_SELECT (0x0D).
    std::uint32_t emb_tid = 0;
    std::uint32_t emb_out_tid = 0;
    std::uint32_t emb_T = 0;
    std::uint32_t emb_D = 0;
    std::uint32_t emb_V = 0;

    // Populated for REC_DATASET_ROW_SELECT (0x0E, VLUNIT v1.2 / v1.3 external bindings).
    std::uint32_t ds_batch_size = 0;
    std::uint32_t ds_seq_len = 0;
    std::uint32_t ds_tok_idx_tid = 0;
    std::uint32_t ds_tgt_idx_tid = 0;
};

struct UnitSchedule {
    std::uint32_t batch_size = 1;
    std::uint32_t layer_start = 0;
    std::vector<UnitTensorMeta> tensors;       // 0..16 boundaries + intermediates
    std::vector<UnitScheduledRecord> records;  // exact 4591 (B=1) or 8655 (B=2)
    std::array<std::uint32_t, 6> stage_counts{};
};

// Build the exact frozen S1 single-layer verification schedule (Section 8.2-8.3).
// Self-verifies frozen tensor and per-stage record counts and ensures every
// operand reference targets a previously registered tensor or valid sentinel.
UnitSchedule build_s1_schedule(std::uint32_t batch_size,
                               std::uint32_t layer_start = 0);

// Deterministic lookup query view rule (Section 6.3 0x08/0x09):
// query_D = max(E_src, table_N); uses VIEW_CONST_PAD(K, pad_const) iff
// E_src < table_N or source has 2D padding, else VIEW_DIRECT.
UnitTensorView unit_make_lookup_query_view(const UnitTensorMeta& src_meta,
                                           std::uint32_t table_N,
                                           const UnitFr& pad_const,
                                           std::uint32_t& query_D_out);

// Extract the exact ordered list of operand views from a frozen non-commit
// scheduled relation record (used by both registry enforcement and prover).
std::vector<UnitTensorView> unit_scheduled_relation_operands(
    const UnitScheduledRecord& srec);

// Modular VLUNIT v1.1 per-stage schedule slice (Stage 0 = EMBED, Stages 1..L =
// LAYER[0..L-1], Stage L+1 = HEAD_CE). Generated on demand per stage so neither
// prover nor pure-CPU verifier needs all L layers resident simultaneously.
struct UnitS2StageSchedule {
    std::uint32_t stage_idx = 0;
    std::uint32_t start_tid = 0;
    std::uint32_t end_tid = 0;
    std::uint32_t start_seq = 0;
    std::uint32_t end_seq = 0;
    std::vector<UnitTensorMeta> new_tensors;
    std::vector<UnitScheduledRecord> records;
};

UnitS2StageSchedule build_s2_embed_schedule(const UnitS2Config& cfg,
                                            std::uint32_t& next_tid_inout,
                                            std::uint32_t& next_seq_inout,
                                            bool include_dataset_row_select = false);

UnitS2StageSchedule build_s2_layer_schedule(const UnitS2Config& cfg,
                                            std::uint32_t layer_idx,
                                            std::uint32_t& next_tid_inout,
                                            std::uint32_t& next_seq_inout);

UnitS2StageSchedule build_s2_head_ce_schedule(const UnitS2Config& cfg,
                                              std::int64_t loss_mean_q,
                                              std::uint32_t& next_tid_inout,
                                              std::uint32_t& next_seq_inout);

// Exact deterministic total record count across EMBED + L layers + HEAD_CE.
std::uint32_t count_s2_unit_records(const UnitS2Config& cfg,
                                    bool include_dataset_row_select = false);

}  // namespace verilora_unit

#endif
