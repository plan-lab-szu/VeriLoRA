#include "unit-verifier-core.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <sys/stat.h>
#include <unistd.h>

namespace verilora_unit {
namespace {

using Clock = std::chrono::steady_clock;

UnitFr eval_poly_deg2(const UnitFr c[3], const UnitFr& x) noexcept {
    return fr_add(c[0], fr_mul(x, fr_add(c[1], fr_mul(x, c[2]))));
}

UnitFr eval_poly_deg3(const UnitFr c[4], const UnitFr& x) noexcept {
    return fr_add(c[0], fr_mul(x, fr_add(c[1], fr_mul(x, fr_add(c[2], fr_mul(x, c[3]))))));
}

void check_lookup_query_view_rule(const UnitTensorView& query,
                                  const UnitTensorMeta& meta,
                                  std::uint32_t query_D,
                                  std::uint32_t table_N,
                                  const UnitFr& expected_pad_const,
                                  const char* label) {
    const std::uint64_t e_log =
        static_cast<std::uint64_t>(meta.logical_rows) *
        static_cast<std::uint64_t>(meta.logical_cols);
    const std::uint64_t e_src =
        static_cast<std::uint64_t>(meta.phys_rows) *
        static_cast<std::uint64_t>(meta.phys_cols);
    const std::uint64_t expected_D =
        std::max<std::uint64_t>(e_src, static_cast<std::uint64_t>(table_N));
    if (static_cast<std::uint64_t>(query_D) != expected_D) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             std::string(label) + ": query_D != max(E_src, table_N)");
    }
    const std::uint32_t K = unit_log2_pow2(query_D);
    const bool needs_pad =
        (e_src < static_cast<std::uint64_t>(table_N)) || (e_log < e_src);
    if (needs_pad) {
        if (query.view_mode != kViewConstPad || query.is_transposed() ||
            query.param0 != K || query.param1 != 0U ||
            query.pad_const != expected_pad_const) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 std::string(label) +
                                     ": padded lookup requires VIEW_CONST_PAD(K, pad_const)");
        }
    } else {
        if (query.view_mode != kViewDirect || query.is_transposed()) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 std::string(label) +
                                     ": unpadded lookup requires untransposed VIEW_DIRECT");
        }
    }
}

void check_lookup_mult_meta(const UnitTensorView& mult,
                            const UnitTensorMeta& meta,
                            std::uint32_t table_N) {
    if (mult.view_mode != kViewDirect || mult.is_transposed()) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "lookup mult view must be untransposed VIEW_DIRECT");
    }
    const std::uint32_t mult_c = std::min<std::uint32_t>(table_N, kUnitMaxPhysCols);
    const std::uint32_t mult_r = table_N / mult_c;
    if (meta.logical_rows != 1U || meta.logical_cols != table_N ||
        meta.phys_rows != mult_r || meta.phys_cols != mult_c) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "lookup mult tensor shape does not match table_N");
    }
}

void check_view_shape_for_opening(const UnitTensorView& view,
                                  const UnitTensorMeta& meta,
                                  const UnitEvalContext& ctx,
                                  std::uint32_t& req_rows_out,
                                  std::uint32_t& req_cols_out,
                                  std::uint32_t& d_c_out,
                                  std::uint32_t& d_r_out,
                                  bool& is_flat_const_pad_out) {
    is_flat_const_pad_out = false;
    switch (view.view_mode) {
        case kViewDirect: {
            req_rows_out = view.is_transposed() ? meta.logical_cols : meta.logical_rows;
            req_cols_out = view.is_transposed() ? meta.logical_rows : meta.logical_cols;
            const std::uint32_t Mp =
                (req_rows_out == 1U) ? 1U : unit_next_pow2_u32(req_rows_out);
            const std::uint32_t Np =
                std::max<std::uint32_t>(2U, unit_next_pow2_u32(req_cols_out));
            d_c_out = unit_log2_pow2(Np);
            d_r_out = unit_log2_pow2(Mp);
            return;
        }
        case kViewRowBroadcast:
        case kViewColBroadcast: {
            req_rows_out = view.is_transposed() ? view.param1 : view.param0;
            req_cols_out = view.is_transposed() ? view.param0 : view.param1;
            const std::uint32_t Mp =
                (req_rows_out == 1U) ? 1U : unit_next_pow2_u32(req_rows_out);
            const std::uint32_t Np =
                std::max<std::uint32_t>(2U, unit_next_pow2_u32(req_cols_out));
            d_c_out = unit_log2_pow2(Np);
            d_r_out = unit_log2_pow2(Mp);
            return;
        }
        case kViewConstPad: {
            if (view.is_transposed() || view.param0 == 0U ||
                view.param0 > kUnitMaxTotalBits) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "REC_OPENING VIEW_CONST_PAD requires untransposed 1<=K<=26");
            }
            is_flat_const_pad_out = true;
            req_rows_out = 1U;
            req_cols_out = 1U << view.param0;
            d_c_out = view.param0;
            d_r_out = 0U;
            return;
        }
        case kViewHeadSlice: {
            req_rows_out = view.is_transposed() ? ctx.head_dim : ctx.seq_len;
            req_cols_out = view.is_transposed() ? ctx.seq_len : ctx.head_dim;
            d_c_out = unit_log2_pow2(req_cols_out);
            d_r_out = unit_log2_pow2(req_rows_out);
            return;
        }
        case kViewBhsSlice: {
            req_rows_out = ctx.seq_len;
            req_cols_out = ctx.seq_len;
            d_c_out = unit_log2_pow2(ctx.seq_len);
            d_r_out = unit_log2_pow2(ctx.seq_len);
            return;
        }
        case kViewRowSelect: {
            req_rows_out = view.is_transposed() ? meta.logical_cols : view.param1;
            req_cols_out = view.is_transposed() ? view.param1 : meta.logical_cols;
            const std::uint32_t Mp =
                (req_rows_out == 1U) ? 1U : unit_next_pow2_u32(req_rows_out);
            const std::uint32_t Np =
                std::max<std::uint32_t>(2U, unit_next_pow2_u32(req_cols_out));
            d_c_out = unit_log2_pow2(Np);
            d_r_out = unit_log2_pow2(Mp);
            return;
        }
        default:
            throw UnitProofError("ERR_VIEW_MISMATCH", "unknown view_mode in REC_OPENING");
    }
}

}  // namespace

UnitRecordVerifierSession::UnitRecordVerifierSession(
    const std::array<std::uint8_t, 32>& statement_sha256,
    const std::vector<UnitTensorDecl>& initial_decls,
    std::uint32_t batch_size,
    std::uint32_t layer_start,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    bool batch_ipa)
    : statement_sha256_(statement_sha256),
      batch_size_(batch_size),
      layer_start_(layer_start),
      num_layers_(1U),
      boundary_count_(static_cast<std::uint32_t>(initial_decls.size())),
      eval_ctx_(UnitEvalContext::for_v10(batch_size)),
      tables_(UnitPublicTables::get()),
      G_col_(G_col),
      U_ipa_(U_ipa),
      batch_ipa_(batch_ipa) {
    init_session(initial_decls, false);
}

UnitRecordVerifierSession::UnitRecordVerifierSession(
    PrevalidatedStatementTag,
    const std::array<std::uint8_t, 32>& statement_sha256,
    const std::vector<UnitTensorDecl>& initial_decls,
    std::uint32_t batch_size,
    std::uint32_t layer_start,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    bool batch_ipa)
    : statement_sha256_(statement_sha256),
      batch_size_(batch_size),
      layer_start_(layer_start),
      num_layers_(1U),
      boundary_count_(static_cast<std::uint32_t>(initial_decls.size())),
      eval_ctx_(UnitEvalContext::for_v10(batch_size)),
      tables_(UnitPublicTables::get()),
      G_col_(G_col),
      U_ipa_(U_ipa),
      batch_ipa_(batch_ipa) {
    init_session(initial_decls, true);
}

UnitRecordVerifierSession::UnitRecordVerifierSession(
    const std::array<std::uint8_t, 32>& statement_sha256,
    const UnitStatementV11& stmt,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    bool batch_ipa,
    const UnitG1Affine* H_blind_opt,
    const UnitExternalVerifyInputs* ext_opt)
    : statement_sha256_(statement_sha256),
      batch_size_(stmt.cfg.batch_size),
      layer_start_(stmt.cfg.layer_start),
      num_layers_(stmt.cfg.num_layers),
      boundary_count_(stmt.cfg.boundary_count()),
      tables_(UnitPublicTables::get()),
      G_col_(G_col),
      U_ipa_(U_ipa),
      batch_ipa_(batch_ipa) {
    init_session_v11(stmt, false, H_blind_opt, ext_opt);
}

UnitRecordVerifierSession::UnitRecordVerifierSession(
    PrevalidatedStatementTag,
    const std::array<std::uint8_t, 32>& statement_sha256,
    const UnitStatementV11& stmt,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    bool batch_ipa,
    const UnitG1Affine* H_blind_opt,
    const UnitExternalVerifyInputs* ext_opt)
    : statement_sha256_(statement_sha256),
      batch_size_(stmt.cfg.batch_size),
      layer_start_(stmt.cfg.layer_start),
      num_layers_(stmt.cfg.num_layers),
      boundary_count_(stmt.cfg.boundary_count()),
      tables_(UnitPublicTables::get()),
      G_col_(G_col),
      U_ipa_(U_ipa),
      batch_ipa_(batch_ipa) {
    init_session_v11(stmt, true, H_blind_opt, ext_opt);
}

UnitIpaProof UnitRecordVerifierSession::read_ipa_proof(
    UnitByteReader& r,
    std::size_t d) const {
    if (d == 0 || d > kUnitMaxIpaRounds) {
        throw UnitProofError("ERR_BOUNDS", "invalid IPA round dimension");
    }
    const std::size_t bytes_needed = (blinded_mode_ ? 192U : 64U) + 192U * d;
    if (r.remaining() < bytes_needed) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated IPA opening proof");
    }
    std::vector<std::uint8_t> raw(bytes_needed);
    r.read_bytes(raw.data(), bytes_needed, "ERR_RECORD_FRAMING");
    return unit_ipa_deserialize(raw.data(), raw.size(), d, blinded_mode_);
}

void UnitRecordVerifierSession::init_session(
    const std::vector<UnitTensorDecl>& initial_decls,
    bool initial_decls_prevalidated) {
    g1_validate_or_throw(U_ipa_);
    if (U_ipa_.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "U_ipa cannot be infinity");
    }
    decls_.reserve(initial_decls.size());
    evicted_.reserve(initial_decls.size());
    registered_rows_.reserve(initial_decls.size());
    for (std::size_t i = 0; i < initial_decls.size(); ++i) {
        initial_decls[i].validate(layer_start_, !initial_decls_prevalidated);
        if (initial_decls[i].meta.tensor_id != static_cast<std::uint32_t>(i)) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "initial tensor_id must be contiguous from 0");
        }
        decls_.push_back(initial_decls[i]);
        evicted_.push_back(0U);
        registered_rows_.push_back(initial_decls[i].row_commitments);
    }
    evict_from_tid_ = decls_.size();
    fs_.absorb("statement.sha256", statement_sha256_.data(), statement_sha256_.size());
}

void UnitRecordVerifierSession::init_session_v11(
    const UnitStatementV11& stmt,
    bool initial_decls_prevalidated,
    const UnitG1Affine* H_blind_opt,
    const UnitExternalVerifyInputs* ext_opt) {
    g1_validate_or_throw(U_ipa_);
    if (U_ipa_.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "U_ipa cannot be infinity");
    }
    stmt.validate(!initial_decls_prevalidated);
    blinded_mode_ = stmt.is_blinded();
    zk_masked_mode_ = stmt.is_zk_masked();
    has_external_bindings_ = stmt.has_external_bindings();
    if (blinded_mode_) {
        if (H_blind_opt == nullptr) {
            throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                                 "VLUNIT v1.2/v1.3 blinded session requires H_blind");
        }
        g1_validate_or_throw(*H_blind_opt);
        if (H_blind_opt->infinity) {
            throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "H_blind cannot be infinity");
        }
        H_blind_ = *H_blind_opt;
    }
    if (has_external_bindings_) {
        if (ext_opt == nullptr) {
            throw UnitProofError(
                "ERR_UNSUPPORTED_FLAGS",
                "VLUNIT v1.2/v1.3 external-bindings session requires external commitment inputs");
        }
        ext_opt->verify_all_against_statement(stmt);
        dataset_commit_ = &ext_opt->dataset_commit;
        dataset_commit_sha256_ = ext_opt->dataset_commit_sha256;
        external_sample_indices_ = stmt.external_ext.sample_indices;
    } else if (ext_opt != nullptr) {
        ext_opt->verify_all_against_statement(stmt);
    }
    rope_v11_ = UnitRopeTables::build(stmt.cfg.seq_len, stmt.cfg.head_dim,
                                      stmt.cfg.rope_theta_num);
    token_ids_ = stmt.token_ids;
    targets_ = stmt.targets;
    eval_ctx_ = UnitEvalContext::for_v11(stmt.cfg, &rope_v11_, zk_masked_mode_ ? nullptr : &targets_);
    boundary_count_ = static_cast<std::uint32_t>(stmt.boundaries.size());

    decls_.reserve(stmt.boundaries.size());
    evicted_.reserve(stmt.boundaries.size());
    registered_rows_.reserve(stmt.boundaries.size());
    for (std::size_t i = 0; i < stmt.boundaries.size(); ++i) {
        decls_.push_back(stmt.boundaries[i]);
        evicted_.push_back(0U);
        registered_rows_.push_back(stmt.boundaries[i].row_commitments);
    }
    evict_from_tid_ = decls_.size();
    if (zk_masked_mode_) {
        fs_.absorb("VeriLoRA-Unit-v1.3|statement", statement_sha256_.data(),
                   statement_sha256_.size());
    } else {
        fs_.absorb("statement.sha256", statement_sha256_.data(), statement_sha256_.size());
    }
}

const UnitTensorDecl& UnitRecordVerifierSession::require_decl(std::uint32_t tid) const {
    if (tid >= decls_.size() || evicted_[tid] != 0U) {
        throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                             "reference to unknown or evicted tensor_id=" +
                                 std::to_string(tid));
    }
    return decls_[tid];
}

void UnitRecordVerifierSession::verify_ipa_registered_bytes(
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    std::uint32_t tid,
    const std::vector<UnitFr>& p_col,
    const std::vector<UnitFr>& p_row,
    const UnitIpaProof& proof) {
    const UnitTensorDecl& decl = require_decl(tid);
    ++ipa_count_;
    if (batch_ipa_) {
        ipa_batch_.enqueue_prevalidated(fs_, prefix, target_bytes, target_len,
                                        false, tid, decl.row_commitments,
                                        p_col, p_row, proof);
    } else {
        unit_ipa_verify(fs_, prefix, target_bytes, target_len,
                        decl.row_commitments, p_col, p_row, proof, G_col_, U_ipa_,
                        blinded_mode_ ? &H_blind_ : nullptr);
    }
}

void UnitRecordVerifierSession::verify_ipa_registered(
    const std::string& prefix,
    const std::array<std::uint8_t, 48>& view48,
    std::uint32_t tid,
    const std::vector<UnitFr>& p_col,
    const std::vector<UnitFr>& p_row,
    const UnitIpaProof& proof) {
    verify_ipa_registered_bytes(prefix, view48.data(), view48.size(),
                                tid, p_col, p_row, proof);
}

void UnitRecordVerifierSession::verify_ipa_inline_bytes(
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    std::uint32_t inline_id,
    const std::vector<UnitFr>& p_col,
    const std::vector<UnitFr>& p_row,
    const UnitIpaProof& proof) {
    const std::vector<UnitG1Affine>& rows = inline_rows_.at(inline_id);
    ++ipa_count_;
    if (batch_ipa_) {
        ipa_batch_.enqueue_prevalidated(fs_, prefix, target_bytes, target_len,
                                        true, inline_id, rows,
                                        p_col, p_row, proof);
    } else {
        unit_ipa_verify(fs_, prefix, target_bytes, target_len,
                        rows, p_col, p_row, proof, G_col_, U_ipa_,
                        blinded_mode_ ? &H_blind_ : nullptr);
    }
}

void UnitRecordVerifierSession::verify_ipa_inline(
    const std::string& prefix,
    std::uint32_t inline_id,
    const std::vector<UnitFr>& p_col,
    const std::vector<UnitFr>& p_row,
    const UnitIpaProof& proof) {
    static const char kInlineTag[] = "inline.inv";
    verify_ipa_inline_bytes(prefix,
                            reinterpret_cast<const std::uint8_t*>(kInlineTag),
                            sizeof(kInlineTag) - 1U,
                            inline_id, p_col, p_row, proof);
}

void UnitRecordVerifierSession::flush_v11_stage_and_evict(std::uint32_t stage_idx) {
    if (!eval_ctx_.is_v11) {
        throw UnitProofError("ERR_UNSUPPORTED_SCOPE",
                             "flush_v11_stage_and_evict requires VLUNIT v1.1 session");
    }
    if (batch_ipa_ && ipa_batch_.size() > 0U) {
        ipa_batch_.verify_all_stage_prevalidated(
            statement_sha256_, stage_idx, fs_.state(),
            registered_rows_, inline_rows_, G_col_, U_ipa_,
            blinded_mode_ ? &H_blind_ : nullptr);
        ipa_batch_.clear();
    }
    if (batch_ipa_ && zk_eq_batch_.size() > 0U) {
        zk_eq_batch_.verify_all_stage(
            statement_sha256_, stage_idx, fs_.state(), U_ipa_, H_blind_);
        zk_eq_batch_.clear();
    }
    std::vector<std::vector<UnitG1Affine>>().swap(inline_rows_);
    for (std::size_t tid = evict_from_tid_; tid < decls_.size(); ++tid) {
        evicted_[tid] = 1U;
        std::vector<UnitG1Affine>().swap(decls_[tid].row_commitments);
        std::vector<UnitG1Affine>().swap(registered_rows_[tid]);
    }
    evict_from_tid_ = decls_.size();
}

void UnitRecordVerifierSession::verify_next_frame(
    UnitByteReader& reader,
    const UnitScheduledRecord* expected_srec) {
    const UnitRecordFrameHeader hdr = UnitRecordFrameHeader::deserialize(reader);
    if (reader.remaining() < hdr.payload_len) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated record payload");
    }
    std::vector<std::uint8_t> payload(hdr.payload_len);
    if (hdr.payload_len > 0U) {
        reader.read_bytes(payload.data(), payload.size(), "ERR_RECORD_FRAMING");
    }
    verify_next_frame_from_parts(hdr, payload.data(), payload.size(), expected_srec);
}

void UnitRecordVerifierSession::verify_next_frame_from_parts(
    const UnitRecordFrameHeader& hdr,
    const std::uint8_t* payload,
    std::size_t payload_len,
    const UnitScheduledRecord* expected_srec) {
    if (hdr.payload_len != payload_len) {
        throw UnitProofError("ERR_RECORD_FRAMING", "payload_len mismatch");
    }
    if (hdr.seq_idx != next_seq_) {
        throw UnitProofError("ERR_RECORD_FRAMING",
                             "out-of-sequence seq_idx=" + std::to_string(hdr.seq_idx) +
                                 " expected=" + std::to_string(next_seq_));
    }
    if (expected_srec != nullptr) {
        if (hdr.seq_idx != expected_srec->seq_idx ||
            hdr.record_type != expected_srec->record_type) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "record_type mismatch at seq=" + std::to_string(hdr.seq_idx));
        }
    }

    // Absorb top-level record header per VLUNIT Section 7.3.
    UnitByteWriter rec_hdr_w;
    rec_hdr_w.write_u16(hdr.record_type);
    rec_hdr_w.write_u32(hdr.seq_idx);
    fs_.absorb("rec.hdr", rec_hdr_w.buf.data(), rec_hdr_w.buf.size());

    UnitByteReader pr(payload, payload_len);
    switch (hdr.record_type) {
        case kRecCommitTensor:
            verify_commit_tensor(pr, expected_srec);
            break;
        case kRecOpening:
            if (zk_masked_mode_) verify_opening_v13(pr, expected_srec);
            else verify_opening(pr, expected_srec);
            break;
        case kRecAffineEqual:
            if (zk_masked_mode_) {
                if (expected_srec != nullptr) {
                    verify_affine_body_v13(pr, "", &expected_srec->rows, &expected_srec->cols,
                                           &expected_srec->const_term, &expected_srec->affine_terms);
                } else {
                    verify_affine_body_v13(pr, "", nullptr, nullptr, nullptr, nullptr);
                }
            } else if (expected_srec != nullptr) {
                verify_affine_body(pr, "", &expected_srec->rows, &expected_srec->cols,
                                   &expected_srec->const_term, &expected_srec->affine_terms);
            } else {
                verify_affine_body(pr, "", nullptr, nullptr, nullptr, nullptr);
            }
            break;
        case kRecTranspose:
            if (zk_masked_mode_) verify_transpose_v13(pr, expected_srec);
            else verify_transpose(pr, expected_srec);
            break;
        case kRecRopePairPerm:
            if (zk_masked_mode_) verify_rope_pair_perm_v13(pr, expected_srec);
            else verify_rope_pair_perm(pr, expected_srec);
            break;
        case kRecHadamard:
            if (zk_masked_mode_) verify_hadamard_v13(pr, expected_srec);
            else verify_hadamard(pr, expected_srec);
            break;
        case kRecMatmul:
            if (zk_masked_mode_) verify_matmul_v13(pr, expected_srec);
            else verify_matmul(pr, expected_srec);
            break;
        case kRecLookupRange:
            if (zk_masked_mode_) {
                if (expected_srec != nullptr) {
                    verify_lookup_range_body_v13(pr, "", &expected_srec->lu_query_D,
                                                 &expected_srec->lu_table_N,
                                                 &expected_srec->lu_table_low,
                                                 &expected_srec->lu_query_in,
                                                 &expected_srec->lu_mult);
                } else {
                    verify_lookup_range_body_v13(pr, "", nullptr, nullptr, nullptr, nullptr, nullptr);
                }
            } else if (expected_srec != nullptr) {
                verify_lookup_range_body(pr, "", &expected_srec->lu_query_D,
                                         &expected_srec->lu_table_N,
                                         &expected_srec->lu_table_low,
                                         &expected_srec->lu_query_in,
                                         &expected_srec->lu_mult);
            } else {
                verify_lookup_range_body(pr, "", nullptr, nullptr, nullptr, nullptr, nullptr);
            }
            break;
        case kRecLookupMapping:
            if (zk_masked_mode_) verify_lookup_mapping_v13(pr, expected_srec);
            else verify_lookup_mapping(pr, expected_srec);
            break;
        case kRecRescale:
            verify_rescale(pr, expected_srec);
            break;
        case kRecMaskZero:
            if (zk_masked_mode_) verify_mask_zero_v13(pr, expected_srec);
            else verify_mask_zero(pr, expected_srec);
            break;
        case kRecLayerBoundary:
            verify_layer_boundary(pr, expected_srec);
            break;
        case kRecEmbedRowSelect:
            if (zk_masked_mode_) {
                throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                     "REC_EMBED_ROW_SELECT is forbidden in VLUNIT v1.3");
            }
            verify_embed_row_select(pr, expected_srec);
            break;
        case kRecDatasetRowSelect:
            if (zk_masked_mode_) verify_dataset_row_select_v13(pr, expected_srec);
            else verify_dataset_row_select(pr, expected_srec);
            break;
        default:
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "unsupported or reserved record_type=" +
                                     std::to_string(hdr.record_type));
    }
    pr.expect_eof();
    ++next_seq_;
}

void UnitRecordVerifierSession::verify_commit_tensor(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    std::uint32_t expected_layer = layer_start_;
    if (eval_ctx_.is_v11) {
        if (srec != nullptr) {
            expected_layer = srec->commit_meta.layer_idx;
        } else {
            if (pr.remaining() < 8U) {
                throw UnitProofError("ERR_RECORD_FRAMING", "truncated TensorDecl header");
            }
            // Peek layer_idx at byte offset 6..7 without advancing pr.
            UnitByteReader peek = pr;
            (void)peek.read_u32();
            (void)peek.read_u16();
            expected_layer = peek.read_u16();
            if (expected_layer != kUnitLayerGlobal && expected_layer >= num_layers_) {
                throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                     "v1.1 TensorDecl layer_idx out of range");
            }
        }
    }
    UnitTensorDecl decl = UnitTensorDecl::deserialize(pr, expected_layer);
    if (decl.meta.tensor_id != static_cast<std::uint32_t>(decls_.size())) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "REC_COMMIT_TENSOR tensor_id != next_tid");
    }
    if (srec != nullptr && decl.meta != srec->commit_meta) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "REC_COMMIT_TENSOR metadata does not match frozen schedule");
    }
    UnitByteWriter mw;
    mw.write_u32(decl.meta.tensor_id);
    mw.write_u16(decl.meta.role_id);
    mw.write_u16(decl.meta.layer_idx);
    mw.write_u8(decl.meta.layout_kind);
    mw.write_u32(decl.meta.logical_rows);
    mw.write_u32(decl.meta.logical_cols);
    mw.write_u32(decl.meta.phys_rows);
    mw.write_u32(decl.meta.phys_cols);
    fs_.absorb("commit.meta", mw.buf.data(), mw.buf.size());
    for (std::size_t r = 0; r < decl.row_commitments.size(); ++r) {
        fs_.absorb_g1_aff96("commit.row." + std::to_string(r),
                            decl.row_commitments[r]);
    }
    registered_rows_.push_back(decl.row_commitments);
    decls_.push_back(std::move(decl));
    evicted_.push_back(0U);
}

void UnitRecordVerifierSession::verify_opening(
    UnitByteReader& pr,
    const UnitScheduledRecord* /*srec*/) {
    const UnitTensorView view = UnitTensorView::deserialize(pr);
    const std::uint8_t point_mode = pr.read_u8();
    std::uint8_t rz[3] = {0, 0, 0};
    pr.read_bytes(rz, 3U);
    const std::uint32_t point_len = pr.read_u32();
    if (point_mode != 0U || rz[0] != 0U || rz[1] != 0U || rz[2] != 0U) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "REC_OPENING requires point_mode==0 and reserved_zero==0");
    }
    if (view.is_public_sentinel()) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "REC_OPENING cannot target public sentinel");
    }
    const UnitTensorDecl& decl = require_decl(view.tensor_id);
    std::uint32_t req_r = 0, req_c = 0, d_c = 0, d_r = 0;
    bool is_flat_cp = false;
    check_view_shape_for_opening(view, decl.meta, eval_ctx_, req_r, req_c, d_c, d_r, is_flat_cp);
    if (point_len != d_c + d_r || point_len == 0U || point_len > kUnitMaxTotalBits) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "REC_OPENING point_len mismatch");
    }

    const auto v48 = view.encode48();
    UnitByteWriter meta_w;
    meta_w.write_bytes(v48.data(), v48.size());
    meta_w.write_u8(point_mode);
    meta_w.write_u32(point_len);
    fs_.absorb("open.meta", meta_w.buf.data(), meta_w.buf.size());

    const std::vector<UnitFr> u = fs_.challenge("open.u", point_len);
    UnitResolvedViewOpening res{};
    if (is_flat_cp) {
        res = unit_resolve_flat_view_opening_ctx(view, decl.meta, u, eval_ctx_);
    } else {
        std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
        std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());
        res = unit_resolve_view_opening_ctx(view, decl.meta, req_r, req_c, u_c, u_r, eval_ctx_);
    }
    const UnitIpaProof open = read_ipa_proof(pr, res.p_col.size());
    verify_ipa_registered("open", v48, view.tensor_id, res.p_col, res.p_row, open);
}

void UnitRecordVerifierSession::verify_affine_body(
    UnitByteReader& pr,
    const std::string& prefix,
    const std::uint32_t* exp_rows,
    const std::uint32_t* exp_cols,
    const UnitFr* exp_const,
    const std::vector<UnitAffineTermSpec>* exp_terms) {
    if (zk_masked_mode_) {
        verify_affine_body_v13(pr, prefix, exp_rows, exp_cols, exp_const, exp_terms);
        return;
    }
    const std::uint32_t M = pr.read_u32();
    const std::uint32_t N = pr.read_u32();
    const std::uint16_t term_count = pr.read_u16();
    const std::uint16_t reserved_zero = pr.read_u16();
    if (reserved_zero != 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "REC_AFFINE_EQUAL reserved_zero != 0");
    }
    if (M == 0U || N == 0U || term_count == 0U) {
        throw UnitProofError("ERR_BOUNDS", "invalid REC_AFFINE_EQUAL dims or term_count");
    }
    const UnitFr const_term = pr.read_fr();
    const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
    if (static_cast<std::uint64_t>(Mp) * Np > kUnitMaxPhysElems) {
        throw UnitProofError("ERR_BOUNDS", "REC_AFFINE_EQUAL physical size exceeds limit");
    }
    const std::uint32_t d_c = unit_log2_pow2(Np);
    const std::uint32_t d_r = unit_log2_pow2(Mp);

    if (pr.remaining() < static_cast<std::size_t>(term_count) * 80U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated REC_AFFINE_EQUAL terms");
    }
    std::vector<UnitAffineTermSpec> terms(term_count);
    for (std::uint16_t i = 0; i < term_count; ++i) {
        terms[i].coeff = pr.read_fr();
        terms[i].view = UnitTensorView::deserialize(pr);
    }

    if (exp_rows && M != *exp_rows) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD", "affine logical_rows mismatch");
    }
    if (exp_cols && N != *exp_cols) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD", "affine logical_cols mismatch");
    }
    if (exp_const && const_term != *exp_const) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD", "affine const_term mismatch");
    }
    if (exp_terms) {
        if (terms.size() != exp_terms->size()) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD", "affine term_count mismatch");
        }
        for (std::size_t i = 0; i < terms.size(); ++i) {
            if (terms[i].coeff != (*exp_terms)[i].coeff ||
                terms[i].view != (*exp_terms)[i].view) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "affine term[" + std::to_string(i) + "] mismatch");
            }
        }
    }

    UnitByteWriter meta_w;
    meta_w.write_u32(M);
    meta_w.write_u32(N);
    meta_w.write_u16(term_count);
    meta_w.write_fr(const_term);
    fs_.absorb(prefix + "aff.meta", meta_w.buf.data(), meta_w.buf.size());

    std::vector<std::array<std::uint8_t, 48>> v48s(term_count);
    for (std::uint16_t i = 0; i < term_count; ++i) {
        v48s[i] = terms[i].view.encode48();
        UnitByteWriter tw;
        tw.write_fr(terms[i].coeff);
        tw.write_bytes(v48s[i].data(), v48s[i].size());
        fs_.absorb(prefix + "aff.term." + std::to_string(i), tw.buf.data(), tw.buf.size());
    }

    const std::vector<UnitFr> u = fs_.challenge(prefix + "aff.u", d_c + d_r);
    const std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());

    UnitFr acc = fr_zero();
    for (std::uint16_t i = 0; i < term_count; ++i) {
        UnitFr v_i{};
        if (terms[i].view.is_public_sentinel()) {
            v_i = unit_eval_public_sentinel_ctx(
                tables_, eval_ctx_, terms[i].view.tensor_id, M, N, u_c, u_r);
        } else {
            const UnitTensorDecl& decl = require_decl(terms[i].view.tensor_id);
            const UnitResolvedViewOpening res = unit_resolve_view_opening_ctx(
                terms[i].view, decl.meta, M, N, u_c, u_r, eval_ctx_);
            const UnitIpaProof open = read_ipa_proof(pr, res.p_col.size());
            verify_ipa_registered(prefix + "aff.t." + std::to_string(i),
                                  v48s[i], terms[i].view.tensor_id,
                                  res.p_col, res.p_row, open);
            v_i = fr_add(fr_mul(res.scale, open.claim), res.addend);
        }
        acc = fr_add(acc, fr_mul(terms[i].coeff, v_i));
    }

    const UnitFr chi_D = fr_mul(unit_eval_prefix_indicator(M, u_r),
                                unit_eval_prefix_indicator(N, u_c));
    acc = fr_add(acc, fr_mul(const_term, chi_D));
    if (!fr_is_zero(acc)) {
        throw UnitProofError("ERR_AFFINE_MISMATCH",
                             "REC_AFFINE_EQUAL evaluation identity failed");
    }
}

void UnitRecordVerifierSession::verify_transpose(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    const std::uint32_t rows = pr.read_u32();
    const std::uint32_t cols = pr.read_u32();
    const UnitTensorView a = UnitTensorView::deserialize(pr);
    const UnitTensorView b = UnitTensorView::deserialize(pr);
    if (rows < 2U || cols < 2U || a.is_public_sentinel() || b.is_public_sentinel()) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "invalid REC_TRANSPOSE dims or operand");
    }
    if (srec != nullptr) {
        if (rows != srec->rows || cols != srec->cols ||
            a != srec->perm_in || b != srec->perm_paired) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD", "REC_TRANSPOSE schedule mismatch");
        }
    }
    const std::uint32_t Mp = unit_next_pow2_u32(rows);
    const std::uint32_t Np = unit_next_pow2_u32(cols);
    if (static_cast<std::uint64_t>(Mp) * Np > kUnitMaxPhysElems) {
        throw UnitProofError("ERR_BOUNDS", "REC_TRANSPOSE size exceeds limit");
    }
    const std::uint32_t d_r = unit_log2_pow2(Mp);
    const std::uint32_t d_c = unit_log2_pow2(Np);

    const auto va48 = a.encode48();
    const auto vb48 = b.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(rows);
    meta_w.write_u32(cols);
    meta_w.write_bytes(va48.data(), va48.size());
    meta_w.write_bytes(vb48.data(), vb48.size());
    fs_.absorb("tr.meta", meta_w.buf.data(), meta_w.buf.size());

    const std::vector<UnitFr> u_c = fs_.challenge("tr.uc", d_c);
    const std::vector<UnitFr> u_r = fs_.challenge("tr.ur", d_r);

    const UnitTensorDecl& decl_a = require_decl(a.tensor_id);
    const UnitTensorDecl& decl_b = require_decl(b.tensor_id);
    const UnitResolvedViewOpening res_a =
        unit_resolve_view_opening_ctx(a, decl_a.meta, rows, cols, u_c, u_r, eval_ctx_);
    const UnitResolvedViewOpening res_b =
        unit_resolve_view_opening_ctx(b, decl_b.meta, cols, rows, u_r, u_c, eval_ctx_);

    const UnitIpaProof open_a = read_ipa_proof(pr, res_a.p_col.size());
    const UnitIpaProof open_b = read_ipa_proof(pr, res_b.p_col.size());
    verify_ipa_registered("tr.a", va48, a.tensor_id, res_a.p_col, res_a.p_row, open_a);
    verify_ipa_registered("tr.b", vb48, b.tensor_id, res_b.p_col, res_b.p_row, open_b);

    const UnitFr v_a = fr_add(fr_mul(res_a.scale, open_a.claim), res_a.addend);
    const UnitFr v_b = fr_add(fr_mul(res_b.scale, open_b.claim), res_b.addend);
    if (v_a != v_b) {
        throw UnitProofError("ERR_PERM_MISMATCH", "REC_TRANSPOSE evaluations disagree");
    }
}

void UnitRecordVerifierSession::verify_rope_pair_perm(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    const std::uint32_t num_th = pr.read_u32();
    const std::uint32_t half_hd = pr.read_u32();
    const UnitTensorView in_v = UnitTensorView::deserialize(pr);
    const UnitTensorView pair_v = UnitTensorView::deserialize(pr);
    if (!unit_is_pow2(num_th) || !unit_is_pow2(half_hd) ||
        in_v.is_public_sentinel() || pair_v.is_public_sentinel() ||
        in_v.view_mode != kViewDirect || in_v.is_transposed() ||
        pair_v.view_mode != kViewDirect || pair_v.is_transposed()) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "invalid REC_ROPE_PAIR_PERM dims or views");
    }
    if (srec != nullptr) {
        if (num_th != srec->num_tokens_heads ||
            half_hd != srec->half_hd ||
            in_v != srec->perm_in || pair_v != srec->perm_paired) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "REC_ROPE_PAIR_PERM schedule mismatch");
        }
    }
    const std::uint32_t d_l = unit_log2_pow2(half_hd);
    const std::uint32_t d_t = unit_log2_pow2(num_th);
    const std::uint32_t total_bits = d_l + 1U + d_t;
    if (total_bits > kUnitMaxTotalBits) {
        throw UnitProofError("ERR_BOUNDS", "REC_ROPE_PAIR_PERM dimension exceeds limit");
    }
    const UnitTensorDecl& decl_in = require_decl(in_v.tensor_id);
    const UnitTensorDecl& decl_pair = require_decl(pair_v.tensor_id);
    const std::uint64_t expected_elems = static_cast<std::uint64_t>(1ULL) << total_bits;
    auto check_meta_elems = [&](const UnitTensorMeta& m) {
        const std::uint64_t phys_e =
            static_cast<std::uint64_t>(m.phys_rows) * m.phys_cols;
        const std::uint64_t log_e =
            static_cast<std::uint64_t>(m.logical_rows) * m.logical_cols;
        if (phys_e != expected_elems || log_e != expected_elems) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "REC_ROPE_PAIR_PERM tensor size mismatch");
        }
    };
    check_meta_elems(decl_in.meta);
    check_meta_elems(decl_pair.meta);

    const auto vin48 = in_v.encode48();
    const auto vpr48 = pair_v.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(num_th);
    meta_w.write_u32(half_hd);
    meta_w.write_bytes(vin48.data(), vin48.size());
    meta_w.write_bytes(vpr48.data(), vpr48.size());
    fs_.absorb("rope.meta", meta_w.buf.data(), meta_w.buf.size());

    const std::vector<UnitFr> u_lane = fs_.challenge("rope.ulane", d_l);
    const UnitFr u_half = fs_.challenge_one("rope.uhalf");
    const std::vector<UnitFr> u_th = fs_.challenge("rope.uth", d_t);

    std::vector<UnitFr> p_in;
    std::vector<UnitFr> p_pair;
    p_in.reserve(total_bits);
    p_pair.reserve(total_bits);
    p_in.insert(p_in.end(), u_lane.begin(), u_lane.end());
    p_in.push_back(fr_sub(fr_one(), u_half));
    p_in.insert(p_in.end(), u_th.begin(), u_th.end());
    p_pair.insert(p_pair.end(), u_lane.begin(), u_lane.end());
    p_pair.push_back(u_half);
    p_pair.insert(p_pair.end(), u_th.begin(), u_th.end());

    const std::uint32_t dc_in = unit_log2_pow2(decl_in.meta.phys_cols);
    const std::uint32_t dc_pr = unit_log2_pow2(decl_pair.meta.phys_cols);
    const std::vector<UnitFr> p_col_in(
        p_in.begin(), p_in.begin() + static_cast<std::ptrdiff_t>(dc_in));
    const std::vector<UnitFr> p_row_in(
        p_in.begin() + static_cast<std::ptrdiff_t>(dc_in), p_in.end());
    const std::vector<UnitFr> p_col_pr(
        p_pair.begin(), p_pair.begin() + static_cast<std::ptrdiff_t>(dc_pr));
    const std::vector<UnitFr> p_row_pr(
        p_pair.begin() + static_cast<std::ptrdiff_t>(dc_pr), p_pair.end());

    const UnitIpaProof open_in = read_ipa_proof(pr, dc_in);
    const UnitIpaProof open_pr = read_ipa_proof(pr, dc_pr);
    verify_ipa_registered("rope.in", vin48, in_v.tensor_id, p_col_in, p_row_in, open_in);
    verify_ipa_registered("rope.pair", vpr48, pair_v.tensor_id, p_col_pr, p_row_pr, open_pr);

    if (open_in.claim != open_pr.claim) {
        throw UnitProofError("ERR_PERM_MISMATCH",
                             "REC_ROPE_PAIR_PERM evaluations disagree");
    }
}

void UnitRecordVerifierSession::verify_hadamard(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    const std::uint32_t M = pr.read_u32();
    const std::uint32_t N = pr.read_u32();
    const UnitTensorView out_v = UnitTensorView::deserialize(pr);
    const UnitTensorView left_v = UnitTensorView::deserialize(pr);
    const UnitTensorView right_v = UnitTensorView::deserialize(pr);
    if (M == 0U || N == 0U) {
        throw UnitProofError("ERR_BOUNDS", "invalid REC_HADAMARD dims");
    }
    if (srec != nullptr) {
        if (M != srec->rows || N != srec->cols ||
            out_v != srec->had_out || left_v != srec->had_left ||
            right_v != srec->had_right) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD", "REC_HADAMARD schedule mismatch");
        }
    }
    const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
    if (static_cast<std::uint64_t>(Mp) * Np > kUnitMaxPhysElems) {
        throw UnitProofError("ERR_BOUNDS", "REC_HADAMARD physical size exceeds limit");
    }
    const std::uint32_t d_c = unit_log2_pow2(Np);
    const std::uint32_t d_r = unit_log2_pow2(Mp);
    const std::uint32_t d = d_c + d_r;

    if (pr.remaining() < static_cast<std::size_t>(d) * 96U + 32U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated REC_HADAMARD rounds");
    }
    std::vector<std::array<UnitFr, 3>> rounds(d);
    for (std::uint32_t i = 0; i < d; ++i) {
        for (int j = 0; j < 3; ++j) rounds[i][j] = pr.read_fr();
    }
    const UnitFr final_claim = pr.read_fr();

    const auto vo48 = out_v.encode48();
    const auto vl48 = left_v.encode48();
    const auto vr48 = right_v.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(M);
    meta_w.write_u32(N);
    meta_w.write_bytes(vo48.data(), vo48.size());
    meta_w.write_bytes(vl48.data(), vl48.size());
    meta_w.write_bytes(vr48.data(), vr48.size());
    fs_.absorb("had.meta", meta_w.buf.data(), meta_w.buf.size());

    const std::vector<UnitFr> u = fs_.challenge("had.u", d);
    const std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());

    UnitResolvedViewOpening res_out{};
    UnitIpaProof open_out{};
    UnitFr init_claim{};
    if (out_v.is_public_sentinel()) {
        init_claim = unit_eval_public_sentinel_ctx(
            tables_, eval_ctx_, out_v.tensor_id, M, N, u_c, u_r);
    } else {
        const UnitTensorDecl& decl_o = require_decl(out_v.tensor_id);
        res_out = unit_resolve_view_opening_ctx(out_v, decl_o.meta, M, N, u_c, u_r, eval_ctx_);
        open_out = read_ipa_proof(pr, res_out.p_col.size());
        init_claim = fr_add(fr_mul(res_out.scale, open_out.claim), res_out.addend);
    }
    fs_.absorb_fr("had.init-claim", init_claim);

    UnitFr cur = init_claim;
    std::vector<UnitFr> v(d);
    const UnitFr one = fr_one();
    for (std::uint32_t i = 0; i < d; ++i) {
        const std::uint32_t idx = d - 1U - i;
        const UnitFr q0 = rounds[i][0];
        const UnitFr q1 = fr_add(fr_add(rounds[i][0], rounds[i][1]), rounds[i][2]);
        const UnitFr p0 = fr_mul(fr_sub(one, u[idx]), q0);
        const UnitFr p1 = fr_mul(u[idx], q1);
        if (cur != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "REC_HADAMARD round " + std::to_string(i) + " check failed");
        }
        const std::vector<UnitFr> rv(rounds[i].begin(), rounds[i].end());
        fs_.absorb_fr_vec("had.round." + std::to_string(i), rv);
        v[idx] = fs_.challenge_one("had.v." + std::to_string(i));
        cur = eval_poly_deg2(rounds[i].data(), v[idx]);
    }
    fs_.absorb_fr("had.final-claim", final_claim);
    if (cur != final_claim) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "REC_HADAMARD cur != final_claim");
    }

    const std::vector<UnitFr> v_c(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> v_r(v.begin() + static_cast<std::ptrdiff_t>(d_c), v.end());

    if (!out_v.is_public_sentinel()) {
        verify_ipa_registered("had.open.out", vo48, out_v.tensor_id,
                              res_out.p_col, res_out.p_row, open_out);
    }

    UnitFr v_left{};
    if (left_v.is_public_sentinel()) {
        v_left = unit_eval_public_sentinel_ctx(
            tables_, eval_ctx_, left_v.tensor_id, M, N, v_c, v_r);
    } else {
        const UnitTensorDecl& decl_l = require_decl(left_v.tensor_id);
        const UnitResolvedViewOpening res_l =
            unit_resolve_view_opening_ctx(left_v, decl_l.meta, M, N, v_c, v_r, eval_ctx_);
        const UnitIpaProof open_l = read_ipa_proof(pr, res_l.p_col.size());
        verify_ipa_registered("had.open.left", vl48, left_v.tensor_id,
                              res_l.p_col, res_l.p_row, open_l);
        v_left = fr_add(fr_mul(res_l.scale, open_l.claim), res_l.addend);
    }

    UnitFr v_right{};
    if (right_v.is_public_sentinel()) {
        v_right = unit_eval_public_sentinel_ctx(
            tables_, eval_ctx_, right_v.tensor_id, M, N, v_c, v_r);
    } else {
        const UnitTensorDecl& decl_r = require_decl(right_v.tensor_id);
        const UnitResolvedViewOpening res_r =
            unit_resolve_view_opening_ctx(right_v, decl_r.meta, M, N, v_c, v_r, eval_ctx_);
        const UnitIpaProof open_r = read_ipa_proof(pr, res_r.p_col.size());
        verify_ipa_registered("had.open.right", vr48, right_v.tensor_id,
                              res_r.p_col, res_r.p_row, open_r);
        v_right = fr_add(fr_mul(res_r.scale, open_r.claim), res_r.addend);
    }

    if (final_claim != fr_mul(v_left, v_right)) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "REC_HADAMARD final_claim != v_left * v_right");
    }
}

void UnitRecordVerifierSession::verify_mask_zero(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    const std::uint32_t M = pr.read_u32();
    const std::uint32_t N = pr.read_u32();
    const UnitTensorView target = UnitTensorView::deserialize(pr);
    if (M == 0U || N == 0U || target.is_public_sentinel()) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "invalid REC_MASK_ZERO dims or target");
    }
    if (srec != nullptr) {
        if (M != srec->rows || N != srec->cols || target != srec->had_out) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD", "REC_MASK_ZERO schedule mismatch");
        }
    }
    const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
    if (static_cast<std::uint64_t>(Mp) * Np > kUnitMaxPhysElems) {
        throw UnitProofError("ERR_BOUNDS", "REC_MASK_ZERO physical size exceeds limit");
    }
    const std::uint32_t d_c = unit_log2_pow2(Np);
    const std::uint32_t d_r = unit_log2_pow2(Mp);
    const std::uint32_t d = d_c + d_r;

    if (pr.remaining() < static_cast<std::size_t>(d) * 96U + 32U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated REC_MASK_ZERO rounds");
    }
    std::vector<std::array<UnitFr, 3>> rounds(d);
    for (std::uint32_t i = 0; i < d; ++i) {
        for (int j = 0; j < 3; ++j) rounds[i][j] = pr.read_fr();
    }
    const UnitFr final_claim = pr.read_fr();

    const auto vt48 = target.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(M);
    meta_w.write_u32(N);
    meta_w.write_bytes(vt48.data(), vt48.size());
    fs_.absorb("mz.meta", meta_w.buf.data(), meta_w.buf.size());

    const std::vector<UnitFr> u = fs_.challenge("mz.u", d);
    const std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());

    const UnitTensorDecl& decl = require_decl(target.tensor_id);
    const UnitResolvedViewOpening res_out =
        unit_resolve_view_opening_ctx(target, decl.meta, M, N, u_c, u_r, eval_ctx_);
    const UnitIpaProof open_out = read_ipa_proof(pr, res_out.p_col.size());
    const UnitFr init_claim = fr_add(fr_mul(res_out.scale, open_out.claim), res_out.addend);
    fs_.absorb_fr("mz.init-claim", init_claim);

    UnitFr cur = init_claim;
    std::vector<UnitFr> v(d);
    const UnitFr one = fr_one();
    for (std::uint32_t i = 0; i < d; ++i) {
        const std::uint32_t idx = d - 1U - i;
        const UnitFr q0 = rounds[i][0];
        const UnitFr q1 = fr_add(fr_add(rounds[i][0], rounds[i][1]), rounds[i][2]);
        const UnitFr p0 = fr_mul(fr_sub(one, u[idx]), q0);
        const UnitFr p1 = fr_mul(u[idx], q1);
        if (cur != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "REC_MASK_ZERO round " + std::to_string(i) + " check failed");
        }
        const std::vector<UnitFr> rv(rounds[i].begin(), rounds[i].end());
        fs_.absorb_fr_vec("mz.round." + std::to_string(i), rv);
        v[idx] = fs_.challenge_one("mz.v." + std::to_string(i));
        cur = eval_poly_deg2(rounds[i].data(), v[idx]);
    }
    fs_.absorb_fr("mz.final-claim", final_claim);
    if (cur != final_claim) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL", "REC_MASK_ZERO cur != final_claim");
    }

    const std::vector<UnitFr> v_c(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> v_r(v.begin() + static_cast<std::ptrdiff_t>(d_c), v.end());
    const UnitResolvedViewOpening res_in =
        unit_resolve_view_opening_ctx(target, decl.meta, M, N, v_c, v_r, eval_ctx_);
    const UnitIpaProof open_in = read_ipa_proof(pr, res_in.p_col.size());

    verify_ipa_registered("mz.open.out", vt48, target.tensor_id,
                          res_out.p_col, res_out.p_row, open_out);
    verify_ipa_registered("mz.open.in", vt48, target.tensor_id,
                          res_in.p_col, res_in.p_row, open_in);

    const UnitFr v_in = fr_add(fr_mul(res_in.scale, open_in.claim), res_in.addend);
    const UnitFr v_mask = fr_mul(unit_eval_prefix_indicator(N, v_c),
                                 unit_eval_prefix_indicator(M, v_r));
    if (final_claim != fr_mul(v_in, v_mask)) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "REC_MASK_ZERO final_claim != v_in * v_mask");
    }
}

void UnitRecordVerifierSession::verify_matmul(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    const std::uint32_t m = pr.read_u32();
    const std::uint32_t k = pr.read_u32();
    const std::uint32_t n = pr.read_u32();
    const UnitTensorView a_v = UnitTensorView::deserialize(pr);
    const UnitTensorView b_v = UnitTensorView::deserialize(pr);
    const UnitTensorView c_v = UnitTensorView::deserialize(pr);
    if (m == 0U || k == 0U || n == 0U || a_v.is_public_sentinel()) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "invalid REC_MATMUL dims or operand a");
    }
    if (srec != nullptr) {
        if (m != srec->mm_m || k != srec->mm_k || n != srec->mm_n ||
            a_v != srec->mm_a || b_v != srec->mm_b || c_v != srec->mm_c) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD", "REC_MATMUL schedule mismatch");
        }
    }
    const std::uint32_t mp = (m == 1U) ? 1U : unit_next_pow2_u32(m);
    const std::uint32_t kp = std::max<std::uint32_t>(2U, unit_next_pow2_u32(k));
    const std::uint32_t np = (n == 1U) ? 1U : std::max<std::uint32_t>(2U, unit_next_pow2_u32(n));
    const std::uint32_t d_m = unit_log2_pow2(mp);
    const std::uint32_t d_k = unit_log2_pow2(kp);
    const std::uint32_t d_n = (n == 1U) ? 0U : unit_log2_pow2(np);

    if (pr.remaining() < static_cast<std::size_t>(d_k) * 96U + 32U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated REC_MATMUL rounds");
    }
    std::vector<std::array<UnitFr, 3>> rounds(d_k);
    for (std::uint32_t i = 0; i < d_k; ++i) {
        for (int j = 0; j < 3; ++j) rounds[i][j] = pr.read_fr();
    }
    const UnitFr final_claim = pr.read_fr();

    const auto va48 = a_v.encode48();
    const auto vb48 = b_v.encode48();
    const auto vc48 = c_v.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(m);
    meta_w.write_u32(k);
    meta_w.write_u32(n);
    meta_w.write_bytes(va48.data(), va48.size());
    meta_w.write_bytes(vb48.data(), vb48.size());
    meta_w.write_bytes(vc48.data(), vc48.size());
    fs_.absorb("mm.meta", meta_w.buf.data(), meta_w.buf.size());

    const std::vector<UnitFr> u_batch = fs_.challenge("mm.ubatch", d_m);
    const std::vector<UnitFr> u_out =
        (d_n > 0U) ? fs_.challenge("mm.uout", d_n) : std::vector<UnitFr>{};

    // Resolve output c (for n == 1, canonical 1D row vector (1, m) at (u_batch, empty)).
    const std::uint32_t c_req_r = (n == 1U) ? 1U : m;
    const std::uint32_t c_req_c = (n == 1U) ? m : n;
    const std::vector<UnitFr>& c_ucol = (n == 1U) ? u_batch : u_out;
    const std::vector<UnitFr> empty_u;
    const std::vector<UnitFr>& c_urow = (n == 1U) ? empty_u : u_batch;

    UnitResolvedViewOpening res_c{};
    UnitIpaProof open_c{};
    UnitFr init_claim{};
    if (c_v.is_public_sentinel()) {
        init_claim = unit_eval_public_sentinel_ctx(
            tables_, eval_ctx_, c_v.tensor_id, c_req_r, c_req_c, c_ucol, c_urow);
    } else {
        const UnitTensorDecl& decl_c = require_decl(c_v.tensor_id);
        res_c = unit_resolve_view_opening_ctx(
            c_v, decl_c.meta, c_req_r, c_req_c, c_ucol, c_urow, eval_ctx_);
        open_c = read_ipa_proof(pr, res_c.p_col.size());
        init_claim = fr_add(fr_mul(res_c.scale, open_c.claim), res_c.addend);
    }
    fs_.absorb_fr("mm.init-claim", init_claim);

    UnitFr cur = init_claim;
    std::vector<UnitFr> u_k(d_k);
    for (std::uint32_t i = 0; i < d_k; ++i) {
        const std::uint32_t idx = d_k - 1U - i;
        const UnitFr p0 = rounds[i][0];
        const UnitFr p1 = fr_add(fr_add(rounds[i][0], rounds[i][1]), rounds[i][2]);
        if (cur != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "REC_MATMUL round " + std::to_string(i) + " check failed");
        }
        const std::vector<UnitFr> rv(rounds[i].begin(), rounds[i].end());
        fs_.absorb_fr_vec("mm.round." + std::to_string(i), rv);
        u_k[idx] = fs_.challenge_one("mm.uk." + std::to_string(i));
        cur = eval_poly_deg2(rounds[i].data(), u_k[idx]);
    }
    fs_.absorb_fr("mm.final-claim", final_claim);
    if (cur != final_claim) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL", "REC_MATMUL cur != final_claim");
    }

    if (!c_v.is_public_sentinel()) {
        verify_ipa_registered("mm.open.c", vc48, c_v.tensor_id,
                              res_c.p_col, res_c.p_row, open_c);
    }

    const UnitTensorDecl& decl_a = require_decl(a_v.tensor_id);
    const UnitResolvedViewOpening res_a =
        unit_resolve_view_opening_ctx(a_v, decl_a.meta, m, k, u_k, u_batch, eval_ctx_);
    const UnitIpaProof open_a = read_ipa_proof(pr, res_a.p_col.size());
    verify_ipa_registered("mm.open.a", va48, a_v.tensor_id,
                          res_a.p_col, res_a.p_row, open_a);
    const UnitFr v_a = fr_add(fr_mul(res_a.scale, open_a.claim), res_a.addend);

    UnitFr v_b{};
    if (b_v.is_public_sentinel()) {
        if (n == 1U) {
            v_b = unit_eval_public_sentinel_ctx(
                tables_, eval_ctx_, b_v.tensor_id, k, 1U, empty_u, u_k);
        } else {
            v_b = unit_eval_public_sentinel_ctx(
                tables_, eval_ctx_, b_v.tensor_id, k, n, u_out, u_k);
        }
    } else {
        const UnitTensorDecl& decl_b = require_decl(b_v.tensor_id);
        const UnitResolvedViewOpening res_b =
            (n == 1U)
                ? unit_resolve_view_opening_ctx(b_v, decl_b.meta, 1U, k, u_k, empty_u, eval_ctx_)
                : unit_resolve_view_opening_ctx(b_v, decl_b.meta, k, n, u_out, u_k, eval_ctx_);
        const UnitIpaProof open_b = read_ipa_proof(pr, res_b.p_col.size());
        verify_ipa_registered("mm.open.b", vb48, b_v.tensor_id,
                              res_b.p_col, res_b.p_row, open_b);
        v_b = fr_add(fr_mul(res_b.scale, open_b.claim), res_b.addend);
    }

    if (final_claim != fr_mul(v_a, v_b)) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "REC_MATMUL final_claim != v_a * v_b");
    }
}

void UnitRecordVerifierSession::verify_lookup_range_body(
    UnitByteReader& pr,
    const std::string& prefix,
    const std::uint32_t* exp_query_D,
    const std::uint32_t* exp_table_N,
    const std::int32_t* exp_table_low,
    const UnitTensorView* exp_query,
    const UnitTensorView* exp_mult) {
    if (zk_masked_mode_) {
        verify_lookup_range_body_v13(pr, prefix, exp_query_D, exp_table_N,
                                     exp_table_low, exp_query, exp_mult);
        return;
    }
    const std::uint32_t query_D = pr.read_u32();
    const std::uint32_t table_N = pr.read_u32();
    const std::int32_t table_low = pr.read_i32();
    const UnitTensorView q_v = UnitTensorView::deserialize(pr);
    const UnitTensorView m_v = UnitTensorView::deserialize(pr);

    if (!unit_is_pow2(query_D) || !unit_is_pow2(table_N) ||
        table_N < 2U || query_D < table_N || query_D > kUnitMaxPhysElems ||
        q_v.is_public_sentinel() || m_v.is_public_sentinel()) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "invalid REC_LOOKUP_RANGE domain or operands");
    }
    if (exp_query_D && query_D != *exp_query_D) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD", "lookup_range query_D mismatch");
    }
    if (exp_table_N && table_N != *exp_table_N) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD", "lookup_range table_N mismatch");
    }
    if (exp_table_low && table_low != *exp_table_low) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD", "lookup_range table_low mismatch");
    }
    if (exp_query && q_v != *exp_query) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "lookup_range query view mismatch");
    }
    if (exp_mult && m_v != *exp_mult) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "lookup_range mult view mismatch");
    }

    const UnitTensorDecl& decl_q = require_decl(q_v.tensor_id);
    const UnitTensorDecl& decl_m = require_decl(m_v.tensor_id);
    check_lookup_query_view_rule(q_v, decl_q.meta, query_D, table_N,
                                 fr_zero(), "REC_LOOKUP_RANGE");
    if (q_v.view_mode == kViewConstPad) {
        const std::int64_t high_excl =
            static_cast<std::int64_t>(table_low) + static_cast<std::int64_t>(table_N);
        if (table_low > 0 || high_excl <= 0) {
            throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                                 "padded range table must include 0");
        }
    }
    check_lookup_mult_meta(m_v, decl_m.meta, table_N);

    const std::uint32_t K = unit_log2_pow2(query_D);
    const std::uint32_t n = unit_log2_pow2(table_N);
    const std::uint32_t inv_c = std::min<std::uint32_t>(query_D, kUnitMaxPhysCols);
    const std::uint32_t inv_r = query_D / inv_c;
    const std::uint32_t d_inv_c = unit_log2_pow2(inv_c);

    if (pr.remaining() < static_cast<std::size_t>(inv_r) * 96U +
                             static_cast<std::size_t>(K) * 128U + 192U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated lookup body");
    }

    const auto vq48 = q_v.encode48();
    const auto vm48 = m_v.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(query_D);
    meta_w.write_u32(table_N);
    meta_w.write_i32(table_low);
    meta_w.write_bytes(vq48.data(), vq48.size());
    meta_w.write_bytes(vm48.data(), vm48.size());
    fs_.absorb(prefix + "lu.meta", meta_w.buf.data(), meta_w.buf.size());

    const UnitFr beta = fs_.challenge_one(prefix + "lu.beta");

    // Fail-closed O(1) zero-denominator check immediately after deriving beta
    // and strictly BEFORE decoding/validating inline inv_rows per VLUNIT v1.0 Section 6.3:
    // table_low + i + beta == 0 iff (-beta - table_low) in [0, table_N).
    {
        const UnitFr offset = fr_sub(fr_neg(beta), unit_fr_from_i64(table_low));
        if ((offset.limbs[1] | offset.limbs[2] | offset.limbs[3] |
             offset.limbs[4] | offset.limbs[5] | offset.limbs[6] |
             offset.limbs[7]) == 0U &&
            offset.limbs[0] < table_N) {
            throw UnitProofError("ERR_LOOKUP_ZERO_DENOM",
                                 "REC_LOOKUP_RANGE denominator T_i + beta == 0");
        }
    }

    std::vector<UnitG1Affine> inv_rows = pr.read_g1_batch(inv_r);
    std::vector<std::array<UnitFr, 4>> rounds(K);
    for (std::uint32_t i = 0; i < K; ++i) {
        for (int j = 0; j < 4; ++j) rounds[i][j] = pr.read_fr();
    }
    const UnitFr final_claim = pr.read_fr();
    std::vector<UnitFr> terminal(5U);
    for (std::size_t i = 0; i < 5U; ++i) terminal[i] = pr.read_fr();

    // Absorb inline inverse commitments BEFORE alpha and u.
    for (std::uint32_t r = 0; r < inv_r; ++r) {
        fs_.absorb_g1_aff96(prefix + "lu.inv." + std::to_string(r), inv_rows[r]);
    }
    const std::uint32_t inline_id = static_cast<std::uint32_t>(inline_rows_.size());
    inline_rows_.push_back(std::move(inv_rows));

    const UnitFr alpha = fs_.challenge_one(prefix + "lu.alpha");
    const std::vector<UnitFr> u = fs_.challenge(prefix + "lu.u", K);
    const UnitFr alpha_sq_init = fr_sqr(alpha);
    const UnitFr init_claim = fr_add(alpha, alpha_sq_init);
    fs_.absorb_fr(prefix + "lu.init-claim", init_claim);

    UnitFr cur = init_claim;
    const std::uint32_t d1 = K - n;
    const std::uint32_t d2 = n;
    std::vector<UnitFr> v1(d1), v2(d2);
    for (std::uint32_t i = 0; i < K; ++i) {
        const UnitFr p0 = rounds[i][0];
        const UnitFr p1 = fr_add(fr_add(rounds[i][0], rounds[i][1]),
                                 fr_add(rounds[i][2], rounds[i][3]));
        if (cur != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "REC_LOOKUP_RANGE round " + std::to_string(i) + " failed");
        }
        const std::vector<UnitFr> rv(rounds[i].begin(), rounds[i].end());
        fs_.absorb_fr_vec(prefix + "lu.round." + std::to_string(i), rv);
        const UnitFr ch = fs_.challenge_one(prefix + "lu.v." + std::to_string(i));
        if (i < d1) {
            v1[d1 - 1U - i] = ch;
        } else {
            v2[d2 - 1U - (i - d1)] = ch;
        }
        cur = eval_poly_deg3(rounds[i].data(), ch);
    }

    fs_.absorb_fr_vec(prefix + "lu.terminal", terminal);
    fs_.absorb_fr(prefix + "lu.final-claim", final_claim);
    if (cur != final_claim) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "REC_LOOKUP_RANGE cur != final_claim");
    }

    std::vector<UnitFr> v_full;
    v_full.reserve(K);
    v_full.insert(v_full.end(), v2.begin(), v2.end());
    v_full.insert(v_full.end(), v1.begin(), v1.end());

    const UnitFr alpha_final = fr_mul(alpha, unit_eval_eq(u, v_full));
    const std::vector<UnitFr> u_low(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(n));
    const UnitFr alpha_sq_final = fr_mul(alpha_sq_init, unit_eval_eq(u_low, v2));
    const UnitFr inv_ratio = fr_mul(fr_from_u64(table_N), fr_inv(fr_from_u64(query_D)));

    const UnitFr& A = terminal[0];
    const UnitFr& S = terminal[1];
    const UnitFr& B = terminal[2];
    const UnitFr& T = terminal[3];
    const UnitFr& m = terminal[4];

    const UnitFr term1 = fr_mul(fr_mul(alpha_final, A), fr_add(S, beta));
    const UnitFr term2 =
        fr_mul(fr_mul(fr_mul(inv_ratio, alpha_sq_final), B), fr_add(T, beta));
    const UnitFr term3 = fr_sub(A, fr_mul(fr_mul(inv_ratio, m), B));
    if (final_claim != fr_add(fr_add(term1, term2), term3)) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "REC_LOOKUP_RANGE terminal equation mismatch");
    }

    // Checks T_i + beta != 0 for ALL i in [0, table_N) (ERR_LOOKUP_ZERO_DENOM)
    // and evaluates exact MLEs T(v2), B(v2).
    const UnitLookupTableEval teval =
        unit_eval_range_table(table_low, table_N, beta, v2);
    if (teval.T_eval != T || teval.B_eval != B) {
        throw UnitProofError("ERR_LOOKUP_TABLE_EVAL",
                             "REC_LOOKUP_RANGE public table evaluation mismatch");
    }

    // Open query, inline inv, and mult in exact Section 7.3 order.
    const UnitResolvedViewOpening res_q =
        unit_resolve_flat_view_opening_ctx(q_v, decl_q.meta, v_full, eval_ctx_);
    const std::vector<UnitFr> p_inv_col(
        v_full.begin(), v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c));
    const std::vector<UnitFr> p_inv_row(
        v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c), v_full.end());
    const UnitResolvedViewOpening res_m =
        unit_resolve_flat_view_opening_ctx(m_v, decl_m.meta, v2, eval_ctx_);

    const UnitIpaProof open_q = read_ipa_proof(pr, res_q.p_col.size());
    const UnitIpaProof open_inv = read_ipa_proof(pr, p_inv_col.size());
    const UnitIpaProof open_m = read_ipa_proof(pr, res_m.p_col.size());

    verify_ipa_registered(prefix + "lu.open.q", vq48, q_v.tensor_id,
                          res_q.p_col, res_q.p_row, open_q);
    verify_ipa_inline(prefix + "lu.open.inv", inline_id, p_inv_col, p_inv_row, open_inv);
    verify_ipa_registered(prefix + "lu.open.m", vm48, m_v.tensor_id,
                          res_m.p_col, res_m.p_row, open_m);

    const UnitFr v_q = fr_add(fr_mul(res_q.scale, open_q.claim), res_q.addend);
    const UnitFr v_m = fr_add(fr_mul(res_m.scale, open_m.claim), res_m.addend);
    if (v_q != S || open_inv.claim != A || v_m != m) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "REC_LOOKUP_RANGE opening claim mismatch");
    }
}

void UnitRecordVerifierSession::verify_lookup_mapping(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    const std::uint32_t query_D = pr.read_u32();
    const std::uint32_t table_N = pr.read_u32();
    const std::uint16_t table_id = pr.read_u16();
    const std::uint16_t reserved_zero = pr.read_u16();
    if (reserved_zero != 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "REC_LOOKUP_MAPPING reserved_zero != 0");
    }
    const UnitTensorView qin_v = UnitTensorView::deserialize(pr);
    const UnitTensorView qout_v = UnitTensorView::deserialize(pr);
    const UnitTensorView m_v = UnitTensorView::deserialize(pr);

    if (!tables_.is_valid_table_id(table_id, eval_ctx_.is_v11)) {
        throw UnitProofError("ERR_LOOKUP_TABLE_EVAL",
                             "unknown REC_LOOKUP_MAPPING table_id");
    }
    if (table_N != tables_.table_size(table_id) || !unit_is_pow2(query_D) ||
        query_D < table_N || query_D > kUnitMaxPhysElems ||
        qin_v.is_public_sentinel() || qout_v.is_public_sentinel() ||
        m_v.is_public_sentinel()) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "invalid REC_LOOKUP_MAPPING domain or operands");
    }
    if (srec != nullptr) {
        if (query_D != srec->lu_query_D || table_N != srec->lu_table_N ||
            table_id != srec->lu_table_id || qin_v != srec->lu_query_in ||
            qout_v != srec->lu_query_out || m_v != srec->lu_mult) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "REC_LOOKUP_MAPPING schedule mismatch");
        }
    }

    const UnitTensorDecl& decl_in = require_decl(qin_v.tensor_id);
    const UnitTensorDecl& decl_out = require_decl(qout_v.tensor_id);
    const UnitTensorDecl& decl_m = require_decl(m_v.tensor_id);
    if (decl_in.meta.logical_rows != decl_out.meta.logical_rows ||
        decl_in.meta.logical_cols != decl_out.meta.logical_cols ||
        decl_in.meta.phys_rows != decl_out.meta.phys_rows ||
        decl_in.meta.phys_cols != decl_out.meta.phys_cols) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "REC_LOOKUP_MAPPING query_in/query_out shape mismatch");
    }
    check_lookup_query_view_rule(
        qin_v, decl_in.meta, query_D, table_N,
        unit_fr_from_i64(tables_.table_low(table_id)), "REC_LOOKUP_MAPPING in");
    check_lookup_query_view_rule(
        qout_v, decl_out.meta, query_D, table_N,
        unit_fr_from_i64(tables_.table_output_at0(table_id)), "REC_LOOKUP_MAPPING out");
    check_lookup_mult_meta(m_v, decl_m.meta, table_N);

    const std::uint32_t K = unit_log2_pow2(query_D);
    const std::uint32_t n = unit_log2_pow2(table_N);
    const std::uint32_t inv_c = std::min<std::uint32_t>(query_D, kUnitMaxPhysCols);
    const std::uint32_t inv_r = query_D / inv_c;
    const std::uint32_t d_inv_c = unit_log2_pow2(inv_c);

    if (pr.remaining() < static_cast<std::size_t>(inv_r) * 96U +
                             static_cast<std::size_t>(K) * 128U + 192U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated lookup body");
    }

    const auto vin48 = qin_v.encode48();
    const auto vout48 = qout_v.encode48();
    const auto vm48 = m_v.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(query_D);
    meta_w.write_u32(table_N);
    meta_w.write_u16(table_id);
    meta_w.write_bytes(vin48.data(), vin48.size());
    meta_w.write_bytes(vout48.data(), vout48.size());
    meta_w.write_bytes(vm48.data(), vm48.size());
    fs_.absorb("lum.meta", meta_w.buf.data(), meta_w.buf.size());

    const UnitFr r_c = fs_.challenge_one("lum.rc");
    const UnitFr beta = fs_.challenge_one("lum.beta");

    // Fail-closed zero-denominator check immediately after deriving (r_c, beta)
    // and strictly BEFORE decoding/validating inline inv_rows per VLUNIT v1.0 Section 6.3.
    {
        const std::int32_t table_low = tables_.table_low(table_id);
        const std::vector<UnitFr>& M_tbl = tables_.table_output_fr(table_id);
        const UnitFr one = fr_one();
        UnitFr cur_in = unit_fr_from_i64(table_low);
        for (std::uint32_t i = 0; i < table_N; ++i) {
            const UnitFr t_com = fr_add(cur_in, fr_mul(r_c, M_tbl[i]));
            if (fr_is_zero(fr_add(t_com, beta))) {
                throw UnitProofError("ERR_LOOKUP_ZERO_DENOM",
                                     "REC_LOOKUP_MAPPING denominator T_com[i] + beta == 0");
            }
            cur_in = fr_add(cur_in, one);
        }
    }

    std::vector<UnitG1Affine> inv_rows = pr.read_g1_batch(inv_r);
    std::vector<std::array<UnitFr, 4>> rounds(K);
    for (std::uint32_t i = 0; i < K; ++i) {
        for (int j = 0; j < 4; ++j) rounds[i][j] = pr.read_fr();
    }
    const UnitFr final_claim = pr.read_fr();
    std::vector<UnitFr> terminal(5U);
    for (std::size_t i = 0; i < 5U; ++i) terminal[i] = pr.read_fr();

    for (std::uint32_t r = 0; r < inv_r; ++r) {
        fs_.absorb_g1_aff96("lum.inv." + std::to_string(r), inv_rows[r]);
    }
    const std::uint32_t inline_id = static_cast<std::uint32_t>(inline_rows_.size());
    inline_rows_.push_back(std::move(inv_rows));

    const UnitFr alpha = fs_.challenge_one("lum.alpha");
    const std::vector<UnitFr> u = fs_.challenge("lum.u", K);
    const UnitFr alpha_sq_init = fr_sqr(alpha);
    const UnitFr init_claim = fr_add(alpha, alpha_sq_init);
    fs_.absorb_fr("lum.init-claim", init_claim);

    UnitFr cur = init_claim;
    const std::uint32_t d1 = K - n;
    const std::uint32_t d2 = n;
    std::vector<UnitFr> v1(d1), v2(d2);
    for (std::uint32_t i = 0; i < K; ++i) {
        const UnitFr p0 = rounds[i][0];
        const UnitFr p1 = fr_add(fr_add(rounds[i][0], rounds[i][1]),
                                 fr_add(rounds[i][2], rounds[i][3]));
        if (cur != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "REC_LOOKUP_MAPPING round " + std::to_string(i) + " failed");
        }
        const std::vector<UnitFr> rv(rounds[i].begin(), rounds[i].end());
        fs_.absorb_fr_vec("lum.round." + std::to_string(i), rv);
        const UnitFr ch = fs_.challenge_one("lum.v." + std::to_string(i));
        if (i < d1) {
            v1[d1 - 1U - i] = ch;
        } else {
            v2[d2 - 1U - (i - d1)] = ch;
        }
        cur = eval_poly_deg3(rounds[i].data(), ch);
    }

    fs_.absorb_fr_vec("lum.terminal", terminal);
    fs_.absorb_fr("lum.final-claim", final_claim);
    if (cur != final_claim) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "REC_LOOKUP_MAPPING cur != final_claim");
    }

    std::vector<UnitFr> v_full;
    v_full.reserve(K);
    v_full.insert(v_full.end(), v2.begin(), v2.end());
    v_full.insert(v_full.end(), v1.begin(), v1.end());

    const UnitFr alpha_final = fr_mul(alpha, unit_eval_eq(u, v_full));
    const std::vector<UnitFr> u_low(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(n));
    const UnitFr alpha_sq_final = fr_mul(alpha_sq_init, unit_eval_eq(u_low, v2));
    const UnitFr inv_ratio = fr_mul(fr_from_u64(table_N), fr_inv(fr_from_u64(query_D)));

    const UnitFr& A = terminal[0];
    const UnitFr& S = terminal[1];
    const UnitFr& B = terminal[2];
    const UnitFr& T = terminal[3];
    const UnitFr& m = terminal[4];

    const UnitFr term1 = fr_mul(fr_mul(alpha_final, A), fr_add(S, beta));
    const UnitFr term2 =
        fr_mul(fr_mul(fr_mul(inv_ratio, alpha_sq_final), B), fr_add(T, beta));
    const UnitFr term3 = fr_sub(A, fr_mul(fr_mul(inv_ratio, m), B));
    if (final_claim != fr_add(fr_add(term1, term2), term3)) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "REC_LOOKUP_MAPPING terminal equation mismatch");
    }

    const UnitLookupTableEval teval =
        unit_eval_mapping_table(tables_, table_id, r_c, beta, v2);
    if (teval.T_eval != T || teval.B_eval != B) {
        throw UnitProofError("ERR_LOOKUP_TABLE_EVAL",
                             "REC_LOOKUP_MAPPING public table evaluation mismatch");
    }

    const UnitResolvedViewOpening res_in =
        unit_resolve_flat_view_opening_ctx(qin_v, decl_in.meta, v_full, eval_ctx_);
    const UnitResolvedViewOpening res_out =
        unit_resolve_flat_view_opening_ctx(qout_v, decl_out.meta, v_full, eval_ctx_);
    const std::vector<UnitFr> p_inv_col(
        v_full.begin(), v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c));
    const std::vector<UnitFr> p_inv_row(
        v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c), v_full.end());
    const UnitResolvedViewOpening res_m =
        unit_resolve_flat_view_opening_ctx(m_v, decl_m.meta, v2, eval_ctx_);

    const UnitIpaProof open_in = read_ipa_proof(pr, res_in.p_col.size());
    const UnitIpaProof open_out = read_ipa_proof(pr, res_out.p_col.size());
    const UnitIpaProof open_inv = read_ipa_proof(pr, p_inv_col.size());
    const UnitIpaProof open_m = read_ipa_proof(pr, res_m.p_col.size());

    verify_ipa_registered("lum.open.in", vin48, qin_v.tensor_id,
                          res_in.p_col, res_in.p_row, open_in);
    verify_ipa_registered("lum.open.out", vout48, qout_v.tensor_id,
                          res_out.p_col, res_out.p_row, open_out);
    verify_ipa_inline("lum.open.inv", inline_id, p_inv_col, p_inv_row, open_inv);
    verify_ipa_registered("lum.open.m", vm48, m_v.tensor_id,
                          res_m.p_col, res_m.p_row, open_m);

    const UnitFr v_in = fr_add(fr_mul(res_in.scale, open_in.claim), res_in.addend);
    const UnitFr v_out = fr_add(fr_mul(res_out.scale, open_out.claim), res_out.addend);
    const UnitFr v_m = fr_add(fr_mul(res_m.scale, open_m.claim), res_m.addend);
    const UnitFr s_com = fr_add(v_in, fr_mul(r_c, v_out));
    if (s_com != S || open_inv.claim != A || v_m != m) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "REC_LOOKUP_MAPPING opening claim mismatch");
    }
}

void UnitRecordVerifierSession::verify_rescale(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    const std::uint32_t M = pr.read_u32();
    const std::uint32_t N = pr.read_u32();
    const std::uint32_t scale_s = pr.read_u32();
    const std::uint16_t quotient_limbs = pr.read_u16();
    const std::uint16_t reserved_zero = pr.read_u16();
    if (reserved_zero != 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "REC_RESCALE reserved_zero != 0");
    }

    // VLUNIT v1.1 two-limb remainder rescale (scale_s == 1048576 = 2^20).
    if (scale_s == kUnitS2ProbScaleP) {
        if (!eval_ctx_.is_v11) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "two-limb REC_RESCALE (scale_s=1048576) requires VLUNIT v1.1");
        }
        const UnitTensorView in_v = UnitTensorView::deserialize(pr);
        const UnitTensorView q_v = UnitTensorView::deserialize(pr);
        const UnitTensorView rem_v = UnitTensorView::deserialize(pr);
        const UnitTensorView rlo_v = UnitTensorView::deserialize(pr);
        const UnitTensorView rhi_v = UnitTensorView::deserialize(pr);
        const UnitTensorView ql_v = UnitTensorView::deserialize(pr);
        if (M == 0U || N == 0U || quotient_limbs != 4U ||
            rem_v.is_public_sentinel() || rlo_v.is_public_sentinel() ||
            rhi_v.is_public_sentinel() || ql_v.is_public_sentinel() ||
            rem_v.view_mode != kViewDirect || rem_v.is_transposed() ||
            rlo_v.view_mode != kViewDirect || rlo_v.is_transposed() ||
            rhi_v.view_mode != kViewDirect || rhi_v.is_transposed() ||
            ql_v.view_mode != kViewDirect || ql_v.is_transposed()) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "invalid two-limb REC_RESCALE parameters or views");
        }
        if (srec != nullptr) {
            if (M != srec->rows || N != srec->cols || scale_s != srec->rs_scale_s ||
                quotient_limbs != srec->rs_quotient_limbs ||
                in_v != srec->rs_input || q_v != srec->rs_quotient ||
                rem_v != srec->rs_remainder || rlo_v != srec->rs_r_lo ||
                rhi_v != srec->rs_r_hi || ql_v != srec->rs_q_limbs) {
                throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                     "two-limb REC_RESCALE schedule mismatch");
            }
        }
        const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
        const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
        const UnitTensorDecl& decl_rem = require_decl(rem_v.tensor_id);
        const UnitTensorDecl& decl_rlo = require_decl(rlo_v.tensor_id);
        const UnitTensorDecl& decl_rhi = require_decl(rhi_v.tensor_id);
        const UnitTensorDecl& decl_ql = require_decl(ql_v.tensor_id);
        auto check_mn = [&](const UnitTensorDecl& d, const char* nm) {
            if (d.meta.layout_kind != static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) ||
                d.meta.logical_rows != M || d.meta.logical_cols != N ||
                d.meta.phys_rows != Mp || d.meta.phys_cols != Np) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     std::string("two-limb REC_RESCALE ") + nm + " shape mismatch");
            }
        };
        check_mn(decl_rem, "rem");
        check_mn(decl_rlo, "r_lo");
        check_mn(decl_rhi, "r_hi");
        if (decl_ql.meta.layout_kind != static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) ||
            decl_ql.meta.logical_rows != 4U * Mp || decl_ql.meta.logical_cols != Np ||
            decl_ql.meta.phys_rows != 4U * Mp || decl_ql.meta.phys_cols != Np) {
            throw UnitProofError("ERR_VIEW_MISMATCH", "two-limb REC_RESCALE q_limbs shape mismatch");
        }

        const auto vin48 = in_v.encode48();
        const auto vq48 = q_v.encode48();
        const auto vrem48 = rem_v.encode48();
        const auto vrlo48 = rlo_v.encode48();
        const auto vrhi48 = rhi_v.encode48();
        const auto vql48 = ql_v.encode48();
        UnitByteWriter meta_w;
        meta_w.write_u32(M);
        meta_w.write_u32(N);
        meta_w.write_u32(scale_s);
        meta_w.write_u16(quotient_limbs);
        meta_w.write_u16(reserved_zero);
        meta_w.write_bytes(vin48.data(), vin48.size());
        meta_w.write_bytes(vq48.data(), vq48.size());
        meta_w.write_bytes(vrem48.data(), vrem48.size());
        meta_w.write_bytes(vrlo48.data(), vrlo48.size());
        meta_w.write_bytes(vrhi48.data(), vrhi48.size());
        meta_w.write_bytes(vql48.data(), vql48.size());
        fs_.absorb("rescale.meta", meta_w.buf.data(), meta_w.buf.size());

        const UnitFr zero = fr_zero();
        const std::vector<UnitAffineTermSpec> eq_terms = {
            {fr_one(), in_v},
            {fr_neg(fr_from_u64(scale_s)), q_v},
            {fr_neg(fr_one()), rem_v},
        };
        verify_affine_body(pr, "rescale.eq.", &M, &N, &zero, &eq_terms);

        const UnitFr half_s = fr_from_u64(524288ULL);
        const std::vector<UnitAffineTermSpec> rem_terms = {
            {fr_one(), rem_v},
            {fr_neg(fr_one()), rlo_v},
            {fr_neg(fr_from_u64(65536ULL)), rhi_v},
        };
        verify_affine_body(pr, "rescale.rem_decomp.", &M, &N, &half_s, &rem_terms);

        const std::uint32_t rlo_N = 65536U;
        const std::int32_t zero_low = 0;
        std::uint32_t exp_rlo_D = 0;
        const UnitTensorView exp_rlo_qv =
            unit_make_lookup_query_view(decl_rlo.meta, rlo_N, fr_zero(), exp_rlo_D);
        const UnitTensorView exp_rlo_mv =
            srec ? view_direct(srec->rs_r_lo_mult_tid) : UnitTensorView{};
        verify_lookup_range_body(pr, "rescale.rem_lo.", &exp_rlo_D, &rlo_N, &zero_low,
                                 &exp_rlo_qv, srec ? &exp_rlo_mv : nullptr);

        const std::uint32_t rhi_N = 16U;
        std::uint32_t exp_rhi_D = 0;
        const UnitTensorView exp_rhi_qv =
            unit_make_lookup_query_view(decl_rhi.meta, rhi_N, fr_zero(), exp_rhi_D);
        const UnitTensorView exp_rhi_mv =
            srec ? view_direct(srec->rs_r_hi_mult_tid) : UnitTensorView{};
        verify_lookup_range_body(pr, "rescale.rem_hi.", &exp_rhi_D, &rhi_N, &zero_low,
                                 &exp_rhi_qv, srec ? &exp_rhi_mv : nullptr);

        const UnitFr offset_2p63 = fr_from_u64(1ULL << 63);
        std::vector<UnitAffineTermSpec> qrec_terms;
        qrec_terms.reserve(5U);
        qrec_terms.push_back({fr_one(), q_v});
        const UnitFr base16 = fr_from_u64(65536ULL);
        UnitFr pow_val = fr_one();
        for (std::uint16_t l = 0; l < quotient_limbs; ++l) {
            qrec_terms.push_back({fr_neg(pow_val), view_row_select(ql_v.tensor_id, l, Mp)});
            pow_val = fr_mul(pow_val, base16);
        }
        verify_affine_body(pr, "rescale.ql_eq.", &M, &N, &offset_2p63, &qrec_terms);

        const std::uint32_t ql_N = 65536U;
        std::uint32_t exp_ql_D = 0;
        const UnitTensorView exp_ql_qv =
            unit_make_lookup_query_view(decl_ql.meta, ql_N, fr_zero(), exp_ql_D);
        const UnitTensorView exp_ql_mv =
            srec ? view_direct(srec->rs_ql_mult_tid) : UnitTensorView{};
        verify_lookup_range_body(pr, "rescale.ql_range.", &exp_ql_D, &ql_N, &zero_low,
                                 &exp_ql_qv, srec ? &exp_ql_mv : nullptr);
        return;
    }

    const UnitTensorView in_v = UnitTensorView::deserialize(pr);
    const UnitTensorView q_v = UnitTensorView::deserialize(pr);
    const UnitTensorView rem_v = UnitTensorView::deserialize(pr);
    const UnitTensorView ql_v = UnitTensorView::deserialize(pr);

    if (M == 0U || N == 0U || quotient_limbs != 4U ||
        scale_s < 2U || scale_s > kUnitS1FixedPointQ || !unit_is_pow2(scale_s) ||
        rem_v.is_public_sentinel() || ql_v.is_public_sentinel() ||
        rem_v.view_mode != kViewDirect || rem_v.is_transposed() ||
        ql_v.view_mode != kViewDirect || ql_v.is_transposed()) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "invalid REC_RESCALE parameters or operand views");
    }
    if (srec != nullptr) {
        if (M != srec->rows || N != srec->cols || scale_s != srec->rs_scale_s ||
            quotient_limbs != srec->rs_quotient_limbs ||
            in_v != srec->rs_input || q_v != srec->rs_quotient ||
            rem_v != srec->rs_remainder || ql_v != srec->rs_q_limbs) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD", "REC_RESCALE schedule mismatch");
        }
    }

    const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
    const UnitTensorDecl& decl_rem = require_decl(rem_v.tensor_id);
    const UnitTensorDecl& decl_ql = require_decl(ql_v.tensor_id);
    if (decl_rem.meta.layout_kind != static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) ||
        decl_rem.meta.logical_rows != M || decl_rem.meta.logical_cols != N ||
        decl_rem.meta.phys_rows != Mp || decl_rem.meta.phys_cols != Np) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "REC_RESCALE remainder shape mismatch");
    }
    if (decl_ql.meta.layout_kind != static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) ||
        decl_ql.meta.logical_rows != 4U * Mp || decl_ql.meta.logical_cols != Np ||
        decl_ql.meta.phys_rows != 4U * Mp || decl_ql.meta.phys_cols != Np) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "REC_RESCALE q_limbs shape mismatch");
    }

    const auto vin48 = in_v.encode48();
    const auto vq48 = q_v.encode48();
    const auto vrem48 = rem_v.encode48();
    const auto vql48 = ql_v.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(M);
    meta_w.write_u32(N);
    meta_w.write_u32(scale_s);
    meta_w.write_u16(quotient_limbs);
    meta_w.write_bytes(vin48.data(), vin48.size());
    meta_w.write_bytes(vq48.data(), vq48.size());
    meta_w.write_bytes(vrem48.data(), vrem48.size());
    meta_w.write_bytes(vql48.data(), vql48.size());
    fs_.absorb("rs.meta", meta_w.buf.data(), meta_w.buf.size());

    // Sub-body 1: rs.eq.: input - scale_s * quotient - remainder == 0
    const UnitFr zero = fr_zero();
    const std::vector<UnitAffineTermSpec> eq_terms = {
        {fr_one(), in_v},
        {fr_neg(fr_from_u64(scale_s)), q_v},
        {fr_neg(fr_one()), rem_v},
    };
    verify_affine_body(pr, "rs.eq.", &M, &N, &zero, &eq_terms);

    // Sub-body 2: rs.rem.: remainder in [-s/2, s/2 - 1]
    std::uint32_t exp_rem_D = 0;
    const UnitTensorView exp_rem_qv =
        unit_make_lookup_query_view(decl_rem.meta, scale_s, fr_zero(), exp_rem_D);
    const std::int32_t exp_rem_low = -static_cast<std::int32_t>(scale_s >> 1);
    const UnitTensorView exp_rem_mv =
        srec ? view_direct(srec->rs_rem_mult_tid) : UnitTensorView{};
    verify_lookup_range_body(pr, "rs.rem.", &exp_rem_D, &scale_s, &exp_rem_low,
                             &exp_rem_qv, srec ? &exp_rem_mv : nullptr);

    // Sub-body 3: rs.qrec.: quotient + 2^63 * chi_D - sum_{l=0}^3 2^{16l} q_limbs[l] == 0
    const UnitFr offset_2p63 = fr_from_u64(1ULL << 63);
    std::vector<UnitAffineTermSpec> qrec_terms;
    qrec_terms.reserve(5U);
    qrec_terms.push_back({fr_one(), q_v});
    const UnitFr base16 = fr_from_u64(65536ULL);
    UnitFr pow_val = fr_one();
    for (std::uint16_t l = 0; l < quotient_limbs; ++l) {
        qrec_terms.push_back({fr_neg(pow_val), view_row_select(ql_v.tensor_id, l, Mp)});
        pow_val = fr_mul(pow_val, base16);
    }
    verify_affine_body(pr, "rs.qrec.", &M, &N, &offset_2p63, &qrec_terms);

    // Sub-body 4: rs.qlimb.: q_limbs in [0, 65536)
    const std::uint32_t ql_table_N = 65536U;
    const std::int32_t ql_table_low = 0;
    std::uint32_t exp_ql_D = 0;
    const UnitTensorView exp_ql_qv =
        unit_make_lookup_query_view(decl_ql.meta, ql_table_N, fr_zero(), exp_ql_D);
    const UnitTensorView exp_ql_mv =
        srec ? view_direct(srec->rs_ql_mult_tid) : UnitTensorView{};
    verify_lookup_range_body(pr, "rs.qlimb.", &exp_ql_D, &ql_table_N, &ql_table_low,
                             &exp_ql_qv, srec ? &exp_ql_mv : nullptr);
}

void UnitRecordVerifierSession::verify_layer_boundary(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    if (!eval_ctx_.is_v11) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "REC_LAYER_BOUNDARY is reserved in VLUNIT v1.0");
    }
    if (pr.remaining() < 24U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated REC_LAYER_BOUNDARY");
    }
    std::uint8_t raw24[24];
    UnitByteReader copy = pr;
    copy.read_bytes(raw24, 24U, "ERR_RECORD_FRAMING");

    const std::uint32_t left_layer = pr.read_u32();
    const std::uint32_t right_layer = pr.read_u32();
    const std::uint32_t fwd_left_tid = pr.read_u32();
    const std::uint32_t fwd_right_tid = pr.read_u32();
    const std::uint32_t bwd_left_tid = pr.read_u32();
    const std::uint32_t bwd_right_tid = pr.read_u32();

    if (right_layer != left_layer + 1U || right_layer >= num_layers_ ||
        fwd_left_tid != fwd_right_tid || bwd_left_tid != bwd_right_tid) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "REC_LAYER_BOUNDARY invalid layer/tid linkage");
    }
    if (srec != nullptr) {
        if (left_layer != srec->lb_left_layer ||
            right_layer != srec->lb_right_layer ||
            fwd_left_tid != srec->lb_fwd_tid ||
            bwd_left_tid != srec->lb_bwd_tid) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "REC_LAYER_BOUNDARY schedule mismatch");
        }
    }
    const UnitTensorDecl& df = require_decl(fwd_left_tid);
    const UnitTensorDecl& db = require_decl(bwd_left_tid);
    if (df.meta.role_id != kRoleBoundaryH || db.meta.role_id != kRoleBoundaryGH ||
        df.meta.logical_rows != eval_ctx_.batch_size * eval_ctx_.seq_len ||
        df.meta.logical_cols != eval_ctx_.hidden_dim ||
        db.meta.logical_rows != eval_ctx_.batch_size * eval_ctx_.seq_len ||
        db.meta.logical_cols != eval_ctx_.hidden_dim) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "REC_LAYER_BOUNDARY referenced decls do not match boundary H/GH");
    }
    fs_.absorb("boundary.link", raw24, 24U);
}

void UnitRecordVerifierSession::verify_embed_row_select(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    if (!eval_ctx_.is_v11) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "REC_EMBED_ROW_SELECT is unsupported in VLUNIT v1.0");
    }
    const std::uint32_t embed_tid = pr.read_u32();
    const std::uint32_t out_tid = pr.read_u32();
    const std::uint32_t T = pr.read_u32();
    const std::uint32_t D = pr.read_u32();
    const std::uint32_t V = pr.read_u32();

    const std::uint32_t exp_T = eval_ctx_.batch_size * eval_ctx_.seq_len;
    if (embed_tid != 0U || out_tid != 3U ||
        T != exp_T || D != eval_ctx_.hidden_dim || V != eval_ctx_.vocab_size ||
        token_ids_.size() != T) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "REC_EMBED_ROW_SELECT metadata mismatch");
    }
    if (srec != nullptr) {
        if (embed_tid != srec->emb_tid || out_tid != srec->emb_out_tid ||
            T != srec->emb_T || D != srec->emb_D || V != srec->emb_V) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "REC_EMBED_ROW_SELECT schedule mismatch");
        }
    }

    const UnitTensorDecl& decl_emb = require_decl(embed_tid);
    const UnitTensorDecl& decl_out = require_decl(out_tid);
    if (decl_emb.meta.logical_rows != V || decl_emb.meta.logical_cols != D ||
        decl_out.meta.logical_rows != T || decl_out.meta.logical_cols != D) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "REC_EMBED_ROW_SELECT tensor shape mismatch");
    }

    UnitByteWriter meta_w;
    meta_w.write_u32(embed_tid);
    meta_w.write_u32(out_tid);
    meta_w.write_u32(T);
    meta_w.write_u32(D);
    meta_w.write_u32(V);
    fs_.absorb("embed.meta", meta_w.buf.data(), meta_w.buf.size());

    UnitByteWriter tok_w;
    tok_w.buf.reserve(static_cast<std::size_t>(T) * 4U);
    for (std::uint32_t tok : token_ids_) tok_w.write_u32(tok);
    const std::array<std::uint8_t, 32> tok_sha =
        unit_sha256_bytes(tok_w.buf.data(), tok_w.buf.size());
    fs_.absorb("embed.tokens_sha256", tok_sha.data(), tok_sha.size());

    const std::uint32_t d_t = unit_log2_pow2(T);
    const std::uint32_t d_d = unit_log2_pow2(D);
    const std::vector<UnitFr> r_pos = fs_.challenge("embed.r_pos", d_t);
    const std::vector<UnitFr> r_col = fs_.challenge("embed.r_col", d_d);

    // Sparse row commitment aggregation C_agg = sum_{v: alpha_v != 0} [alpha_v] C_{W_embed, v}.
    const std::vector<UnitFr> w_pos = unit_mle_weights(r_pos);
    std::map<std::uint32_t, UnitFr> sparse_alpha;
    for (std::uint32_t t = 0; t < T; ++t) {
        const std::uint32_t v = token_ids_[t];
        if (v >= V || v >= decl_emb.row_commitments.size()) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "REC_EMBED_ROW_SELECT token_id out of vocab bounds");
        }
        auto it = sparse_alpha.find(v);
        if (it == sparse_alpha.end()) {
            sparse_alpha.emplace(v, w_pos[t]);
        } else {
            it->second = fr_add(it->second, w_pos[t]);
        }
    }
    std::vector<UnitG1Affine> agg_pts;
    std::vector<UnitFr> agg_scalars;
    agg_pts.reserve(sparse_alpha.size());
    agg_scalars.reserve(sparse_alpha.size());
    for (const auto& kv : sparse_alpha) {
        if (!fr_is_zero(kv.second)) {
            agg_pts.push_back(decl_emb.row_commitments[kv.first]);
            agg_scalars.push_back(kv.second);
        }
    }
    const UnitG1Affine C_agg =
        agg_pts.empty() ? g1_infinity() : g1_msm(agg_pts, agg_scalars);

    const UnitIpaProof open_out = read_ipa_proof(pr, d_d);
    const UnitIpaProof open_emb = read_ipa_proof(pr, d_d);

    UnitByteWriter out_target_w;
    out_target_w.write_u32(out_tid);
    verify_ipa_registered_bytes("embed.open_out",
                                out_target_w.buf.data(), out_target_w.buf.size(),
                                out_tid, r_col, r_pos, open_out);

    const std::uint32_t inline_id = static_cast<std::uint32_t>(inline_rows_.size());
    inline_rows_.push_back(std::vector<UnitG1Affine>{C_agg});
    UnitByteWriter emb_target_w;
    static const char kAggPrefix[] = "embed.agg";
    emb_target_w.write_bytes(kAggPrefix, sizeof(kAggPrefix) - 1U);
    emb_target_w.write_u32(embed_tid);
    verify_ipa_inline_bytes("embed.open_emb",
                            emb_target_w.buf.data(), emb_target_w.buf.size(),
                            inline_id, r_col, {}, open_emb);

    if (open_out.claim != open_emb.claim) {
        throw UnitProofError("ERR_PERM_MISMATCH",
                             "REC_EMBED_ROW_SELECT y_out != y_emb");
    }
}

void UnitRecordVerifierSession::verify_dataset_row_select(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    if (!has_external_bindings_ || dataset_commit_ == nullptr) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "REC_DATASET_ROW_SELECT requires VLUNIT v1.2 external bindings");
    }
    const std::uint32_t num_samples = pr.read_u32();
    const std::uint32_t phys_rows = pr.read_u32();
    const std::uint32_t B = pr.read_u32();
    const std::uint32_t S = pr.read_u32();
    std::array<std::uint8_t, 32> ds_sha{};
    pr.read_bytes(ds_sha.data(), ds_sha.size());

    if (B != eval_ctx_.batch_size || S != eval_ctx_.seq_len) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "REC_DATASET_ROW_SELECT batch_size/seq_len mismatch");
    }
    if (srec != nullptr && (B != srec->ds_batch_size || S != srec->ds_seq_len)) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "REC_DATASET_ROW_SELECT schedule mismatch");
    }
    std::vector<std::uint32_t> indices(B);
    for (std::uint32_t b = 0; b < B; ++b) {
        indices[b] = pr.read_u32();
    }
    if (num_samples != dataset_commit_->num_samples ||
        phys_rows != dataset_commit_->phys_rows ||
        ds_sha != dataset_commit_sha256_ ||
        indices != external_sample_indices_) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "REC_DATASET_ROW_SELECT header or sample_indices mismatch");
    }
    for (std::uint32_t idx : indices) {
        if (idx >= num_samples || idx >= dataset_commit_->row_commitments.size()) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "REC_DATASET_ROW_SELECT sample index out of dataset bounds");
        }
    }

    UnitByteWriter meta_w;
    meta_w.write_u32(num_samples);
    meta_w.write_u32(phys_rows);
    meta_w.write_u32(B);
    meta_w.write_u32(S);
    meta_w.write_bytes(ds_sha.data(), ds_sha.size());
    for (std::uint32_t idx : indices) meta_w.write_u32(idx);
    fs_.absorb("dataset.meta", meta_w.buf.data(), meta_w.buf.size());

    const std::uint32_t d_b = unit_log2_pow2(B);
    const std::uint32_t d_c = unit_log2_pow2(2U * S);
    const std::vector<UnitFr> r_b = (d_b > 0U) ? fs_.challenge("dataset.r_b", d_b)
                                               : std::vector<UnitFr>{};
    const std::vector<UnitFr> r_c = fs_.challenge("dataset.r_c", d_c);
    const std::vector<UnitFr> w_b =
        (B == 1U) ? std::vector<UnitFr>{fr_one()} : unit_mle_weights(r_b);
    const std::vector<UnitFr> w_c = unit_mle_weights(r_c);

    // Aggregate selected rows of C_D and compute expected MLE of (token_ids, targets).
    std::vector<UnitG1Affine> agg_pts;
    std::vector<UnitFr> agg_scalars;
    agg_pts.reserve(B);
    agg_scalars.reserve(B);
    UnitFr y_expected = fr_zero();
    for (std::uint32_t b = 0; b < B; ++b) {
        if (!fr_is_zero(w_b[b])) {
            agg_pts.push_back(dataset_commit_->row_commitments[indices[b]]);
            agg_scalars.push_back(w_b[b]);
        }
        UnitFr row_val = fr_zero();
        for (std::uint32_t t = 0; t < S; ++t) {
            const std::size_t off = static_cast<std::size_t>(b) * S + t;
            row_val = fr_add(row_val, fr_mul(w_c[t], fr_from_u64(token_ids_[off])));
            row_val = fr_add(row_val, fr_mul(w_c[S + t], fr_from_u64(targets_[off])));
        }
        y_expected = fr_add(y_expected, fr_mul(w_b[b], row_val));
    }
    const UnitG1Affine C_d_agg =
        agg_pts.empty() ? g1_infinity() : g1_msm(agg_pts, agg_scalars);

    const UnitIpaProof open_data = read_ipa_proof(pr, d_c);
    const std::uint32_t inline_id = static_cast<std::uint32_t>(inline_rows_.size());
    inline_rows_.push_back(std::vector<UnitG1Affine>{C_d_agg});

    UnitByteWriter target_w;
    static const char kDsTag[] = "dataset.row";
    target_w.write_bytes(kDsTag, sizeof(kDsTag) - 1U);
    target_w.write_bytes(ds_sha.data(), ds_sha.size());
    verify_ipa_inline_bytes("dataset.open",
                            target_w.buf.data(), target_w.buf.size(),
                            inline_id, r_c, {}, open_data);

    if (open_data.claim != y_expected) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "REC_DATASET_ROW_SELECT opened dataset MLE != statement tokens/targets");
    }
}

void UnitRecordVerifierSession::finalize_and_check_v11(
    std::uint32_t record_count,
    const std::array<std::uint8_t, 32>& expected_transcript_digest) {
    if (!eval_ctx_.is_v11) {
        throw UnitProofError("ERR_UNSUPPORTED_SCOPE",
                             "finalize_and_check_v11 requires VLUNIT v1.1 session");
    }
    if (next_seq_ != record_count) {
        throw UnitProofError("ERR_RECORD_FRAMING",
                             "processed record count != header record_count");
    }
    if (batch_ipa_ && ipa_batch_.size() > 0U) {
        ipa_batch_.verify_all_stage_prevalidated(
            statement_sha256_, num_layers_ + 2U, fs_.state(),
            registered_rows_, inline_rows_, G_col_, U_ipa_,
            blinded_mode_ ? &H_blind_ : nullptr);
        ipa_batch_.clear();
    }
    if (batch_ipa_ && zk_eq_batch_.size() > 0U) {
        zk_eq_batch_.verify_all_stage(
            statement_sha256_, num_layers_ + 2U, fs_.state(), U_ipa_, H_blind_);
        zk_eq_batch_.clear();
    }
    UnitByteWriter rc_w;
    rc_w.write_u32(record_count);
    fs_.absorb("summary.record_count", rc_w.buf.data(), rc_w.buf.size());
    if (fs_.state() != expected_transcript_digest) {
        throw UnitProofError("ERR_TRANSCRIPT_DIGEST",
                             "replayed transcript digest != footer.transcript_digest");
    }
}

void UnitRecordVerifierSession::finalize_and_check(
    std::uint32_t record_count,
    const std::array<std::uint8_t, 32>& proof_sha256,
    const std::array<std::uint8_t, 32>& expected_transcript_digest) {
    if (next_seq_ != record_count) {
        throw UnitProofError("ERR_RECORD_FRAMING",
                             "processed record count != header record_count");
    }
    UnitByteWriter rc_w;
    rc_w.write_u32(record_count);
    fs_.absorb("summary.record_count", rc_w.buf.data(), rc_w.buf.size());
    if (fs_.state() != expected_transcript_digest) {
        throw UnitProofError("ERR_TRANSCRIPT_DIGEST",
                             "replayed transcript digest != footer.transcript_digest");
    }
    if (batch_ipa_) {
        // Every point in registered_rows_ and inline_rows_ was already validated
        // during UnitStatement/UnitTensorDecl/read_g1_batch deserialization or
        // in the public UnitRecordVerifierSession constructor.
        ipa_batch_.verify_all_prevalidated(statement_sha256_, proof_sha256,
                                           expected_transcript_digest,
                                           registered_rows_, inline_rows_,
                                           G_col_, U_ipa_);
    }
}

UnitVerifyResult UnitRecordVerifierSession::verify_unit_proof_bytes_internal(
    const std::vector<std::uint8_t>& statement_bytes,
    const std::vector<std::uint8_t>& proof_bytes,
    const std::vector<UnitG1Affine>* G_col_opt,
    const UnitG1Affine* U_ipa_opt,
    bool batch_ipa,
    std::int64_t t0_ns) {
    const UnitStatement stmt =
        UnitStatement::deserialize(statement_bytes.data(), statement_bytes.size());
    const std::array<std::uint8_t, 32> stmt_sha =
        unit_sha256_bytes(statement_bytes.data(), statement_bytes.size());
    const std::array<std::uint8_t, 32> proof_sha =
        unit_sha256_bytes(proof_bytes.data(), proof_bytes.size());

    UnitByteReader pr(proof_bytes.data(), proof_bytes.size());
    const UnitProofHeader hdr = UnitProofHeader::deserialize(pr);
    if (hdr.flags != stmt.flags) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "proof flags != statement flags");
    }
    if (hdr.statement_sha256 != stmt_sha) {
        throw UnitProofError("ERR_STATEMENT_HASH_MISMATCH",
                             "proof statement_sha256 != SHA256(statement)");
    }

    const UnitSchedule sched = build_s1_schedule(stmt.batch_size, stmt.layer_start);
    if (hdr.record_count != static_cast<std::uint32_t>(sched.records.size())) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "proof record_count does not match frozen S1 schedule");
    }

    const std::size_t body_start = pr.pos();
    if (pr.remaining() < hdr.body_byte_length) {
        throw UnitProofError("ERR_RECORD_FRAMING",
                             "proof truncated before body_byte_length");
    }
    const std::size_t after_body = pr.remaining() - static_cast<std::size_t>(hdr.body_byte_length);
    if (after_body < 40U) {
        throw UnitProofError("ERR_RECORD_FRAMING",
                             "proof truncated before VLUEOF footer");
    }
    if (after_body > 40U) {
        throw UnitProofError("ERR_TRAILING_BYTES",
                             "unexpected trailing bytes after VLUEOF footer: " +
                                 std::to_string(after_body - 40U));
    }
    {
        UnitByteReader footer_peek(
            proof_bytes.data() + body_start + static_cast<std::size_t>(hdr.body_byte_length),
            40U);
        (void)UnitProofFooter::deserialize(footer_peek);
    }

    std::vector<UnitG1Affine> derived_G_col;
    UnitG1Affine derived_U_ipa{};
    const std::vector<UnitG1Affine>* G_col_use = G_col_opt;
    const UnitG1Affine* U_ipa_use = U_ipa_opt;
    if (G_col_use == nullptr || U_ipa_use == nullptr) {
        derived_G_col = derive_safe_generators(
            stmt.generator_suite_id, "hyrax-col", kUnitMaxPhysCols);
        derived_U_ipa = derive_safe_generator(
            stmt.generator_suite_id, "hyrax-ipa-u", 0ULL);
        G_col_use = &derived_G_col;
        U_ipa_use = &derived_U_ipa;
    }

    // `stmt.boundaries` points were strictly validated during `UnitStatement::deserialize`.
    UnitRecordVerifierSession session(
        PrevalidatedStatementTag{},
        stmt_sha, stmt.boundaries, stmt.batch_size, stmt.layer_start,
        *G_col_use, *U_ipa_use, batch_ipa);
    UnitByteReader body_reader(
        proof_bytes.data() + body_start,
        static_cast<std::size_t>(hdr.body_byte_length));
    for (std::uint32_t seq = 0; seq < hdr.record_count; ++seq) {
        session.verify_next_frame(body_reader, &sched.records[seq]);
    }
    if (body_reader.remaining() != 0U) {
        throw UnitProofError("ERR_RECORD_FRAMING",
                             "record stream byte length != header.body_byte_length");
    }

    UnitByteReader footer_reader(
        proof_bytes.data() + body_start + static_cast<std::size_t>(hdr.body_byte_length),
        40U);
    const UnitProofFooter footer = UnitProofFooter::deserialize(footer_reader);
    footer_reader.expect_eof();

    session.finalize_and_check(hdr.record_count, proof_sha, footer.transcript_digest);

    UnitVerifyResult res{};
    res.record_count = hdr.record_count;
    res.ipa_opening_count = session.ipa_opening_count();
    res.transcript_digest_hex = session.transcript().digest_hex();
    const std::int64_t t1_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count();
    res.verify_s = static_cast<double>(t1_ns - t0_ns) * 1e-9;
    return res;
}

namespace {

bool is_v11_or_v12_statement_magic(const std::uint8_t* data, std::size_t len) noexcept {
    return len >= 8U &&
           (std::memcmp(data, kUnitStatementMagicV11.data(), 8U) == 0 ||
            std::memcmp(data, kUnitStatementMagicV12.data(), 8U) == 0 ||
            std::memcmp(data, kUnitStatementMagicV13.data(), 8U) == 0);
}

void read_exact_fd(int fd, std::uint8_t* dst, std::size_t n, const char* err_code) {
    std::size_t got = 0;
    while (got < n) {
        const ssize_t r = ::read(fd, dst + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            throw UnitProofError("ERR_IO", "failed reading streaming proof file");
        }
        if (r == 0) {
            throw UnitProofError(err_code, "unexpected EOF while reading streaming proof file");
        }
        got += static_cast<std::size_t>(r);
    }
}

void pread_exact_fd(int fd, std::uint8_t* dst, std::size_t n, std::uint64_t offset,
                    const char* err_code) {
    std::size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, dst + got, n - got,
                                  static_cast<off_t>(offset + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw UnitProofError("ERR_IO", "failed pread on streaming proof file");
        }
        if (r == 0) {
            throw UnitProofError(err_code, "unexpected EOF during pread");
        }
        got += static_cast<std::size_t>(r);
    }
}

}  // namespace

UnitVerifyResult UnitRecordVerifierSession::verify_v11_proof_bytes_internal(
    const std::vector<std::uint8_t>& statement_bytes,
    const std::vector<std::uint8_t>& proof_bytes,
    const std::vector<UnitG1Affine>* G_col_opt,
    const UnitG1Affine* U_ipa_opt,
    const UnitG1Affine* H_blind_opt,
    const UnitExternalVerifyInputs* ext_opt,
    bool batch_ipa,
    std::int64_t t0_ns) {
    const UnitStatementV11 stmt =
        UnitStatementV11::deserialize(statement_bytes.data(), statement_bytes.size());
    const std::array<std::uint8_t, 32> stmt_sha =
        unit_sha256_bytes(statement_bytes.data(), statement_bytes.size());

    if (stmt.has_external_bindings()) {
        if (ext_opt == nullptr) {
            throw UnitProofError(
                "ERR_UNSUPPORTED_FLAGS",
                "VLUNIT v1.2 external-bindings proof requires --base-commit, "
                "--dataset-commit, and --audit-bundle");
        }
        ext_opt->verify_all_against_statement(stmt);
    } else if (ext_opt != nullptr) {
        ext_opt->verify_all_against_statement(stmt);
    }

    UnitByteReader pr(proof_bytes.data(), proof_bytes.size());
    const UnitProofHeader hdr =
        stmt.is_v13 ? UnitProofHeader::deserialize_v13(pr)
                    : (stmt.is_v12 ? UnitProofHeader::deserialize_v12(pr)
                                   : UnitProofHeader::deserialize_v11(pr));
    if (hdr.flags != stmt.flags) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "proof flags != statement flags");
    }
    if (hdr.statement_sha256 != stmt_sha) {
        throw UnitProofError("ERR_STATEMENT_HASH_MISMATCH",
                             "proof statement_sha256 != SHA256(statement)");
    }
    const bool has_ds_rec = stmt.has_external_bindings();
    const std::uint32_t expected_records = count_s2_unit_records(stmt.cfg, has_ds_rec);
    if (hdr.record_count != expected_records) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "v1.1/v1.2 proof record_count != deterministic schedule count");
    }

    const std::size_t body_start = pr.pos();
    if (pr.remaining() < hdr.body_byte_length) {
        throw UnitProofError("ERR_RECORD_FRAMING", "proof truncated before body_byte_length");
    }
    const std::size_t after_body =
        pr.remaining() - static_cast<std::size_t>(hdr.body_byte_length);
    if (after_body < 40U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "proof truncated before VLUEOF footer");
    }
    if (after_body > 40U) {
        throw UnitProofError("ERR_TRAILING_BYTES",
                             "unexpected trailing bytes after VLUEOF footer: " +
                                 std::to_string(after_body - 40U));
    }
    UnitProofFooter footer{};
    {
        UnitByteReader footer_peek(
            proof_bytes.data() + body_start + static_cast<std::size_t>(hdr.body_byte_length),
            40U);
        footer = stmt.is_v13 ? UnitProofFooter::deserialize_v13(footer_peek)
                             : (stmt.is_v12 ? UnitProofFooter::deserialize_v12(footer_peek)
                                            : UnitProofFooter::deserialize_v11(footer_peek));
        footer_peek.expect_eof();
    }

    std::vector<UnitG1Affine> derived_G_col;
    UnitG1Affine derived_U_ipa{};
    UnitG1Affine derived_H_blind{};
    const std::vector<UnitG1Affine>* G_col_use = G_col_opt;
    const UnitG1Affine* U_ipa_use = U_ipa_opt;
    const UnitG1Affine* H_blind_use = H_blind_opt;
    if (G_col_use == nullptr || U_ipa_use == nullptr) {
        derived_G_col = derive_safe_generators(
            stmt.generator_suite_id, "hyrax-col", kUnitMaxPhysCols);
        derived_U_ipa = derive_safe_generator(
            stmt.generator_suite_id, "hyrax-ipa-u", 0ULL);
        G_col_use = &derived_G_col;
        U_ipa_use = &derived_U_ipa;
    }
    if (stmt.is_blinded() && H_blind_use == nullptr) {
        derived_H_blind = derive_safe_generator(
            stmt.generator_suite_id, "hyrax-blind", 0ULL);
        H_blind_use = &derived_H_blind;
    }

    UnitRecordVerifierSession session(
        PrevalidatedStatementTag{}, stmt_sha, stmt, *G_col_use, *U_ipa_use, batch_ipa,
        H_blind_use, ext_opt);
    UnitByteReader body_reader(
        proof_bytes.data() + body_start,
        static_cast<std::size_t>(hdr.body_byte_length));

    std::uint32_t next_tid = stmt.cfg.boundary_count();
    std::uint32_t next_seq = 0U;
    auto run_stage = [&](const UnitS2StageSchedule& stg) {
        for (const UnitScheduledRecord& srec : stg.records) {
            session.verify_next_frame(body_reader, &srec);
        }
        session.flush_v11_stage_and_evict(stg.stage_idx);
    };

    run_stage(build_s2_embed_schedule(stmt.cfg, next_tid, next_seq, has_ds_rec));
    for (std::uint32_t l = 0; l < stmt.cfg.num_layers; ++l) {
        run_stage(build_s2_layer_schedule(stmt.cfg, l, next_tid, next_seq));
    }
    run_stage(build_s2_head_ce_schedule(stmt.cfg, stmt.loss_mean_q, next_tid, next_seq));

    if (body_reader.remaining() != 0U) {
        throw UnitProofError("ERR_RECORD_FRAMING",
                             "v1.1/v1.2 record stream byte length != header.body_byte_length");
    }
    session.finalize_and_check_v11(hdr.record_count, footer.transcript_digest);

    UnitVerifyResult res{};
    res.record_count = hdr.record_count;
    res.ipa_opening_count = session.ipa_opening_count();
    res.transcript_digest_hex = session.transcript().digest_hex();
    const std::int64_t t1_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count();
    res.verify_s = static_cast<double>(t1_ns - t0_ns) * 1e-9;
    return res;
}

UnitVerifyResult UnitRecordVerifierSession::verify_v11_proof_files_internal(
    const std::vector<std::uint8_t>& stmt_bytes,
    const std::string& proof_path,
    const std::vector<UnitG1Affine>* G_col_opt,
    const UnitG1Affine* U_ipa_opt,
    const UnitG1Affine* H_blind_opt,
    const UnitExternalVerifyInputs* ext_opt,
    bool batch_ipa,
    std::int64_t t0_ns) {
    const UnitStatementV11 stmt =
        UnitStatementV11::deserialize(stmt_bytes.data(), stmt_bytes.size());
    const std::array<std::uint8_t, 32> stmt_sha =
        unit_sha256_bytes(stmt_bytes.data(), stmt_bytes.size());

    if (stmt.has_external_bindings()) {
        if (ext_opt == nullptr) {
            throw UnitProofError(
                "ERR_UNSUPPORTED_FLAGS",
                "VLUNIT v1.2 external-bindings proof requires --base-commit, "
                "--dataset-commit, and --audit-bundle");
        }
        ext_opt->verify_all_against_statement(stmt);
    } else if (ext_opt != nullptr) {
        ext_opt->verify_all_against_statement(stmt);
    }

    if (proof_path.empty()) {
        throw UnitProofError("ERR_IO", "empty proof file path");
    }
    struct FdGuard {
        int fd = -1;
        ~FdGuard() noexcept {
            if (fd >= 0) ::close(fd);
        }
    } guard;
    int open_flags = O_RDONLY | O_NONBLOCK;
#ifdef O_CLOEXEC
    open_flags |= O_CLOEXEC;
#endif
    do {
        guard.fd = ::open(proof_path.c_str(), open_flags);
    } while (guard.fd < 0 && errno == EINTR);
    if (guard.fd < 0) {
        throw UnitProofError("ERR_IO", "failed to open proof file for reading: " + proof_path);
    }
    struct stat st{};
    if (::fstat(guard.fd, &st) != 0) {
        throw UnitProofError("ERR_IO", "failed to stat proof file: " + proof_path);
    }
    if (!S_ISREG(st.st_mode)) {
        throw UnitProofError("ERR_IO", "proof path is not a regular file: " + proof_path);
    }
    constexpr std::uint64_t kMaxStreamProofBytes = 64ULL << 30;
    if (st.st_size < 0 || static_cast<std::uint64_t>(st.st_size) > kMaxStreamProofBytes) {
        throw UnitProofError("ERR_BOUNDS", "proof file size exceeds 64 GiB limit");
    }
    const std::uint64_t file_size = static_cast<std::uint64_t>(st.st_size);

    if (file_size < 56ULL) {
        throw UnitProofError("ERR_MAGIC_OR_VERSION", "proof file shorter than 56-byte header");
    }
    std::uint8_t hdr_raw[56];
    read_exact_fd(guard.fd, hdr_raw, 56U, "ERR_MAGIC_OR_VERSION");
    UnitByteReader hdr_r(hdr_raw, 56U);
    const UnitProofHeader hdr =
        stmt.is_v13 ? UnitProofHeader::deserialize_v13(hdr_r)
                    : (stmt.is_v12 ? UnitProofHeader::deserialize_v12(hdr_r)
                                   : UnitProofHeader::deserialize_v11(hdr_r));
    if (hdr.flags != stmt.flags) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "proof flags != statement flags");
    }
    if (hdr.statement_sha256 != stmt_sha) {
        throw UnitProofError("ERR_STATEMENT_HASH_MISMATCH",
                             "proof statement_sha256 != SHA256(statement)");
    }
    const bool has_ds_rec = stmt.has_external_bindings();
    const std::uint32_t expected_records = count_s2_unit_records(stmt.cfg, has_ds_rec);
    if (hdr.record_count != expected_records) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "v1.1/v1.2 proof record_count != deterministic schedule count");
    }
    if (hdr.body_byte_length > file_size - 56ULL) {
        throw UnitProofError("ERR_RECORD_FRAMING", "proof truncated before body_byte_length");
    }
    const std::uint64_t after_body = (file_size - 56ULL) - hdr.body_byte_length;
    if (after_body < 40ULL) {
        throw UnitProofError("ERR_RECORD_FRAMING", "proof truncated before VLUEOF footer");
    }
    if (after_body > 40ULL) {
        throw UnitProofError("ERR_TRAILING_BYTES",
                             "unexpected trailing bytes after VLUEOF footer: " +
                                 std::to_string(after_body - 40ULL));
    }
    std::uint8_t ftr_peek_raw[40];
    pread_exact_fd(guard.fd, ftr_peek_raw, 40U, 56ULL + hdr.body_byte_length,
                   "ERR_RECORD_FRAMING");
    {
        UnitByteReader ftr_r(ftr_peek_raw, 40U);
        if (stmt.is_v13) {
            (void)UnitProofFooter::deserialize_v13(ftr_r);
        } else if (stmt.is_v12) {
            (void)UnitProofFooter::deserialize_v12(ftr_r);
        } else {
            (void)UnitProofFooter::deserialize_v11(ftr_r);
        }
    }

    std::vector<UnitG1Affine> derived_G_col;
    UnitG1Affine derived_U_ipa{};
    UnitG1Affine derived_H_blind{};
    const std::vector<UnitG1Affine>* G_col_use = G_col_opt;
    const UnitG1Affine* U_ipa_use = U_ipa_opt;
    const UnitG1Affine* H_blind_use = H_blind_opt;
    if (G_col_use == nullptr || U_ipa_use == nullptr) {
        derived_G_col = derive_safe_generators(
            stmt.generator_suite_id, "hyrax-col", kUnitMaxPhysCols);
        derived_U_ipa = derive_safe_generator(
            stmt.generator_suite_id, "hyrax-ipa-u", 0ULL);
        G_col_use = &derived_G_col;
        U_ipa_use = &derived_U_ipa;
    }
    if (stmt.is_blinded() && H_blind_use == nullptr) {
        derived_H_blind = derive_safe_generator(
            stmt.generator_suite_id, "hyrax-blind", 0ULL);
        H_blind_use = &derived_H_blind;
    }

    UnitRecordVerifierSession session(
        PrevalidatedStatementTag{}, stmt_sha, stmt, *G_col_use, *U_ipa_use, batch_ipa,
        H_blind_use, ext_opt);

    constexpr std::uint32_t kMaxSingleFramePayload = 256U << 20;  // 256 MiB
    std::uint64_t body_remaining = hdr.body_byte_length;
    std::vector<std::uint8_t> frame_buf;
    std::uint32_t next_tid = stmt.cfg.boundary_count();
    std::uint32_t next_seq = 0U;

    auto run_stage_stream = [&](const UnitS2StageSchedule& stg) {
        for (const UnitScheduledRecord& srec : stg.records) {
            if (body_remaining < 12ULL) {
                throw UnitProofError("ERR_RECORD_FRAMING",
                                     "truncated record frame header in stream");
            }
            std::uint8_t fhdr_raw[12];
            read_exact_fd(guard.fd, fhdr_raw, 12U, "ERR_RECORD_FRAMING");
            body_remaining -= 12ULL;
            UnitByteReader fhdr_r(fhdr_raw, 12U);
            const UnitRecordFrameHeader fhdr = UnitRecordFrameHeader::deserialize(fhdr_r);
            if (fhdr.payload_len > body_remaining ||
                fhdr.payload_len > kMaxSingleFramePayload) {
                throw UnitProofError("ERR_RECORD_FRAMING",
                                     "record payload_len exceeds remaining body or cap");
            }
            frame_buf.resize(fhdr.payload_len);
            if (fhdr.payload_len > 0U) {
                read_exact_fd(guard.fd, frame_buf.data(), fhdr.payload_len,
                              "ERR_RECORD_FRAMING");
                body_remaining -= fhdr.payload_len;
            }
            session.verify_next_frame_from_parts(
                fhdr, frame_buf.data(), frame_buf.size(), &srec);
        }
        session.flush_v11_stage_and_evict(stg.stage_idx);
    };

    run_stage_stream(build_s2_embed_schedule(stmt.cfg, next_tid, next_seq, has_ds_rec));
    for (std::uint32_t l = 0; l < stmt.cfg.num_layers; ++l) {
        run_stage_stream(build_s2_layer_schedule(stmt.cfg, l, next_tid, next_seq));
    }
    run_stage_stream(build_s2_head_ce_schedule(stmt.cfg, stmt.loss_mean_q, next_tid, next_seq));

    if (body_remaining != 0ULL) {
        throw UnitProofError("ERR_RECORD_FRAMING",
                             "v1.1/v1.2 stream record byte length != header.body_byte_length");
    }
    std::uint8_t ftr_raw[40];
    read_exact_fd(guard.fd, ftr_raw, 40U, "ERR_RECORD_FRAMING");
    std::uint8_t extra = 0;
    ssize_t tail_r = 0;
    do {
        tail_r = ::read(guard.fd, &extra, 1U);
    } while (tail_r < 0 && errno == EINTR);
    if (tail_r < 0) {
        throw UnitProofError("ERR_IO", "failed checking EOF on streaming proof file");
    }
    if (tail_r > 0) {
        throw UnitProofError("ERR_TRAILING_BYTES",
                             "unexpected trailing bytes after VLUEOF footer");
    }
    UnitByteReader ftr_r(ftr_raw, 40U);
    const UnitProofFooter footer =
        stmt.is_v13 ? UnitProofFooter::deserialize_v13(ftr_r)
                    : (stmt.is_v12 ? UnitProofFooter::deserialize_v12(ftr_r)
                                   : UnitProofFooter::deserialize_v11(ftr_r));
    ftr_r.expect_eof();

    session.finalize_and_check_v11(hdr.record_count, footer.transcript_digest);

    UnitVerifyResult res{};
    res.record_count = hdr.record_count;
    res.ipa_opening_count = session.ipa_opening_count();
    res.transcript_digest_hex = session.transcript().digest_hex();
    const std::int64_t t1_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count();
    res.verify_s = static_cast<double>(t1_ns - t0_ns) * 1e-9;
    return res;
}

UnitVerifyResult unit_verify_unit_proof_bytes(
    const std::vector<std::uint8_t>& statement_bytes,
    const std::vector<std::uint8_t>& proof_bytes,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    bool batch_ipa) {
    const std::int64_t t0_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count();
    if (is_v11_or_v12_statement_magic(statement_bytes.data(), statement_bytes.size())) {
        return UnitRecordVerifierSession::verify_v11_proof_bytes_internal(
            statement_bytes, proof_bytes, &G_col, &U_ipa, nullptr, nullptr, batch_ipa, t0_ns);
    }
    return UnitRecordVerifierSession::verify_unit_proof_bytes_internal(
        statement_bytes, proof_bytes, &G_col, &U_ipa, batch_ipa, t0_ns);
}

UnitVerifyResult unit_verify_unit_proof_files(
    const std::string& statement_path,
    const std::string& proof_path,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    bool batch_ipa) {
    const std::int64_t t0_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count();
    const std::vector<std::uint8_t> stmt_bytes = unit_read_file_bytes(statement_path);
    if (is_v11_or_v12_statement_magic(stmt_bytes.data(), stmt_bytes.size())) {
        return UnitRecordVerifierSession::verify_v11_proof_files_internal(
            stmt_bytes, proof_path, &G_col, &U_ipa, nullptr, nullptr, batch_ipa, t0_ns);
    }
    const std::vector<std::uint8_t> proof_bytes = unit_read_file_bytes(proof_path);
    return UnitRecordVerifierSession::verify_unit_proof_bytes_internal(
        stmt_bytes, proof_bytes, &G_col, &U_ipa, batch_ipa, t0_ns);
}

UnitVerifyResult unit_verify_unit_proof_bytes_auto_suite(
    const std::vector<std::uint8_t>& statement_bytes,
    const std::vector<std::uint8_t>& proof_bytes,
    bool batch_ipa,
    const UnitExternalVerifyInputs* ext_opt) {
    const std::int64_t t0_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count();
    if (is_v11_or_v12_statement_magic(statement_bytes.data(), statement_bytes.size())) {
        return UnitRecordVerifierSession::verify_v11_proof_bytes_internal(
            statement_bytes, proof_bytes, nullptr, nullptr, nullptr, ext_opt, batch_ipa, t0_ns);
    }
    if (ext_opt != nullptr && (ext_opt->has_base || ext_opt->has_dataset || ext_opt->has_bundle)) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "external commitment flags require VLUNIT v1.2 proof");
    }
    return UnitRecordVerifierSession::verify_unit_proof_bytes_internal(
        statement_bytes, proof_bytes, nullptr, nullptr, batch_ipa, t0_ns);
}

UnitVerifyResult unit_verify_unit_proof_files_auto_suite(
    const std::string& statement_path,
    const std::string& proof_path,
    bool batch_ipa,
    const UnitExternalVerifyInputs* ext_opt) {
    const std::int64_t t0_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count();
    const std::vector<std::uint8_t> stmt_bytes = unit_read_file_bytes(statement_path);
    if (is_v11_or_v12_statement_magic(stmt_bytes.data(), stmt_bytes.size())) {
        return UnitRecordVerifierSession::verify_v11_proof_files_internal(
            stmt_bytes, proof_path, nullptr, nullptr, nullptr, ext_opt, batch_ipa, t0_ns);
    }
    if (ext_opt != nullptr && (ext_opt->has_base || ext_opt->has_dataset || ext_opt->has_bundle)) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "external commitment flags require VLUNIT v1.2 proof");
    }
    const std::vector<std::uint8_t> proof_bytes = unit_read_file_bytes(proof_path);
    return UnitRecordVerifierSession::verify_unit_proof_bytes_internal(
        stmt_bytes, proof_bytes, nullptr, nullptr, batch_ipa, t0_ns);
}

}  // namespace verilora_unit
