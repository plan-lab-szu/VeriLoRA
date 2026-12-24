#include "unit-verifier-core.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_unit {
namespace {

UnitFr eval_poly_deg2(const UnitFr c[3], const UnitFr& x) noexcept {
    return fr_add(c[0], fr_mul(x, fr_add(c[1], fr_mul(x, c[2]))));
}

UnitFr eval_poly_deg3(const UnitFr c[4], const UnitFr& x) noexcept {
    return fr_add(c[0], fr_mul(x, fr_add(c[1], fr_mul(x, fr_add(c[2], fr_mul(x, c[3]))))));
}

UnitG1Affine g1_linear_comb(const std::vector<UnitG1Affine>& pts,
                            const std::vector<UnitFr>& scalars) {
    std::vector<UnitG1Affine> nz_pts;
    std::vector<UnitFr> nz_sc;
    nz_pts.reserve(pts.size());
    nz_sc.reserve(scalars.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        if (!fr_is_zero(scalars[i]) && !pts[i].infinity) {
            nz_pts.push_back(pts[i]);
            nz_sc.push_back(scalars[i]);
        }
    }
    if (nz_pts.empty()) return g1_infinity();
    return g1_msm(nz_pts, nz_sc);
}

void check_lookup_query_view_rule_v13(const UnitTensorView& query,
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

void check_lookup_mult_meta_v13(const UnitTensorView& mult,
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

void check_view_shape_for_opening_v13(const UnitTensorView& view,
                                      const UnitTensorMeta& meta,
                                      const UnitEvalContext& ctx,
                                      std::uint32_t& req_rows_out,
                                      std::uint32_t& req_cols_out,
                                      std::uint32_t& d_c_out,
                                      std::uint32_t& d_r_out,
                                      bool& is_flat_const_pad_out) {
    // Padding belongs to the source axes. In particular, transposing a
    // (1,N) row must move its zero-bit row coordinate to the column axis.
    // Re-padding the transposed logical shape would introduce a phantom bit.
    is_flat_const_pad_out = false;
    switch (view.view_mode) {
        case kViewDirect:
            req_rows_out = meta.logical_rows;
            req_cols_out = meta.logical_cols;
            break;
        case kViewRowBroadcast:
        case kViewColBroadcast:
            req_rows_out = view.param0;
            req_cols_out = view.param1;
            break;
        case kViewConstPad:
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
        case kViewHeadSlice:
            req_rows_out = ctx.seq_len;
            req_cols_out = ctx.head_dim;
            break;
        case kViewBhsSlice:
            req_rows_out = req_cols_out = ctx.seq_len;
            break;
        case kViewRowSelect:
            req_rows_out = view.param1;
            req_cols_out = meta.logical_cols;
            break;
        case kViewColSelect:
            req_rows_out = meta.logical_rows;
            req_cols_out = view.param1;
            break;
        default:
            throw UnitProofError("ERR_VIEW_MISMATCH", "unknown view_mode in REC_OPENING");
    }
    const bool folded = view.view_mode == kViewDirect &&
        meta.layout_kind == static_cast<std::uint8_t>(UnitLayoutKind::FlatFolded);
    const auto cols = unit_next_pow2_u32(req_cols_out);
    d_c_out = unit_log2_pow2(folded ? cols : std::max<std::uint32_t>(2U, cols));
    d_r_out = unit_log2_pow2(unit_next_pow2_u32(req_rows_out));
    if (view.is_transposed()) {
        std::swap(req_rows_out, req_cols_out);
        std::swap(d_r_out, d_c_out);
    }
}

}  // namespace

// ---- v1.3 Deserialization & Common Opening Helpers ----

UnitIpaProof UnitRecordVerifierSession::read_blind_claim_ipa_proof(
    UnitByteReader& r,
    std::size_t d) const {
    if (d == 0U || d > kUnitMaxIpaRounds) {
        throw UnitProofError("ERR_BOUNDS", "invalid blind-claim IPA round dimension");
    }
    const std::size_t bytes_needed = 160U + 192U * d;
    if (r.remaining() < bytes_needed) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated blind-claim IPA opening proof");
    }
    std::vector<std::uint8_t> raw(bytes_needed);
    r.read_bytes(raw.data(), bytes_needed, "ERR_RECORD_FRAMING");
    return unit_ipa_deserialize(raw.data(), raw.size(), d, true, true);
}

UnitBatchPoK2BaseProof UnitRecordVerifierSession::read_batch_pok2(UnitByteReader& r) const {
    std::uint8_t raw[UnitBatchPoK2BaseProof::kWireBytes];
    r.read_bytes(raw, sizeof(raw), "ERR_RECORD_FRAMING");
    return UnitBatchPoK2BaseProof::deserialize(raw, sizeof(raw));
}

UnitSchnorrHProof UnitRecordVerifierSession::read_schnorr_h(UnitByteReader& r) const {
    std::uint8_t raw[UnitSchnorrHProof::kWireBytes];
    r.read_bytes(raw, sizeof(raw), "ERR_RECORD_FRAMING");
    return UnitSchnorrHProof::deserialize(raw, sizeof(raw));
}

UnitPedersenMulProof UnitRecordVerifierSession::read_pedersen_mul(UnitByteReader& r) const {
    std::uint8_t raw[UnitPedersenMulProof::kWireBytes];
    r.read_bytes(raw, sizeof(raw), "ERR_RECORD_FRAMING");
    return UnitPedersenMulProof::deserialize(raw, sizeof(raw));
}

void UnitRecordVerifierSession::verify_blind_claim_registered_bytes(
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    std::uint32_t tid,
    const std::vector<UnitFr>& p_col,
    const std::vector<UnitFr>& p_row,
    const UnitG1Affine& C_claim,
    const UnitIpaProof& proof) {
    const UnitTensorDecl& decl = require_decl(tid);
    ++ipa_count_;
    if (batch_ipa_) {
        ipa_batch_.enqueue_blind_claim(fs_, prefix, target_bytes, target_len,
                                       false, tid, decl.row_commitments,
                                       p_col, p_row, C_claim, proof, true);
    } else {
        unit_ipa_verify_blind_claim(fs_, prefix, target_bytes, target_len,
                                    decl.row_commitments, p_col, p_row, C_claim,
                                    proof, G_col_, U_ipa_, H_blind_);
    }
}

void UnitRecordVerifierSession::verify_blind_claim_inline_bytes(
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    std::uint32_t inline_id,
    const std::vector<UnitFr>& p_col,
    const std::vector<UnitFr>& p_row,
    const UnitG1Affine& C_claim,
    const UnitIpaProof& proof) {
    const std::vector<UnitG1Affine>& rows = inline_rows_.at(inline_id);
    ++ipa_count_;
    if (batch_ipa_) {
        ipa_batch_.enqueue_blind_claim(fs_, prefix, target_bytes, target_len,
                                       true, inline_id, rows,
                                       p_col, p_row, C_claim, proof, true);
    } else {
        unit_ipa_verify_blind_claim(fs_, prefix, target_bytes, target_len,
                                    rows, p_col, p_row, C_claim,
                                    proof, G_col_, U_ipa_, H_blind_);
    }
}

void UnitRecordVerifierSession::verify_blind_claim_view(
    const std::string& prefix,
    const std::array<std::uint8_t, 48>& view48,
    std::uint32_t tid,
    const UnitResolvedViewOpening& res,
    const UnitG1Affine& C_view,
    UnitByteReader& pr) {
    if (fr_is_zero(res.scale)) {
        const UnitG1Affine D = g1_linear_comb(
            {C_view, U_ipa_}, {fr_one(), fr_neg(res.addend)});
        const UnitSchnorrHProof sch = read_schnorr_h(pr);
        unit_zk_verify_schnorr_h(fs_, prefix + ".deg0", D, sch, U_ipa_, H_blind_, zk_batch_ptr());
        return;
    }
    UnitG1Affine C_raw = C_view;
    if (res.scale != fr_one() || !fr_is_zero(res.addend)) {
        const UnitFr inv_s = fr_inv(res.scale);
        C_raw = g1_linear_comb(
            {C_view, U_ipa_}, {inv_s, fr_neg(fr_mul(inv_s, res.addend))});
    }
    const UnitIpaProof open = read_blind_claim_ipa_proof(pr, res.p_col.size());
    verify_blind_claim_registered_bytes(
        prefix, view48.data(), view48.size(), tid, res.p_col, res.p_row, C_raw, open);
}

void UnitRecordVerifierSession::verify_mask_combined_opening(
    const std::string& prefix,
    const UnitG1Affine& C_g,
    const UnitG1Affine& C_h,
    const UnitG1Affine& C_gr,
    UnitMaskKind kind,
    std::uint32_t num_vars,
    std::uint32_t degree,
    const std::vector<UnitFr>& eq_u,
    const std::vector<UnitFr>& r,
    UnitByteReader& pr) {
    const std::vector<UnitFr> etas = fs_.challenge(prefix + ".eta", 2U);
    const UnitFr& eta1 = etas[0];
    const UnitFr& eta2 = etas[1];
    const std::vector<UnitFr> wh = UnitZkMaskPoly::weights_h(kind, num_vars, degree, eq_u);
    const std::vector<UnitFr> wr = UnitZkMaskPoly::weights_r(num_vars, degree, r);
    const std::vector<UnitFr> wcomb = UnitZkMaskPoly::combine_weights(eta1, wh, eta2, wr);
    const UnitG1Affine C_comb = g1_linear_comb({C_h, C_gr}, {eta1, eta2});
    const std::size_t d_mask = UnitZkMaskPoly::padded_log2(num_vars, degree);
    const UnitIpaProof open_m = read_blind_claim_ipa_proof(pr, d_mask);

    const std::uint32_t inline_id = static_cast<std::uint32_t>(inline_rows_.size());
    inline_rows_.push_back(std::vector<UnitG1Affine>{C_g});
    ++ipa_count_;
    static const char kMaskTag[] = "zk.mask.poly";
    if (batch_ipa_) {
        ipa_batch_.enqueue_blind_claim_vec(
            fs_, prefix + ".open", reinterpret_cast<const std::uint8_t*>(kMaskTag),
            sizeof(kMaskTag) - 1U, inline_id, C_g, wcomb, C_comb, open_m, true);
    } else {
        unit_ipa_verify_blind_claim_vec(
            fs_, prefix + ".open", reinterpret_cast<const std::uint8_t*>(kMaskTag),
            sizeof(kMaskTag) - 1U, C_g, wcomb, C_comb, open_m, G_col_, U_ipa_, H_blind_);
    }
}

// ---- 0x02 REC_OPENING (v1.3) ----

void UnitRecordVerifierSession::verify_opening_v13(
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
        throw UnitProofError("ERR_VIEW_MISMATCH", "REC_OPENING cannot target public sentinel");
    }
    const UnitTensorDecl& decl = require_decl(view.tensor_id);
    std::uint32_t req_r = 0, req_c = 0, d_c = 0, d_r = 0;
    bool is_flat_cp = false;
    check_view_shape_for_opening_v13(view, decl.meta, eval_ctx_, req_r, req_c, d_c, d_r, is_flat_cp);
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
    const UnitG1Affine C_v = pr.read_g1();
    const UnitBatchPoK2BaseProof pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "open.pok", {C_v}, pok, U_ipa_, H_blind_, zk_batch_ptr());
    verify_blind_claim_view("open", v48, view.tensor_id, res, C_v, pr);
}

// ---- 0x03 REC_AFFINE_EQUAL (v1.3) ----

void UnitRecordVerifierSession::verify_affine_body_v13(
    UnitByteReader& pr,
    const std::string& prefix,
    const std::uint32_t* exp_rows,
    const std::uint32_t* exp_cols,
    const UnitFr* exp_const,
    const std::vector<UnitAffineTermSpec>* exp_terms) {
    const std::uint32_t M = pr.read_u32();
    const std::uint32_t N = pr.read_u32();
    const std::uint16_t term_count = pr.read_u16();
    const std::uint16_t reserved_zero = pr.read_u16();
    if (reserved_zero != 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "REC_AFFINE_EQUAL reserved_zero != 0");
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
    std::size_t priv_count = 0U;
    for (std::uint16_t i = 0; i < term_count; ++i) {
        v48s[i] = terms[i].view.encode48();
        UnitByteWriter tw;
        tw.write_fr(terms[i].coeff);
        tw.write_bytes(v48s[i].data(), v48s[i].size());
        fs_.absorb(prefix + "aff.term." + std::to_string(i), tw.buf.data(), tw.buf.size());
        if (!terms[i].view.is_public_sentinel()) ++priv_count;
    }

    const std::vector<UnitFr> u = fs_.challenge(prefix + "aff.u", d_c + d_r);
    const std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());

    const std::vector<UnitG1Affine> priv_commits =
        priv_count > 0U ? pr.read_g1_batch(priv_count) : std::vector<UnitG1Affine>{};
    if (priv_count > 0U) {
        const UnitBatchPoK2BaseProof pok = read_batch_pok2(pr);
        unit_zk_verify_batch_pok2(fs_, prefix + "aff.pok", priv_commits, pok,
                                  U_ipa_, H_blind_, zk_batch_ptr());
    }

    const UnitFr chi_D = fr_mul(unit_eval_prefix_indicator(M, u_r),
                                unit_eval_prefix_indicator(N, u_c));
    UnitFr pub_acc = fr_mul(const_term, chi_D);

    std::vector<UnitG1Affine> lin_pts;
    std::vector<UnitFr> lin_sc;
    lin_pts.reserve(priv_count + 1U);
    lin_sc.reserve(priv_count + 1U);

    std::size_t pi = 0U;
    for (std::uint16_t i = 0; i < term_count; ++i) {
        if (terms[i].view.is_public_sentinel()) {
            const UnitFr v_pub = unit_eval_public_sentinel_ctx(
                tables_, eval_ctx_, terms[i].view.tensor_id, M, N, u_c, u_r);
            pub_acc = fr_add(pub_acc, fr_mul(terms[i].coeff, v_pub));
        } else {
            const UnitTensorDecl& decl = require_decl(terms[i].view.tensor_id);
            const UnitResolvedViewOpening res = unit_resolve_view_opening_ctx(
                terms[i].view, decl.meta, M, N, u_c, u_r, eval_ctx_);
            const UnitG1Affine& C_i = priv_commits[pi++];
            verify_blind_claim_view(prefix + "aff.t." + std::to_string(i),
                                    v48s[i], terms[i].view.tensor_id, res, C_i, pr);
            lin_pts.push_back(C_i);
            lin_sc.push_back(terms[i].coeff);
        }
    }
    if (priv_count == 0U) {
        if (!fr_is_zero(pub_acc)) {
            throw UnitProofError("ERR_AFFINE_MISMATCH",
                                 "REC_AFFINE_EQUAL public-only evaluation mismatch");
        }
        return;
    }
    if (!fr_is_zero(pub_acc)) {
        lin_pts.push_back(U_ipa_);
        lin_sc.push_back(pub_acc);
    }
    const UnitG1Affine D = g1_linear_comb(lin_pts, lin_sc);
    const UnitSchnorrHProof sch = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, prefix + "aff.lin", D, sch, U_ipa_, H_blind_, zk_batch_ptr());
}

// ---- 0x04 REC_TRANSPOSE (v1.3) ----

void UnitRecordVerifierSession::verify_transpose_v13(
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

    const auto cs = pr.read_g1_batch(2U);
    const UnitBatchPoK2BaseProof pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "tr.pok", cs, pok, U_ipa_, H_blind_, zk_batch_ptr());
    verify_blind_claim_view("tr.a", va48, a.tensor_id, res_a, cs[0], pr);
    verify_blind_claim_view("tr.b", vb48, b.tensor_id, res_b, cs[1], pr);

    const UnitG1Affine D = g1_linear_comb({cs[0], cs[1]}, {fr_one(), fr_neg(fr_one())});
    const UnitSchnorrHProof sch = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "tr.eq", D, sch, U_ipa_, H_blind_, zk_batch_ptr());
}

// ---- 0x05 REC_ROPE_PAIR_PERM (v1.3) ----

void UnitRecordVerifierSession::verify_rope_pair_perm_v13(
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
        throw UnitProofError("ERR_VIEW_MISMATCH", "invalid REC_ROPE_PAIR_PERM dims or views");
    }
    if (srec != nullptr) {
        if (num_th != srec->num_tokens_heads ||
            half_hd != srec->half_hd ||
            in_v != srec->perm_in || pair_v != srec->perm_paired) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD", "REC_ROPE_PAIR_PERM schedule mismatch");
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
        const std::uint64_t phys_e = static_cast<std::uint64_t>(m.phys_rows) * m.phys_cols;
        const std::uint64_t log_e = static_cast<std::uint64_t>(m.logical_rows) * m.logical_cols;
        if (phys_e != expected_elems || log_e != expected_elems) {
            throw UnitProofError("ERR_VIEW_MISMATCH", "REC_ROPE_PAIR_PERM tensor size mismatch");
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

    std::vector<UnitFr> p_in, p_pair;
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
    const std::vector<UnitFr> p_col_in(p_in.begin(), p_in.begin() + static_cast<std::ptrdiff_t>(dc_in));
    const std::vector<UnitFr> p_row_in(p_in.begin() + static_cast<std::ptrdiff_t>(dc_in), p_in.end());
    const std::vector<UnitFr> p_col_pr(p_pair.begin(), p_pair.begin() + static_cast<std::ptrdiff_t>(dc_pr));
    const std::vector<UnitFr> p_row_pr(p_pair.begin() + static_cast<std::ptrdiff_t>(dc_pr), p_pair.end());

    const auto cs = pr.read_g1_batch(2U);
    const UnitBatchPoK2BaseProof pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "rope.pok", cs, pok, U_ipa_, H_blind_, zk_batch_ptr());

    const UnitIpaProof open_in = read_blind_claim_ipa_proof(pr, dc_in);
    const UnitIpaProof open_pr = read_blind_claim_ipa_proof(pr, dc_pr);
    verify_blind_claim_registered_bytes("rope.in", vin48.data(), vin48.size(),
                                        in_v.tensor_id, p_col_in, p_row_in, cs[0], open_in);
    verify_blind_claim_registered_bytes("rope.pair", vpr48.data(), vpr48.size(),
                                        pair_v.tensor_id, p_col_pr, p_row_pr, cs[1], open_pr);

    const UnitG1Affine D = g1_linear_comb({cs[0], cs[1]}, {fr_one(), fr_neg(fr_one())});
    const UnitSchnorrHProof sch = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "rope.eq", D, sch, U_ipa_, H_blind_, zk_batch_ptr());
}

// ---- 0x06 REC_HADAMARD (v1.3) ----

void UnitRecordVerifierSession::verify_hadamard_v13(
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

    const bool out_pub = out_v.is_public_sentinel();
    UnitG1Affine C_y{};
    UnitFr y_pub{};
    if (out_pub) {
        y_pub = unit_eval_public_sentinel_ctx(tables_, eval_ctx_, out_v.tensor_id, M, N, u_c, u_r);
    } else {
        C_y = pr.read_g1();
    }
    const auto mask_init_pts = pr.read_g1_batch(2U);
    const UnitG1Affine& C_g = mask_init_pts[0];
    const UnitG1Affine& C_h = mask_init_pts[1];
    fs_.absorb_g1_aff96("had.mask.cg", C_g);

    const std::vector<UnitG1Affine> init_pok_cs =
        out_pub ? std::vector<UnitG1Affine>{C_h} : std::vector<UnitG1Affine>{C_y, C_h};
    const UnitBatchPoK2BaseProof init_pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "had.init.pok", init_pok_cs, init_pok,
                              U_ipa_, H_blind_, zk_batch_ptr());

    const UnitFr rho = fs_.challenge_one("had.rho");
    if (fr_is_zero(rho)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "REC_HADAMARD mask challenge rho == 0");
    }

    const UnitFr s_0 = pr.read_fr();
    fs_.absorb_fr("had.s0", s_0);
    const UnitG1Affine D_0 = out_pub
        ? g1_linear_comb({C_h, U_ipa_}, {rho, fr_sub(y_pub, s_0)})
        : g1_linear_comb({C_y, C_h, U_ipa_}, {fr_one(), rho, fr_neg(s_0)});
    const UnitSchnorrHProof init_lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "had.init.lin", D_0, init_lin, U_ipa_, H_blind_, zk_batch_ptr());

    if (pr.remaining() < static_cast<std::size_t>(d) * 96U + 32U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated REC_HADAMARD v1.3 rounds");
    }
    std::vector<std::array<UnitFr, 3>> rounds(d);
    for (std::uint32_t i = 0; i < d; ++i) {
        for (int j = 0; j < 3; ++j) rounds[i][j] = pr.read_fr();
    }
    const UnitFr s_f = pr.read_fr();

    UnitFr cur = s_0;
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
                                 "REC_HADAMARD v1.3 round " + std::to_string(i) + " failed");
        }
        const std::vector<UnitFr> rv(rounds[i].begin(), rounds[i].end());
        fs_.absorb_fr_vec("had.round." + std::to_string(i), rv);
        v[idx] = fs_.challenge_one("had.v." + std::to_string(i));
        cur = eval_poly_deg2(rounds[i].data(), v[idx]);
    }
    fs_.absorb_fr("had.sf", s_f);
    if (cur != s_f) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL", "REC_HADAMARD v1.3 cur != s_f");
    }

    const std::vector<UnitFr> v_c(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> v_r(v.begin() + static_cast<std::ptrdiff_t>(d_c), v.end());
    const bool l_pub = left_v.is_public_sentinel();
    const bool r_pub = right_v.is_public_sentinel();
    const bool both_priv = (!l_pub && !r_pub);

    const std::size_t n_term_pts = 1U + (l_pub ? 0U : 1U) + (r_pub ? 0U : 1U) + (both_priv ? 1U : 0U);
    const auto tpts = pr.read_g1_batch(n_term_pts);
    std::size_t ti = 0U;
    const UnitG1Affine C_gr = tpts[ti++];
    UnitG1Affine C_l{}, C_r{}, C_prod{};
    if (!l_pub) C_l = tpts[ti++];
    if (!r_pub) C_r = tpts[ti++];
    if (both_priv) C_prod = tpts[ti++];

    std::vector<UnitG1Affine> term_pok_cs = {C_gr};
    if (!l_pub && r_pub) term_pok_cs.push_back(C_l);
    if (l_pub && !r_pub) term_pok_cs.push_back(C_r);
    const UnitBatchPoK2BaseProof term_pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "had.term.pok", term_pok_cs, term_pok,
                              U_ipa_, H_blind_, zk_batch_ptr());
    if (both_priv) {
        const UnitPedersenMulProof mulp = read_pedersen_mul(pr);
        unit_zk_verify_pedersen_mul(fs_, "had.term.mul", C_l, C_r, C_prod, mulp,
                                    U_ipa_, H_blind_, zk_batch_ptr());
    }

    verify_mask_combined_opening("had.mask", C_g, C_h, C_gr,
                                 UnitMaskKind::EqWeighted, d, 2U, u, v, pr);

    if (!out_pub) {
        const UnitTensorDecl& decl_o = require_decl(out_v.tensor_id);
        const UnitResolvedViewOpening res_o =
            unit_resolve_view_opening_ctx(out_v, decl_o.meta, M, N, u_c, u_r, eval_ctx_);
        verify_blind_claim_view("had.open.out", vo48, out_v.tensor_id, res_o, C_y, pr);
    }
    UnitFr v_l_pub{}, v_r_pub{};
    if (l_pub) {
        v_l_pub = unit_eval_public_sentinel_ctx(tables_, eval_ctx_, left_v.tensor_id, M, N, v_c, v_r);
    } else {
        const UnitTensorDecl& decl_l = require_decl(left_v.tensor_id);
        const UnitResolvedViewOpening res_l =
            unit_resolve_view_opening_ctx(left_v, decl_l.meta, M, N, v_c, v_r, eval_ctx_);
        verify_blind_claim_view("had.open.left", vl48, left_v.tensor_id, res_l, C_l, pr);
    }
    if (r_pub) {
        v_r_pub = unit_eval_public_sentinel_ctx(tables_, eval_ctx_, right_v.tensor_id, M, N, v_c, v_r);
    } else {
        const UnitTensorDecl& decl_r = require_decl(right_v.tensor_id);
        const UnitResolvedViewOpening res_r =
            unit_resolve_view_opening_ctx(right_v, decl_r.meta, M, N, v_c, v_r, eval_ctx_);
        verify_blind_claim_view("had.open.right", vr48, right_v.tensor_id, res_r, C_r, pr);
    }

    UnitG1Affine D_f{};
    if (both_priv) {
        D_f = g1_linear_comb({C_prod, C_gr, U_ipa_}, {fr_one(), rho, fr_neg(s_f)});
    } else if (!l_pub && r_pub) {
        D_f = g1_linear_comb({C_l, C_gr, U_ipa_}, {v_r_pub, rho, fr_neg(s_f)});
    } else if (l_pub && !r_pub) {
        D_f = g1_linear_comb({C_r, C_gr, U_ipa_}, {v_l_pub, rho, fr_neg(s_f)});
    } else {
        D_f = g1_linear_comb({C_gr, U_ipa_}, {rho, fr_sub(fr_mul(v_l_pub, v_r_pub), s_f)});
    }
    const UnitSchnorrHProof term_lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "had.term.lin", D_f, term_lin, U_ipa_, H_blind_, zk_batch_ptr());
}

// ---- 0x0C REC_MASK_ZERO (v1.3) ----

void UnitRecordVerifierSession::verify_mask_zero_v13(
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

    const auto vt48 = target.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(M);
    meta_w.write_u32(N);
    meta_w.write_bytes(vt48.data(), vt48.size());
    fs_.absorb("mz.meta", meta_w.buf.data(), meta_w.buf.size());

    const std::vector<UnitFr> u = fs_.challenge("mz.u", d);
    const std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());

    const auto init_pts = pr.read_g1_batch(3U);
    const UnitG1Affine& C_y = init_pts[0];
    const UnitG1Affine& C_g = init_pts[1];
    const UnitG1Affine& C_h = init_pts[2];
    fs_.absorb_g1_aff96("mz.mask.cg", C_g);

    const UnitBatchPoK2BaseProof init_pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "mz.init.pok", {C_y, C_h}, init_pok,
                              U_ipa_, H_blind_, zk_batch_ptr());

    const UnitFr rho = fs_.challenge_one("mz.rho");
    if (fr_is_zero(rho)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "REC_MASK_ZERO rho == 0");
    }
    const UnitFr s_0 = pr.read_fr();
    fs_.absorb_fr("mz.s0", s_0);
    const UnitG1Affine D_0 = g1_linear_comb({C_y, C_h, U_ipa_}, {fr_one(), rho, fr_neg(s_0)});
    const UnitSchnorrHProof init_lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "mz.init.lin", D_0, init_lin, U_ipa_, H_blind_, zk_batch_ptr());

    if (pr.remaining() < static_cast<std::size_t>(d) * 96U + 32U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated REC_MASK_ZERO v1.3 rounds");
    }
    std::vector<std::array<UnitFr, 3>> rounds(d);
    for (std::uint32_t i = 0; i < d; ++i) {
        for (int j = 0; j < 3; ++j) rounds[i][j] = pr.read_fr();
    }
    const UnitFr s_f = pr.read_fr();

    UnitFr cur = s_0;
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
                                 "REC_MASK_ZERO v1.3 round " + std::to_string(i) + " failed");
        }
        const std::vector<UnitFr> rv(rounds[i].begin(), rounds[i].end());
        fs_.absorb_fr_vec("mz.round." + std::to_string(i), rv);
        v[idx] = fs_.challenge_one("mz.v." + std::to_string(i));
        cur = eval_poly_deg2(rounds[i].data(), v[idx]);
    }
    fs_.absorb_fr("mz.sf", s_f);
    if (cur != s_f) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL", "REC_MASK_ZERO v1.3 cur != s_f");
    }

    const auto tpts = pr.read_g1_batch(2U);
    const UnitG1Affine& C_gr = tpts[0];
    const UnitG1Affine& C_in = tpts[1];
    const UnitBatchPoK2BaseProof term_pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "mz.term.pok", {C_gr, C_in}, term_pok,
                              U_ipa_, H_blind_, zk_batch_ptr());

    verify_mask_combined_opening("mz.mask", C_g, C_h, C_gr,
                                 UnitMaskKind::EqWeighted, d, 2U, u, v, pr);

    const std::vector<UnitFr> v_c(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> v_r(v.begin() + static_cast<std::ptrdiff_t>(d_c), v.end());
    const UnitTensorDecl& decl = require_decl(target.tensor_id);
    const UnitResolvedViewOpening res_out =
        unit_resolve_view_opening_ctx(target, decl.meta, M, N, u_c, u_r, eval_ctx_);
    const UnitResolvedViewOpening res_in =
        unit_resolve_view_opening_ctx(target, decl.meta, M, N, v_c, v_r, eval_ctx_);
    verify_blind_claim_view("mz.open.out", vt48, target.tensor_id, res_out, C_y, pr);
    verify_blind_claim_view("mz.open.in", vt48, target.tensor_id, res_in, C_in, pr);

    const UnitFr v_mask = fr_mul(unit_eval_prefix_indicator(N, v_c),
                                 unit_eval_prefix_indicator(M, v_r));
    const UnitG1Affine D_f = g1_linear_comb({C_in, C_gr, U_ipa_}, {v_mask, rho, fr_neg(s_f)});
    const UnitSchnorrHProof term_lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "mz.term.lin", D_f, term_lin, U_ipa_, H_blind_, zk_batch_ptr());
}

// ---- 0x07 REC_MATMUL (v1.3) ----

void UnitRecordVerifierSession::verify_matmul_v13(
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

    const std::uint32_t c_req_r = (n == 1U) ? 1U : m;
    const std::uint32_t c_req_c = (n == 1U) ? m : n;
    const std::vector<UnitFr>& c_ucol = (n == 1U) ? u_batch : u_out;
    const std::vector<UnitFr> empty_u;
    const std::vector<UnitFr>& c_urow = (n == 1U) ? empty_u : u_batch;

    const bool c_pub = c_v.is_public_sentinel();
    UnitG1Affine C_y{};
    UnitFr y_pub{};
    if (c_pub) {
        y_pub = unit_eval_public_sentinel_ctx(
            tables_, eval_ctx_, c_v.tensor_id, c_req_r, c_req_c, c_ucol, c_urow);
    } else {
        C_y = pr.read_g1();
    }
    const auto mask_init_pts = pr.read_g1_batch(2U);
    const UnitG1Affine& C_g = mask_init_pts[0];
    const UnitG1Affine& C_h = mask_init_pts[1];
    fs_.absorb_g1_aff96("mm.mask.cg", C_g);

    const std::vector<UnitG1Affine> init_pok_cs =
        c_pub ? std::vector<UnitG1Affine>{C_h} : std::vector<UnitG1Affine>{C_y, C_h};
    const UnitBatchPoK2BaseProof init_pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "mm.init.pok", init_pok_cs, init_pok,
                              U_ipa_, H_blind_, zk_batch_ptr());

    const UnitFr rho = fs_.challenge_one("mm.rho");
    if (fr_is_zero(rho)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "REC_MATMUL rho == 0");
    }
    const UnitFr s_0 = pr.read_fr();
    fs_.absorb_fr("mm.s0", s_0);
    const UnitG1Affine D_0 = c_pub
        ? g1_linear_comb({C_h, U_ipa_}, {rho, fr_sub(y_pub, s_0)})
        : g1_linear_comb({C_y, C_h, U_ipa_}, {fr_one(), rho, fr_neg(s_0)});
    const UnitSchnorrHProof init_lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "mm.init.lin", D_0, init_lin, U_ipa_, H_blind_, zk_batch_ptr());

    if (pr.remaining() < static_cast<std::size_t>(d_k) * 96U + 32U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated REC_MATMUL v1.3 rounds");
    }
    std::vector<std::array<UnitFr, 3>> rounds(d_k);
    for (std::uint32_t i = 0; i < d_k; ++i) {
        for (int j = 0; j < 3; ++j) rounds[i][j] = pr.read_fr();
    }
    const UnitFr s_f = pr.read_fr();

    UnitFr cur = s_0;
    std::vector<UnitFr> u_k(d_k);
    for (std::uint32_t i = 0; i < d_k; ++i) {
        const std::uint32_t idx = d_k - 1U - i;
        const UnitFr p0 = rounds[i][0];
        const UnitFr p1 = fr_add(fr_add(rounds[i][0], rounds[i][1]), rounds[i][2]);
        if (cur != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "REC_MATMUL v1.3 round " + std::to_string(i) + " failed");
        }
        const std::vector<UnitFr> rv(rounds[i].begin(), rounds[i].end());
        fs_.absorb_fr_vec("mm.round." + std::to_string(i), rv);
        u_k[idx] = fs_.challenge_one("mm.uk." + std::to_string(i));
        cur = eval_poly_deg2(rounds[i].data(), u_k[idx]);
    }
    fs_.absorb_fr("mm.sf", s_f);
    if (cur != s_f) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL", "REC_MATMUL v1.3 cur != s_f");
    }

    const bool b_pub = b_v.is_public_sentinel();
    const std::size_t n_term_pts = b_pub ? 2U : 4U;  // {C_gr, C_a} or {C_gr, C_a, C_b, C_prod}
    const auto tpts = pr.read_g1_batch(n_term_pts);
    const UnitG1Affine& C_gr = tpts[0];
    const UnitG1Affine& C_a = tpts[1];
    UnitG1Affine C_b{}, C_prod{};
    if (!b_pub) {
        C_b = tpts[2];
        C_prod = tpts[3];
    }

    const std::vector<UnitG1Affine> term_pok_cs =
        b_pub ? std::vector<UnitG1Affine>{C_gr, C_a} : std::vector<UnitG1Affine>{C_gr};
    const UnitBatchPoK2BaseProof term_pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "mm.term.pok", term_pok_cs, term_pok,
                              U_ipa_, H_blind_, zk_batch_ptr());
    if (!b_pub) {
        const UnitPedersenMulProof mulp = read_pedersen_mul(pr);
        unit_zk_verify_pedersen_mul(fs_, "mm.term.mul", C_a, C_b, C_prod, mulp,
                                    U_ipa_, H_blind_, zk_batch_ptr());
    }

    verify_mask_combined_opening("mm.mask", C_g, C_h, C_gr,
                                 UnitMaskKind::Plain, d_k, 2U, {}, u_k, pr);

    if (!c_pub) {
        const UnitTensorDecl& decl_c = require_decl(c_v.tensor_id);
        const UnitResolvedViewOpening res_c = unit_resolve_view_opening_ctx(
            c_v, decl_c.meta, c_req_r, c_req_c, c_ucol, c_urow, eval_ctx_);
        verify_blind_claim_view("mm.open.c", vc48, c_v.tensor_id, res_c, C_y, pr);
    }

    const UnitTensorDecl& decl_a = require_decl(a_v.tensor_id);
    const UnitResolvedViewOpening res_a =
        unit_resolve_view_opening_ctx(a_v, decl_a.meta, m, k, u_k, u_batch, eval_ctx_);
    verify_blind_claim_view("mm.open.a", va48, a_v.tensor_id, res_a, C_a, pr);

    UnitG1Affine D_f{};
    if (b_pub) {
        const UnitFr v_b_pub =
            (n == 1U)
                ? unit_eval_public_sentinel_ctx(tables_, eval_ctx_, b_v.tensor_id, k, 1U, empty_u, u_k)
                : unit_eval_public_sentinel_ctx(tables_, eval_ctx_, b_v.tensor_id, k, n, u_out, u_k);
        D_f = g1_linear_comb({C_a, C_gr, U_ipa_}, {v_b_pub, rho, fr_neg(s_f)});
    } else {
        const UnitTensorDecl& decl_b = require_decl(b_v.tensor_id);
        const UnitResolvedViewOpening res_b =
            (n == 1U)
                ? unit_resolve_view_opening_ctx(b_v, decl_b.meta, 1U, k, u_k, empty_u, eval_ctx_)
                : unit_resolve_view_opening_ctx(b_v, decl_b.meta, k, n, u_out, u_k, eval_ctx_);
        verify_blind_claim_view("mm.open.b", vb48, b_v.tensor_id, res_b, C_b, pr);
        D_f = g1_linear_comb({C_prod, C_gr, U_ipa_}, {fr_one(), rho, fr_neg(s_f)});
    }
    const UnitSchnorrHProof term_lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "mm.term.lin", D_f, term_lin, U_ipa_, H_blind_, zk_batch_ptr());
}

// ---- 0x08 REC_LOOKUP_RANGE (v1.3) ----

void UnitRecordVerifierSession::verify_lookup_range_body_v13(
    UnitByteReader& pr,
    const std::string& prefix,
    const std::uint32_t* exp_query_D,
    const std::uint32_t* exp_table_N,
    const std::int32_t* exp_table_low,
    const UnitTensorView* exp_query,
    const UnitTensorView* exp_mult) {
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
    check_lookup_query_view_rule_v13(q_v, decl_q.meta, query_D, table_N,
                                     fr_zero(), "REC_LOOKUP_RANGE");
    if (q_v.view_mode == kViewConstPad) {
        const std::int64_t high_excl =
            static_cast<std::int64_t>(table_low) + static_cast<std::int64_t>(table_N);
        if (table_low > 0 || high_excl <= 0) {
            throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                                 "padded range table must include 0");
        }
    }
    check_lookup_mult_meta_v13(m_v, decl_m.meta, table_N);

    const std::uint32_t K = unit_log2_pow2(query_D);
    const std::uint32_t n = unit_log2_pow2(table_N);
    const std::uint32_t inv_c = std::min<std::uint32_t>(query_D, kUnitMaxPhysCols);
    const std::uint32_t inv_r = query_D / inv_c;
    const std::uint32_t d_inv_c = unit_log2_pow2(inv_c);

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
    for (std::uint32_t r = 0; r < inv_r; ++r) {
        fs_.absorb_g1_aff96(prefix + "lu.inv." + std::to_string(r), inv_rows[r]);
    }
    const std::uint32_t inline_id = static_cast<std::uint32_t>(inline_rows_.size());
    inline_rows_.push_back(std::move(inv_rows));

    const UnitFr alpha = fs_.challenge_one(prefix + "lu.alpha");
    const std::vector<UnitFr> u = fs_.challenge(prefix + "lu.u", K);
    const UnitFr alpha_sq_init = fr_sqr(alpha);
    const UnitFr y_pub = fr_add(alpha, alpha_sq_init);

    const auto mask_init = pr.read_g1_batch(2U);
    const UnitG1Affine& C_g = mask_init[0];
    const UnitG1Affine& C_h = mask_init[1];
    fs_.absorb_g1_aff96(prefix + "lu.mask.cg", C_g);
    const UnitBatchPoK2BaseProof init_pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, prefix + "lu.init.pok", {C_h}, init_pok,
                              U_ipa_, H_blind_, zk_batch_ptr());

    const UnitFr rho = fs_.challenge_one(prefix + "lu.rho");
    if (fr_is_zero(rho)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "REC_LOOKUP_RANGE rho == 0");
    }
    const UnitFr s_0 = pr.read_fr();
    fs_.absorb_fr(prefix + "lu.s0", s_0);
    const UnitG1Affine D_0 = g1_linear_comb({C_h, U_ipa_}, {rho, fr_sub(y_pub, s_0)});
    const UnitSchnorrHProof init_lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, prefix + "lu.init.lin", D_0, init_lin,
                             U_ipa_, H_blind_, zk_batch_ptr());

    if (pr.remaining() < static_cast<std::size_t>(K) * 128U + 32U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated REC_LOOKUP_RANGE v1.3 rounds");
    }
    std::vector<std::array<UnitFr, 4>> rounds(K);
    for (std::uint32_t i = 0; i < K; ++i) {
        for (int j = 0; j < 4; ++j) rounds[i][j] = pr.read_fr();
    }
    const UnitFr s_f = pr.read_fr();

    UnitFr cur = s_0;
    const std::uint32_t d1 = K - n;
    const std::uint32_t d2 = n;
    std::vector<UnitFr> v1(d1), v2(d2);
    for (std::uint32_t i = 0; i < K; ++i) {
        const UnitFr p0 = rounds[i][0];
        const UnitFr p1 = fr_add(fr_add(rounds[i][0], rounds[i][1]),
                                 fr_add(rounds[i][2], rounds[i][3]));
        if (cur != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "REC_LOOKUP_RANGE v1.3 round " + std::to_string(i) + " failed");
        }
        const std::vector<UnitFr> rv(rounds[i].begin(), rounds[i].end());
        fs_.absorb_fr_vec(prefix + "lu.round." + std::to_string(i), rv);
        const UnitFr ch = fs_.challenge_one(prefix + "lu.v." + std::to_string(i));
        if (i < d1) v1[d1 - 1U - i] = ch;
        else v2[d2 - 1U - (i - d1)] = ch;
        cur = eval_poly_deg3(rounds[i].data(), ch);
    }
    fs_.absorb_fr(prefix + "lu.sf", s_f);
    if (cur != s_f) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL", "REC_LOOKUP_RANGE v1.3 cur != s_f");
    }

    std::vector<UnitFr> v_full;
    v_full.reserve(K);
    v_full.insert(v_full.end(), v2.begin(), v2.end());
    v_full.insert(v_full.end(), v1.begin(), v1.end());

    // Terminal scalar commitments: {C_gr, C_A, C_m, C_AS, C_q}.
    const auto tpts = pr.read_g1_batch(5U);
    const UnitG1Affine& C_gr = tpts[0];
    const UnitG1Affine& C_A = tpts[1];
    const UnitG1Affine& C_m = tpts[2];
    const UnitG1Affine& C_AS = tpts[3];
    const UnitG1Affine& C_q = tpts[4];

    const UnitBatchPoK2BaseProof term_pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, prefix + "lu.term.pok", {C_gr, C_m}, term_pok,
                              U_ipa_, H_blind_, zk_batch_ptr());
    const UnitPedersenMulProof mulp = read_pedersen_mul(pr);
    unit_zk_verify_pedersen_mul(fs_, prefix + "lu.term.mul", C_A, C_q, C_AS, mulp,
                                U_ipa_, H_blind_, zk_batch_ptr());

    verify_mask_combined_opening(prefix + "lu.mask", C_g, C_h, C_gr,
                                 UnitMaskKind::Plain, K, 3U, {}, v_full, pr);

    const UnitResolvedViewOpening res_q =
        unit_resolve_flat_view_opening_ctx(q_v, decl_q.meta, v_full, eval_ctx_);
    const std::vector<UnitFr> p_inv_col(
        v_full.begin(), v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c));
    const std::vector<UnitFr> p_inv_row(
        v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c), v_full.end());
    const UnitResolvedViewOpening res_m =
        unit_resolve_flat_view_opening_ctx(m_v, decl_m.meta, v2, eval_ctx_);

    verify_blind_claim_view(prefix + "lu.open.q", vq48, q_v.tensor_id, res_q, C_q, pr);
    const UnitIpaProof open_inv = read_blind_claim_ipa_proof(pr, p_inv_col.size());
    static const char kInlineTag[] = "inline.inv";
    verify_blind_claim_inline_bytes(prefix + "lu.open.inv",
                                    reinterpret_cast<const std::uint8_t*>(kInlineTag),
                                    sizeof(kInlineTag) - 1U, inline_id,
                                    p_inv_col, p_inv_row, C_A, open_inv);
    verify_blind_claim_view(prefix + "lu.open.m", vm48, m_v.tensor_id, res_m, C_m, pr);

    const UnitLookupTableEval teval = unit_eval_range_table(table_low, table_N, beta, v2);
    const UnitFr a1 = fr_mul(alpha, unit_eval_eq(u, v_full));
    const std::vector<UnitFr> u_low(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(n));
    const UnitFr a2 = fr_mul(alpha_sq_init, unit_eval_eq(u_low, v2));
    const UnitFr r_ratio = fr_mul(fr_from_u64(table_N), fr_inv(fr_from_u64(query_D)));

    const UnitFr c_A = fr_add(fr_mul(a1, beta), fr_one());
    const UnitFr c_m = fr_neg(fr_mul(r_ratio, teval.B_eval));
    const UnitFr c_U = fr_sub(
        fr_mul(fr_mul(fr_mul(r_ratio, a2), teval.B_eval), fr_add(teval.T_eval, beta)), s_f);
    const UnitG1Affine D_f = g1_linear_comb(
        {C_AS, C_A, C_m, C_gr, U_ipa_}, {a1, c_A, c_m, rho, c_U});
    const UnitSchnorrHProof term_lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, prefix + "lu.term.lin", D_f, term_lin,
                             U_ipa_, H_blind_, zk_batch_ptr());
}

// ---- 0x09 REC_LOOKUP_MAPPING (v1.3) ----

void UnitRecordVerifierSession::verify_lookup_mapping_v13(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    const std::uint32_t query_D = pr.read_u32();
    const std::uint32_t table_N = pr.read_u32();
    const std::uint16_t table_id = pr.read_u16();
    const std::uint16_t reserved_zero = pr.read_u16();
    if (reserved_zero != 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "REC_LOOKUP_MAPPING reserved_zero != 0");
    }
    const UnitTensorView qin_v = UnitTensorView::deserialize(pr);
    const UnitTensorView qout_v = UnitTensorView::deserialize(pr);
    const UnitTensorView m_v = UnitTensorView::deserialize(pr);

    if (!tables_.is_valid_table_id(table_id, eval_ctx_.is_v11)) {
        throw UnitProofError("ERR_LOOKUP_TABLE_EVAL", "unknown REC_LOOKUP_MAPPING table_id");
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
            throw UnitProofError("ERR_UNEXPECTED_RECORD", "REC_LOOKUP_MAPPING schedule mismatch");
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
    check_lookup_query_view_rule_v13(
        qin_v, decl_in.meta, query_D, table_N,
        unit_fr_from_i64(tables_.table_low(table_id)), "REC_LOOKUP_MAPPING in");
    check_lookup_query_view_rule_v13(
        qout_v, decl_out.meta, query_D, table_N,
        unit_fr_from_i64(tables_.table_output_at0(table_id)), "REC_LOOKUP_MAPPING out");
    check_lookup_mult_meta_v13(m_v, decl_m.meta, table_N);

    const std::uint32_t K = unit_log2_pow2(query_D);
    const std::uint32_t n = unit_log2_pow2(table_N);
    const std::uint32_t inv_c = std::min<std::uint32_t>(query_D, kUnitMaxPhysCols);
    const std::uint32_t inv_r = query_D / inv_c;
    const std::uint32_t d_inv_c = unit_log2_pow2(inv_c);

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
    for (std::uint32_t r = 0; r < inv_r; ++r) {
        fs_.absorb_g1_aff96("lum.inv." + std::to_string(r), inv_rows[r]);
    }
    const std::uint32_t inline_id = static_cast<std::uint32_t>(inline_rows_.size());
    inline_rows_.push_back(std::move(inv_rows));

    const UnitFr alpha = fs_.challenge_one("lum.alpha");
    const std::vector<UnitFr> u = fs_.challenge("lum.u", K);
    const UnitFr alpha_sq_init = fr_sqr(alpha);
    const UnitFr y_pub = fr_add(alpha, alpha_sq_init);

    const auto mask_init = pr.read_g1_batch(2U);
    const UnitG1Affine& C_g = mask_init[0];
    const UnitG1Affine& C_h = mask_init[1];
    fs_.absorb_g1_aff96("lum.mask.cg", C_g);
    const UnitBatchPoK2BaseProof init_pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "lum.init.pok", {C_h}, init_pok,
                              U_ipa_, H_blind_, zk_batch_ptr());

    const UnitFr rho = fs_.challenge_one("lum.rho");
    if (fr_is_zero(rho)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "REC_LOOKUP_MAPPING rho == 0");
    }
    const UnitFr s_0 = pr.read_fr();
    fs_.absorb_fr("lum.s0", s_0);
    const UnitG1Affine D_0 = g1_linear_comb({C_h, U_ipa_}, {rho, fr_sub(y_pub, s_0)});
    const UnitSchnorrHProof init_lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "lum.init.lin", D_0, init_lin, U_ipa_, H_blind_, zk_batch_ptr());

    if (pr.remaining() < static_cast<std::size_t>(K) * 128U + 32U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated REC_LOOKUP_MAPPING v1.3 rounds");
    }
    std::vector<std::array<UnitFr, 4>> rounds(K);
    for (std::uint32_t i = 0; i < K; ++i) {
        for (int j = 0; j < 4; ++j) rounds[i][j] = pr.read_fr();
    }
    const UnitFr s_f = pr.read_fr();

    UnitFr cur = s_0;
    const std::uint32_t d1 = K - n;
    const std::uint32_t d2 = n;
    std::vector<UnitFr> v1(d1), v2(d2);
    for (std::uint32_t i = 0; i < K; ++i) {
        const UnitFr p0 = rounds[i][0];
        const UnitFr p1 = fr_add(fr_add(rounds[i][0], rounds[i][1]),
                                 fr_add(rounds[i][2], rounds[i][3]));
        if (cur != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "REC_LOOKUP_MAPPING v1.3 round " + std::to_string(i) + " failed");
        }
        const std::vector<UnitFr> rv(rounds[i].begin(), rounds[i].end());
        fs_.absorb_fr_vec("lum.round." + std::to_string(i), rv);
        const UnitFr ch = fs_.challenge_one("lum.v." + std::to_string(i));
        if (i < d1) v1[d1 - 1U - i] = ch;
        else v2[d2 - 1U - (i - d1)] = ch;
        cur = eval_poly_deg3(rounds[i].data(), ch);
    }
    fs_.absorb_fr("lum.sf", s_f);
    if (cur != s_f) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL", "REC_LOOKUP_MAPPING v1.3 cur != s_f");
    }

    std::vector<UnitFr> v_full;
    v_full.reserve(K);
    v_full.insert(v_full.end(), v2.begin(), v2.end());
    v_full.insert(v_full.end(), v1.begin(), v1.end());

    // Terminal scalar commitments: {C_gr, C_A, C_m, C_AS, C_qin, C_qout}.
    const auto tpts = pr.read_g1_batch(6U);
    const UnitG1Affine& C_gr = tpts[0];
    const UnitG1Affine& C_A = tpts[1];
    const UnitG1Affine& C_m = tpts[2];
    const UnitG1Affine& C_AS = tpts[3];
    const UnitG1Affine& C_qin = tpts[4];
    const UnitG1Affine& C_qout = tpts[5];

    const UnitBatchPoK2BaseProof term_pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "lum.term.pok", {C_gr, C_m, C_qin, C_qout}, term_pok,
                              U_ipa_, H_blind_, zk_batch_ptr());
    const UnitG1Affine C_S = g1_linear_comb({C_qin, C_qout}, {fr_one(), r_c});
    const UnitPedersenMulProof mulp = read_pedersen_mul(pr);
    unit_zk_verify_pedersen_mul(fs_, "lum.term.mul", C_A, C_S, C_AS, mulp,
                                U_ipa_, H_blind_, zk_batch_ptr());

    verify_mask_combined_opening("lum.mask", C_g, C_h, C_gr,
                                 UnitMaskKind::Plain, K, 3U, {}, v_full, pr);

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

    verify_blind_claim_view("lum.open.in", vin48, qin_v.tensor_id, res_in, C_qin, pr);
    verify_blind_claim_view("lum.open.out", vout48, qout_v.tensor_id, res_out, C_qout, pr);
    const UnitIpaProof open_inv = read_blind_claim_ipa_proof(pr, p_inv_col.size());
    static const char kInlineTag[] = "inline.inv";
    verify_blind_claim_inline_bytes("lum.open.inv",
                                    reinterpret_cast<const std::uint8_t*>(kInlineTag),
                                    sizeof(kInlineTag) - 1U, inline_id,
                                    p_inv_col, p_inv_row, C_A, open_inv);
    verify_blind_claim_view("lum.open.m", vm48, m_v.tensor_id, res_m, C_m, pr);

    const UnitLookupTableEval teval =
        unit_eval_mapping_table(tables_, table_id, r_c, beta, v2);
    const UnitFr a1 = fr_mul(alpha, unit_eval_eq(u, v_full));
    const std::vector<UnitFr> u_low(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(n));
    const UnitFr a2 = fr_mul(alpha_sq_init, unit_eval_eq(u_low, v2));
    const UnitFr r_ratio = fr_mul(fr_from_u64(table_N), fr_inv(fr_from_u64(query_D)));

    const UnitFr c_A = fr_add(fr_mul(a1, beta), fr_one());
    const UnitFr c_m = fr_neg(fr_mul(r_ratio, teval.B_eval));
    const UnitFr c_U = fr_sub(
        fr_mul(fr_mul(fr_mul(r_ratio, a2), teval.B_eval), fr_add(teval.T_eval, beta)), s_f);
    const UnitG1Affine D_f = g1_linear_comb(
        {C_AS, C_A, C_m, C_gr, U_ipa_}, {a1, c_A, c_m, rho, c_U});
    const UnitSchnorrHProof term_lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "lum.term.lin", D_f, term_lin, U_ipa_, H_blind_, zk_batch_ptr());
}

// ---- 0x0E REC_DATASET_ROW_SELECT (v1.3 private token/target binding) ----

void UnitRecordVerifierSession::verify_dataset_row_select_v13(
    UnitByteReader& pr,
    const UnitScheduledRecord* srec) {
    if (!has_external_bindings_ || dataset_commit_ == nullptr || !dataset_commit_->is_v2) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "VLUNIT v1.3 REC_DATASET_ROW_SELECT requires VLUDATA v2");
    }
    const std::uint32_t num_samples = pr.read_u32();
    const std::uint32_t phys_rows = pr.read_u32();
    const std::uint32_t B = pr.read_u32();
    const std::uint32_t S = pr.read_u32();
    std::array<std::uint8_t, 32> ds_sha{};
    pr.read_bytes(ds_sha.data(), ds_sha.size());

    if (B != eval_ctx_.batch_size || S != eval_ctx_.seq_len) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "REC_DATASET_ROW_SELECT v1.3 batch_size/seq_len mismatch");
    }
    std::vector<std::uint32_t> indices(B);
    for (std::uint32_t b = 0; b < B; ++b) indices[b] = pr.read_u32();
    const std::uint32_t tok_idx_tid = pr.read_u32();
    const std::uint32_t tgt_idx_tid = pr.read_u32();

    if (srec != nullptr) {
        if (B != srec->ds_batch_size || S != srec->ds_seq_len ||
            tok_idx_tid != srec->ds_tok_idx_tid || tgt_idx_tid != srec->ds_tgt_idx_tid) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "REC_DATASET_ROW_SELECT v1.3 schedule mismatch");
        }
    }
    if (num_samples != dataset_commit_->num_samples ||
        phys_rows != dataset_commit_->phys_rows ||
        ds_sha != dataset_commit_sha256_ ||
        indices != external_sample_indices_) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "REC_DATASET_ROW_SELECT v1.3 header or sample_indices mismatch");
    }
    for (std::uint32_t idx : indices) {
        if (idx >= num_samples || idx >= dataset_commit_->row_commitments.size()) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "REC_DATASET_ROW_SELECT v1.3 sample index out of bounds");
        }
    }
    const std::uint32_t T = B * S;
    const UnitTensorDecl& decl_tok = require_decl(tok_idx_tid);
    const UnitTensorDecl& decl_tgt = require_decl(tgt_idx_tid);
    if (decl_tok.meta.logical_rows != 1U || decl_tok.meta.logical_cols != T ||
        decl_tgt.meta.logical_rows != 1U || decl_tgt.meta.logical_cols != T) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "REC_DATASET_ROW_SELECT v1.3 tok_idx/tgt_idx shape mismatch");
    }

    UnitByteWriter meta_w;
    meta_w.write_u32(num_samples);
    meta_w.write_u32(phys_rows);
    meta_w.write_u32(B);
    meta_w.write_u32(S);
    meta_w.write_bytes(ds_sha.data(), ds_sha.size());
    for (std::uint32_t idx : indices) meta_w.write_u32(idx);
    meta_w.write_u32(tok_idx_tid);
    meta_w.write_u32(tgt_idx_tid);
    fs_.absorb("dataset.v13.meta", meta_w.buf.data(), meta_w.buf.size());

    const std::uint32_t d_b = unit_log2_pow2(B);
    const std::uint32_t d_s = unit_log2_pow2(S);
    const std::uint32_t d_c = d_s + 1U;
    const std::vector<UnitFr> r_b = (d_b > 0U) ? fs_.challenge("dataset.r_b", d_b)
                                               : std::vector<UnitFr>{};
    const std::vector<UnitFr> r_c = fs_.challenge("dataset.r_c", d_c);
    const std::vector<UnitFr> w_b =
        (B == 1U) ? std::vector<UnitFr>{fr_one()} : unit_mle_weights(r_b);

    std::vector<UnitG1Affine> agg_pts;
    std::vector<UnitFr> agg_scalars;
    agg_pts.reserve(B);
    agg_scalars.reserve(B);
    for (std::uint32_t b = 0; b < B; ++b) {
        if (!fr_is_zero(w_b[b])) {
            agg_pts.push_back(dataset_commit_->row_commitments[indices[b]]);
            agg_scalars.push_back(w_b[b]);
        }
    }
    const UnitG1Affine C_d_agg =
        agg_pts.empty() ? g1_infinity() : g1_msm(agg_pts, agg_scalars);

    // Private scalar commitments: {C_yD, C_ytok, C_ytgt}.
    const auto cs = pr.read_g1_batch(3U);
    const UnitBatchPoK2BaseProof pok = read_batch_pok2(pr);
    unit_zk_verify_batch_pok2(fs_, "dataset.pok", cs, pok, U_ipa_, H_blind_, zk_batch_ptr());

    // Open C_d_agg at r_c.
    const std::uint32_t inline_id = static_cast<std::uint32_t>(inline_rows_.size());
    inline_rows_.push_back(std::vector<UnitG1Affine>{C_d_agg});
    const UnitIpaProof open_d = read_blind_claim_ipa_proof(pr, d_c);
    UnitByteWriter target_w;
    static const char kDsTag[] = "dataset.v13.row";
    target_w.write_bytes(kDsTag, sizeof(kDsTag) - 1U);
    target_w.write_bytes(ds_sha.data(), ds_sha.size());
    verify_blind_claim_inline_bytes("dataset.open.d",
                                    target_w.buf.data(), target_w.buf.size(),
                                    inline_id, r_c, {}, cs[0], open_d);

    // Open tok_idx and tgt_idx (shape (1, T) with T = B * S) at p_col = [r_lo, r_b].
    std::vector<UnitFr> p_idx_col;
    p_idx_col.reserve(d_s + d_b);
    p_idx_col.insert(p_idx_col.end(), r_c.begin(), r_c.begin() + static_cast<std::ptrdiff_t>(d_s));
    p_idx_col.insert(p_idx_col.end(), r_b.begin(), r_b.end());

    const auto vtok48 = view_direct(tok_idx_tid).encode48();
    const auto vtgt48 = view_direct(tgt_idx_tid).encode48();
    const UnitIpaProof open_tok = read_blind_claim_ipa_proof(pr, p_idx_col.size());
    const UnitIpaProof open_tgt = read_blind_claim_ipa_proof(pr, p_idx_col.size());
    verify_blind_claim_registered_bytes("dataset.open.tok", vtok48.data(), vtok48.size(),
                                        tok_idx_tid, p_idx_col, {}, cs[1], open_tok);
    verify_blind_claim_registered_bytes("dataset.open.tgt", vtgt48.data(), vtgt48.size(),
                                        tgt_idx_tid, p_idx_col, {}, cs[2], open_tgt);

    // Check C_yD - (1 - r_hi) C_ytok - r_hi C_ytgt == [delta] H.
    const UnitFr r_hi = r_c[d_s];
    const UnitFr one_minus_rhi = fr_sub(fr_one(), r_hi);
    const UnitG1Affine D = g1_linear_comb(
        {cs[0], cs[1], cs[2]},
        {fr_one(), fr_neg(one_minus_rhi), fr_neg(r_hi)});
    const UnitSchnorrHProof lin = read_schnorr_h(pr);
    unit_zk_verify_schnorr_h(fs_, "dataset.lin", D, lin, U_ipa_, H_blind_, zk_batch_ptr());
}

}  // namespace verilora_unit
