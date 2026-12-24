#include "unit-format.hpp"
#include "unit-schedule.hpp"
#include "unit-verifier-core.hpp"
#include "unit-transcript.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace verilora_unit;

void require_true(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("FAIL: " + msg);
    }
}

void require_reject_code(const std::function<void()>& fn,
                         const std::string& expected_code,
                         const std::string& label) {
    try {
        fn();
    } catch (const UnitProofError& err) {
        if (err.code() == expected_code) {
            return;
        }
        throw std::runtime_error("FAIL [" + label + "]: expected code=" +
                                 expected_code + " got=" + err.code() + " (" +
                                 err.what() + ")");
    }
    throw std::runtime_error("FAIL [" + label + "]: expected reject " +
                             expected_code + " but accepted");
}

void test_public_tables_and_digests() {
    const UnitPublicTables& t = UnitPublicTables::get();
    require_true(t.exp_table.size() == 8192U, "EXP size");
    require_true(t.exp_table[0] == 57836 && t.exp_table[8191] == 65536, "EXP endpoints");
    require_true(t.silu_table.size() == 524288U, "SILU size");
    require_true(t.silu_table[0] == -4715 && t.silu_table[262144] == 0 &&
                     t.silu_table[524287] == 257428,
                 "SILU endpoints");
    require_true(t.silu_grad_table.size() == 524288U, "SILU_GRAD size");
    require_true(t.silu_grad_table[0] == -3451 && t.silu_grad_table[262144] == 32768 &&
                     t.silu_grad_table[524287] == 68987,
                 "SILU_GRAD endpoints");
    require_true(t.rope_cos_64x64[0] == 65536 && t.rope_cos_64x64[64] == 35409 &&
                     t.rope_cos_64x64[63 * 64 + 63] == 65534,
                 "ROPE_COS endpoints");
    require_true(t.rope_sin_64x64[0] == 0 && t.rope_sin_64x64[64] == 55147 &&
                     t.rope_sin_64x64[63 * 64 + 63] == 477,
                 "ROPE_SIN endpoints");
    std::cout << "CPU_PUBLIC_TABLES_SHA256_ACCEPT\n";
}

void test_prefix_and_public_sentinels() {
    UnitTranscript fs;
    const UnitPublicTables& tables = UnitPublicTables::get();

    // Prefix indicator vs explicit 0/1 vector MLE.
    for (std::uint32_t d : {1U, 3U, 6U}) {
        const std::vector<UnitFr> u = fs.challenge("pref." + std::to_string(d), d);
        const std::uint32_t cap = 1U << d;
        for (std::uint32_t L : {0U, 1U, cap / 2U - 1U, cap / 2U, cap / 2U + 1U, cap - 1U, cap}) {
            if (L > cap) continue;
            std::vector<UnitFr> ind(cap, fr_zero());
            for (std::uint32_t i = 0; i < L; ++i) ind[i] = fr_one();
            const UnitFr brute = unit_eval_mle_table(ind, u);
            const UnitFr fast = unit_eval_prefix_indicator(L, u);
            require_true(brute == fast, "prefix indicator mismatch d=" +
                                            std::to_string(d) + " L=" + std::to_string(L));
        }
    }
    // Check L=11008 in d=14 (FFN column indicator).
    {
        const std::vector<UnitFr> u14 = fs.challenge("pref.ff", 14);
        std::vector<UnitFr> ind(16384, fr_zero());
        for (std::size_t i = 0; i < 11008U; ++i) ind[i] = fr_one();
        require_true(unit_eval_mle_table(ind, u14) ==
                         unit_eval_prefix_indicator(11008U, u14),
                     "prefix indicator L=11008 d=14");
    }

    // PUB_ZERO, PUB_ONES, PUB_ONES_S, PUB_RMS_TARGET
    const auto u6 = fs.challenge("s.u6", 6);
    const auto v6 = fs.challenge("s.v6", 6);
    const auto u12 = fs.challenge("s.u12", 12);
    require_true(unit_eval_public_sentinel(tables, kPubZero, 64, 64, u6, v6) == fr_zero(),
                 "PUB_ZERO");
    require_true(unit_eval_public_sentinel(tables, kPubOnes, 4096, 1, u12, {}) == fr_one(),
                 "PUB_ONES");
    require_true(unit_eval_public_sentinel(tables, kPubOnesS, 64, 1, u6, {}) == fr_one(),
                 "PUB_ONES_S");
    const UnitFr rms_t =
        unit_eval_public_sentinel(tables, kPubRmsTarget, 1, 64, u6, {});
    require_true(fr_to_hex(rms_t) ==
                     "0x0000000000000000000000000000000000000000000040000000000000000000",
                 "PUB_RMS_TARGET exact hex 2^78");

    // PUB_CAUSAL_MASK (64x64) vs brute-force MLE.
    {
        std::vector<UnitFr> mask(4096, fr_zero());
        for (std::uint32_t r = 0; r < 64U; ++r) {
            for (std::uint32_t c = 0; c <= r; ++c) {
                mask[r * 64U + c] = fr_one();
            }
        }
        std::vector<UnitFr> pt = u6;
        pt.insert(pt.end(), v6.begin(), v6.end());
        const UnitFr brute = unit_eval_mle_table(mask, pt);
        const UnitFr fast =
            unit_eval_public_sentinel(tables, kPubCausalMask, 64, 64, u6, v6);
        require_true(brute == fast, "PUB_CAUSAL_MASK differential");
    }

    // PUB_ROPE_COS / PUB_ROPE_SIN_FWD / PUB_ROPE_SIN_INV on (64, 4096) vs brute-force!
    {
        const std::vector<UnitFr> rc = u12;
        const std::vector<UnitFr> rr = v6;
        std::vector<UnitFr> cos_full(64U * 4096U);
        std::vector<UnitFr> sin_fwd_full(64U * 4096U);
        std::vector<UnitFr> sin_inv_full(64U * 4096U);
        for (std::uint32_t tok = 0; tok < 64U; ++tok) {
            for (std::uint32_t d = 0; d < 4096U; ++d) {
                const std::uint32_t within = d % 128U;
                const std::uint32_t lane = within % 64U;
                const bool second_half = (within >= 64U);
                const std::size_t idx = static_cast<std::size_t>(tok) * 4096U + d;
                const std::size_t tidx = static_cast<std::size_t>(tok) * 64U + lane;
                cos_full[idx] = tables.rope_cos_fr[tidx];
                const UnitFr s = tables.rope_sin_fr[tidx];
                sin_fwd_full[idx] = second_half ? s : fr_neg(s);
                sin_inv_full[idx] = second_half ? fr_neg(s) : s;
            }
        }
        std::vector<UnitFr> pt = rc;
        pt.insert(pt.end(), rr.begin(), rr.end());
        require_true(unit_eval_mle_table(cos_full, pt) ==
                         unit_eval_public_sentinel(tables, kPubRopeCos, 64, 4096, rc, rr),
                     "PUB_ROPE_COS differential");
        require_true(unit_eval_mle_table(sin_fwd_full, pt) ==
                         unit_eval_public_sentinel(tables, kPubRopeSinFwd, 64, 4096, rc, rr),
                     "PUB_ROPE_SIN_FWD differential");
        require_true(unit_eval_mle_table(sin_inv_full, pt) ==
                         unit_eval_public_sentinel(tables, kPubRopeSinInv, 64, 4096, rc, rr),
                     "PUB_ROPE_SIN_INV differential");
    }
    std::cout << "CPU_PUBLIC_SENTINELS_ACCEPT\n";
}

void test_views_and_lookup_tables() {
    UnitTranscript fs;
    const UnitPublicTables& tables = UnitPublicTables::get();

    // 1. VIEW_ROW_BROADCAST & VIEW_COL_BROADCAST (with and without non-pow2 padding)
    {
        UnitTensorMeta row_vec{};
        row_vec.tensor_id = 100;
        row_vec.layout_kind = static_cast<std::uint8_t>(UnitLayoutKind::Padded2D);
        row_vec.logical_rows = 1;
        row_vec.logical_cols = 4;
        row_vec.phys_rows = 1;
        row_vec.phys_cols = 4;
        const std::vector<UnitFr> vec = fs.challenge("rb.vec", 4);
        // Broadcast to (4, 6) padded to (4, 8)
        std::vector<UnitFr> mat(32, fr_zero());
        for (std::size_t r = 0; r < 4; ++r)
            for (std::size_t c = 0; c < 6; ++c) mat[r * 8 + c] = vec[r];
        const auto u_col = fs.challenge("rb.uc", 3);
        const auto u_row = fs.challenge("rb.ur", 2);
        std::vector<UnitFr> pt = u_col;
        pt.insert(pt.end(), u_row.begin(), u_row.end());
        const UnitFr brute = unit_eval_mle_table(mat, pt);
        const auto res = unit_resolve_view_opening(
            view_row_broadcast(100, 4, 6), row_vec, 4, 6, u_col, u_row);
        const UnitFr got = fr_add(fr_mul(res.scale, unit_eval_mle_table(vec, res.p_col)),
                                  res.addend);
        require_true(got == brute, "VIEW_ROW_BROADCAST padded differential");

        // Col broadcast (3, 4) padded to (4, 4)
        std::vector<UnitFr> cmat(16, fr_zero());
        for (std::size_t r = 0; r < 3; ++r)
            for (std::size_t c = 0; c < 4; ++c) cmat[r * 4 + c] = vec[c];
        const auto cu_col = fs.challenge("cb.uc", 2);
        const auto cu_row = fs.challenge("cb.ur", 2);
        std::vector<UnitFr> cpt = cu_col;
        cpt.insert(cpt.end(), cu_row.begin(), cu_row.end());
        const auto cres = unit_resolve_view_opening(
            view_col_broadcast(100, 3, 4), row_vec, 3, 4, cu_col, cu_row);
        const UnitFr cgot = fr_add(
            fr_mul(cres.scale, unit_eval_mle_table(vec, cres.p_col)), cres.addend);
        require_true(cgot == unit_eval_mle_table(cmat, cpt),
                     "VIEW_COL_BROADCAST padded differential");
    }

    // 2. VIEW_CONST_PAD on (2, 3) -> (2, 4) extended to K=4 (16 entries) with pad_const=7
    {
        UnitTensorMeta src{};
        src.tensor_id = 17;
        src.layout_kind = static_cast<std::uint8_t>(UnitLayoutKind::Padded2D);
        src.logical_rows = 2;
        src.logical_cols = 3;
        src.phys_rows = 2;
        src.phys_cols = 4;
        std::vector<UnitFr> src_data = {
            fr_from_u64(1), fr_from_u64(2), fr_from_u64(3), fr_zero(),
            fr_from_u64(4), fr_from_u64(5), fr_from_u64(6), fr_zero(),
        };
        std::vector<UnitFr> padded(16, fr_from_u64(7));
        padded[0] = fr_from_u64(1); padded[1] = fr_from_u64(2); padded[2] = fr_from_u64(3);
        padded[4] = fr_from_u64(4); padded[5] = fr_from_u64(5); padded[6] = fr_from_u64(6);
        const auto p = fs.challenge("cp.p", 4);
        const auto res = unit_resolve_flat_view_opening(
            view_const_pad(17, 4, fr_from_u64(7)), src, p);
        std::vector<UnitFr> src_pt = res.p_col;
        src_pt.insert(src_pt.end(), res.p_row.begin(), res.p_row.end());
        const UnitFr got = fr_add(
            fr_mul(res.scale, unit_eval_mle_table(src_data, src_pt)), res.addend);
        require_true(got == unit_eval_mle_table(padded, p),
                     "VIEW_CONST_PAD differential");

        // Transposed VIEW_CONST_PAD (frozen Section 5.1 swaps (u_col, u_row) before base map).
        UnitTensorView cp_tr = view_const_pad(17, 4, fr_from_u64(7));
        cp_tr.view_flags = kViewFlagTranspose;
        const auto uc2 = fs.challenge("cp.tr.uc", 2);
        const auto ur2 = fs.challenge("cp.tr.ur", 2);
        const auto res_tr = unit_resolve_view_opening(cp_tr, src, 4, 4, uc2, ur2);
        std::vector<UnitFr> src_pt_tr = res_tr.p_col;
        src_pt_tr.insert(src_pt_tr.end(), res_tr.p_row.begin(), res_tr.p_row.end());
        const UnitFr got_tr = fr_add(
            fr_mul(res_tr.scale, unit_eval_mle_table(src_data, src_pt_tr)),
            res_tr.addend);
        std::vector<UnitFr> swapped_p = ur2;
        swapped_p.insert(swapped_p.end(), uc2.begin(), uc2.end());
        require_true(got_tr == unit_eval_mle_table(padded, swapped_p),
                     "transposed VIEW_CONST_PAD differential");
    }

    // 3. VIEW_ROW_SELECT on (16, 4) selecting block 2 of height 4
    {
        UnitTensorMeta src{};
        src.tensor_id = 200;
        src.layout_kind = static_cast<std::uint8_t>(UnitLayoutKind::Padded2D);
        src.logical_rows = 16;
        src.logical_cols = 4;
        src.phys_rows = 16;
        src.phys_cols = 4;
        const std::vector<UnitFr> full = fs.challenge("rs.full", 64);
        const std::vector<UnitFr> blk(full.begin() + 32, full.begin() + 48);
        const auto u_col = fs.challenge("rs.uc", 2);
        const auto u_row = fs.challenge("rs.ur", 2);
        std::vector<UnitFr> bpt = u_col;
        bpt.insert(bpt.end(), u_row.begin(), u_row.end());
        const auto res = unit_resolve_view_opening(
            view_row_select(200, 2, 4), src, 4, 4, u_col, u_row);
        std::vector<UnitFr> fpt = res.p_col;
        fpt.insert(fpt.end(), res.p_row.begin(), res.p_row.end());
        require_true(unit_eval_mle_table(full, fpt) == unit_eval_mle_table(blk, bpt),
                     "VIEW_ROW_SELECT differential");
        // Out of bounds block_idx must reject.
        require_reject_code(
            [&]() {
                (void)unit_resolve_view_opening(
                    view_row_select(200, 4, 4), src, 4, 4, u_col, u_row);
            },
            "ERR_VIEW_MISMATCH", "VIEW_ROW_SELECT out of bounds");
    }

    // 4. Lookup evaluations vs naive inversion + zero-denominator guard.
    {
        const UnitFr beta = fs.challenge_one("lu.beta");
        const auto v2 = fs.challenge("lu.v2", 13);
        const auto ev = unit_eval_range_table(-4096, 8192U, beta, v2);
        std::vector<UnitFr> t_vec(8192), b_vec(8192);
        for (std::uint32_t i = 0; i < 8192U; ++i) {
            t_vec[i] = unit_fr_from_i64(-4096 + static_cast<std::int64_t>(i));
            b_vec[i] = fr_inv(fr_add(t_vec[i], beta));
        }
        require_true(ev.T_eval == unit_eval_mle_table(t_vec, v2), "range T_eval");
        require_true(ev.B_eval == unit_eval_mle_table(b_vec, v2), "range B_eval");

        // Zero denominator rejection: beta = -(-4096 + 5)
        const UnitFr bad_beta = fr_neg(unit_fr_from_i64(-4091));
        require_reject_code(
            [&]() { (void)unit_eval_range_table(-4096, 8192U, bad_beta, v2); },
            "ERR_LOOKUP_ZERO_DENOM", "range zero denom");

        // Exercise both ends of the tree, including every parallel join level.
        for (unsigned bits : {1U, 2U, 12U, 16U}) {
            const unsigned n = 1U << bits;
            const unsigned sel = (n - 1U) & 0xa5a5U;
            std::vector<UnitFr> vertex(bits);
            for (unsigned b = 0; b < bits; ++b) vertex[b] = fr_from_u64((sel >> b) & 1U);
            const auto at = unit_eval_range_table(-10, n, beta, vertex);
            const UnitFr t = fr_from_i64(static_cast<std::int64_t>(sel) - 10);
            require_true(at.T_eval == t && at.B_eval == fr_inv(fr_add(t, beta)),
                         "range vertex evaluation");
            // Zero-weight leaves still have to reject a pole.
            for (unsigned i : {0U, n / 2U, n - 1U}) {
                require_reject_code(
                    [&]() { (void)unit_eval_range_table(-10, n, fr_sub(fr_from_u64(10),
                                                                        fr_from_u64(i)), vertex); },
                    "ERR_LOOKUP_ZERO_DENOM", "range boundary pole");
            }
        }

        // EXP mapping table differential + zero-denom rejection
        const UnitFr rc = fs.challenge_one("lum.rc");
        const auto mev = unit_eval_mapping_table(tables, kTableExp, rc, beta, v2);
        std::vector<UnitFr> tc_vec(8192), bc_vec(8192);
        for (std::uint32_t i = 0; i < 8192U; ++i) {
            const UnitFr ti = unit_fr_from_i64(-8191 + static_cast<std::int64_t>(i));
            tc_vec[i] = fr_add(ti, fr_mul(rc, tables.exp_fr[i]));
            bc_vec[i] = fr_inv(fr_add(tc_vec[i], beta));
        }
        require_true(mev.T_eval == unit_eval_mle_table(tc_vec, v2), "mapping T_eval");
        require_true(mev.B_eval == unit_eval_mle_table(bc_vec, v2), "mapping B_eval");
        const UnitFr bad_mbeta = fr_neg(tc_vec[7]);
        require_reject_code(
            [&]() { (void)unit_eval_mapping_table(tables, kTableExp, rc, bad_mbeta, v2); },
            "ERR_LOOKUP_ZERO_DENOM", "mapping zero denom");
    }

    // 5. TensorView syntax tamper checks.
    {
        UnitTensorView bad = view_direct(5);
        bad.pad_const = fr_one();
        require_reject_code([&]() { bad.validate_syntax(); },
                            "ERR_VIEW_MISMATCH", "non-zero pad_const on DIRECT");
        UnitTensorView bad_pub = view_public(kPubZero);
        bad_pub.view_flags = kViewFlagTranspose;
        require_reject_code([&]() { bad_pub.validate_syntax(); },
                            "ERR_VIEW_MISMATCH", "transposed public sentinel");
        UnitTensorView bad_sent = view_public(0xFFFF0099U);
        require_reject_code([&]() { bad_sent.validate_syntax(); },
                            "ERR_UNKNOWN_TENSOR_ID", "unknown sentinel");
    }

    std::cout << "CPU_VIEWS_AND_LOOKUPS_ACCEPT\n";
}

void test_statement_codec_and_tamper() {
    const UnitG1Affine gen = g1_generator();
    UnitStatement st{};
    st.scope_flags = kUnitScopeFlagSynthWeights;
    st.layer_start = 0;
    st.batch_size = 1;
    st.model_revision = "synthetic-s1-test";
    const auto metas = unit_expected_s1_boundaries(1U, 0U);
    st.boundaries.resize(17);
    for (std::size_t i = 0; i < 17U; ++i) {
        st.boundaries[i].meta = metas[i];
        st.boundaries[i].row_commitments.assign(metas[i].phys_rows, gen);
    }

    const std::vector<std::uint8_t> bytes = st.serialize();
    const UnitStatement decoded = UnitStatement::deserialize(bytes.data(), bytes.size());
    require_true(decoded.boundaries.size() == 17U, "statement decoded 17 boundaries");
    require_true(decoded.serialize() == bytes, "statement round-trip byte identical");

    // Tamper 1: bad magic
    {
        auto b = bytes;
        b[0] ^= 1U;
        require_reject_code(
            [&]() { (void)UnitStatement::deserialize(b.data(), b.size()); },
            "ERR_MAGIC_OR_VERSION", "bad VLUSTM magic");
    }
    // Tamper 2: non-zero flags
    {
        auto b = bytes;
        b[8] = 1U;
        require_reject_code(
            [&]() { (void)UnitStatement::deserialize(b.data(), b.size()); },
            "ERR_UNSUPPORTED_FLAGS", "non-zero flags");
    }
    // Tamper 3: unsupported scope_kind
    {
        auto b = bytes;
        b[12] = 2U;
        require_reject_code(
            [&]() { (void)UnitStatement::deserialize(b.data(), b.size()); },
            "ERR_UNSUPPORTED_SCOPE", "scope_kind=2");
    }
    // Tamper 4: unsupported generator_suite_id
    {
        auto b = bytes;
        b[14] = 2U;
        require_reject_code(
            [&]() { (void)UnitStatement::deserialize(b.data(), b.size()); },
            "ERR_UNSUPPORTED_GENERATOR_SUITE", "generator_suite_id=2");
    }
    // Tamper 5: synth flag with non-zero model_digest
    {
        UnitStatement bad = st;
        bad.model_digest[0] = 0xAAU;
        require_reject_code([&]() { bad.validate(); },
                            "ERR_STATEMENT_SCHEMA", "synth flag with non-zero digest");
    }
    // Tamper 6: non-synth flag with all-zero model_digest
    {
        UnitStatement bad = st;
        bad.scope_flags = 0U;
        require_reject_code([&]() { bad.validate(); },
                            "ERR_STATEMENT_SCHEMA", "real weights with zero digest");
    }
    // Tamper 7: trailing byte
    {
        auto b = bytes;
        b.push_back(0U);
        require_reject_code(
            [&]() { (void)UnitStatement::deserialize(b.data(), b.size()); },
            "ERR_TRAILING_BYTES", "statement trailing byte");
    }
    // Tamper 8: flip a bit inside the last G1 commitment -> off-curve rejection
    {
        auto b = bytes;
        b[b.size() - 10] ^= 1U;
        require_reject_code(
            [&]() { (void)UnitStatement::deserialize(b.data(), b.size()); },
            "ERR_POINT_NOT_ON_CURVE", "statement commitment bit flip");
    }

    // Proof header, record frame header, and footer codecs + negative tests.
    {
        UnitProofHeader hdr{};
        hdr.flags = 0U;
        hdr.statement_sha256 = unit_sha256_bytes(bytes.data(), bytes.size());
        hdr.record_count = 4591U;
        hdr.body_byte_length = 123456ULL;
        UnitByteWriter hw;
        hdr.serialize(hw);
        UnitByteReader hr(hw.buf.data(), hw.buf.size());
        const UnitProofHeader dec_h = UnitProofHeader::deserialize(hr);
        hr.expect_eof();
        require_true(dec_h.record_count == 4591U &&
                         dec_h.body_byte_length == 123456ULL &&
                         dec_h.statement_sha256 == hdr.statement_sha256,
                     "proof header round-trip");

        auto bad_magic = hw.buf;
        bad_magic[0] ^= 1U;
        require_reject_code(
            [&]() {
                UnitByteReader r(bad_magic.data(), bad_magic.size());
                (void)UnitProofHeader::deserialize(r);
            },
            "ERR_MAGIC_OR_VERSION", "proof header bad magic");

        auto bad_flags = hw.buf;
        bad_flags[8] = 1U;
        require_reject_code(
            [&]() {
                UnitByteReader r(bad_flags.data(), bad_flags.size());
                (void)UnitProofHeader::deserialize(r);
            },
            "ERR_UNSUPPORTED_FLAGS", "proof header non-zero flags");

        auto bad_rc = hw.buf;
        const std::uint32_t over = kUnitMaxRecordCount + 1U;
        bad_rc[44] = static_cast<std::uint8_t>(over & 0xFFU);
        bad_rc[45] = static_cast<std::uint8_t>((over >> 8) & 0xFFU);
        bad_rc[46] = static_cast<std::uint8_t>((over >> 16) & 0xFFU);
        bad_rc[47] = static_cast<std::uint8_t>((over >> 24) & 0xFFU);
        require_reject_code(
            [&]() {
                UnitByteReader r(bad_rc.data(), bad_rc.size());
                (void)UnitProofHeader::deserialize(r);
            },
            "ERR_BOUNDS", "proof header record_count overflow");

        UnitRecordFrameHeader fh{};
        fh.record_type = kRecCommitTensor;
        fh.record_flags = 0U;
        fh.seq_idx = 7U;
        fh.payload_len = 99U;
        UnitByteWriter fw;
        fh.serialize(fw);
        UnitByteReader fr(fw.buf.data(), fw.buf.size());
        const UnitRecordFrameHeader dec_f = UnitRecordFrameHeader::deserialize(fr);
        fr.expect_eof();
        require_true(dec_f.record_type == kRecCommitTensor && dec_f.seq_idx == 7U &&
                         dec_f.payload_len == 99U,
                     "frame header round-trip");
        auto bad_ff = fw.buf;
        bad_ff[2] = 1U;
        require_reject_code(
            [&]() {
                UnitByteReader r(bad_ff.data(), bad_ff.size());
                (void)UnitRecordFrameHeader::deserialize(r);
            },
            "ERR_UNSUPPORTED_FLAGS", "frame header non-zero flags");

        UnitProofFooter ft{};
        ft.transcript_digest = hdr.statement_sha256;
        UnitByteWriter ftw;
        ft.serialize(ftw);
        UnitByteReader ftr(ftw.buf.data(), ftw.buf.size());
        const UnitProofFooter dec_ft = UnitProofFooter::deserialize(ftr);
        ftr.expect_eof();
        require_true(dec_ft.transcript_digest == ft.transcript_digest,
                     "proof footer round-trip");
        auto bad_ft = ftw.buf;
        bad_ft[0] ^= 1U;
        require_reject_code(
            [&]() {
                UnitByteReader r(bad_ft.data(), bad_ft.size());
                (void)UnitProofFooter::deserialize(r);
            },
            "ERR_MAGIC_OR_VERSION", "proof footer bad magic");
        require_reject_code(
            [&]() {
                UnitByteReader r(ftw.buf.data(), ftw.buf.size() - 1U);
                (void)UnitProofFooter::deserialize(r);
            },
            "ERR_RECORD_FRAMING", "proof footer truncated");
    }

    std::cout << "CPU_STATEMENT_CODEC_ACCEPT\n";
}

void test_s1_schedule_both_batches() {
    UnitTranscript fs;
    const UnitPublicTables& tables = UnitPublicTables::get();

    for (std::uint32_t B : {1U, 2U}) {
        const UnitSchedule sched = build_s1_schedule(B, 0U);
        const std::size_t exp_t = (B == 1U) ? 2963U : 5555U;
        const std::size_t exp_r = (B == 1U) ? 4591U : 8655U;
        require_true(sched.tensors.size() == exp_t, "schedule tensor count B=" + std::to_string(B));
        require_true(sched.records.size() == exp_r, "schedule record count B=" + std::to_string(B));

        // Walk the ENTIRE schedule verifying that every referenced tensor is already
        // registered BEFORE use and every TensorView resolves cleanly!
        std::uint32_t active_tids = 17U;
        for (std::size_t idx = 0; idx < sched.records.size(); ++idx) {
            const UnitScheduledRecord& rec = sched.records[idx];
            require_true(rec.seq_idx == idx, "seq_idx monotonic");

            auto check_view_2d = [&](const UnitTensorView& v,
                                     std::uint32_t req_r, std::uint32_t req_c) {
                v.validate_syntax();
                const std::uint32_t rp = (req_r == 1U) ? 1U : unit_next_pow2_u32(req_r);
                const std::uint32_t cp =
                    std::max<std::uint32_t>(2U, unit_next_pow2_u32(req_c));
                const std::vector<UnitFr> uc(unit_log2_pow2(cp), fr_one());
                const std::vector<UnitFr> ur(unit_log2_pow2(rp), fr_one());
                if (v.is_public_sentinel()) {
                    (void)unit_eval_public_sentinel(tables, v.tensor_id,
                                                    req_r, req_c, uc, ur);
                    return;
                }
                require_true(v.tensor_id < active_tids,
                             "uncommitted tensor referenced at seq=" + std::to_string(idx));
                (void)unit_resolve_view_opening(v, sched.tensors[v.tensor_id],
                                                req_r, req_c, uc, ur, B);
            };

            switch (rec.record_type) {
                case kRecCommitTensor:
                    require_true(rec.commit_meta.tensor_id == active_tids,
                                 "commit tid sequence");
                    require_true(rec.commit_meta == sched.tensors[active_tids],
                                 "commit meta matches table");
                    ++active_tids;
                    break;
                case kRecMaskZero:
                    check_view_2d(rec.had_out, rec.rows, rec.cols);
                    break;
                case kRecAffineEqual:
                    for (const auto& t : rec.affine_terms) {
                        check_view_2d(t.view, rec.rows, rec.cols);
                    }
                    break;
                case kRecRopePairPerm:
                    check_view_2d(rec.perm_in, B * 64U, 4096U);
                    check_view_2d(rec.perm_paired, B * 64U, 4096U);
                    break;
                case kRecHadamard:
                    check_view_2d(rec.had_out, rec.rows, rec.cols);
                    check_view_2d(rec.had_left, rec.rows, rec.cols);
                    check_view_2d(rec.had_right, rec.rows, rec.cols);
                    break;
                case kRecMatmul: {
                    check_view_2d(rec.mm_a, rec.mm_m, rec.mm_k);
                    if (rec.mm_n == 1U) {
                        const std::vector<UnitFr> uk(unit_log2_pow2(unit_next_pow2_u32(rec.mm_k)), fr_one());
                        if (rec.mm_b.is_public_sentinel()) {
                            (void)unit_eval_public_sentinel(tables, rec.mm_b.tensor_id,
                                                            rec.mm_k, 1U, uk, {});
                        } else {
                            require_true(rec.mm_b.tensor_id < active_tids, "mm_b committed");
                            (void)unit_resolve_view_opening(rec.mm_b, sched.tensors[rec.mm_b.tensor_id],
                                                            1U, rec.mm_k, uk, {}, B);
                        }
                        check_view_2d(rec.mm_c, 1U, rec.mm_m);
                    } else {
                        check_view_2d(rec.mm_b, rec.mm_k, rec.mm_n);
                        check_view_2d(rec.mm_c, rec.mm_m, rec.mm_n);
                    }
                    break;
                }
                case kRecLookupRange: {
                    const std::vector<UnitFr> fv(unit_log2_pow2(rec.lu_query_D), fr_one());
                    const std::vector<UnitFr> v2(unit_log2_pow2(rec.lu_table_N), fr_one());
                    require_true(rec.lu_query_in.tensor_id < active_tids, "lu_q committed");
                    require_true(rec.lu_mult.tensor_id < active_tids, "lu_m committed");
                    (void)unit_resolve_flat_view_opening(
                        rec.lu_query_in, sched.tensors[rec.lu_query_in.tensor_id], fv, B);
                    (void)unit_resolve_flat_view_opening(
                        rec.lu_mult, sched.tensors[rec.lu_mult.tensor_id], v2, B);
                    break;
                }
                case kRecLookupMapping: {
                    const std::vector<UnitFr> fv(unit_log2_pow2(rec.lu_query_D), fr_one());
                    const std::vector<UnitFr> v2(unit_log2_pow2(rec.lu_table_N), fr_one());
                    require_true(rec.lu_query_in.tensor_id < active_tids, "lum_in committed");
                    require_true(rec.lu_query_out.tensor_id < active_tids, "lum_out committed");
                    require_true(rec.lu_mult.tensor_id < active_tids, "lum_m committed");
                    (void)unit_resolve_flat_view_opening(
                        rec.lu_query_in, sched.tensors[rec.lu_query_in.tensor_id], fv, B);
                    (void)unit_resolve_flat_view_opening(
                        rec.lu_query_out, sched.tensors[rec.lu_query_out.tensor_id], fv, B);
                    (void)unit_resolve_flat_view_opening(
                        rec.lu_mult, sched.tensors[rec.lu_mult.tensor_id], v2, B);
                    break;
                }
                case kRecRescale: {
                    check_view_2d(rec.rs_input, rec.rows, rec.cols);
                    check_view_2d(rec.rs_quotient, rec.rows, rec.cols);
                    check_view_2d(rec.rs_remainder, rec.rows, rec.cols);
                    const std::uint32_t Mp =
                        (rec.rows == 1U) ? 1U : unit_next_pow2_u32(rec.rows);
                    for (std::uint16_t l = 0; l < rec.rs_quotient_limbs; ++l) {
                        check_view_2d(view_row_select(rec.rs_q_limbs.tensor_id, l, Mp),
                                      rec.rows, rec.cols);
                    }
                    const std::vector<UnitFr> rem_fv(unit_log2_pow2(rec.rs_rem_query_D), fr_one());
                    const std::vector<UnitFr> ql_fv(unit_log2_pow2(rec.rs_ql_query_D), fr_one());
                    (void)unit_resolve_flat_view_opening(
                        rec.rs_rem_query_view,
                        sched.tensors[rec.rs_rem_query_view.tensor_id], rem_fv, B);
                    (void)unit_resolve_flat_view_opening(
                        rec.rs_ql_query_view,
                        sched.tensors[rec.rs_ql_query_view.tensor_id], ql_fv, B);
                    require_true(rec.rs_rem_mult_tid < active_tids &&
                                     rec.rs_ql_mult_tid < active_tids,
                                 "rescale mults committed");
                    break;
                }
                default:
                    throw std::runtime_error("unexpected record_type in S1 schedule");
            }
        }
        require_true(active_tids == exp_t, "all tensors committed");

        // Semantic invariant spot checks across frozen S1 schedule parameters.
        std::size_t attn_scale_affines = 0;
        std::size_t rms_eps_affines = 0;
        std::size_t exp_maps = 0;
        std::size_t silu_maps = 0;
        std::size_t silu_grad_maps = 0;
        std::size_t rescale_4096 = 0;
        std::size_t rescale_65536 = 0;
        const UnitFr neg_attn = fr_neg(fr_from_u64(kUnitS1AttnScale));
        const UnitFr neg_eps = fr_neg(fr_from_u64(kUnitS1RmsEpsDenRaw));
        for (const auto& r : sched.records) {
            if (r.record_type == kRecAffineEqual) {
                if (r.affine_terms.size() == 2U && r.affine_terms[0].coeff == fr_one() &&
                    r.affine_terms[1].coeff == neg_attn && fr_is_zero(r.const_term)) {
                    ++attn_scale_affines;
                }
                if (r.affine_terms.size() == 2U && r.const_term == neg_eps &&
                    r.affine_terms[0].coeff == fr_one() &&
                    r.affine_terms[1].coeff == fr_neg(fr_one())) {
                    ++rms_eps_affines;
                }
            } else if (r.record_type == kRecLookupMapping) {
                if (r.lu_table_id == kTableExp) ++exp_maps;
                if (r.lu_table_id == kTableSilu) ++silu_maps;
                if (r.lu_table_id == kTableSiluGrad) ++silu_grad_maps;
            } else if (r.record_type == kRecRescale) {
                require_true(r.rs_quotient_limbs == 4U, "rescale L=4");
                if (r.rs_scale_s == 4096U) ++rescale_4096;
                if (r.rs_scale_s == 65536U) ++rescale_65536;
            }
        }
        require_true(attn_scale_affines == 2U * B * 32U,
                     "attention -5793 scale affine count");
        require_true(rms_eps_affines == 2U, "RMSNorm -RMS_EPS_DEN_RAW affine count");
        require_true(exp_maps == B * 32U && silu_maps == 1U && silu_grad_maps == 1U,
                     "LookupMapping table_id counts");
        require_true(rescale_4096 == 2U && rescale_65536 > 0U,
                     "Rescale scale_s=4096/65536 counts");

        std::cout << "CPU_S1_SCHEDULE_B" << B << "_ACCEPT tensors=" << sched.tensors.size()
                  << " records=" << sched.records.size() << '\n';
    }

    // Non-zero layer_start propagation and invalid scope rejection.
    const UnitSchedule sched_l7 = build_s1_schedule(1U, 7U);
    require_true(sched_l7.tensors.size() == 2963U && sched_l7.records.size() == 4591U,
                 "schedule layer_start=7 counts");
    for (const auto& t : sched_l7.tensors) {
        require_true(t.layer_idx == 7U, "layer_start=7 propagated to every tensor");
    }
    require_reject_code([]() { (void)build_s1_schedule(3U, 0U); },
                        "ERR_UNSUPPORTED_SCOPE", "batch_size=3 rejected");
    require_reject_code([]() { (void)build_s1_schedule(1U, 70000U); },
                        "ERR_STATEMENT_SCHEMA", "layer_start>65535 rejected");
}

void test_file_io_and_auto_suite_prechecks() {
    // unit_read_file_bytes must fail closed on empty path, directory, and missing file.
    require_reject_code([]() { (void)unit_read_file_bytes(""); },
                        "ERR_IO", "empty input path rejected");
    require_reject_code([]() { (void)unit_read_file_bytes("."); },
                        "ERR_IO", "directory path rejected");
    require_reject_code([]() { (void)unit_read_file_bytes("nonexistent_unit_test_file.bin"); },
                        "ERR_IO", "missing file rejected");

    // unit_verify_unit_proof_bytes_auto_suite pre-checks must reject malformed
    // framing/headers/footer magic before generator derivation.
    const UnitG1Affine g0 = derive_safe_generator(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 0ULL);
    UnitStatement st{};
    st.scope_flags = kUnitScopeFlagSynthWeights;
    st.batch_size = 1U;
    st.layer_start = 0U;
    st.model_revision = "synthetic-s1";
    const UnitSchedule sched = build_s1_schedule(1U, 0U);
    st.boundaries.resize(kUnitS1BoundaryCount);
    for (std::size_t i = 0; i < kUnitS1BoundaryCount; ++i) {
        st.boundaries[i].meta = sched.tensors[i];
        st.boundaries[i].row_commitments.assign(sched.tensors[i].phys_rows, g0);
    }
    const std::vector<std::uint8_t> stmt_bytes = st.serialize();
    const std::array<std::uint8_t, 32> stmt_sha =
        unit_sha256_bytes(stmt_bytes.data(), stmt_bytes.size());

    auto make_proof = [&](std::uint32_t rec_cnt, std::uint64_t body_len,
                          std::size_t actual_body_bytes, bool bad_eof,
                          std::size_t extra_tail) {
        UnitProofHeader hdr{};
        hdr.flags = kUnitFlagsV1;
        hdr.statement_sha256 = stmt_sha;
        hdr.record_count = rec_cnt;
        hdr.body_byte_length = body_len;
        UnitByteWriter w;
        hdr.serialize(w);
        w.buf.insert(w.buf.end(), actual_body_bytes, 0x00U);
        UnitProofFooter ftr{};
        ftr.serialize(w);
        if (bad_eof) w.buf[w.buf.size() - 40U] ^= 1U;
        w.buf.insert(w.buf.end(), extra_tail, 0x00U);
        return w.buf;
    };

    const std::uint32_t exp_recs = static_cast<std::uint32_t>(sched.records.size());
    require_reject_code(
        [&]() {
            (void)unit_verify_unit_proof_bytes_auto_suite(
                stmt_bytes, make_proof(exp_recs - 1U, 0U, 0U, false, 0U), true);
        },
        "ERR_UNEXPECTED_RECORD", "auto-suite rejects wrong record_count");
    require_reject_code(
        [&]() {
            (void)unit_verify_unit_proof_bytes_auto_suite(
                stmt_bytes, make_proof(exp_recs, 16U, 8U, false, 0U), true);
        },
        "ERR_RECORD_FRAMING", "auto-suite rejects truncated footer after body");
    require_reject_code(
        [&]() {
            (void)unit_verify_unit_proof_bytes_auto_suite(
                stmt_bytes, make_proof(exp_recs, 0U, 0U, false, 1U), true);
        },
        "ERR_TRAILING_BYTES", "auto-suite rejects trailing bytes after VLUEOF");
    require_reject_code(
        [&]() {
            (void)unit_verify_unit_proof_bytes_auto_suite(
                stmt_bytes, make_proof(exp_recs, 0U, 0U, true, 0U), true);
        },
        "ERR_MAGIC_OR_VERSION", "auto-suite rejects bad VLUEOF magic");

    // Public UnitRecordVerifierSession ALWAYS validates caller-constructed
    // initial_decls and MUST reject non-subgroup points.
    {
        const UnitG1Affine u_ipa = derive_safe_generator(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0ULL);
        std::vector<UnitTensorDecl> bad_decls = st.boundaries;
        UnitFp two_fp{};
        two_fp.limbs[0] = 2U;
        bad_decls[0].row_commitments[0] = UnitG1Affine{fp_zero(), two_fp, false};
        const std::vector<UnitG1Affine> tiny_g = {g0};
        require_reject_code(
            [&]() {
                UnitRecordVerifierSession sess(
                    stmt_sha, bad_decls, 1U, 0U, tiny_g, u_ipa, true);
                (void)sess;
            },
            "ERR_POINT_NOT_IN_SUBGROUP",
            "UnitRecordVerifierSession rejects order-3 initial boundary point");
    }
    std::cout << "CPU_AUTO_SUITE_PRECHECKS_ACCEPT\n";
}

}  // namespace

int main() {
    try {
        test_public_tables_and_digests();
        test_prefix_and_public_sentinels();
        test_views_and_lookup_tables();
        test_statement_codec_and_tamper();
        test_s1_schedule_both_batches();
        test_file_io_and_auto_suite_prechecks();
        std::cout << "UNIT_FORMAT_CPU_ACCEPT\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "UNIT_FORMAT_CPU_REJECT " << err.what() << '\n';
        return 2;
    }
}
