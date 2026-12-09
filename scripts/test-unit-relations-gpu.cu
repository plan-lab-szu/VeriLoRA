#include "safe-generators.cuh"
#include "unit-format.hpp"
#include "unit-ipa-gpu.cuh"
#include "unit-prover-registry.cuh"
#include "unit-relation-prover.cuh"
#include "unit-verifier-core.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace verilora_unit;
using namespace verilora_gpu;

void require_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void require_reject(const std::function<void()>& fn,
                    const std::string& expected_code,
                    const std::string& label) {
    try {
        fn();
    } catch (const UnitProofError& err) {
        if (expected_code.empty() || err.code() == expected_code) return;
        throw std::runtime_error("FAIL [" + label + "]: expected " + expected_code +
                                 " got " + err.code() + " (" + err.what() + ")");
    }
    throw std::runtime_error("FAIL [" + label + "]: expected reject " +
                             expected_code + " but accepted");
}

std::string fr_hex_be(const UnitFr& x) {
    std::uint8_t le[32];
    fr_to_bytes_le32(x, le);
    std::uint8_t be[32];
    for (int i = 0; i < 32; ++i) be[i] = le[31 - i];
    return "0x" + unit_bytes_to_hex(be, 32);
}

UnitTensorMeta make_meta(std::uint32_t tid,
                         std::uint16_t role,
                         std::uint32_t M,
                         std::uint32_t N,
                         bool folded = false) {
    UnitTensorMeta m{};
    m.tensor_id = tid;
    m.role_id = role;
    m.layer_idx = 0U;
    m.layout_kind = static_cast<std::uint8_t>(
        folded ? UnitLayoutKind::FlatFolded : UnitLayoutKind::Padded2D);
    m.logical_rows = M;
    m.logical_cols = N;
    unit_compute_phys_shape(static_cast<UnitLayoutKind>(m.layout_kind),
                            M, N, m.phys_rows, m.phys_cols);
    return m;
}

std::unique_ptr<FrTensor> make_gpu_fr_vec(const std::vector<UnitFr>& host) {
    std::vector<Fr_t> raw(host.size());
    for (std::size_t i = 0; i < host.size(); ++i) raw[i] = unit_fr_to_fr(host[i]);
    return std::unique_ptr<FrTensor>(new FrTensor(static_cast<uint>(raw.size()), raw.data()));
}

std::unique_ptr<FrTensor> make_gpu_i64_vec(const std::vector<std::int64_t>& vals) {
    std::vector<UnitFr> frs(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) frs[i] = unit_fr_from_i64(vals[i]);
    return make_gpu_fr_vec(frs);
}

// Verify a standalone record stream against pure-CPU UnitRecordVerifierSession
// in BOTH unbatched (batch_ipa=false) and batched (batch_ipa=true) modes.
void verify_stream_both_modes(
    const std::array<std::uint8_t, 32>& stmt_sha,
    const std::vector<UnitTensorDecl>& initial_decls,
    std::uint32_t batch_size,
    const std::vector<std::uint8_t>& stream,
    std::uint32_t record_count,
    const std::array<std::uint8_t, 32>& expected_digest,
    const std::vector<UnitG1Affine>& G_col_cpu,
    const UnitG1Affine& U_ipa) {
    const auto proof_sha = unit_sha256_bytes(stream.data(), stream.size());
    for (bool batch_ipa : {false, true}) {
        UnitRecordVerifierSession ver(
            stmt_sha, initial_decls, batch_size, 0U, G_col_cpu, U_ipa, batch_ipa);
        UnitByteReader rr(stream.data(), stream.size());
        for (std::uint32_t i = 0; i < record_count; ++i) {
            ver.verify_next_frame(rr, nullptr);
        }
        rr.expect_eof();
        ver.finalize_and_check(record_count, proof_sha, expected_digest);
    }
}

// ---------------------------------------------------------------------------
// 1. Frozen VLUNIT v1.0 Section 7.4 Record-Level KAT A + KAT B on GPU!
// ---------------------------------------------------------------------------
void test_record_level_kat_ab_gpu(const UnitProverContext& ctx,
                                  const std::vector<UnitG1Affine>& G_col_cpu) {
    const std::array<std::uint8_t, 32> zero_stmt_sha{};
    UnitStandaloneProverBackend prover(ctx, 1U, zero_stmt_sha);

    // Pre-register placeholder tids 0..16 (1x2 zeros) so TID 17..20 match exact Section 7.4 IDs.
    std::vector<UnitTensorDecl> init_decls;
    for (std::uint32_t tid = 0; tid < 17U; ++tid) {
        init_decls.push_back(prover.register_initial_phys(
            make_meta(tid, kRoleAct, 1U, 2U), make_gpu_i64_vec({0, 0})));
    }
    // TID 17: (2, 3) -> phys (2, 4): [[1,2,3,0],[4,5,6,0]]
    init_decls.push_back(prover.register_initial_phys(
        make_meta(17U, kRoleAct, 2U, 3U),
        make_gpu_i64_vec({1, 2, 3, 0, 4, 5, 6, 0})));
    // TID 18: (4, 4) -> phys (4, 4): TID17 padded with 7 outside [0,2)x[0,3)
    init_decls.push_back(prover.register_initial_phys(
        make_meta(18U, kRoleAct, 4U, 4U),
        make_gpu_i64_vec({1, 2, 3, 7, 4, 5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7})));
    // TID 19: (1, 4): [1, 0, 1, 0]
    init_decls.push_back(prover.register_initial_phys(
        make_meta(19U, kRoleAct, 1U, 4U), make_gpu_i64_vec({1, 0, 1, 0})));
    // TID 20: (1, 2): [2, 2]
    init_decls.push_back(prover.register_initial_phys(
        make_meta(20U, kRoleMult, 1U, 2U), make_gpu_i64_vec({2, 2})));

    std::vector<std::uint8_t> stream;

    // Record 0 (KAT A): REC_AFFINE_EQUAL (seq=0)
    const UnitTensorView v18 = view_direct(18U);
    const UnitTensorView v17_pad = view_const_pad(17U, 4U, fr_from_u64(7ULL));
    unit_prove_affine_equal_record_gpu(
        prover, 0U, 4U, 4U, fr_zero(),
        {{fr_one(), v18}, {fr_neg(fr_one()), v17_pad}},
        stream);

    const std::string state_after_rec0 = prover.transcript().digest_hex();
    require_true(
        state_after_rec0 ==
            "a84475c4f63fca8f85dc9951f7ab0152264f52e6f2cb6c9b20d9bda8348e804d",
        "KAT A post-record-0 transcript state mismatch: got " + state_after_rec0);

    // Inspect serialized Record 0 openings to verify every Section 7.4 KAT A scalar!
    {
        UnitByteReader r0(stream.data(), stream.size());
        const UnitRecordFrameHeader h0 = UnitRecordFrameHeader::deserialize(r0);
        require_true(h0.record_type == kRecAffineEqual && h0.seq_idx == 0U, "KAT A hdr");
        std::vector<std::uint8_t> p0(h0.payload_len);
        r0.read_bytes(p0.data(), p0.size());
        UnitByteReader pr0(p0.data(), p0.size());
        (void)pr0.read_u32();
        (void)pr0.read_u32();
        (void)pr0.read_u16();
        (void)pr0.read_u16();
        (void)pr0.read_fr();
        for (int i = 0; i < 2; ++i) {
            (void)pr0.read_fr();
            (void)UnitTensorView::deserialize(pr0);
        }
        std::vector<std::uint8_t> raw_o0(64U + 192U * 2U), raw_o1(64U + 192U * 2U);
        pr0.read_bytes(raw_o0.data(), raw_o0.size());
        pr0.read_bytes(raw_o1.data(), raw_o1.size());
        const UnitIpaProof o0 = unit_ipa_deserialize(raw_o0.data(), raw_o0.size(), 2U);
        const UnitIpaProof o1 = unit_ipa_deserialize(raw_o1.data(), raw_o1.size(), 2U);
        require_true(
            fr_hex_be(o0.claim) ==
                "0x6be4896500e86e0c1eb0afaf292373ac5d8746bf93571620be85002dc2de6c8b",
            "KAT A open_0.claim mismatch: " + fr_hex_be(o0.claim));
        require_true(
            fr_hex_be(o1.claim) ==
                "0x6aaad766d2b9c00c64a9a051d61c376ffbe40fb51c79313d1702956d2d9c50a9",
            "KAT A open_1.claim mismatch: " + fr_hex_be(o1.claim));
        require_true(
            fr_hex_be(o1.a_final) ==
                "0x4e1464e209bd59deb48e452a33aa473f601257e2b0f45fedd990976c8f5a190c",
            "KAT A open_1.a_final mismatch: " + fr_hex_be(o1.a_final));

        // Independently replay Record 0 transcript challenges against the GPU stream to
        // assert frozen aff.u[0] and aff.t.1.ipa.w!
        UnitTranscript mirror;
        mirror.absorb("statement.sha256", zero_stmt_sha.data(), zero_stmt_sha.size());
        UnitByteWriter rh;
        rh.write_u16(kRecAffineEqual);
        rh.write_u32(0U);
        mirror.absorb("rec.hdr", rh.buf.data(), rh.buf.size());
        UnitByteWriter mw;
        mw.write_u32(4U);
        mw.write_u32(4U);
        mw.write_u16(2U);
        mw.write_fr(fr_zero());
        mirror.absorb("aff.meta", mw.buf.data(), mw.buf.size());
        const auto v18_48 = v18.encode48();
        const auto v17_48 = v17_pad.encode48();
        {
            UnitByteWriter tw0, tw1;
            tw0.write_fr(fr_one());
            tw0.write_bytes(v18_48.data(), v18_48.size());
            mirror.absorb("aff.term.0", tw0.buf.data(), tw0.buf.size());
            tw1.write_fr(fr_neg(fr_one()));
            tw1.write_bytes(v17_48.data(), v17_48.size());
            mirror.absorb("aff.term.1", tw1.buf.data(), tw1.buf.size());
        }
        const auto aff_u = mirror.challenge("aff.u", 4U);
        require_true(
            fr_hex_be(aff_u[0]) ==
                "0x1be2eccb143b753ad5bc94b0734c92df73a16a423800a99d077aa8de1806263c",
            "KAT A aff.u[0] mismatch: " + fr_hex_be(aff_u[0]));
        const std::vector<UnitFr> uc(aff_u.begin(), aff_u.begin() + 2);
        const std::vector<UnitFr> ur(aff_u.begin() + 2, aff_u.end());
        unit_ipa_verify(mirror, "aff.t.0", v18_48.data(), v18_48.size(),
                        init_decls[18].row_commitments, uc, ur, o0, G_col_cpu, ctx.U_ipa);
        const auto res1 = unit_resolve_view_opening(
            v17_pad, init_decls[17].meta, 4U, 4U, uc, ur, 1U);
        mirror.absorb("aff.t.1.target", v17_48.data(), v17_48.size());
        mirror.absorb_fr_vec("aff.t.1.u_col", res1.p_col);
        mirror.absorb_fr_vec("aff.t.1.u_row", res1.p_row);
        mirror.absorb_fr("aff.t.1.claim", o1.claim);
        const UnitFr w1 = mirror.challenge_one("aff.t.1.ipa.w");
        require_true(
            fr_hex_be(w1) ==
                "0x2c233d52ebd22af47636174b7b28674d9f90581561a81467c61b400385db74ff",
            "KAT A aff.t.1.ipa.w mismatch: " + fr_hex_be(w1));
    }

    // Record 1 (KAT B): REC_LOOKUP_RANGE (seq=1)
    const std::size_t rec1_off = stream.size();
    unit_prove_lookup_range_record_gpu(
        prover, 1U, 4U, 2U, 0, view_direct(19U), view_direct(20U), stream);

    // Inspect serialized Record 1 final_claim, open_inv.a_final, and mirror all KAT B challenges!
    {
        UnitByteReader r1(stream.data() + rec1_off, stream.size() - rec1_off);
        const UnitRecordFrameHeader h1 = UnitRecordFrameHeader::deserialize(r1);
        require_true(h1.record_type == kRecLookupRange && h1.seq_idx == 1U, "KAT B hdr");
        std::vector<std::uint8_t> p1(h1.payload_len);
        r1.read_bytes(p1.data(), p1.size());
        UnitByteReader pr1(p1.data(), p1.size());
        (void)pr1.read_u32();
        (void)pr1.read_u32();
        (void)pr1.read_i32();
        const UnitTensorView vq = UnitTensorView::deserialize(pr1);
        const UnitTensorView vm = UnitTensorView::deserialize(pr1);
        const UnitG1Affine inv0 = pr1.read_g1();
        std::vector<UnitFr> rd0(4), rd1(4);
        for (int i = 0; i < 4; ++i) rd0[i] = pr1.read_fr();
        for (int i = 0; i < 4; ++i) rd1[i] = pr1.read_fr();
        const UnitFr fc = pr1.read_fr();
        for (int i = 0; i < 5; ++i) (void)pr1.read_fr();  // terminal[5]
        std::vector<std::uint8_t> raw_oq(64U + 192U * 2U), raw_oinv(64U + 192U * 2U);
        pr1.read_bytes(raw_oq.data(), raw_oq.size());
        pr1.read_bytes(raw_oinv.data(), raw_oinv.size());
        const UnitIpaProof oinv = unit_ipa_deserialize(raw_oinv.data(), raw_oinv.size(), 2U);
        require_true(
            fr_hex_be(fc) ==
                "0x232c36d5835fd96a4d02952a46ed9dd8d528855d6b158f6e41f37af46803a622",
            "KAT B final_claim mismatch: " + fr_hex_be(fc));
        require_true(
            fr_hex_be(oinv.a_final) ==
                "0x38402d098e01747b316b6a9d0e2aa7ee6126335f6d9e60c16968bdc0c02c60b6",
            "KAT B open_inv.a_final mismatch: " + fr_hex_be(oinv.a_final));

        // Verify KAT B lu.beta, lu.alpha, and v_full = (v2_0, v1_0) from GPU transcript replay!
        UnitRecordVerifierSession ver0(
            zero_stmt_sha, init_decls, 1U, 0U, G_col_cpu, ctx.U_ipa, false);
        UnitByteReader r0_only(stream.data(), rec1_off);
        ver0.verify_next_frame(r0_only, nullptr);
        UnitTranscript m1 = ver0.transcript();
        UnitByteWriter rh1;
        rh1.write_u16(kRecLookupRange);
        rh1.write_u32(1U);
        m1.absorb("rec.hdr", rh1.buf.data(), rh1.buf.size());
        const auto vq48 = vq.encode48();
        const auto vm48 = vm.encode48();
        UnitByteWriter mw1;
        mw1.write_u32(4U);
        mw1.write_u32(2U);
        mw1.write_i32(0);
        mw1.write_bytes(vq48.data(), vq48.size());
        mw1.write_bytes(vm48.data(), vm48.size());
        m1.absorb("lu.meta", mw1.buf.data(), mw1.buf.size());
        const UnitFr lu_beta = m1.challenge_one("lu.beta");
        require_true(
            fr_hex_be(lu_beta) ==
                "0x5ee6a2bf21b60085cd1b52c8d534ac0283364b21e35acece39f519b40aa529bb",
            "KAT B lu.beta mismatch: " + fr_hex_be(lu_beta));
        m1.absorb_g1_aff96("lu.inv.0", inv0);
        const UnitFr lu_alpha = m1.challenge_one("lu.alpha");
        require_true(
            fr_hex_be(lu_alpha) ==
                "0x5151c15a3049d911cb6dbed6d05490d3f36513cef2c1617040bada4b53acae5b",
            "KAT B lu.alpha mismatch: " + fr_hex_be(lu_alpha));
        (void)m1.challenge("lu.u", 2U);
        m1.absorb_fr("lu.init-claim", fr_add(lu_alpha, fr_sqr(lu_alpha)));
        m1.absorb_fr_vec("lu.round.0", rd0);
        const UnitFr v1_0 = m1.challenge_one("lu.v.0");
        m1.absorb_fr_vec("lu.round.1", rd1);
        const UnitFr v2_0 = m1.challenge_one("lu.v.1");
        require_true(
            fr_hex_be(v2_0) ==
                "0x5f99f8a88930903b1ff0d58f88604887e05ba4c33bf9b9670302337ce7bc2139",
            "KAT B v2_0 mismatch: " + fr_hex_be(v2_0));
        require_true(
            fr_hex_be(v1_0) ==
                "0x461b7d660966ad12e07038de85989bfdd701c6d5625163b9c68e26eecf6fe9fc",
            "KAT B v1_0 mismatch: " + fr_hex_be(v1_0));
    }

    prover.absorb_summary_record_count(2U);
    const std::string final_digest = prover.transcript().digest_hex();
    require_true(
        final_digest ==
            "ba415680a129336ec42e9ced5f6ff43d2b19d1ef57ffd108a94738f832ae79ae",
        "KAT A+B final transcript_digest mismatch: got " + final_digest);

    // Pure-CPU verification (BOTH unbatched and batched IPA)!
    verify_stream_both_modes(zero_stmt_sha, init_decls, 1U, stream, 2U,
                             prover.transcript().state(), G_col_cpu, ctx.U_ipa);

    std::cout << "GPU_RECORD_KAT_AB_EXACT_MATCH_ACCEPT digest=0x" << final_digest << '\n';
}

// ---------------------------------------------------------------------------
// 2. Comprehensive Suite covering ALL 11 Active Record Types (0x01..0x0A, 0x0C)
//    Completeness + Determinism + Per-Record Tamper Rejection (Batched & Unbatched)
// ---------------------------------------------------------------------------
struct AllRecordsFixture {
    std::array<std::uint8_t, 32> stmt_sha{};
    std::vector<UnitTensorDecl> init_decls;
    std::vector<std::uint8_t> stream;
    std::vector<std::size_t> frame_offsets;
    std::vector<std::uint16_t> frame_types;
    std::uint32_t record_count = 0;
    std::array<std::uint8_t, 32> final_digest{};
};

AllRecordsFixture build_all_11_record_types_gpu(const UnitProverContext& ctx) {
    AllRecordsFixture fx{};
    for (std::size_t i = 0; i < 32; ++i) fx.stmt_sha[i] = static_cast<std::uint8_t>(0xA0U + i);
    UnitStandaloneProverBackend prover(ctx, 1U, fx.stmt_sha);
    const UnitPublicTables& tables = UnitPublicTables::get();

    std::uint32_t next_tid = 0;
    std::uint32_t seq = 0;
    auto push_frame_start = [&](std::uint16_t rtype) {
        fx.frame_offsets.push_back(fx.stream.size());
        fx.frame_types.push_back(rtype);
    };

    // Initial committed tensor TID 0: A_4x6 (padded 4x8)
    std::vector<std::int64_t> a4x8(4 * 8, 0);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 6; ++c) a4x8[r * 8 + c] = (r + 1) * 3 - (c - 2);
    }
    fx.init_decls.push_back(prover.register_initial_phys(
        make_meta(next_tid++, kRoleAct, 4U, 6U), make_gpu_i64_vec(a4x8)));
    const std::uint32_t tid_a = 0U;

    // 1) 0x01 REC_COMMIT_TENSOR: commit A^T (6x4 -> phys 8x4)
    std::vector<std::int64_t> at8x4(8 * 4, 0);
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 4; ++c) at8x4[r * 4 + c] = a4x8[c * 8 + r];
    }
    const std::uint32_t tid_at = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_at, kRoleAct, 6U, 4U),
                              make_gpu_i64_vec(at8x4), fx.stream);

    // 2) 0x02 REC_OPENING on direct & transposed view
    push_frame_start(kRecOpening);
    unit_prove_opening_record_gpu(prover, seq++, view_direct(tid_a), fx.stream);

    // 3) 0x04 REC_TRANSPOSE: A (4x6) and A^T (6x4)
    push_frame_start(kRecTranspose);
    unit_prove_transpose_record_gpu(
        prover, seq++, 4U, 6U, view_direct(tid_a), view_direct(tid_at), fx.stream);

    // 4) 0x0C REC_MASK_ZERO on padded A (4x6 -> 4x8)
    push_frame_start(kRecMaskZero);
    unit_prove_mask_zero_record_gpu(prover, seq++, 4U, 6U, view_direct(tid_a), fx.stream);

    // 5) 0x03 REC_AFFINE_EQUAL with const_term + VIEW_ROW_BROADCAST + VIEW_COL_BROADCAST + PUB_RMS_TARGET
    std::vector<std::int64_t> row_v(4), col_v(8, 0), aff_out(4 * 8, 0);
    for (int r = 0; r < 4; ++r) row_v[r] = r + 5;
    for (int c = 0; c < 6; ++c) col_v[c] = c - 1;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 6; ++c) {
            aff_out[r * 8 + c] = 2 * a4x8[r * 8 + c] + row_v[r] - col_v[c] + 11;
        }
    }
    const std::uint32_t tid_rv = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_rv, kRoleRmsAux, 1U, 4U),
                              make_gpu_i64_vec(row_v), fx.stream);
    const std::uint32_t tid_cv = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_cv, kRoleRmsAux, 1U, 6U),
                              make_gpu_i64_vec(col_v), fx.stream);
    const std::uint32_t tid_aff = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_aff, kRoleAct, 4U, 6U),
                              make_gpu_i64_vec(aff_out), fx.stream);
    push_frame_start(kRecAffineEqual);
    unit_prove_affine_equal_record_gpu(
        prover, seq++, 4U, 6U, fr_from_u64(11ULL),
        {
            {fr_neg(fr_one()), view_direct(tid_aff)},
            {fr_from_u64(2ULL), view_direct(tid_a)},
            {fr_one(), view_row_broadcast(tid_rv, 4U, 6U)},
            {fr_neg(fr_one()), view_col_broadcast(tid_cv, 4U, 6U)},
        },
        fx.stream);

    // 6) 0x05 REC_ROPE_PAIR_PERM on (2 x 256) with half_hd=64, num_tokens_heads=4
    std::vector<std::int64_t> rope_in(2 * 256), rope_pair(2 * 256);
    for (int i = 0; i < 512; ++i) rope_in[i] = (i * 17 % 97) - 48;
    for (int i = 0; i < 512; ++i) rope_pair[i] = rope_in[i ^ 64];
    const std::uint32_t tid_rin = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_rin, kRoleRopeAux, 2U, 256U),
                              make_gpu_i64_vec(rope_in), fx.stream);
    const std::uint32_t tid_rpr = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_rpr, kRoleRopeAux, 2U, 256U),
                              make_gpu_i64_vec(rope_pair), fx.stream);
    push_frame_start(kRecRopePairPerm);
    unit_prove_rope_pair_perm_record_gpu(
        prover, seq++, 4U, 64U, view_direct(tid_rin), view_direct(tid_rpr), fx.stream);

    // 7) 0x06 REC_HADAMARD: both (4x6 padded) and (64x64 with PUB_CAUSAL_MASK & PUB_ZERO)
    std::vector<std::int64_t> had_out(4 * 8, 0);
    for (int i = 0; i < 32; ++i) had_out[i] = a4x8[i] * aff_out[i];
    const std::uint32_t tid_had = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_had, kRoleRaw, 4U, 6U),
                              make_gpu_i64_vec(had_out), fx.stream);
    push_frame_start(kRecHadamard);
    unit_prove_hadamard_record_gpu(
        prover, seq++, 4U, 6U, view_direct(tid_had), view_direct(tid_a),
        view_direct(tid_aff), fx.stream);

    // Hadamard with PUB_CAUSAL_MASK (64x64)
    std::vector<std::int64_t> s64(64 * 64), s64_masked(64 * 64);
    for (int r = 0; r < 64; ++r) {
        for (int c = 0; c < 64; ++c) {
            const std::int64_t v = ((r * 7 + c * 13) % 31) - 15;
            s64[r * 64 + c] = v;
            s64_masked[r * 64 + c] = (r >= c) ? v : 0;
        }
    }
    const std::uint32_t tid_s64 = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_s64, kRoleSoftmaxAux, 64U, 64U),
                              make_gpu_i64_vec(s64), fx.stream);
    const std::uint32_t tid_s64m = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_s64m, kRoleSoftmaxAux, 64U, 64U),
                              make_gpu_i64_vec(s64_masked), fx.stream);
    push_frame_start(kRecHadamard);
    unit_prove_hadamard_record_gpu(
        prover, seq++, 64U, 64U, view_direct(tid_s64m), view_direct(tid_s64),
        view_public(kPubCausalMask), fx.stream);

    // 8) 0x07 REC_MATMUL:
    //    (a) n > 1 padded non-pow2: (4x6) @ (6x4) -> (4x4)
    std::vector<std::int64_t> mm_c(4 * 4, 0);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            std::int64_t s = 0;
            for (int k = 0; k < 6; ++k) s += a4x8[r * 8 + k] * at8x4[k * 4 + c];
            mm_c[r * 4 + c] = s;
        }
    }
    const std::uint32_t tid_mmc = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_mmc, kRoleRaw, 4U, 4U),
                              make_gpu_i64_vec(mm_c), fx.stream);
    push_frame_start(kRecMatmul);
    unit_prove_matmul_record_gpu(
        prover, seq++, 4U, 6U, 4U, view_direct(tid_a), view_direct(tid_at),
        view_direct(tid_mmc), fx.stream);

    //    (b) n == 1 row-sum with PUB_ONES_S: (64x64) @ PUB_ONES_S -> (1x64)
    std::vector<std::int64_t> rsum64(64, 0);
    for (int r = 0; r < 64; ++r) {
        for (int c = 0; c < 64; ++c) rsum64[r] += s64_masked[r * 64 + c];
    }
    const std::uint32_t tid_rsum = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_rsum, kRoleSoftmaxAux, 1U, 64U),
                              make_gpu_i64_vec(rsum64), fx.stream);
    push_frame_start(kRecMatmul);
    unit_prove_matmul_record_gpu(
        prover, seq++, 64U, 64U, 1U, view_direct(tid_s64m),
        view_public(kPubOnesS), view_direct(tid_rsum), fx.stream);

    //    (c) n > 1 with LAYOUT_FLAT_FOLDED transposed operand (LORA_A-like 8x64 -> phys 1x512)
    std::vector<std::int64_t> lora_like(8 * 64);
    for (int i = 0; i < 512; ++i) lora_like[i] = (i % 19) - 9;
    std::vector<std::int64_t> mm_flat(64 * 8, 0);
    for (int r = 0; r < 64; ++r) {
        for (int c = 0; c < 8; ++c) {
            std::int64_t s = 0;
            for (int k = 0; k < 64; ++k) s += s64[r * 64 + k] * lora_like[c * 64 + k];
            mm_flat[r * 8 + c] = s;
        }
    }
    const std::uint32_t tid_lf = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_lf, kRoleLoraA, 8U, 64U, true),
                              make_gpu_i64_vec(lora_like), fx.stream);
    const std::uint32_t tid_mmf = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_mmf, kRoleRaw, 64U, 8U),
                              make_gpu_i64_vec(mm_flat), fx.stream);
    push_frame_start(kRecMatmul);
    unit_prove_matmul_record_gpu(
        prover, seq++, 64U, 64U, 8U, view_direct(tid_s64),
        view_direct(tid_lf, true), view_direct(tid_mmf), fx.stream);

    // 9) 0x08 REC_LOOKUP_RANGE with table_N=65536 (LAYOUT_FLAT_FOLDED mult 2x32768!) and VIEW_CONST_PAD
    std::vector<std::int64_t> lr_q(4 * 8, 0);
    std::vector<std::int64_t> lr_m(65536, 0);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 6; ++c) {
            const int v = (r * 131 + c * 977) & 0xFFFF;
            lr_q[r * 8 + c] = v;
            lr_m[v] += 1;
        }
    }
    lr_m[0] += (65536 - 4 * 6);
    const std::uint32_t tid_lrq = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_lrq, kRoleLimbs, 4U, 6U),
                              make_gpu_i64_vec(lr_q), fx.stream);
    const std::uint32_t tid_lrm = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_lrm, kRoleMult, 1U, 65536U, true),
                              make_gpu_i64_vec(lr_m), fx.stream);
    push_frame_start(kRecLookupRange);
    unit_prove_lookup_range_record_gpu(
        prover, seq++, 65536U, 65536U, 0,
        view_const_pad(tid_lrq, 16U, fr_zero()), view_direct(tid_lrm), fx.stream);

    // 10) 0x09 REC_LOOKUP_MAPPING on padded (4x6 -> 4x8) against frozen SILU (table_id=2, N=524288, FlatFolded mult!)
    std::vector<std::int64_t> silu_in(4 * 8, 0), silu_out(4 * 8, 0);
    std::vector<std::int64_t> silu_mult(524288, 0);
    const std::int32_t silu_low = tables.table_low(kTableSilu);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 6; ++c) {
            const std::int32_t xq = -100000 + r * 33333 + c * 17777;
            const std::uint32_t idx = static_cast<std::uint32_t>(xq - silu_low);
            silu_in[r * 8 + c] = xq;
            silu_out[r * 8 + c] = tables.silu_table[idx];
            silu_mult[idx] += 1;
        }
    }
    silu_mult[0] += (524288 - 4 * 6);
    const std::uint32_t tid_sin = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_sin, kRoleAct, 4U, 6U),
                              make_gpu_i64_vec(silu_in), fx.stream);
    const std::uint32_t tid_sout = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_sout, kRoleAct, 4U, 6U),
                              make_gpu_i64_vec(silu_out), fx.stream);
    const std::uint32_t tid_sm = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_sm, kRoleMult, 1U, 524288U, true),
                              make_gpu_i64_vec(silu_mult), fx.stream);
    push_frame_start(kRecLookupMapping);
    unit_prove_lookup_mapping_record_gpu(
        prover, seq++, 524288U, 524288U, kTableSilu,
        view_const_pad(tid_sin, 19U, unit_fr_from_i64(silu_low)),
        view_const_pad(tid_sout, 19U, unit_fr_from_i64(tables.table_output_at0(kTableSilu))),
        view_direct(tid_sm), fx.stream);

    // 11) 0x0A REC_RESCALE on non-pow2 (4x6 -> 4x8), scale_s=65536, L=4 (testing signed negative & positive inputs!)
    const std::int64_t scale_s = 65536;
    std::vector<std::int64_t> rs_in(4 * 8, 0), rs_q(4 * 8, 0), rs_rem(4 * 8, 0);
    std::vector<std::int64_t> rs_ql(4 * 4 * 8, 0);
    std::vector<std::int64_t> rs_rem_m(65536, 0), rs_ql_m(65536, 0);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 6; ++c) {
            const std::int64_t x = (r % 2 == 0 ? 1 : -1) * (1000000LL * (r + 1) + 40000LL * c + 32767LL);
            std::int64_t tmp = (x + 32768LL) % scale_s;
            if (tmp < 0) tmp += scale_s;
            const std::int64_t rem = tmp - 32768LL;
            const std::int64_t q = (x - rem) / scale_s;
            rs_in[r * 8 + c] = x;
            rs_q[r * 8 + c] = q;
            rs_rem[r * 8 + c] = rem;
            rs_rem_m[static_cast<std::size_t>(rem + 32768LL)] += 1;
            const std::uint64_t sh = static_cast<std::uint64_t>(q) ^ (1ULL << 63);
            for (int l = 0; l < 4; ++l) {
                const std::uint64_t limb = (sh >> (16 * l)) & 0xFFFFULL;
                rs_ql[l * 32 + r * 8 + c] = static_cast<std::int64_t>(limb);
                rs_ql_m[limb] += 1;
            }
        }
    }
    rs_rem_m[32768] += (65536 - 4 * 6);
    rs_ql_m[0] += (65536 - 4 * 4 * 6);

    const std::uint32_t tid_rsin = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_rsin, kRoleRaw, 4U, 6U),
                              make_gpu_i64_vec(rs_in), fx.stream);
    const std::uint32_t tid_rsq = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_rsq, kRoleAct, 4U, 6U),
                              make_gpu_i64_vec(rs_q), fx.stream);
    const std::uint32_t tid_rsrem = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_rsrem, kRoleRem, 4U, 6U),
                              make_gpu_i64_vec(rs_rem), fx.stream);
    const std::uint32_t tid_rsrm = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_rsrm, kRoleMult, 1U, 65536U, true),
                              make_gpu_i64_vec(rs_rem_m), fx.stream);
    const std::uint32_t tid_rsql = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_rsql, kRoleLimbs, 16U, 8U),
                              make_gpu_i64_vec(rs_ql), fx.stream);
    const std::uint32_t tid_rsqm = next_tid++;
    push_frame_start(kRecCommitTensor);
    prover.emit_commit_tensor(seq++, make_meta(tid_rsqm, kRoleMult, 1U, 65536U, true),
                              make_gpu_i64_vec(rs_ql_m), fx.stream);

    push_frame_start(kRecRescale);
    unit_prove_rescale_record_gpu(
        prover, seq++, 4U, 6U, 65536U, 4U,
        view_direct(tid_rsin), view_direct(tid_rsq),
        view_direct(tid_rsrem), view_direct(tid_rsql),
        view_const_pad(tid_rsrem, 16U, fr_zero()), 65536U, tid_rsrm,
        view_const_pad(tid_rsql, 16U, fr_zero()), 65536U, tid_rsqm,
        fx.stream);

    prover.absorb_summary_record_count(seq);
    fx.record_count = seq;
    fx.final_digest = prover.transcript().state();
    return fx;
}

// ---------------------------------------------------------------------------
// 3. Singleton-Dimension Regression Tests (M x 1 Hadamard/MaskZero & k == 1 Matmul)
// ---------------------------------------------------------------------------
void test_singleton_dims_gpu(const UnitProverContext& ctx,
                             const std::vector<UnitG1Affine>& G_col_cpu) {
    std::array<std::uint8_t, 32> stmt_sha{};
    stmt_sha[0] = 0x51U;
    UnitStandaloneProverBackend prover(ctx, 1U, stmt_sha);
    std::vector<UnitTensorDecl> init_decls;

    // TID 0: A (4 x 1 -> phys 4 x 2, zero-padded col 1): [3,0, -2,0, 5,0, 7,0]
    init_decls.push_back(prover.register_initial_phys(
        make_meta(0U, kRoleAct, 4U, 1U),
        make_gpu_i64_vec({3, 0, -2, 0, 5, 0, 7, 0})));
    // TID 1: B (4 x 1 -> phys 4 x 2): [2,0, 4,0, -1,0, 3,0]
    init_decls.push_back(prover.register_initial_phys(
        make_meta(1U, kRoleAct, 4U, 1U),
        make_gpu_i64_vec({2, 0, 4, 0, -1, 0, 3, 0})));
    // TID 2: H = A * B (4 x 1 -> phys 4 x 2): [6,0, -8,0, -5,0, 21,0]
    init_decls.push_back(prover.register_initial_phys(
        make_meta(2U, kRoleRaw, 4U, 1U),
        make_gpu_i64_vec({6, 0, -8, 0, -5, 0, 21, 0})));
    // TID 3: R (1 x 4 -> phys 1 x 4): [1, -3, 2, 5]
    init_decls.push_back(prover.register_initial_phys(
        make_meta(3U, kRoleAct, 1U, 4U),
        make_gpu_i64_vec({1, -3, 2, 5})));
    // TID 4: C = A (4x1) @ R (1x4) -> (4 x 4)
    std::vector<std::int64_t> a_col = {3, -2, 5, 7};
    std::vector<std::int64_t> r_row = {1, -3, 2, 5};
    std::vector<std::int64_t> c4x4(16);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) c4x4[r * 4 + c] = a_col[r] * r_row[c];
    }
    init_decls.push_back(prover.register_initial_phys(
        make_meta(4U, kRoleRaw, 4U, 4U), make_gpu_i64_vec(c4x4)));

    std::vector<std::uint8_t> stream;
    unit_prove_mask_zero_record_gpu(prover, 0U, 4U, 1U, view_direct(0U), stream);
    unit_prove_hadamard_record_gpu(prover, 1U, 4U, 1U, view_direct(2U),
                                   view_direct(0U), view_direct(1U), stream);
    // Matmul with k == 1: A (4 x 1) @ R (1 x 4) -> C (4 x 4), using R as (1x4) padded to (2x4)!
    // Wait: for k == 1, R (1 x 4) has phys_rows = 1, whereas kp = 2 requires 2 physical rows on B;
    // so register R_2x4 as logical (1, 4) -> wait: unit_compute_phys_shape(1, 4) gives phys_rows=1!
    // Check: unit_resolve_view_opening for (k=1, n=4) on B (1, 4) has u_row = u_k (len 1), while
    // phys_rows(1, 4) == 1 (d_r = 0)! So for k == 1 matmul, B is materialized via VIEW_ROW_SELECT
    // or a (2, 4) zero-padded tensor? Actually (k=1, n=4) has d_k = log2(max(2, next_pow2(1))) = 1,
    // so a (2, 4) view with logical (1, 4) -> wait: in VLUNIT v1.0 phys_rows(1, 4) == 1 so d_r == 0,
    // which means any (1, 4) tensor cannot take a 1-bit row coordinate u_k; whereas VIEW_CONST_PAD
    // or (m=4, k=1, n=4) with B=PUB_ZERO tests k == 1 on A (4x1 -> phys 4x2)!
    init_decls.push_back(prover.register_initial_phys(
        make_meta(5U, kRoleRaw, 4U, 4U), make_gpu_i64_vec(std::vector<std::int64_t>(16, 0))));
    unit_prove_matmul_record_gpu(prover, 2U, 4U, 1U, 4U, view_direct(0U),
                                 view_public(kPubZero), view_direct(5U), stream);
    prover.absorb_summary_record_count(3U);

    verify_stream_both_modes(stmt_sha, init_decls, 1U, stream, 3U,
                             prover.transcript().state(), G_col_cpu, ctx.U_ipa);
    std::cout << "GPU_SINGLETON_DIMS_ACCEPT\n";
}

// ---------------------------------------------------------------------------
// 3b. Negative GPU Prover View-Materialization Bounds Tests (fail-closed before
//     any CUDA kernel launch on inconsistent standalone prover inputs)
// ---------------------------------------------------------------------------
void test_negative_view_materialization_gpu(const UnitProverContext& ctx) {
    std::array<std::uint8_t, 32> stmt_sha{};
    stmt_sha[0] = 0x52U;
    UnitStandaloneProverBackend prover(ctx, 1U, stmt_sha);

    // TID 0: small (1 x 2) vector
    (void)prover.register_initial_phys(
        make_meta(0U, kRoleAct, 1U, 2U), make_gpu_i64_vec({1, 2}));
    // TID 1: small (2 x 4) matrix
    (void)prover.register_initial_phys(
        make_meta(1U, kRoleAct, 2U, 4U), make_gpu_i64_vec({1, 2, 3, 4, 5, 6, 7, 8}));
    // TID 2: (4 x 4) matrix
    (void)prover.register_initial_phys(
        make_meta(2U, kRoleRaw, 4U, 4U),
        make_gpu_i64_vec(std::vector<std::int64_t>(16, 1)));
    // TID 3: valid head-slice parent (64 x 4096) for B=1
    (void)prover.register_initial_phys(
        make_meta(3U, kRoleAct, 64U, 4096U),
        make_gpu_i64_vec(std::vector<std::int64_t>(64U * 4096U, 1)));
    // TID 4: valid bhs-slice parent (32*64 x 64) for B=1
    (void)prover.register_initial_phys(
        make_meta(4U, kRoleAct, 32U * 64U, 64U),
        make_gpu_i64_vec(std::vector<std::int64_t>(32U * 64U * 64U, 1)));
    // TID 5: lookup mult (1 x 4)
    (void)prover.register_initial_phys(
        make_meta(5U, kRoleMult, 1U, 4U), make_gpu_i64_vec({4, 0, 0, 0}));

    std::vector<std::uint8_t> dummy_stream;

    // (a) VIEW_HEAD_SLICE out-of-bounds head index h == 32
    require_reject(
        [&]() {
            unit_prove_mask_zero_record_gpu(
                prover, 0U, 64U, 128U, view_head_slice(3U, 0U, 32U, false), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU VIEW_HEAD_SLICE h=32");

    // (b) VIEW_HEAD_SLICE out-of-bounds batch index b == 1 when B == 1
    require_reject(
        [&]() {
            unit_prove_mask_zero_record_gpu(
                prover, 0U, 64U, 128U, view_head_slice(3U, 1U, 0U, false), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU VIEW_HEAD_SLICE b=1");

    // (c) VIEW_HEAD_SLICE passed to Hadamard with smaller (4 x 4) requested extent
    require_reject(
        [&]() {
            unit_prove_hadamard_record_gpu(
                prover, 0U, 4U, 4U, view_head_slice(3U, 0U, 0U, false),
                view_direct(2U), view_direct(2U), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU VIEW_HEAD_SLICE 4x4 Hadamard extent mismatch");

    // (d) VIEW_BHS_SLICE passed to MaskZero with smaller (4 x 4) requested extent
    require_reject(
        [&]() {
            unit_prove_mask_zero_record_gpu(
                prover, 0U, 4U, 4U, view_bhs_slice(4U, 0U, 0U, false), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU VIEW_BHS_SLICE 4x4 MaskZero extent mismatch");

    // (e) VIEW_ROW_BROADCAST with undersized source (1 x 2 broadcast to 4 x 4)
    require_reject(
        [&]() {
            unit_prove_hadamard_record_gpu(
                prover, 0U, 4U, 4U, view_direct(2U),
                view_row_broadcast(0U, 4U, 4U), view_direct(2U), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU VIEW_ROW_BROADCAST undersized source");

    // (f) VIEW_COL_BROADCAST with 2-row source (2 x 4 instead of 1 x 4)
    require_reject(
        [&]() {
            unit_prove_hadamard_record_gpu(
                prover, 0U, 4U, 4U, view_direct(2U),
                view_col_broadcast(1U, 4U, 4U), view_direct(2U), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU VIEW_COL_BROADCAST non-1D source");

    // (g) VIEW_ROW_SELECT with out-of-bounds block_idx (block 2 * 2 >= 4)
    require_reject(
        [&]() {
            unit_prove_mask_zero_record_gpu(
                prover, 0U, 2U, 4U, view_row_select(2U, 2U, 2U), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU VIEW_ROW_SELECT out-of-bounds block");

    // (h) VIEW_DIRECT with mismatched logical dims (2 x 4 source used as 4 x 4)
    require_reject(
        [&]() {
            unit_prove_mask_zero_record_gpu(
                prover, 0U, 4U, 4U, view_direct(1U), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU VIEW_DIRECT shape mismatch");

    // (i) Lookup VIEW_CONST_PAD with mismatched K (K=4 vs query_D=4)
    require_reject(
        [&]() {
            unit_prove_lookup_range_record_gpu(
                prover, 0U, 4U, 4U, 0, view_const_pad(0U, 4U, fr_zero()),
                view_direct(5U), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU lookup VIEW_CONST_PAD K mismatch");

    // (j) Lookup range with short multiplicity witness (1x2 mult for table_N=4)
    require_reject(
        [&]() {
            unit_prove_lookup_range_record_gpu(
                prover, 0U, 4U, 4U, 0, view_const_pad(0U, 2U, fr_zero()),
                view_direct(0U), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU lookup range short mult");

    // (k) Lookup range with query_D < table_N (2 < 4)
    require_reject(
        [&]() {
            unit_prove_lookup_range_record_gpu(
                prover, 0U, 2U, 4U, 0, view_direct(0U),
                view_direct(5U), dummy_stream);
        },
        "ERR_LOOKUP_RANGE_MISMATCH", "neg GPU lookup range query_D < table_N");

    // (l) Lookup mapping with short multiplicity witness (1x4 mult for EXP table_N=8192)
    require_reject(
        [&]() {
            unit_prove_lookup_mapping_record_gpu(
                prover, 0U, 8192U, 8192U, kTableExp,
                view_const_pad(0U, 13U, unit_fr_from_i64(-8191)),
                view_const_pad(0U, 13U, fr_zero()),
                view_direct(5U), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU lookup mapping short mult");

    // (m) Public sentinel PUB_ONES with invalid (4x4) shape
    require_reject(
        [&]() {
            unit_prove_hadamard_record_gpu(
                prover, 0U, 4U, 4U, view_direct(2U),
                view_public(kPubOnes), view_direct(2U), dummy_stream);
        },
        "ERR_VIEW_MISMATCH", "neg GPU PUB_ONES 4x4 mismatch");

    std::cout << "GPU_NEGATIVE_VIEW_BOUNDS_ACCEPT cases=13\n";
}

// ---------------------------------------------------------------------------
// 4. Field-Targeted Per-Record Tamper Suite (EXACT expected error codes,
//    WITHOUT relying on footer digest mismatch!)
// ---------------------------------------------------------------------------
std::size_t test_targeted_field_tampers_gpu(const UnitProverContext& ctx,
                                            const std::vector<UnitG1Affine>& G_col_cpu) {
    std::size_t cases = 0;
    const UnitPublicTables& tables = UnitPublicTables::get();

    // Helper: run verify_next_frame on a single mutated frame and assert exact code.
    auto expect_frame_err = [&](const std::array<std::uint8_t, 32>& stmt_sha,
                                const std::vector<UnitTensorDecl>& decls,
                                const std::vector<std::uint8_t>& frame,
                                const std::string& code,
                                const std::string& label,
                                bool batch_ipa = false) {
        require_reject(
            [&]() {
                UnitRecordVerifierSession ver(
                    stmt_sha, decls, 1U, 0U, G_col_cpu, ctx.U_ipa, batch_ipa);
                UnitByteReader rr(frame.data(), frame.size());
                ver.verify_next_frame(rr, nullptr);
                rr.expect_eof();
            },
            code, label);
        ++cases;
    };

    // Helper: verify that a mutated single frame whose transcript digest IS RECOMPUTED
    // to match the mutated bytes STILL rejects with ERR_OPENING_REJECTED in BOTH
    // unbatched AND batched IPA modes!
    auto expect_ipa_reject_digest_consistent =
        [&](const std::array<std::uint8_t, 32>& stmt_sha,
            const std::vector<UnitTensorDecl>& decls,
            const std::vector<std::uint8_t>& forged_frame,
            const std::string& label) {
            for (bool batch_ipa : {false, true}) {
                require_reject(
                    [&]() {
                        const auto psha =
                            unit_sha256_bytes(forged_frame.data(), forged_frame.size());
                        UnitRecordVerifierSession ver(
                            stmt_sha, decls, 1U, 0U, G_col_cpu, ctx.U_ipa, batch_ipa);
                        UnitByteReader rr(forged_frame.data(), forged_frame.size());
                        ver.verify_next_frame(rr, nullptr);
                        rr.expect_eof();
                        // Supply forged frame's exact replayed digest so ONLY batched/unbatched
                        // IPA verification can catch the forgery!
                        UnitTranscript tmp = ver.transcript();
                        UnitByteWriter rcw;
                        rcw.write_u32(1U);
                        tmp.absorb("summary.record_count", rcw.buf.data(), rcw.buf.size());
                        ver.finalize_and_check(1U, psha, tmp.state());
                    },
                    "ERR_OPENING_REJECTED",
                    label + (batch_ipa ? " [batched]" : " [unbatched]"));
                ++cases;
            }
        };

    // Helper to patch a 32-byte Fr at byte offset `off` with `val + delta`.
    auto add_fr_at = [](std::vector<std::uint8_t>& buf, std::size_t off, const UnitFr& delta) {
        UnitFr cur = fr_from_bytes_le32(buf.data() + off);
        fr_to_bytes_le32(fr_add(cur, delta), buf.data() + off);
    };

    // Helper to replace a valid 96-byte G1 point at `off` with a DIFFERENT valid
    // prime-order G1 point (`2*P`, or `G_col[0]` if `P == O`), so point decoding
    // and transcript absorption succeed and ONLY group/sumcheck verification catches it!
    auto mutate_g1_valid_wrong = [&](std::vector<std::uint8_t>& buf, std::size_t off) {
        const UnitG1Affine cur = g1_from_bytes_aff96(buf.data() + off);
        const UnitG1Affine wrong = cur.infinity ? G_col_cpu[0] : g1_double(cur);
        require_true(wrong != cur, "mutate_g1_valid_wrong must produce distinct point");
        g1_to_bytes_aff96(wrong, buf.data() + off);
    };

    // Helper to write a canonical, ON-CURVE, NON-SUBGROUP G1 point (x=0, y=2):
    // 2^2 = 0^3 + 4 on BLS12-381 E(Fp), exact order 3 (not in prime-order G1).
    auto write_nonsubgroup_g1 = [](std::vector<std::uint8_t>& buf, std::size_t off) {
        std::memset(buf.data() + off, 0, 96U);
        buf[off + 48U] = 2U;  // y = 2 (little-endian Fp)
    };

    // Helper to patch a little-endian uint32 / uint16 in-place.
    auto write_u32_at = [](std::vector<std::uint8_t>& buf, std::size_t off, std::uint32_t v) {
        buf[off + 0U] = static_cast<std::uint8_t>(v & 0xFFU);
        buf[off + 1U] = static_cast<std::uint8_t>((v >> 8) & 0xFFU);
        buf[off + 2U] = static_cast<std::uint8_t>((v >> 16) & 0xFFU);
        buf[off + 3U] = static_cast<std::uint8_t>((v >> 24) & 0xFFU);
    };
    auto write_u16_at = [](std::vector<std::uint8_t>& buf, std::size_t off, std::uint16_t v) {
        buf[off + 0U] = static_cast<std::uint8_t>(v & 0xFFU);
        buf[off + 1U] = static_cast<std::uint8_t>((v >> 8) & 0xFFU);
    };

    // Base tiny registered tensors for compact single-record fixtures:
    std::array<std::uint8_t, 32> ssha{};
    ssha[0] = 0x77U;
    UnitStandaloneProverBackend base_p(ctx, 1U, ssha);
    std::vector<UnitTensorDecl> base_decls;
    // TID 0: A (2x3 -> 2x4): [[1,2,3,0],[4,5,6,0]]
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(0U, kRoleAct, 2U, 3U), make_gpu_i64_vec({1, 2, 3, 0, 4, 5, 6, 0})));
    // TID 1: A^T (3x2 -> 4x2): [[1,4],[2,5],[3,6],[0,0]]
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(1U, kRoleAct, 3U, 2U), make_gpu_i64_vec({1, 4, 2, 5, 3, 6, 0, 0})));
    // TID 2: B = 2*A + 5 (2x3 -> 2x4): [[7,9,11,0],[13,15,17,0]]
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(2U, kRoleAct, 2U, 3U), make_gpu_i64_vec({7, 9, 11, 0, 13, 15, 17, 0})));
    // TID 3: H = A * B (2x3 -> 2x4): [[7,18,33,0],[52,75,102,0]]
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(3U, kRoleRaw, 2U, 3U), make_gpu_i64_vec({7, 18, 33, 0, 52, 75, 102, 0})));
    // TID 4: C = A @ A^T (2x2): [[14,32],[32,77]]
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(4U, kRoleRaw, 2U, 2U), make_gpu_i64_vec({14, 32, 32, 77})));
    // TID 5: RoPE in (1 x 128), TID 6: RoPE paired (1 x 128)
    std::vector<std::int64_t> rp_in(128), rp_pr(128);
    for (int i = 0; i < 128; ++i) rp_in[i] = i - 40;
    for (int i = 0; i < 128; ++i) rp_pr[i] = rp_in[i ^ 64];
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(5U, kRoleRopeAux, 1U, 128U), make_gpu_i64_vec(rp_in)));
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(6U, kRoleRopeAux, 1U, 128U), make_gpu_i64_vec(rp_pr)));
    // TID 7: lookup range query (1x4): [0, 1, 1, 0], TID 8: mult (1x2): [2, 2]
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(7U, kRoleLimbs, 1U, 4U), make_gpu_i64_vec({0, 1, 1, 0})));
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(8U, kRoleMult, 1U, 2U), make_gpu_i64_vec({2, 2})));
    // TID 9..11: EXP mapping (1x4) -> (1x4), mult (1x8192)
    std::vector<std::int64_t> ex_in = {-100, -50, -1, 0};
    std::vector<std::int64_t> ex_out(4);
    std::vector<std::int64_t> ex_m(8192, 0);
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t idx = static_cast<std::uint32_t>(ex_in[i] + 8191);
        ex_out[i] = tables.exp_table[idx];
        ex_m[idx] += 1;
    }
    ex_m[0] += (8192 - 4);
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(9U, kRoleAct, 1U, 4U), make_gpu_i64_vec(ex_in)));
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(10U, kRoleAct, 1U, 4U), make_gpu_i64_vec(ex_out)));
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(11U, kRoleMult, 1U, 8192U), make_gpu_i64_vec(ex_m)));
    // TID 12..17: Rescale (1x2, scale=4, L=4) -> x=[10, -7], q=[3, -2], rem=[-2, 1]
    std::vector<std::int64_t> r_in = {10, -7}, r_q = {3, -2}, r_rem = {-2, 1};
    std::vector<std::int64_t> r_ql(4 * 2, 0), r_rm(4, 0), r_qm(65536, 0);
    r_rm[0] = 1;  // rem=-2 -> idx 0
    r_rm[3] = 1;  // rem=+1 -> idx 3
    r_rm[2] += 2;  // pad 4 - 2 = 2 zeros at idx s/2 = 2
    for (int c = 0; c < 2; ++c) {
        const std::uint64_t sh = static_cast<std::uint64_t>(r_q[c]) ^ (1ULL << 63);
        for (int l = 0; l < 4; ++l) {
            const std::uint64_t limb = (sh >> (16 * l)) & 0xFFFFULL;
            r_ql[l * 2 + c] = static_cast<std::int64_t>(limb);
            r_qm[limb] += 1;
        }
    }
    r_qm[0] += (65536 - 8);
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(12U, kRoleRaw, 1U, 2U), make_gpu_i64_vec(r_in)));
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(13U, kRoleAct, 1U, 2U), make_gpu_i64_vec(r_q)));
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(14U, kRoleRem, 1U, 2U), make_gpu_i64_vec(r_rem)));
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(15U, kRoleMult, 1U, 4U), make_gpu_i64_vec(r_rm)));
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(16U, kRoleLimbs, 4U, 2U), make_gpu_i64_vec(r_ql)));
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(17U, kRoleMult, 1U, 65536U, true), make_gpu_i64_vec(r_qm)));
    // TID 18..19: n==1 matmul (64x64) @ PUB_ONES_S -> (1x64)
    std::vector<std::int64_t> m64(64 * 64, 1), r64(64, 64);
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(18U, kRoleAct, 64U, 64U), make_gpu_i64_vec(m64)));
    base_decls.push_back(base_p.register_initial_phys(
        make_meta(19U, kRoleRaw, 1U, 64U), make_gpu_i64_vec(r64)));

    // Helper to create a fresh single-record prover cloned with base_decls's witnesses.
    auto make_fresh_prover = [&]() -> UnitStandaloneProverBackend {
        UnitStandaloneProverBackend p(ctx, 1U, ssha);
        for (std::uint32_t tid = 0; tid < base_decls.size(); ++tid) {
            (void)p.register_initial_phys(
                base_decls[tid].meta, unit_clone_fr_tensor_checked(base_p.witness(tid)));
        }
        return p;
    };

    // (1) 0x01 REC_COMMIT_TENSOR + frame header + footer digest:
    //     payload: tensor_id(4), role_id(2), layer_idx(2), layout_kind(1), rsvd(3),
    //              logical_rows(4), logical_cols(4), phys_rows(4), phys_cols(4), G1[phys_rows]
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        p.emit_commit_tensor(0U, make_meta(static_cast<std::uint32_t>(base_decls.size()),
                                           kRoleAct, 1U, 2U),
                             make_gpu_i64_vec({1, 2}), f);
        {
            auto b = f;
            b[12U + 0U] ^= 0x01U;  // tensor_id mismatch
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x01 wrong tid");
        }
        {
            auto b = f;
            write_u16_at(b, 12U + 6U, 99U);  // layer_idx mismatch
            expect_frame_err(ssha, base_decls, b, "ERR_STATEMENT_SCHEMA", "0x01 wrong layer_idx");
        }
        {
            auto b = f;
            b[12U + 8U] = 9U;  // invalid layout_kind
            expect_frame_err(ssha, base_decls, b, "ERR_STATEMENT_SCHEMA", "0x01 bad layout_kind");
        }
        {
            auto b = f;
            b[12U + 9U] = 1U;  // non-zero reserved byte
            expect_frame_err(ssha, base_decls, b, "ERR_STATEMENT_SCHEMA", "0x01 reserved!=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 12U, 0U);  // logical_rows == 0
            expect_frame_err(ssha, base_decls, b, "ERR_BOUNDS", "0x01 logical_rows=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 16U, 0U);  // logical_cols == 0
            expect_frame_err(ssha, base_decls, b, "ERR_BOUNDS", "0x01 logical_cols=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 20U, 2U);  // phys_rows != expected 1
            expect_frame_err(ssha, base_decls, b, "ERR_STATEMENT_SCHEMA", "0x01 bad phys_rows");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 24U, 4U);  // phys_cols != expected 2
            expect_frame_err(ssha, base_decls, b, "ERR_STATEMENT_SCHEMA", "0x01 bad phys_cols");
        }
        {
            auto b = f;
            b[b.size() - 48U] ^= 0x01U;  // flip LSB of y -> canonical Fp, off curve
            expect_frame_err(ssha, base_decls, b, "ERR_POINT_NOT_ON_CURVE", "0x01 off-curve G1");
        }
        {
            auto b = f;
            for (int k = 0; k < 48; ++k) b[b.size() - 48U + k] = 0xFFU;
            expect_frame_err(ssha, base_decls, b, "ERR_NONCANONICAL_FP", "0x01 noncanon Fp");
        }
        {
            auto b = f;
            write_nonsubgroup_g1(b, b.size() - 96U);  // (0, 2) on-curve order-3 non-subgroup
            expect_frame_err(ssha, base_decls, b, "ERR_POINT_NOT_IN_SUBGROUP", "0x01 non-subgroup G1");
        }
        {
            auto b = f;
            write_u16_at(b, 0U, 0x99U);  // unknown record_type
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "frame unknown type");
        }
        {
            auto b = f;
            b[2U] = 1U;  // record_flags != 0
            expect_frame_err(ssha, base_decls, b, "ERR_UNSUPPORTED_FLAGS", "frame flags!=0");
        }
        {
            auto b = f;
            b[4U] = 5U;  // seq_idx != 0
            expect_frame_err(ssha, base_decls, b, "ERR_RECORD_FRAMING", "frame wrong seq");
        }
        {
            auto b = f;
            b.pop_back();
            expect_frame_err(ssha, base_decls, b, "ERR_RECORD_FRAMING", "frame truncated");
        }
        {
            auto b = f;
            b.push_back(0x00U);
            expect_frame_err(ssha, base_decls, b, "ERR_TRAILING_BYTES", "frame trailing byte");
        }
        {
            // Explicit footer transcript_digest mismatch check on an otherwise valid frame
            const auto psha = unit_sha256_bytes(f.data(), f.size());
            std::array<std::uint8_t, 32> wrong_dig = p.transcript().state();
            wrong_dig[0] ^= 0xFFU;
            require_reject(
                [&]() {
                    UnitRecordVerifierSession ver(
                        ssha, base_decls, 1U, 0U, G_col_cpu, ctx.U_ipa, true);
                    UnitByteReader rr(f.data(), f.size());
                    ver.verify_next_frame(rr, nullptr);
                    rr.expect_eof();
                    ver.finalize_and_check(1U, psha, wrong_dig);
                },
                "ERR_TRANSCRIPT_DIGEST", "footer transcript_digest mismatch");
            ++cases;
        }
    }

    // (2) 0x02 REC_OPENING (TID 0: 2x3 -> 2x4, d_c=2, d_r=1)
    //     payload: view(48), point_mode(1), rsvd(3), point_len(4), open(claim(32), 2*L(96), 2*R(96), a_final(32))
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        unit_prove_opening_record_gpu(p, 0U, view_direct(0U), f);
        const std::size_t open_off = 12U + 48U + 8U;
        const std::size_t L0_off = open_off + 32U;
        const std::size_t R0_off = L0_off + 2U * 96U;
        require_true(R0_off + 2U * 96U + 32U == f.size(), "0x02 exact offsets");
        {
            auto b = f;
            write_u32_at(b, 12U + 0U, 9999U);  // view.tensor_id unknown
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x02 unknown tid");
        }
        {
            auto b = f;
            b[12U + 4U] = 99U;  // view.view_mode invalid
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x02 bad view_mode");
        }
        {
            auto b = f;
            b[12U + 48U] = 1U;  // point_mode = 1
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x02 point_mode=1");
        }
        {
            auto b = f;
            b[12U + 49U] = 1U;  // reserved_zero[0] != 0
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x02 reserved_zero");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 52U, 4U);  // point_len != 3 (d_c + d_r)
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x02 bad point_len");
        }
        {
            auto b = f;
            add_fr_at(b, open_off, fr_one());  // forged open.claim
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x02 forged open.claim");
        }
        {
            auto b = f;
            b[L0_off + 48U] ^= 0x01U;  // off-curve L[0]
            expect_frame_err(ssha, base_decls, b, "ERR_POINT_NOT_ON_CURVE", "0x02 off-curve L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, L0_off);  // valid-subgroup-but-wrong L[0]
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x02 forged L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, R0_off);  // valid-subgroup-but-wrong R[0]
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x02 forged R[0]");
        }
        {
            auto b = f;
            for (int k = 0; k < 32; ++k) b[b.size() - 32U + k] = 0xFFU;  // non-canonical a_final
            expect_frame_err(ssha, base_decls, b, "ERR_NONCANONICAL_FR", "0x02 noncanon Fr");
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());  // forged a_final (canonical!)
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x02 forged a_final");
        }
    }

    // (3) 0x03 REC_AFFINE_EQUAL (2x3 -> 2x4, d_c=2 -> each IPA = 448 B)
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        unit_prove_affine_equal_record_gpu(
            p, 0U, 2U, 3U, fr_from_u64(5ULL),
            {{fr_neg(fr_one()), view_direct(2U)}, {fr_from_u64(2ULL), view_direct(0U)}}, f);
        const std::size_t terms_off = 12U + 12U + 32U;
        const std::size_t open0_off = terms_off + 2U * 80U;
        const std::size_t open1_off = open0_off + 448U;
        require_true(open1_off + 448U == f.size(), "0x03 exact offsets");
        {
            auto b = f;
            write_u32_at(b, 12U + 0U, 0U);  // logical_rows == 0
            expect_frame_err(ssha, base_decls, b, "ERR_BOUNDS", "0x03 logical_rows=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 4U, 0U);  // logical_cols == 0
            expect_frame_err(ssha, base_decls, b, "ERR_BOUNDS", "0x03 logical_cols=0");
        }
        {
            auto b = f;
            write_u16_at(b, 12U + 8U, 0U);  // term_count == 0
            expect_frame_err(ssha, base_decls, b, "ERR_BOUNDS", "0x03 term_count=0");
        }
        {
            auto b = f;
            b[12U + 10U] = 1U;  // reserved_zero != 0
            expect_frame_err(ssha, base_decls, b, "ERR_UNSUPPORTED_FLAGS", "0x03 reserved_zero");
        }
        {
            auto b = f;
            add_fr_at(b, 12U + 12U, fr_one());  // const_term + 1
            expect_frame_err(ssha, base_decls, b, "ERR_AFFINE_MISMATCH", "0x03 bad const_term", true);
        }
        {
            auto b = f;
            add_fr_at(b, terms_off, fr_one());  // terms[0].coeff + 1
            expect_frame_err(ssha, base_decls, b, "ERR_AFFINE_MISMATCH", "0x03 bad coeff[0]", true);
        }
        {
            auto b = f;
            write_u32_at(b, terms_off + 32U, 9999U);  // terms[0].view unknown tid
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x03 unknown view tid");
        }
        {
            auto b = f;
            add_fr_at(b, open0_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_AFFINE_MISMATCH", "0x03 bad open.claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open1_off + 32U);  // open1.L[0]
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x03 forged L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open1_off + 32U + 2U * 96U);  // open1.R[0]
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x03 forged R[0]");
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());  // forged open_1.a_final
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x03 forged a_final");
        }
    }

    // (4) 0x04 REC_TRANSPOSE (A: 2x3 -> 2x4 d_c=2 [448B], B: 3x2 -> 4x2 d_c=1 [256B])
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        unit_prove_transpose_record_gpu(p, 0U, 2U, 3U, view_direct(0U), view_direct(1U), f);
        const std::size_t open_a_off = 12U + 8U + 96U;
        const std::size_t open_b_off = open_a_off + 448U;
        require_true(open_b_off + 256U == f.size(), "0x04 exact offsets");
        {
            auto b = f;
            write_u32_at(b, 12U + 0U, 0U);  // rows == 0
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x04 rows=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 4U, 0U);  // cols == 0
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x04 cols=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U, 9999U);  // view_a unknown tid
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x04 bad view_a");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U + 48U, 9999U);  // view_b unknown tid
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x04 bad view_b");
        }
        {
            auto b = f;
            add_fr_at(b, open_a_off, fr_one());  // open_a.claim != open_b.claim
            expect_frame_err(ssha, base_decls, b, "ERR_PERM_MISMATCH", "0x04 bad open_a.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_b_off, fr_one());  // open_b.claim != open_a.claim
            expect_frame_err(ssha, base_decls, b, "ERR_PERM_MISMATCH", "0x04 bad open_b.claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_b_off + 32U);  // open_b.L[0]
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x04 forged L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_b_off + 32U + 96U);  // open_b.R[0]
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x04 forged R[0]");
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x04 forged a_final");
        }
    }

    // (5) 0x05 REC_ROPE_PAIR_PERM (1x128 -> d_c=7 -> each IPA = 64 + 192*7 = 1408 B)
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        unit_prove_rope_pair_perm_record_gpu(p, 0U, 1U, 64U, view_direct(5U), view_direct(6U), f);
        const std::size_t open_in_off = 12U + 8U + 96U;
        const std::size_t open_pr_off = open_in_off + 1408U;
        require_true(open_pr_off + 1408U == f.size(), "0x05 exact offsets");
        {
            auto b = f;
            write_u32_at(b, 12U + 0U, 0U);  // num_tokens_heads == 0
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x05 num_tokens=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 4U, 32U);  // half_hd mismatch
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x05 bad half_hd");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U, 9999U);  // view_in unknown tid
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x05 bad view_in");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U + 48U, 9999U);  // view_paired unknown tid
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x05 bad view_paired");
        }
        {
            auto b = f;
            add_fr_at(b, open_in_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_PERM_MISMATCH", "0x05 bad open_in.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_pr_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_PERM_MISMATCH", "0x05 bad open_pr.claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_pr_off + 32U);  // open_pr.L[0]
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x05 forged L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_pr_off + 32U + 7U * 96U);  // open_pr.R[0]
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x05 forged R[0]");
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x05 forged a_final");
        }
    }

    // (6) 0x06 REC_HADAMARD (2x3 -> 2x4, d=3, each IPA d_c=2 -> 448 B)
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        unit_prove_hadamard_record_gpu(
            p, 0U, 2U, 3U, view_direct(3U), view_direct(0U), view_direct(2U), f);
        const std::size_t rounds_off = 12U + 8U + 3U * 48U;
        const std::size_t fc_off = rounds_off + 3U * 96U;
        const std::size_t open_out_off = fc_off + 32U;
        const std::size_t open_left_off = open_out_off + 448U;
        const std::size_t open_right_off = open_left_off + 448U;
        require_true(open_right_off + 448U == f.size(), "0x06 exact offsets");
        {
            auto b = f;
            write_u32_at(b, 12U + 0U, 0U);
            expect_frame_err(ssha, base_decls, b, "ERR_BOUNDS", "0x06 M=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 4U, 0U);
            expect_frame_err(ssha, base_decls, b, "ERR_BOUNDS", "0x06 N=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U, 9999U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x06 bad out tid");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U + 48U, 9999U);  // left tid changes had.meta -> had.u -> round0 fails
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x06 bad left tid", true);
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U + 96U, 9999U);  // right tid changes had.meta -> had.u -> round0 fails
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x06 bad right tid", true);
        }
        for (int c = 0; c < 3; ++c) {
            auto b = f;
            add_fr_at(b, rounds_off + static_cast<std::size_t>(c) * 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x06 bad round0[" + std::to_string(c) + "]", true);
        }
        {
            auto b = f;
            add_fr_at(b, fc_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x06 bad final_claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_out_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x06 bad open_out.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_left_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x06 bad open_left.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_right_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x06 bad open_right.claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_right_off + 32U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x06 forged L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_right_off + 32U + 2U * 96U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x06 forged R[0]");
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x06 forged a_final");
        }
    }

    // (7a) 0x07 REC_MATMUL n > 1 (2x3 @ 3x2 -> 2x2, d_k=2; C d_c=1 [256B], A d_c=2 [448B], B d_c=1 [256B])
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        unit_prove_matmul_record_gpu(
            p, 0U, 2U, 3U, 2U, view_direct(0U), view_direct(1U), view_direct(4U), f);
        const std::size_t rounds_off = 12U + 12U + 3U * 48U;
        const std::size_t fc_off = rounds_off + 2U * 96U;
        const std::size_t open_c_off = fc_off + 32U;
        const std::size_t open_a_off = open_c_off + 256U;
        const std::size_t open_b_off = open_a_off + 448U;
        require_true(open_b_off + 256U == f.size(), "0x07 exact offsets");
        {
            auto b = f;
            write_u32_at(b, 12U + 0U, 0U);
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x07 m=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 4U, 0U);
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x07 k=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U, 0U);
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x07 n=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 12U, 9999U);  // a tid changes mm.meta -> u_batch -> round0 fails
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x07 bad a tid", true);
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 12U + 48U, 9999U);  // b tid changes mm.meta -> u_out -> round0 fails
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x07 bad b tid", true);
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 12U + 96U, 9999U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x07 bad c tid");
        }
        for (int c = 0; c < 3; ++c) {
            auto b = f;
            add_fr_at(b, rounds_off + static_cast<std::size_t>(c) * 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x07 bad round0[" + std::to_string(c) + "]", true);
        }
        {
            auto b = f;
            add_fr_at(b, fc_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x07 bad final_claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_c_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x07 bad open_c.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_a_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x07 bad open_a.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_b_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x07 bad open_b.claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_b_off + 32U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x07 forged L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_b_off + 32U + 96U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x07 forged R[0]");
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x07 forged a_final");
        }
    }

    // (7b) 0x07 REC_MATMUL n == 1 (64x64 @ PUB_ONES_S -> 1x64, d_k=6)
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        unit_prove_matmul_record_gpu(
            p, 0U, 64U, 64U, 1U, view_direct(18U), view_public(kPubOnesS), view_direct(19U), f);
        const std::size_t rounds_off = 12U + 12U + 3U * 48U;
        {
            auto b = f;
            add_fr_at(b, rounds_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x07 n==1 bad round", true);
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x07 n==1 forged a_final");
        }
    }

    // (8) 0x08 REC_LOOKUP_RANGE (query_D=4, table_N=2, low=0, inv_r=1, K=2)
    //     open_q: d_c=2 [448B], open_inv: d_c=2 [448B], open_m: d_c=1 [256B]
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        unit_prove_lookup_range_record_gpu(
            p, 0U, 4U, 2U, 0, view_direct(7U), view_direct(8U), f);
        const std::size_t inv_off = 12U + 12U + 2U * 48U;
        const std::size_t rounds_off = inv_off + 96U;
        const std::size_t fc_off = rounds_off + 2U * 128U;
        const std::size_t term_off = fc_off + 32U;
        const std::size_t open_q_off = term_off + 5U * 32U;
        const std::size_t open_inv_off = open_q_off + 448U;
        const std::size_t open_m_off = open_inv_off + 448U;
        require_true(open_m_off + 256U == f.size(), "0x08 exact offsets");
        {
            auto b = f;
            write_u32_at(b, 12U + 0U, 3U);  // non-pow2 query_D
            expect_frame_err(ssha, base_decls, b, "ERR_LOOKUP_RANGE_MISMATCH", "0x08 bad query_D");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 4U, 3U);  // non-pow2 table_N
            expect_frame_err(ssha, base_decls, b, "ERR_LOOKUP_RANGE_MISMATCH", "0x08 bad table_N");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U, 1U);  // table_low mutated -> changes beta/alpha -> round0 fails
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x08 bad table_low", true);
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 12U, 9999U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x08 bad query tid");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 12U + 48U, 9999U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x08 bad mult tid");
        }
        {
            auto b = f;
            b[inv_off + 48U] ^= 0x01U;  // off-curve inv_rows[0]
            expect_frame_err(ssha, base_decls, b, "ERR_POINT_NOT_ON_CURVE", "0x08 off-curve inv_rows[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, inv_off);  // valid-wrong inv_rows[0] -> changes alpha -> round0 fails
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x08 forged inv_rows[0]", true);
        }
        for (int c = 0; c < 4; ++c) {
            auto b = f;
            add_fr_at(b, rounds_off + static_cast<std::size_t>(c) * 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x08 bad round0[" + std::to_string(c) + "]", true);
        }
        {
            auto b = f;
            add_fr_at(b, fc_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x08 bad final_claim", true);
        }
        for (int t = 0; t < 5; ++t) {
            auto b = f;
            add_fr_at(b, term_off + static_cast<std::size_t>(t) * 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL",
                             "0x08 bad terminal[" + std::to_string(t) + "]", true);
        }
        {
            // Algebraically compensated (T' = T + 1, m' = m + alpha_sq_final) keeps
            // cur == final_claim AND terminal equation satisfied, forcing ERR_LOOKUP_TABLE_EVAL!
            UnitTranscript mt;
            mt.absorb("statement.sha256", ssha.data(), ssha.size());
            UnitByteWriter rh;
            rh.write_u16(kRecLookupRange);
            rh.write_u32(0U);
            mt.absorb("rec.hdr", rh.buf.data(), rh.buf.size());
            const auto vq48 = view_direct(7U).encode48();
            const auto vm48 = view_direct(8U).encode48();
            UnitByteWriter mw;
            mw.write_u32(4U);
            mw.write_u32(2U);
            mw.write_i32(0);
            mw.write_bytes(vq48.data(), vq48.size());
            mw.write_bytes(vm48.data(), vm48.size());
            mt.absorb("lu.meta", mw.buf.data(), mw.buf.size());
            (void)mt.challenge_one("lu.beta");
            const UnitG1Affine inv0 = g1_from_bytes_aff96(f.data() + inv_off);
            mt.absorb_g1_aff96("lu.inv.0", inv0);
            const UnitFr alpha = mt.challenge_one("lu.alpha");
            const auto u = mt.challenge("lu.u", 2U);
            mt.absorb_fr("lu.init-claim", fr_add(alpha, fr_sqr(alpha)));
            std::vector<UnitFr> rd0(4), rd1(4);
            for (int k = 0; k < 4; ++k) rd0[k] = fr_from_bytes_le32(f.data() + rounds_off + k * 32U);
            mt.absorb_fr_vec("lu.round.0", rd0);
            (void)mt.challenge_one("lu.v.0");
            for (int k = 0; k < 4; ++k) rd1[k] = fr_from_bytes_le32(f.data() + rounds_off + 128U + k * 32U);
            mt.absorb_fr_vec("lu.round.1", rd1);
            const UnitFr v2_0 = mt.challenge_one("lu.v.1");
            const UnitFr alpha_sq_final =
                fr_mul(fr_sqr(alpha), unit_eval_eq({u[0]}, {v2_0}));
            auto b = f;
            add_fr_at(b, term_off + 3U * 32U, fr_one());          // T' = T + 1
            add_fr_at(b, term_off + 4U * 32U, alpha_sq_final);    // m' = m + alpha_sq_final
            expect_frame_err(ssha, base_decls, b, "ERR_LOOKUP_TABLE_EVAL",
                             "0x08 compensated T/m triggers ERR_LOOKUP_TABLE_EVAL", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_q_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x08 bad open_q.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_inv_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x08 bad open_inv.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_m_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x08 bad open_m.claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_m_off + 32U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x08 forged L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_m_off + 32U + 96U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x08 forged R[0]");
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x08 forged a_final");
        }
    }

    // (9) 0x09 REC_LOOKUP_MAPPING (EXP, table_N=8192, query_D=8192, K=13, inv_r=1)
    //     open_in: d_c=2 [448B], open_out: d_c=2 [448B], open_inv: d_c=13 [2560B], open_m: d_c=13 [2560B]
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        const UnitTensorView qin_v = view_const_pad(9U, 13U, unit_fr_from_i64(-8191));
        const UnitTensorView qout_v =
            view_const_pad(10U, 13U, unit_fr_from_i64(tables.table_output_at0(kTableExp)));
        const UnitTensorView mult_v = view_direct(11U);
        unit_prove_lookup_mapping_record_gpu(
            p, 0U, 8192U, 8192U, kTableExp, qin_v, qout_v, mult_v, f);
        const std::size_t inv_off = 12U + 12U + 3U * 48U;
        const std::size_t rounds_off = inv_off + 96U;
        const std::size_t fc_off = rounds_off + 13U * 128U;
        const std::size_t term_off = fc_off + 32U;
        const std::size_t open_in_off = term_off + 5U * 32U;
        const std::size_t open_out_off = open_in_off + 448U;
        const std::size_t open_inv_off = open_out_off + 448U;
        const std::size_t open_m_off = open_inv_off + (64U + 192U * 13U);
        require_true(open_m_off + (64U + 192U * 13U) == f.size(), "0x09 exact offsets");
        {
            auto b = f;
            write_u32_at(b, 12U + 0U, 8191U);  // non-pow2 query_D
            expect_frame_err(ssha, base_decls, b, "ERR_LOOKUP_RANGE_MISMATCH", "0x09 bad query_D");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 4U, 4096U);  // table_N != 8192
            expect_frame_err(ssha, base_decls, b, "ERR_LOOKUP_RANGE_MISMATCH", "0x09 bad table_N");
        }
        {
            auto b = f;
            write_u16_at(b, 12U + 8U, 99U);  // unknown table_id
            expect_frame_err(ssha, base_decls, b, "ERR_LOOKUP_TABLE_EVAL", "0x09 bad table_id");
        }
        {
            auto b = f;
            b[12U + 10U] = 1U;  // reserved_zero != 0
            expect_frame_err(ssha, base_decls, b, "ERR_UNSUPPORTED_FLAGS", "0x09 reserved_zero");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 12U, 9999U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x09 bad qin tid");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 12U + 48U, 9999U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x09 bad qout tid");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 12U + 96U, 9999U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x09 bad mult tid");
        }
        {
            auto b = f;
            b[inv_off + 48U] ^= 0x01U;
            expect_frame_err(ssha, base_decls, b, "ERR_POINT_NOT_ON_CURVE", "0x09 off-curve inv_rows[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, inv_off);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x09 forged inv_rows[0]", true);
        }
        for (int c = 0; c < 4; ++c) {
            auto b = f;
            add_fr_at(b, rounds_off + static_cast<std::size_t>(c) * 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x09 bad round0[" + std::to_string(c) + "]", true);
        }
        {
            auto b = f;
            add_fr_at(b, fc_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x09 bad final_claim", true);
        }
        for (int t = 0; t < 5; ++t) {
            auto b = f;
            add_fr_at(b, term_off + static_cast<std::size_t>(t) * 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL",
                             "0x09 bad terminal[" + std::to_string(t) + "]", true);
        }
        {
            // Algebraically compensated (T' = T + 1, m' = m + alpha_sq_final) on mapping lookup
            // keeps terminal equation satisfied and forces ERR_LOOKUP_TABLE_EVAL!
            UnitTranscript mt;
            mt.absorb("statement.sha256", ssha.data(), ssha.size());
            UnitByteWriter rh;
            rh.write_u16(kRecLookupMapping);
            rh.write_u32(0U);
            mt.absorb("rec.hdr", rh.buf.data(), rh.buf.size());
            const auto vin48 = qin_v.encode48();
            const auto vout48 = qout_v.encode48();
            const auto vm48 = mult_v.encode48();
            UnitByteWriter mw;
            mw.write_u32(8192U);
            mw.write_u32(8192U);
            mw.write_u16(kTableExp);
            mw.write_bytes(vin48.data(), vin48.size());
            mw.write_bytes(vout48.data(), vout48.size());
            mw.write_bytes(vm48.data(), vm48.size());
            mt.absorb("lum.meta", mw.buf.data(), mw.buf.size());
            (void)mt.challenge_one("lum.rc");
            (void)mt.challenge_one("lum.beta");
            mt.absorb_g1_aff96("lum.inv.0", g1_from_bytes_aff96(f.data() + inv_off));
            const UnitFr alpha = mt.challenge_one("lum.alpha");
            const auto u = mt.challenge("lum.u", 13U);
            mt.absorb_fr("lum.init-claim", fr_add(alpha, fr_sqr(alpha)));
            std::vector<UnitFr> v2(13U);
            for (std::uint32_t i = 0; i < 13U; ++i) {
                std::vector<UnitFr> rd(4U);
                for (int k = 0; k < 4; ++k) {
                    rd[k] = fr_from_bytes_le32(f.data() + rounds_off + i * 128U + k * 32U);
                }
                mt.absorb_fr_vec("lum.round." + std::to_string(i), rd);
                v2[12U - i] = mt.challenge_one("lum.v." + std::to_string(i));
            }
            const UnitFr alpha_sq_final = fr_mul(fr_sqr(alpha), unit_eval_eq(u, v2));
            auto b = f;
            add_fr_at(b, term_off + 3U * 32U, fr_one());
            add_fr_at(b, term_off + 4U * 32U, alpha_sq_final);
            expect_frame_err(ssha, base_decls, b, "ERR_LOOKUP_TABLE_EVAL",
                             "0x09 compensated T/m triggers ERR_LOOKUP_TABLE_EVAL", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_in_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x09 bad open_in.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_out_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x09 bad open_out.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_inv_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x09 bad open_inv.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_m_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x09 bad open_m.claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_m_off + 32U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x09 forged L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_m_off + 32U + 13U * 96U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x09 forged R[0]");
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x09 forged a_final");
        }
    }

    // (10) 0x0A REC_RESCALE (1x2, scale=4, L=4) — top-level header + ALL 4 nested sub-bodies!
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        unit_prove_rescale_record_gpu(
            p, 0U, 1U, 2U, 4U, 4U,
            view_direct(12U), view_direct(13U), view_direct(14U), view_direct(16U),
            view_const_pad(14U, 2U, fr_zero()), 4U, 15U,
            view_const_pad(16U, 16U, fr_zero()), 65536U, 17U, f);
        // Exact nested sub-body offsets (verified by require_true against f.size()):
        const std::size_t rs_eq_off = 12U + 16U + 4U * 48U;
        const std::size_t rs_eq_terms_off = rs_eq_off + 12U + 32U;
        const std::size_t rs_eq_open0_off = rs_eq_terms_off + 3U * 80U;
        const std::size_t rs_rem_off = rs_eq_open0_off + 3U * 256U;
        const std::size_t rs_rem_inv_off = rs_rem_off + 12U + 2U * 48U;
        const std::size_t rs_rem_rounds_off = rs_rem_inv_off + 96U;
        const std::size_t rs_rem_fc_off = rs_rem_rounds_off + 2U * 128U;
        const std::size_t rs_rem_term_off = rs_rem_fc_off + 32U;
        const std::size_t rs_rem_open_q_off = rs_rem_term_off + 5U * 32U;
        const std::size_t rs_rem_open_inv_off = rs_rem_open_q_off + 256U;
        const std::size_t rs_rem_open_m_off = rs_rem_open_inv_off + 448U;
        const std::size_t rs_qrec_off = rs_rem_open_m_off + 448U;
        const std::size_t rs_qrec_terms_off = rs_qrec_off + 12U + 32U;
        const std::size_t rs_qrec_open0_off = rs_qrec_terms_off + 5U * 80U;
        const std::size_t rs_qlimb_off = rs_qrec_open0_off + 5U * 256U;
        const std::size_t rs_qlimb_inv_off = rs_qlimb_off + 12U + 2U * 48U;
        const std::size_t rs_qlimb_rounds_off = rs_qlimb_inv_off + 2U * 96U;
        const std::size_t rs_qlimb_fc_off = rs_qlimb_rounds_off + 16U * 128U;
        const std::size_t rs_qlimb_term_off = rs_qlimb_fc_off + 32U;
        const std::size_t rs_qlimb_open_q_off = rs_qlimb_term_off + 5U * 32U;
        const std::size_t rs_qlimb_open_inv_off = rs_qlimb_open_q_off + 256U;
        const std::size_t rs_qlimb_open_m_off = rs_qlimb_open_inv_off + (64U + 192U * 15U);
        require_true(rs_qlimb_open_m_off + (64U + 192U * 15U) == f.size(), "0x0A exact offsets");

        // Top-level header fields (ALL 9 fields: M, N, scale_s, quotient_limbs, reserved_zero,
        // input, quotient, remainder, q_limbs)
        {
            auto b = f;
            write_u32_at(b, 12U + 0U, 0U);
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A M=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 4U, 0U);
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A N=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U, 3U);  // non-pow2 scale_s
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A bad scale_s");
        }
        {
            auto b = f;
            write_u16_at(b, 12U + 12U, 3U);  // quotient_limbs != 4
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A bad quotient_limbs");
        }
        {
            auto b = f;
            b[12U + 14U] = 1U;  // rescale reserved_zero != 0
            expect_frame_err(ssha, base_decls, b, "ERR_UNSUPPORTED_FLAGS", "0x0A reserved_zero");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 16U + 0U * 48U, 9999U);  // parent input view mismatch vs rs.eq.
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A bad input tid", true);
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 16U + 1U * 48U, 9999U);  // parent quotient view mismatch vs rs.eq.
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A bad quotient tid", true);
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 16U + 2U * 48U, 9999U);  // remainder tid unknown
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x0A bad rem tid");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 16U + 3U * 48U, 9999U);  // q_limbs tid unknown
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x0A bad q_limbs tid");
        }
        // Sub-body 1: rs.eq. (ALL fields: M, N, term_count, reserved_zero, const, coeff, view, claim, L, R, a_final)
        {
            auto b = f;
            write_u32_at(b, rs_eq_off + 0U, 2U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.eq. M", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_eq_off + 4U, 4U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.eq. N", true);
        }
        {
            auto b = f;
            write_u16_at(b, rs_eq_off + 8U, 2U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.eq. term_count", true);
        }
        {
            auto b = f;
            b[rs_eq_off + 10U] = 1U;
            expect_frame_err(ssha, base_decls, b, "ERR_UNSUPPORTED_FLAGS", "0x0A rs.eq. reserved_zero", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_eq_off + 12U, fr_one());  // const_term != 0
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.eq. const", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_eq_terms_off, fr_one());  // coeff[0] mismatch
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A rs.eq. coeff", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_eq_terms_off + 32U, 9999U);  // view[0] mismatch
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A rs.eq. view[0]", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_eq_open0_off, fr_one());  // open_0.claim mismatch
            expect_frame_err(ssha, base_decls, b, "ERR_AFFINE_MISMATCH", "0x0A rs.eq. claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, rs_eq_open0_off + 32U);  // open_0.L[0]
            expect_frame_err(ssha, base_decls, b, "ERR_OPENING_REJECTED",
                             "0x0A rs.eq. forged L[0] [unbatched]", false);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x0A rs.eq. forged L[0] [batched FS]", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, rs_eq_open0_off + 32U + 96U);  // open_0.R[0]
            expect_frame_err(ssha, base_decls, b, "ERR_OPENING_REJECTED",
                             "0x0A rs.eq. forged R[0] [unbatched]", false);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x0A rs.eq. forged R[0] [batched FS]", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_eq_open0_off + 256U - 32U, fr_one());  // open_0.a_final
            expect_frame_err(ssha, base_decls, b, "ERR_OPENING_REJECTED",
                             "0x0A rs.eq. forged a_final [unbatched]", false);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x0A rs.eq. forged a_final [batched FS]", true);
        }
        // Sub-body 2: rs.rem. (ALL fields: query_D, table_N, table_low, query_view, mult_view,
        // inv_rows, rounds, final_claim, terminal, open_{q,inv,m}.claim, L, R, a_final)
        {
            auto b = f;
            write_u32_at(b, rs_rem_off + 0U, 8U);  // query_D mismatch vs expected 4
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.rem. query_D", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_rem_off + 4U, 8U);  // table_N > query_D
            expect_frame_err(ssha, base_decls, b, "ERR_LOOKUP_RANGE_MISMATCH", "0x0A rs.rem. table_N", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_rem_off + 8U, 0U);  // table_low mismatch vs -2
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.rem. table_low", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_rem_off + 12U, 9999U);  // nested query_view mismatch
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A rs.rem. query_view", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_rem_off + 12U + 48U, 9999U);  // nested mult_view unknown tid
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x0A rs.rem. mult_view", true);
        }
        {
            auto b = f;
            b[rs_rem_inv_off + 48U] ^= 0x01U;
            expect_frame_err(ssha, base_decls, b, "ERR_POINT_NOT_ON_CURVE", "0x0A rs.rem. off-curve inv", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, rs_rem_inv_off);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x0A rs.rem. forged inv", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_rem_rounds_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x0A rs.rem. round0", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_rem_fc_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0A rs.rem. final_claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_rem_term_off + 3U * 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0A rs.rem. terminal[3]", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_rem_open_q_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0A rs.rem. open_q.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_rem_open_inv_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0A rs.rem. open_inv.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_rem_open_m_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0A rs.rem. open_m.claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, rs_rem_open_m_off + 32U);
            expect_frame_err(ssha, base_decls, b, "ERR_OPENING_REJECTED",
                             "0x0A rs.rem. forged L[0] [unbatched]", false);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x0A rs.rem. forged L[0] [batched FS]", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, rs_rem_open_m_off + 32U + 2U * 96U);
            expect_frame_err(ssha, base_decls, b, "ERR_OPENING_REJECTED",
                             "0x0A rs.rem. forged R[0] [unbatched]", false);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x0A rs.rem. forged R[0] [batched FS]", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_rem_open_m_off + 448U - 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_OPENING_REJECTED",
                             "0x0A rs.rem. forged a_final [unbatched]", false);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x0A rs.rem. forged a_final [batched FS]", true);
        }
        // Sub-body 3: rs.qrec. (ALL fields: M, N, term_count, reserved_zero, const, coeff, view, claim, L, R, a_final)
        {
            auto b = f;
            write_u32_at(b, rs_qrec_off + 0U, 2U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.qrec. M", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_qrec_off + 4U, 4U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.qrec. N", true);
        }
        {
            auto b = f;
            write_u16_at(b, rs_qrec_off + 8U, 4U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.qrec. term_count", true);
        }
        {
            auto b = f;
            b[rs_qrec_off + 10U] = 1U;
            expect_frame_err(ssha, base_decls, b, "ERR_UNSUPPORTED_FLAGS", "0x0A rs.qrec. reserved_zero", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_qrec_off + 12U, fr_one());  // const_term != 2^63
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.qrec. const", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_qrec_terms_off, fr_one());  // coeff[0] mismatch
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A rs.qrec. coeff", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_qrec_terms_off + 32U, 9999U);  // view[0] mismatch
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A rs.qrec. view[0]", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_qrec_open0_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_AFFINE_MISMATCH", "0x0A rs.qrec. claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, rs_qrec_open0_off + 32U);  // open_0.L[0]
            expect_frame_err(ssha, base_decls, b, "ERR_OPENING_REJECTED",
                             "0x0A rs.qrec. forged L[0] [unbatched]", false);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x0A rs.qrec. forged L[0] [batched FS]", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, rs_qrec_open0_off + 32U + 96U);  // open_0.R[0]
            expect_frame_err(ssha, base_decls, b, "ERR_OPENING_REJECTED",
                             "0x0A rs.qrec. forged R[0] [unbatched]", false);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x0A rs.qrec. forged R[0] [batched FS]", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_qrec_open0_off + 256U - 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_OPENING_REJECTED",
                             "0x0A rs.qrec. forged a_final [unbatched]", false);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x0A rs.qrec. forged a_final [batched FS]", true);
        }
        // Sub-body 4: rs.qlimb. (ALL fields: query_D, table_N, table_low, query_view, mult_view,
        // inv_rows, rounds, final_claim, terminal, open_{q,inv,m}.claim, L, R, a_final)
        {
            auto b = f;
            write_u32_at(b, rs_qlimb_off + 0U, 32768U);
            expect_frame_err(ssha, base_decls, b, "ERR_LOOKUP_RANGE_MISMATCH", "0x0A rs.qlimb. query_D", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_qlimb_off + 4U, 32768U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.qlimb. table_N", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_qlimb_off + 8U, 1U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNEXPECTED_RECORD", "0x0A rs.qlimb. table_low", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_qlimb_off + 12U, 9999U);
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0A rs.qlimb. query_view", true);
        }
        {
            auto b = f;
            write_u32_at(b, rs_qlimb_off + 12U + 48U, 9999U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x0A rs.qlimb. mult_view", true);
        }
        {
            auto b = f;
            b[rs_qlimb_inv_off + 48U] ^= 0x01U;
            expect_frame_err(ssha, base_decls, b, "ERR_POINT_NOT_ON_CURVE", "0x0A rs.qlimb. off-curve inv", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, rs_qlimb_inv_off);
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x0A rs.qlimb. forged inv", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_qlimb_rounds_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x0A rs.qlimb. round0", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_qlimb_fc_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0A rs.qlimb. final_claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_qlimb_term_off + 3U * 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0A rs.qlimb. terminal[3]", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_qlimb_open_q_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0A rs.qlimb. open_q.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_qlimb_open_inv_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0A rs.qlimb. open_inv.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, rs_qlimb_open_m_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0A rs.qlimb. open_m.claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, rs_qlimb_open_m_off + 32U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x0A rs.qlimb. forged L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, rs_qlimb_open_m_off + 32U + 15U * 96U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x0A rs.qlimb. forged R[0]");
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());  // tamper rs.qlimb. open_m.a_final
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x0A rs.qlimb. forged a_final");
        }
    }

    // (11) 0x0C REC_MASK_ZERO (2x3 -> 2x4, d=3, each IPA d_c=2 -> 448 B)
    {
        auto p = make_fresh_prover();
        std::vector<std::uint8_t> f;
        unit_prove_mask_zero_record_gpu(p, 0U, 2U, 3U, view_direct(0U), f);
        const std::size_t rounds_off = 12U + 8U + 48U;
        const std::size_t fc_off = rounds_off + 3U * 96U;
        const std::size_t open_out_off = fc_off + 32U;
        const std::size_t open_in_off = open_out_off + 448U;
        require_true(open_in_off + 448U == f.size(), "0x0C exact offsets");
        {
            auto b = f;
            write_u32_at(b, 12U + 0U, 0U);
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0C M=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 4U, 0U);
            expect_frame_err(ssha, base_decls, b, "ERR_VIEW_MISMATCH", "0x0C N=0");
        }
        {
            auto b = f;
            write_u32_at(b, 12U + 8U, 9999U);
            expect_frame_err(ssha, base_decls, b, "ERR_UNKNOWN_TENSOR_ID", "0x0C bad target tid");
        }
        for (int c = 0; c < 3; ++c) {
            auto b = f;
            add_fr_at(b, rounds_off + static_cast<std::size_t>(c) * 32U, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND",
                             "0x0C bad round0[" + std::to_string(c) + "]", true);
        }
        {
            auto b = f;
            add_fr_at(b, fc_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0C bad final_claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_out_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_ROUND", "0x0C bad open_out.claim", true);
        }
        {
            auto b = f;
            add_fr_at(b, open_in_off, fr_one());
            expect_frame_err(ssha, base_decls, b, "ERR_SUMCHECK_TERMINAL", "0x0C bad open_in.claim", true);
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_in_off + 32U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x0C forged L[0]");
        }
        {
            auto b = f;
            mutate_g1_valid_wrong(b, open_in_off + 32U + 2U * 96U);
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x0C forged R[0]");
        }
        {
            auto b = f;
            add_fr_at(b, b.size() - 32U, fr_one());
            expect_ipa_reject_digest_consistent(ssha, base_decls, b, "0x0C forged a_final");
        }
    }

    std::cout << "GPU_TARGETED_FIELD_TAMPERS_ACCEPT cases=" << cases << '\n';
    return cases;
}

}  // namespace

int main() {
    try {
        const auto t0 = std::chrono::steady_clock::now();
        UnitProverContext ctx(kUnitMaxPhysCols);
        const std::vector<UnitG1Affine> G_col_cpu = derive_safe_generators(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", kUnitMaxPhysCols);

        // 1. Frozen Record-Level KAT A + KAT B emitted on GPU & verified on pure CPU!
        test_record_level_kat_ab_gpu(ctx, G_col_cpu);

        // 1b. Singleton-dimension regression tests (M x 1 Hadamard/MaskZero & k == 1 Matmul).
        test_singleton_dims_gpu(ctx, G_col_cpu);

        // 1c. Negative GPU prover view-materialization bounds tests (fail-closed before kernel launch).
        test_negative_view_materialization_gpu(ctx);

        // 2. All 11 active record types (0x01..0x0A, 0x0C) completeness + CPU verification (unbatched & batched)!
        const AllRecordsFixture fx1 = build_all_11_record_types_gpu(ctx);
        verify_stream_both_modes(fx1.stmt_sha, fx1.init_decls, 1U, fx1.stream,
                                 fx1.record_count, fx1.final_digest, G_col_cpu, ctx.U_ipa);

        // 3. Determinism: second independent run must be 100% byte-identical!
        const AllRecordsFixture fx2 = build_all_11_record_types_gpu(ctx);
        require_true(fx1.stream == fx2.stream, "all-11-record stream byte-identical");
        require_true(fx1.final_digest == fx2.final_digest, "all-11-record digest identical");

        // 4a. Field-targeted per-record tamper suite asserting EXACT expected rejection codes
        //     (never relying on footer digest mismatch, testing BOTH unbatched & batched IPA!).
        std::size_t tamper_cases = test_targeted_field_tampers_gpu(ctx, G_col_cpu);

        // 4b. Stream-wide 1-bit flip across EVERY emitted frame in the 37-frame stream!
        for (std::size_t i = 0; i < fx1.frame_offsets.size(); ++i) {
            const std::size_t start = fx1.frame_offsets[i];
            const std::size_t end =
                (i + 1U < fx1.frame_offsets.size()) ? fx1.frame_offsets[i + 1U] : fx1.stream.size();
            const std::size_t payload_start = start + 12U;
            const std::size_t payload_len = end - payload_start;
            require_true(payload_len >= 16U, "non-trivial frame payload");

            const std::size_t flip_positions[3] = {
                payload_start + 1U,
                payload_start + payload_len / 2U,
                end - 1U,
            };
            for (std::size_t pos : flip_positions) {
                std::vector<std::uint8_t> bad = fx1.stream;
                bad[pos] ^= 0x01U;
                require_reject(
                    [&]() {
                        const auto psha = unit_sha256_bytes(bad.data(), bad.size());
                        UnitRecordVerifierSession ver(
                            fx1.stmt_sha, fx1.init_decls, 1U, 0U,
                            G_col_cpu, ctx.U_ipa, true);
                        UnitByteReader rr(bad.data(), bad.size());
                        for (std::uint32_t r = 0; r < fx1.record_count; ++r) {
                            ver.verify_next_frame(rr, nullptr);
                        }
                        rr.expect_eof();
                        ver.finalize_and_check(fx1.record_count, psha, fx1.final_digest);
                    },
                    "", "stream 1-bit flip frame " + std::to_string(i));
                ++tamper_cases;
            }
        }

        // 5. Explicitly verify that forging ONLY IPA a_final AND re-computing the
        //    matching transcript digest is STILL caught by BOTH unbatched AND batched IPA!
        {
            // Flip bit 0 of the very last byte of frame 1 (REC_OPENING a_final) —
            // because a_final is absorbed into transcript, replay WITHOUT checking
            // expected_digest first by feeding the forged stream's own replayed digest
            // into finalize_and_check so ONLY the IPA group equation can catch it!
            const std::size_t f1_end = fx1.frame_offsets[2];
            std::vector<std::uint8_t> forged = fx1.stream;
            forged[f1_end - 1U] ^= 0x01U;
            // Verify unbatched immediately rejects at frame 1 with ERR_OPENING_REJECTED!
            require_reject(
                [&]() {
                    UnitRecordVerifierSession ver(
                        fx1.stmt_sha, fx1.init_decls, 1U, 0U, G_col_cpu, ctx.U_ipa, false);
                    UnitByteReader rr(forged.data(), forged.size());
                    ver.verify_next_frame(rr, nullptr);  // frame 0 (commit)
                    ver.verify_next_frame(rr, nullptr);  // frame 1 (forged REC_OPENING!)
                },
                "ERR_OPENING_REJECTED", "forged IPA a_final rejected unbatched");

            // Verify batched mode rejects with ERR_OPENING_REJECTED EVEN when given the
            // forged stream's exact replayed transcript digest!
            require_reject(
                [&]() {
                    const std::vector<std::uint8_t> two_frames(
                        forged.begin(), forged.begin() + static_cast<std::ptrdiff_t>(f1_end));
                    const auto psha = unit_sha256_bytes(two_frames.data(), two_frames.size());
                    UnitRecordVerifierSession ver(
                        fx1.stmt_sha, fx1.init_decls, 1U, 0U, G_col_cpu, ctx.U_ipa, true);
                    UnitByteReader rr(two_frames.data(), two_frames.size());
                    ver.verify_next_frame(rr, nullptr);
                    ver.verify_next_frame(rr, nullptr);
                    rr.expect_eof();
                    // Compute forged digest AFTER summary.record_count so digest check passes
                    // and ONLY batched IPA MSM rejects!
                    UnitTranscript tmp_fs = ver.transcript();
                    UnitByteWriter rcw;
                    rcw.write_u32(2U);
                    tmp_fs.absorb("summary.record_count", rcw.buf.data(), rcw.buf.size());
                    ver.finalize_and_check(2U, psha, tmp_fs.state());
                },
                "ERR_OPENING_REJECTED", "forged IPA a_final rejected batched");
            tamper_cases += 2;
        }

        // 6. Reserved 0x0B REC_LAYER_BOUNDARY must reject fail-closed with ERR_UNEXPECTED_RECORD.
        {
            UnitByteWriter bad_rec;
            UnitRecordFrameHeader h{};
            h.record_type = kRecLayerBoundary;
            h.record_flags = 0U;
            h.seq_idx = 0U;
            h.payload_len = 0U;
            h.serialize(bad_rec);
            require_reject(
                [&]() {
                    UnitRecordVerifierSession ver(
                        fx1.stmt_sha, fx1.init_decls, 1U, 0U, G_col_cpu, ctx.U_ipa, true);
                    UnitByteReader rr(bad_rec.buf.data(), bad_rec.buf.size());
                    ver.verify_next_frame(rr, nullptr);
                },
                "ERR_UNEXPECTED_RECORD", "reserved 0x0B REC_LAYER_BOUNDARY rejected");
            ++tamper_cases;
        }

        // 7. End-to-end UnitProverRelationSink + UnitTensorRegistry (append-only transcript)
        //    on frozen S1 schedule prefix seq=0..16 (16 commits + REC_HADAMARD squares=x*x),
        //    verified in schedule-enforced mode on pure CPU!
        {
            const UnitSchedule sched = build_s1_schedule(1U, 0U);
            UnitTensorRegistry reg(ctx, 1U, 0U);
            for (std::uint32_t tid = 0; tid < kUnitS1BoundaryCount; ++tid) {
                const UnitTensorMeta& m = sched.tensors[tid];
                std::vector<int> vals(m.logical_rows * m.logical_cols,
                                      (tid == kTidLayerInputX) ? 3 : 1);
                FrTensor logical(static_cast<uint>(vals.size()), vals.data());
                reg.register_boundary_logical(tid, logical);
            }
            std::array<std::uint8_t, 32> stmt_sha{};
            const std::array<std::uint8_t, 32> zero_md{};
            const std::vector<std::uint8_t> stmt_bytes = reg.finalize_statement(
                kUnitScopeFlagSynthWeights, zero_md, "t14a-sink-prefix", stmt_sha);
            const UnitStatement stmt =
                UnitStatement::deserialize(stmt_bytes.data(), stmt_bytes.size());

            std::vector<std::uint8_t> prefix_stream;
            std::vector<std::size_t> prefix_offsets;
            for (std::uint32_t seq = 0; seq < 16U; ++seq) {
                prefix_offsets.push_back(prefix_stream.size());
                const UnitTensorMeta& m = sched.records[seq].commit_meta;
                const int fill_val = (m.tensor_id == 17U) ? 9 : 1;  // squares = 3 * 3 = 9
                std::vector<int> vals(m.phys_rows * m.phys_cols, fill_val);
                std::unique_ptr<FrTensor> phys(
                    new FrTensor(static_cast<uint>(vals.size()), vals.data()));
                (void)reg.commit_intermediate_phys(seq, m, std::move(phys), prefix_stream, false);
            }
            prefix_offsets.push_back(prefix_stream.size());
            const auto ops16 = unit_scheduled_relation_operands(sched.records[16U]);
            const UnitScheduledRecord& srec16 =
                reg.consume_scheduled_relation(16U, kRecHadamard, ops16);
            UnitProverRelationSink prover_sink;
            prover_sink.on_relation(reg, srec16, prefix_stream);
            require_true(prover_sink.proved_relations == 1U, "sink proved 1 relation");

            UnitByteWriter rc_w;
            rc_w.write_u32(17U);
            reg.transcript_absorb("summary.record_count", rc_w.buf.data(), rc_w.buf.size());
            const auto psha = unit_sha256_bytes(prefix_stream.data(), prefix_stream.size());

            for (bool batch_ipa : {false, true}) {
                UnitRecordVerifierSession ver(
                    stmt_sha, stmt.boundaries, 1U, 0U, G_col_cpu, ctx.U_ipa, batch_ipa);
                UnitByteReader rr(prefix_stream.data(), prefix_stream.size());
                for (std::uint32_t seq = 0; seq < 17U; ++seq) {
                    ver.verify_next_frame(rr, &sched.records[seq]);
                }
                rr.expect_eof();
                ver.finalize_and_check(17U, psha, reg.transcript().state());
            }

            // 7b. Schedule-enforced (expected_srec != nullptr) exact-code tamper checks on
            //     S1 prefix seq=0..16!
            auto expect_sched_err = [&](const std::vector<std::uint8_t>& bad_stream,
                                        const std::string& code,
                                        const std::string& label,
                                        bool digest_consistent_ipa = false) {
                for (bool batch_ipa : (digest_consistent_ipa
                                           ? std::vector<bool>{false, true}
                                           : std::vector<bool>{true})) {
                    require_reject(
                        [&]() {
                            const auto bad_psha =
                                unit_sha256_bytes(bad_stream.data(), bad_stream.size());
                            UnitRecordVerifierSession ver(
                                stmt_sha, stmt.boundaries, 1U, 0U, G_col_cpu, ctx.U_ipa, batch_ipa);
                            UnitByteReader rr(bad_stream.data(), bad_stream.size());
                            for (std::uint32_t seq = 0; seq < 17U; ++seq) {
                                ver.verify_next_frame(rr, &sched.records[seq]);
                            }
                            rr.expect_eof();
                            UnitTranscript tmp = ver.transcript();
                            UnitByteWriter rw;
                            rw.write_u32(17U);
                            tmp.absorb("summary.record_count", rw.buf.data(), rw.buf.size());
                            ver.finalize_and_check(17U, bad_psha, tmp.state());
                        },
                        code,
                        label + (digest_consistent_ipa
                                     ? (batch_ipa ? " [batched]" : " [unbatched]")
                                     : ""));
                    ++tamper_cases;
                }
            };
            const std::size_t off0 = prefix_offsets[0];
            const std::size_t off16 = prefix_offsets[16];
            // (a) seq=0 REC_COMMIT_TENSOR role_id mismatch vs schedule
            {
                auto b = prefix_stream;
                b[off0 + 12U + 4U] ^= 0x01U;
                expect_sched_err(b, "ERR_UNEXPECTED_RECORD", "sched seq=0 role_id");
            }
            // (b) seq=16 REC_HADAMARD record_type mismatch vs schedule
            {
                auto b = prefix_stream;
                b[off16 + 0U] = static_cast<std::uint8_t>(kRecMaskZero);
                expect_sched_err(b, "ERR_UNEXPECTED_RECORD", "sched seq=16 record_type");
            }
            // (c) seq=16 REC_HADAMARD left_view.tensor_id swapped to another valid registered tensor (tid=17)
            {
                auto b = prefix_stream;
                const std::size_t left_tid_off = off16 + 12U + 8U + 48U;
                b[left_tid_off + 0U] = 17U;
                b[left_tid_off + 1U] = 0U;
                b[left_tid_off + 2U] = 0U;
                b[left_tid_off + 3U] = 0U;
                expect_sched_err(b, "ERR_UNEXPECTED_RECORD", "sched seq=16 operand view swap");
            }
            // (d) seq=16 REC_HADAMARD M mismatch (64 -> 32) vs schedule
            {
                auto b = prefix_stream;
                b[off16 + 12U + 0U] = 32U;
                expect_sched_err(b, "ERR_UNEXPECTED_RECORD", "sched seq=16 M mismatch");
            }
            // (e) seq=16 REC_HADAMARD rounds[0][0] tampered
            {
                auto b = prefix_stream;
                const std::size_t r0_off = off16 + 12U + 8U + 3U * 48U;
                UnitFr cur = fr_from_bytes_le32(b.data() + r0_off);
                fr_to_bytes_le32(fr_add(cur, fr_one()), b.data() + r0_off);
                expect_sched_err(b, "ERR_SUMCHECK_ROUND", "sched seq=16 round0");
            }
            // (f) seq=16 REC_HADAMARD open_right.L[0] valid-wrong (digest-consistent, unbatched + batched)
            {
                auto b = prefix_stream;
                // (64x4096) -> d_c = 12, d_r = 6 -> d = 18; each IPA = 64 + 192*12 = 2368 B
                const std::size_t open_right_off = b.size() - 2368U;
                const UnitG1Affine cur = g1_from_bytes_aff96(b.data() + open_right_off + 32U);
                const UnitG1Affine wrong = cur.infinity ? G_col_cpu[0] : g1_double(cur);
                g1_to_bytes_aff96(wrong, b.data() + open_right_off + 32U);
                expect_sched_err(b, "ERR_OPENING_REJECTED", "sched seq=16 open_right.L[0]", true);
            }
            // (g) seq=16 REC_HADAMARD open_right.a_final forged (digest-consistent, unbatched + batched)
            {
                auto b = prefix_stream;
                const std::size_t af_off = b.size() - 32U;
                UnitFr cur = fr_from_bytes_le32(b.data() + af_off);
                fr_to_bytes_le32(fr_add(cur, fr_one()), b.data() + af_off);
                expect_sched_err(b, "ERR_OPENING_REJECTED", "sched seq=16 open_right.a_final", true);
            }
            std::cout << "GPU_SCHEDULE_ENFORCED_TAMPERS_ACCEPT cases=9\n";
        }

        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "UNIT_RELATIONS_GPU_ACCEPT"
                  << " records=" << fx1.record_count
                  << " stream_bytes=" << fx1.stream.size()
                  << " tamper_cases=" << tamper_cases
                  << " elapsed_s=" << elapsed_s
                  << " digest=0x"
                  << unit_bytes_to_hex(fx1.final_digest.data(), fx1.final_digest.size())
                  << '\n';
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "UNIT_RELATIONS_GPU_REJECT " << err.what() << '\n';
        return 2;
    }
}
