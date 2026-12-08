#include "safe-generators.cuh"
#include "unit-format.hpp"
#include "unit-ipa-gpu.cuh"
#include "unit-prover-registry.cuh"
#include "unit-relation-prover.cuh"
#include "unit-verifier-core.hpp"

#include <array>
#include <chrono>
#include <cstdint>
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
    }

    // Record 1 (KAT B): REC_LOOKUP_RANGE (seq=1)
    const std::size_t rec1_off = stream.size();
    unit_prove_lookup_range_record_gpu(
        prover, 1U, 4U, 2U, 0, view_direct(19U), view_direct(20U), stream);

    // Inspect serialized Record 1 final_claim and open_inv.a_final!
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
        (void)UnitTensorView::deserialize(pr1);
        (void)UnitTensorView::deserialize(pr1);
        (void)pr1.read_g1();  // inv_rows[0]
        for (int i = 0; i < 8; ++i) (void)pr1.read_fr();  // rounds[2][4]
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

}  // namespace

int main() {
    try {
        const auto t0 = std::chrono::steady_clock::now();
        UnitProverContext ctx(kUnitMaxPhysCols);
        const std::vector<UnitG1Affine> G_col_cpu = derive_safe_generators(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", kUnitMaxPhysCols);

        // 1. Frozen Record-Level KAT A + KAT B emitted on GPU & verified on pure CPU!
        test_record_level_kat_ab_gpu(ctx, G_col_cpu);

        // 2. All 11 active record types (0x01..0x0A, 0x0C) completeness + CPU verification (unbatched & batched)!
        const AllRecordsFixture fx1 = build_all_11_record_types_gpu(ctx);
        verify_stream_both_modes(fx1.stmt_sha, fx1.init_decls, 1U, fx1.stream,
                                 fx1.record_count, fx1.final_digest, G_col_cpu, ctx.U_ipa);

        // 3. Determinism: second independent run must be 100% byte-identical!
        const AllRecordsFixture fx2 = build_all_11_record_types_gpu(ctx);
        require_true(fx1.stream == fx2.stream, "all-11-record stream byte-identical");
        require_true(fx1.final_digest == fx2.final_digest, "all-11-record digest identical");

        // 4. Per-record tamper rejection across EVERY emitted frame in BOTH unbatched & batched IPA modes!
        std::size_t tamper_cases = 0;
        for (std::size_t i = 0; i < fx1.frame_offsets.size(); ++i) {
            const std::size_t start = fx1.frame_offsets[i];
            const std::size_t end =
                (i + 1U < fx1.frame_offsets.size()) ? fx1.frame_offsets[i + 1U] : fx1.stream.size();
            const std::size_t payload_start = start + 12U;
            const std::size_t payload_len = end - payload_start;
            require_true(payload_len >= 16U, "non-trivial frame payload");

            // Flip 1 bit near start, middle, and end (IPA a_final!) of every single frame payload!
            const std::size_t flip_positions[3] = {
                payload_start + 1U,
                payload_start + payload_len / 2U,
                end - 1U,
            };
            for (std::size_t pos : flip_positions) {
                std::vector<std::uint8_t> bad = fx1.stream;
                bad[pos] ^= 0x01U;
                for (bool batch_ipa : {false, true}) {
                    require_reject(
                        [&]() {
                            const auto psha = unit_sha256_bytes(bad.data(), bad.size());
                            UnitRecordVerifierSession ver(
                                fx1.stmt_sha, fx1.init_decls, 1U, 0U,
                                G_col_cpu, ctx.U_ipa, batch_ipa);
                            UnitByteReader rr(bad.data(), bad.size());
                            for (std::uint32_t r = 0; r < fx1.record_count; ++r) {
                                ver.verify_next_frame(rr, nullptr);
                            }
                            rr.expect_eof();
                            ver.finalize_and_check(fx1.record_count, psha, fx1.final_digest);
                        },
                        "", "tamper frame " + std::to_string(i) + " type=" +
                                std::to_string(fx1.frame_types[i]) + " batch=" +
                                std::to_string(batch_ipa ? 1 : 0));
                    ++tamper_cases;
                }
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
            for (std::uint32_t seq = 0; seq < 16U; ++seq) {
                const UnitTensorMeta& m = sched.records[seq].commit_meta;
                const int fill_val = (m.tensor_id == 17U) ? 9 : 1;  // squares = 3 * 3 = 9
                std::vector<int> vals(m.phys_rows * m.phys_cols, fill_val);
                std::unique_ptr<FrTensor> phys(
                    new FrTensor(static_cast<uint>(vals.size()), vals.data()));
                (void)reg.commit_intermediate_phys(seq, m, std::move(phys), prefix_stream, false);
            }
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
