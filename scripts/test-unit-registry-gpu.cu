#include "safe-generators.cuh"
#include "unit-format.hpp"
#include "unit-ipa-gpu.cuh"
#include "unit-layer-driver.cuh"
#include "unit-prover-registry.cuh"
#include "unit-schedule.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace {

using namespace verilora_unit;
using namespace verilora_gpu;

void require_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void require_reject_code(const std::function<void()>& fn,
                         const std::string& expected_code,
                         const std::string& label) {
    try {
        fn();
    } catch (const UnitProofError& err) {
        if (err.code() == expected_code) return;
        throw std::runtime_error("FAIL [" + label + "]: expected " + expected_code +
                                 " got " + err.code() + " (" + err.what() + ")");
    }
    throw std::runtime_error("FAIL [" + label + "]: expected reject " +
                             expected_code + " but accepted");
}

FrTensor make_deterministic_tensor(uint count, int seed_offset) {
    std::vector<int> vals(count);
    for (uint i = 0; i < count; ++i) {
        const int v = static_cast<int>((static_cast<std::uint64_t>(i) * 1315423911ULL +
                                        static_cast<std::uint64_t>(seed_offset) * 2654435761ULL) %
                                       251ULL) -
                      125;
        vals[i] = v;
    }
    return FrTensor(count, vals.data());
}

// Verify low-level UnitTensorRegistry invariants, IPA opening parity across all
// layout types, Premise P1 zero-padding rejection, schedule-slot enforcement,
// and tamper rejection.
void test_registry_unit_invariants(const UnitProverContext& ctx,
                                   const std::vector<UnitG1Affine>& G_col_cpu) {
    const UnitSchedule sched = build_s1_schedule(1U, 0U);
    UnitTensorRegistry reg(ctx, 1U, 0U);

    for (std::uint32_t tid = 0; tid < kUnitS1BoundaryCount; ++tid) {
        const UnitTensorMeta& m = sched.tensors[tid];
        FrTensor logical = make_deterministic_tensor(
            m.logical_rows * m.logical_cols, static_cast<int>(tid + 1));
        reg.register_boundary_logical(tid, logical);
    }

    require_reject_code([&]() { (void)reg.require_committed(17U); },
                        "ERR_UNKNOWN_TENSOR_ID", "uncommitted tid=17");
    require_reject_code([&]() { reg.require_view_committed(view_direct(999U)); },
                        "ERR_UNKNOWN_TENSOR_ID", "uncommitted view tid=999");
    // Registry-level check against scheduled relation operands before tid=17 is committed.
    require_reject_code(
        [&]() { reg.check_record_operands_committed(sched.records[16U]); },
        "ERR_UNKNOWN_TENSOR_ID", "scheduled relation seq=16 with uncommitted tid=17");
    // Session transcript must not be accessible prior to statement finalization,
    // and must NEVER be replaceable/assignable at compile time.
    static_assert(!std::is_assignable<decltype(reg.transcript()), UnitTranscript>::value,
                  "UnitTensorRegistry::transcript() must be non-assignable const reference");
    static_assert(!std::is_copy_assignable<UnitTensorRegistry>::value,
                  "UnitTensorRegistry must be non-copy-assignable");
    require_reject_code([&]() { (void)reg.transcript(); },
                        "ERR_STATEMENT_SCHEMA", "transcript before finalize_statement");
    require_reject_code([&]() { (void)reg.transcript_challenge_one("pre.final"); },
                        "ERR_STATEMENT_SCHEMA", "challenge before finalize_statement");

    std::array<std::uint8_t, 32> stmt_hash{};
    const std::array<std::uint8_t, 32> zero_digest{};
    const std::vector<std::uint8_t> stmt_bytes = reg.finalize_statement(
        kUnitScopeFlagSynthWeights, zero_digest, "t13-unit-invariants", stmt_hash);

    const UnitStatement decoded_stmt =
        UnitStatement::deserialize(stmt_bytes.data(), stmt_bytes.size());
    require_true(unit_sha256_bytes(stmt_bytes.data(), stmt_bytes.size()) == stmt_hash,
                 "statement sha256 match");
    UnitTranscript fs_v;
    fs_v.absorb("statement.sha256", stmt_hash.data(), stmt_hash.size());

    std::vector<std::uint8_t> record_stream;
    for (std::uint32_t seq = 0; seq < 3U; ++seq) {
        const UnitScheduledRecord& srec = sched.records[seq];
        const UnitTensorMeta& m = srec.commit_meta;
        std::unique_ptr<FrTensor> phys(
            new FrTensor(make_deterministic_tensor(m.phys_rows * m.phys_cols,
                                                   static_cast<int>(100 + seq))));
        const std::uint32_t got_tid =
            reg.commit_intermediate_phys(seq, m, std::move(phys), record_stream, true);
        require_true(got_tid == m.tensor_id, "committed intermediate tid match");
    }

    // Wrong seq_idx / wrong metadata / premature relation slot must all hard-fail!
    require_reject_code(
        [&]() {
            UnitTensorMeta wrong = sched.records[4].commit_meta;
            std::unique_ptr<FrTensor> dummy(new FrTensor(wrong.phys_rows * wrong.phys_cols));
            (void)reg.commit_intermediate_phys(3U, wrong, std::move(dummy), record_stream);
        },
        "ERR_UNEXPECTED_RECORD", "mismatched metadata at seq=3");
    require_reject_code(
        [&]() {
            (void)reg.consume_scheduled_relation(3U, kRecHadamard, {view_direct(17U)});
        },
        "ERR_UNEXPECTED_RECORD", "relation at commit slot seq=3");
    require_reject_code(
        [&]() {
            UnitTensorMeta m = sched.records[3].commit_meta;
            std::unique_ptr<FrTensor> dummy(new FrTensor(m.phys_rows * m.phys_cols));
            (void)reg.commit_intermediate_phys(99U, m, std::move(dummy), record_stream);
        },
        "ERR_UNEXPECTED_RECORD", "out-of-sequence seq_idx=99");

    // Pure-CPU replay of the 3 frames + spot IPA openings across all layouts.
    UnitByteReader rr(record_stream.data(), record_stream.size());
    std::vector<UnitTensorDecl> cpu_registry = decoded_stmt.boundaries;
    for (std::uint32_t seq = 0; seq < 3U; ++seq) {
        const UnitRecordFrameHeader hdr = UnitRecordFrameHeader::deserialize(rr);
        require_true(hdr.record_type == kRecCommitTensor && hdr.seq_idx == seq, "frame hdr");
        std::vector<std::uint8_t> payload(hdr.payload_len);
        rr.read_bytes(payload.data(), payload.size());
        UnitByteReader pr(payload.data(), payload.size());
        UnitTensorDecl decl = UnitTensorDecl::deserialize(pr, 0U);
        pr.expect_eof();

        UnitByteWriter rh;
        rh.write_u16(hdr.record_type);
        rh.write_u32(hdr.seq_idx);
        fs_v.absorb("rec.hdr", rh.buf.data(), rh.buf.size());

        UnitByteWriter mw;
        mw.write_u32(decl.meta.tensor_id);
        mw.write_u16(decl.meta.role_id);
        mw.write_u16(decl.meta.layer_idx);
        mw.write_u8(decl.meta.layout_kind);
        mw.write_u32(decl.meta.logical_rows);
        mw.write_u32(decl.meta.logical_cols);
        mw.write_u32(decl.meta.phys_rows);
        mw.write_u32(decl.meta.phys_cols);
        fs_v.absorb("commit.meta", mw.buf.data(), mw.buf.size());
        for (std::size_t r = 0; r < decl.row_commitments.size(); ++r) {
            fs_v.absorb_g1_aff96("commit.row." + std::to_string(r),
                                 decl.row_commitments[r]);
        }
        cpu_registry.push_back(std::move(decl));
    }
    rr.expect_eof();
    require_true(reg.transcript().state() == fs_v.state(), "transcript sync after 3 commits");

    const std::uint32_t spot_tids[] = {
        kTidWUp, kTidWDown, kTidLoraA, kTidLayerInputX, 17U, 18U};
    for (std::uint32_t tid : spot_tids) {
        const UnitTensorDecl& decl = cpu_registry[tid];
        const UnitTensorView v = view_direct(tid);
        const auto v48 = v.encode48();
        const std::uint32_t dc =
            (decl.meta.layout_kind == static_cast<std::uint8_t>(UnitLayoutKind::Padded2D))
                ? unit_log2_pow2(decl.meta.phys_cols)
                : unit_log2_pow2(decl.meta.logical_cols);
        const std::uint32_t dr =
            (decl.meta.layout_kind == static_cast<std::uint8_t>(UnitLayoutKind::Padded2D))
                ? unit_log2_pow2(decl.meta.phys_rows)
                : unit_log2_pow2(decl.meta.logical_rows);
        const std::string tag = "spot." + std::to_string(tid);
        const auto u_col = reg.transcript_challenge(tag + ".uc", dc);
        const auto u_row =
            (dr > 0U) ? reg.transcript_challenge(tag + ".ur", dr) : std::vector<UnitFr>{};
        const auto v_col = fs_v.challenge(tag + ".uc", dc);
        const auto v_row = (dr > 0U) ? fs_v.challenge(tag + ".ur", dr) : std::vector<UnitFr>{};
        require_true(u_col == v_col && u_row == v_row, "spot challenges equal");

        const auto res = unit_resolve_view_opening(
            v, decl.meta, decl.meta.logical_rows, decl.meta.logical_cols, u_col, u_row, 1U);
        const UnitIpaProof proof =
            reg.prove_ipa_opening_registered(tag, v, res.p_col, res.p_row);
        UnitTranscript fs_v_snap = fs_v;
        unit_ipa_verify(fs_v, tag, v48.data(), v48.size(), decl.row_commitments,
                        res.p_col, res.p_row, proof, G_col_cpu, ctx.U_ipa);

        UnitIpaProof bad_proof = proof;
        bad_proof.claim = fr_add(bad_proof.claim, fr_one());
        require_reject_code(
            [&]() {
                UnitTranscript fs_bad = fs_v_snap;
                unit_ipa_verify(fs_bad, tag, v48.data(), v48.size(),
                                decl.row_commitments, res.p_col, res.p_row,
                                bad_proof, G_col_cpu, ctx.U_ipa);
            },
            "ERR_OPENING_REJECTED", "tampered spot claim tid=" + std::to_string(tid));
    }

    // Premise P1 negative test: non-zero padding in W_UP must reject.
    {
        UnitTensorRegistry bad_reg(ctx, 1U, 0U);
        const UnitTensorMeta& wup_meta = sched.tensors[kTidWUp];
        std::unique_ptr<FrTensor> bad_wup(
            new FrTensor(wup_meta.phys_rows * wup_meta.phys_cols));
        cudaMemset(bad_wup->gpu_data, 0,
                   static_cast<std::size_t>(bad_wup->size) * sizeof(Fr_t));
        const Fr_t one_fr = {1, 0, 0, 0, 0, 0, 0, 0};
        cudaMemcpy(bad_wup->gpu_data + 11008U, &one_fr, sizeof(Fr_t),
                   cudaMemcpyHostToDevice);
        require_reject_code(
            [&]() { bad_reg.register_boundary_phys(kTidWUp, std::move(bad_wup)); },
            "ERR_STATEMENT_SCHEMA", "Premise P1 non-zero padding in W_UP");
    }

    // Missing boundary finalize_statement must reject.
    {
        UnitTensorRegistry partial_reg(ctx, 1U, 0U);
        std::array<std::uint8_t, 32> tmp_hash{};
        require_reject_code(
            [&]() {
                (void)partial_reg.finalize_statement(
                    kUnitScopeFlagSynthWeights, zero_digest, "partial", tmp_hash);
            },
            "ERR_UNKNOWN_TENSOR_ID", "finalize_statement with missing boundaries");
    }

    // Release witness keeps commitment registered.
    reg.release_witness(kTidWUp);
    require_true(reg.require_committed(kTidWUp).registered, "commitment stays registered");
    require_reject_code([&]() { (void)reg.require_witness(kTidWUp); },
                        "ERR_BOUNDS", "released witness rejected");

    // Advance commits seq=3..15 so seq=16 (kRecHadamard) is next, then verify
    // consume_scheduled_relation strictly binds operand_views to the frozen schedule.
    for (std::uint32_t seq = 3U; seq < 16U; ++seq) {
        const UnitTensorMeta& m = sched.records[seq].commit_meta;
        std::unique_ptr<FrTensor> phys(
            new FrTensor(make_deterministic_tensor(m.phys_rows * m.phys_cols,
                                                   static_cast<int>(100 + seq))));
        (void)reg.commit_intermediate_phys(seq, m, std::move(phys), record_stream, false);
    }
    require_reject_code(
        [&]() { (void)reg.consume_scheduled_relation(16U, kRecHadamard, {}); },
        "ERR_VIEW_MISMATCH", "empty operand list at relation seq=16");
    require_reject_code(
        [&]() {
            (void)reg.consume_scheduled_relation(
                16U, kRecHadamard,
                {view_direct(kTidLayerInputX), view_direct(kTidLayerInputX),
                 view_direct(kTidLayerInputX)});
        },
        "ERR_VIEW_MISMATCH", "substituted committed operand views at relation seq=16");
    require_true(reg.next_seq() == 16U, "rejected relation did not advance next_seq");
    // Exact frozen operand list succeeds and advances next_seq to 17.
    const auto exact_ops16 = unit_scheduled_relation_operands(sched.records[16U]);
    (void)reg.consume_scheduled_relation(16U, kRecHadamard, exact_ops16);
    require_true(reg.next_seq() == 17U, "exact operand list advanced next_seq");

    // Rescale signed-64-bit representability checks: exact boundaries pass;
    // unrepresentable quotients (including 2^91 / 2^16 = 2^75 and +/-2^63 boundary
    // spillovers) must reject with ERR_BOUNDS instead of narrowing silently!
    {
        auto make_single_fr_tensor = [](const UnitFr& v) -> FrTensor {
            std::vector<Fr_t> h(2U, Fr_t{0, 0, 0, 0, 0, 0, 0, 0});
            h[0] = unit_fr_to_fr(v);
            return FrTensor(2U, h.data());
        };
        const UnitFr s = fr_from_u64(65536ULL);
        const UnitFr i64_max = fr_from_u64((1ULL << 63) - 1ULL);
        const UnitFr i64_min_mag = fr_from_u64(1ULL << 63);  // |-2^63|
        const UnitFr max_ok = fr_add(fr_mul(i64_max, s), fr_from_u64(32767ULL));
        const UnitFr min_ok = fr_neg(fr_add(fr_mul(i64_min_mag, s), fr_from_u64(32768ULL)));
        const UnitFr max_ovf = fr_add(fr_mul(i64_max, s), fr_from_u64(32768ULL));  // q = +2^63
        const UnitFr min_ovf = fr_neg(fr_add(fr_mul(i64_min_mag, s), fr_from_u64(32769ULL)));  // q = -2^63-1
        // 2^91 = 2^64 * 2^27 => quotient 2^75 (outside int64_t)
        UnitFr two91 = fr_one();
        for (int i = 0; i < 91; ++i) two91 = fr_add(two91, two91);
        const UnitFr neg_two91 = fr_neg(two91);

        unit_check_rescale_representable_gpu(make_single_fr_tensor(max_ok), 1U, 2U, 65536U);
        unit_check_rescale_representable_gpu(make_single_fr_tensor(min_ok), 1U, 2U, 65536U);
        require_reject_code(
            [&]() {
                unit_check_rescale_representable_gpu(
                    make_single_fr_tensor(max_ovf), 1U, 2U, 65536U);
            },
            "ERR_BOUNDS", "rescale quotient +2^63 overflow");
        require_reject_code(
            [&]() {
                unit_check_rescale_representable_gpu(
                    make_single_fr_tensor(min_ovf), 1U, 2U, 65536U);
            },
            "ERR_BOUNDS", "rescale quotient -2^63-1 overflow");
        require_reject_code(
            [&]() {
                unit_check_rescale_representable_gpu(
                    make_single_fr_tensor(two91), 1U, 2U, 65536U);
            },
            "ERR_BOUNDS", "rescale 2^91 (q=2^75) overflow");
        require_reject_code(
            [&]() {
                unit_check_rescale_representable_gpu(
                    make_single_fr_tensor(neg_two91), 1U, 2U, 65536U);
            },
            "ERR_BOUNDS", "rescale -2^91 (q=-2^75) overflow");
        require_reject_code(
            [&]() {
                unit_check_rescale_representable_gpu(
                    make_single_fr_tensor(max_ok), 1U, 4U, 65536U);
            },
            "ERR_BOUNDS", "rescale undersized physical tensor");
        require_reject_code(
            [&]() {
                unit_check_rescale_representable_gpu(
                    make_single_fr_tensor(max_ok), 1U, 2U, 3U);
            },
            "ERR_BOUNDS", "rescale non-power-of-two scale_s");
        require_reject_code(
            [&]() {
                unit_check_rescale_representable_gpu(
                    make_single_fr_tensor(max_ok), 1U, 2U, 131072U);
            },
            "ERR_BOUNDS", "rescale scale_s > 65536");
    }

    // Real-weight layer binding test: layer_start=1 MUST NOT silently load layer-0 files.
    {
        const char* env_tmp = std::getenv("TMPDIR");
        const std::string tmpl_str =
            std::string((env_tmp && env_tmp[0] != '\0') ? env_tmp : ".") +
            "/verilora-layer-check-XXXXXX";
        std::vector<char> dir_tmpl(tmpl_str.begin(), tmpl_str.end());
        dir_tmpl.push_back('\0');
        char* tmp_dir = mkdtemp(dir_tmpl.data());
        require_true(tmp_dir != nullptr, "mkdtemp for layer-index weight test");
        const std::string l0_file =
            std::string(tmp_dir) + "/layer-0-input_layernorm.weight-int.bin";
        {
            std::ofstream ofs(l0_file, std::ios::binary);
            std::vector<std::int32_t> ones(kUnitS1HiddenDim, static_cast<std::int32_t>(kUnitS1FixedPointQ));
            ofs.write(reinterpret_cast<const char*>(ones.data()),
                      static_cast<std::streamsize>(ones.size() * sizeof(std::int32_t)));
        }
        UnitLayerRunConfig l1_cfg{};
        l1_cfg.batch_size = 1U;
        l1_cfg.layer_start = 1U;
        l1_cfg.weight_dir = tmp_dir;
        UnitWitnessVerifySink l1_sink;
        bool got_l1_err = false;
        try {
            (void)unit_run_single_layer_schedule(ctx, l1_cfg, l1_sink);
        } catch (const UnitProofError& err) {
            got_l1_err = (err.code() == "ERR_IO" &&
                          std::string(err.what()).find("layer-1-input_layernorm") !=
                              std::string::npos);
        }
        std::remove(l0_file.c_str());
        rmdir(tmp_dir);
        require_true(got_l1_err, "layer_start=1 must request layer-1-* weights, never layer-0-*");
    }

    std::cout << "GPU_REGISTRY_INVARIANTS_ACCEPT\n";
}

// Pure-CPU verification of ALL 2,946 REC_COMMIT_TENSOR frames emitted by a full
// single-layer run against the frozen S1 schedule and transcript digest!
void verify_commit_stream_cpu(const UnitLayerRunResult& res, std::uint32_t B) {
    const UnitSchedule sched = build_s1_schedule(B, 0U);
    const UnitStatement stmt =
        UnitStatement::deserialize(res.statement_bytes.data(), res.statement_bytes.size());
    const auto sha = unit_sha256_bytes(res.statement_bytes.data(), res.statement_bytes.size());
    require_true(sha == res.statement_sha256, "full layer statement sha256");

    UnitTranscript fs_v;
    fs_v.absorb("statement.sha256", sha.data(), sha.size());

    UnitByteReader rr(res.record_stream.data(), res.record_stream.size());
    std::uint32_t decoded_commits = 0;
    for (const UnitScheduledRecord& srec : sched.records) {
        if (srec.record_type != kRecCommitTensor) continue;
        const UnitRecordFrameHeader hdr = UnitRecordFrameHeader::deserialize(rr);
        require_true(hdr.record_type == kRecCommitTensor && hdr.seq_idx == srec.seq_idx,
                     "full layer commit frame header match");
        std::vector<std::uint8_t> payload(hdr.payload_len);
        rr.read_bytes(payload.data(), payload.size());
        UnitByteReader pr(payload.data(), payload.size());
        UnitTensorDecl decl = UnitTensorDecl::deserialize(pr, 0U);
        pr.expect_eof();
        require_true(decl.meta == srec.commit_meta, "full layer commit meta match");

        UnitByteWriter rh;
        rh.write_u16(hdr.record_type);
        rh.write_u32(hdr.seq_idx);
        fs_v.absorb("rec.hdr", rh.buf.data(), rh.buf.size());

        UnitByteWriter mw;
        mw.write_u32(decl.meta.tensor_id);
        mw.write_u16(decl.meta.role_id);
        mw.write_u16(decl.meta.layer_idx);
        mw.write_u8(decl.meta.layout_kind);
        mw.write_u32(decl.meta.logical_rows);
        mw.write_u32(decl.meta.logical_cols);
        mw.write_u32(decl.meta.phys_rows);
        mw.write_u32(decl.meta.phys_cols);
        fs_v.absorb("commit.meta", mw.buf.data(), mw.buf.size());
        for (std::size_t r = 0; r < decl.row_commitments.size(); ++r) {
            fs_v.absorb_g1_aff96("commit.row." + std::to_string(r),
                                 decl.row_commitments[r]);
        }
        ++decoded_commits;
    }
    rr.expect_eof();
    require_true(decoded_commits == sched.tensors.size() - kUnitS1BoundaryCount,
                 "decoded all intermediate commits");
    require_true(fs_v.digest_hex() == res.transcript_digest,
                 "pure-CPU commit-stream transcript digest matches GPU prover");
    (void)stmt;
}

}  // namespace

int main() {
    try {
        const auto t_gen0 = std::chrono::steady_clock::now();
        UnitProverContext ctx(kUnitMaxPhysCols);
        const double gen_gpu_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();

        const std::vector<UnitG1Affine> G_col_cpu = derive_safe_generators(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", kUnitMaxPhysCols);

        // 1. Low-level registry invariants + spot IPA openings + tamper tests.
        test_registry_unit_invariants(ctx, G_col_cpu);

        // 2. Full single-layer forward + backward pass (B=1, S=64):
        //    commits ALL 2,963 tensors (17 boundary + 2,946 intermediate) on BLS12-381 G1,
        //    enforces commitment-before-challenge & verifies all 1,645 relation records
        //    (4,591 total scheduled records) with zero SHA-256 tensor digests!
        UnitLayerRunConfig cfg{};
        cfg.batch_size = 1U;
        cfg.layer_start = 0U;
        cfg.model_revision = "t13-full-layer-synth";

        UnitWitnessVerifySink sink1;
        const UnitLayerRunResult r1 = unit_run_single_layer_schedule(ctx, cfg, sink1);
        require_true(r1.committed_tensors == 2963U, "full layer committed 2963 tensors");
        require_true(r1.processed_records == 4591U, "full layer processed 4591 records");
        require_true(sink1.verified_relations == 1645U, "verified all 1645 relations");
        verify_commit_stream_cpu(r1, 1U);

        // 3. Determinism: second full single-layer run must be 100% byte-identical.
        UnitWitnessVerifySink sink2;
        const UnitLayerRunResult r2 = unit_run_single_layer_schedule(ctx, cfg, sink2);
        require_true(r1.statement_bytes == r2.statement_bytes, "full layer VLUSTM byte-identical");
        require_true(r1.statement_sha256 == r2.statement_sha256, "full layer stmt hash identical");
        require_true(r1.record_stream == r2.record_stream, "full layer 2946 commits byte-identical");
        require_true(r1.transcript_digest == r2.transcript_digest, "full layer digest identical");

        // 4. Hard-fail negative tests: deliberately omit an intermediate commitment
        //    and assert immediate rejection at the registry boundary (ERR_UNEXPECTED_RECORD).
        {
            UnitLayerRunConfig bad_cfg = cfg;
            bad_cfg.fault_omit_commit_tid = 32;  // RMSNorm1 output n1 right before relation
            UnitWitnessVerifySink bad_sink;
            require_reject_code(
                [&]() { (void)unit_run_single_layer_schedule(ctx, bad_cfg, bad_sink); },
                "ERR_UNEXPECTED_RECORD", "full layer omitted commitment tid=32 (n1)");
        }
        {
            // Tamper 1 bit in the full-layer commitment stream and verify CPU rejection.
            UnitLayerRunResult bad_res = r1;
            bad_res.record_stream[bad_res.record_stream.size() - 17U] ^= 1U;
            bool rejected = false;
            try {
                verify_commit_stream_cpu(bad_res, 1U);
            } catch (const UnitProofError&) {
                rejected = true;
            }
            require_true(rejected, "tampered full-layer commit stream rejected on CPU");
        }

        std::cout << "UNIT_REGISTRY_GPU_ACCEPT"
                  << " tensors=" << r1.committed_tensors
                  << " records=" << r1.processed_records
                  << " relations=" << sink1.verified_relations
                  << " stmt_bytes=" << r1.statement_bytes.size()
                  << " commit_stream_bytes=" << r1.record_stream.size()
                  << " gen_gpu_s=" << gen_gpu_s
                  << " witness_s=" << r1.witness_s
                  << " boundary_commit_s=" << r1.boundary_commit_s
                  << " replay_s=" << r1.replay_s
                  << " statement_sha256=0x"
                  << unit_bytes_to_hex(r1.statement_sha256.data(), r1.statement_sha256.size())
                  << " transcript_digest=0x" << r1.transcript_digest << '\n';
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "UNIT_REGISTRY_GPU_REJECT " << err.what() << '\n';
        return 2;
    }
}
