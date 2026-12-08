#include "safe-generators.cuh"
#include "unit-format.hpp"
#include "unit-ipa-gpu.cuh"
#include "unit-prover-registry.cuh"
#include "unit-schedule.hpp"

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

struct RegistryRunResult {
    std::vector<std::uint8_t> statement_bytes;
    std::array<std::uint8_t, 32> statement_sha256{};
    std::vector<std::uint8_t> record_stream;
    std::string transcript_digest;
    double commit_seconds = 0.0;
};

RegistryRunResult run_boundary_and_intermediate_commit(
    const UnitProverContext& ctx,
    const std::vector<UnitG1Affine>& G_col_cpu) {
    const auto t0 = std::chrono::steady_clock::now();
    const UnitSchedule sched = build_s1_schedule(1U, 0U);
    UnitTensorRegistry reg(ctx, 1U, 0U);

    // Register all 17 S1 boundary tensors with realistic non-trivial values,
    // exercising Premise P1 zero-padding on W_UP (4096x11008->4096x16384),
    // W_GATE (4096x11008->4096x16384), W_DOWN (11008x4096->16384x4096),
    // and LAYOUT_FLAT_FOLDED on LORA_A/B/dA/dB (1x32768).
    for (std::uint32_t tid = 0; tid < kUnitS1BoundaryCount; ++tid) {
        const UnitTensorMeta& m = sched.tensors[tid];
        const uint logical_elems = m.logical_rows * m.logical_cols;
        FrTensor logical = make_deterministic_tensor(logical_elems, static_cast<int>(tid + 1));
        reg.register_boundary_logical(tid, logical);
    }

    // Hard-fail test: uncommitted tensor must reject with ERR_UNKNOWN_TENSOR_ID.
    require_reject_code([&]() { (void)reg.require_committed(17U); },
                        "ERR_UNKNOWN_TENSOR_ID", "uncommitted tid=17");
    require_reject_code([&]() { reg.require_view_committed(view_direct(999U)); },
                        "ERR_UNKNOWN_TENSOR_ID", "uncommitted view tid=999");

    // Finalize VLUSTM\x01\x00 statement & seed UnitTranscript.
    UnitTranscript fs_p;
    std::array<std::uint8_t, 32> stmt_hash{};
    const std::array<std::uint8_t, 32> zero_digest{};
    const std::vector<std::uint8_t> stmt_bytes = reg.finalize_statement(
        kUnitScopeFlagSynthWeights, zero_digest, "t13-synth-test", fs_p, stmt_hash);

    // Pure-CPU statement validation & independent transcript seed.
    const UnitStatement decoded_stmt =
        UnitStatement::deserialize(stmt_bytes.data(), stmt_bytes.size());
    require_true(unit_sha256_bytes(stmt_bytes.data(), stmt_bytes.size()) == stmt_hash,
                 "statement sha256 match");
    UnitTranscript fs_v;
    fs_v.absorb("statement.sha256", stmt_hash.data(), stmt_hash.size());

    // Commit first 3 scheduled intermediate tensors (squares, sums, den) via REC_COMMIT_TENSOR.
    std::vector<std::uint8_t> record_stream;
    for (std::uint32_t seq = 0; seq < 3U; ++seq) {
        const UnitScheduledRecord& srec = sched.records[seq];
        require_true(srec.record_type == kRecCommitTensor, "first 3 records are commits");
        const UnitTensorMeta& m = srec.commit_meta;
        std::unique_ptr<FrTensor> phys(
            new FrTensor(make_deterministic_tensor(m.phys_rows * m.phys_cols,
                                                   static_cast<int>(100 + seq))));
        const std::uint32_t got_tid =
            reg.commit_intermediate_phys(seq, m, std::move(phys), fs_p, record_stream, true);
        require_true(got_tid == m.tensor_id, "committed intermediate tid match");
    }

    // Verify out-of-order intermediate tid is rejected.
    require_reject_code(
        [&]() {
            UnitTensorMeta wrong = sched.records[4].commit_meta;  // skips tid=20!
            std::unique_ptr<FrTensor> dummy(
                new FrTensor(wrong.phys_rows * wrong.phys_cols));
            (void)reg.commit_intermediate_phys(3U, wrong, std::move(dummy), fs_p, record_stream);
        },
        "ERR_UNEXPECTED_RECORD", "out-of-order intermediate tid");

    const double commit_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Pure-CPU replay of the 3 emitted REC_COMMIT_TENSOR frames & transcript sync check.
    UnitByteReader rr(record_stream.data(), record_stream.size());
    std::vector<UnitTensorDecl> cpu_registry = decoded_stmt.boundaries;
    for (std::uint32_t seq = 0; seq < 3U; ++seq) {
        const UnitRecordFrameHeader hdr = UnitRecordFrameHeader::deserialize(rr);
        require_true(hdr.record_type == kRecCommitTensor && hdr.seq_idx == seq,
                     "frame header match");
        std::vector<std::uint8_t> payload(hdr.payload_len);
        rr.read_bytes(payload.data(), payload.size());
        UnitByteReader pr(payload.data(), payload.size());
        UnitTensorDecl decl = UnitTensorDecl::deserialize(pr, 0U);
        pr.expect_eof();
        require_true(decl.meta == sched.records[seq].commit_meta,
                     "decoded intermediate meta matches schedule");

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
    require_true(fs_p.state() == fs_v.state(), "prover/verifier transcript sync after commits");

    // Cross-verify Bulletproofs/Hyrax IPA openings on pure CPU for boundary & intermediate
    // tensors across all layout types (2D padded non-pow2, flat-folded 1x32768, 2D pow2, 1D).
    const std::uint32_t spot_tids[] = {
        kTidWUp,          // 4096 x 11008 -> phys 4096 x 16384 (2D padded)
        kTidWDown,        // 11008 x 4096 -> phys 16384 x 4096 (2D padded)
        kTidLoraA,        // 8 x 4096 -> phys 1 x 32768 (flat-folded)
        kTidLayerInputX,  // 64 x 4096 (2D pow2)
        17U,              // intermediate squares (64 x 4096)
        18U,              // intermediate sums (1 x 64)
    };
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
        const auto u_col = fs_p.challenge(tag + ".uc", dc);
        const auto u_row = (dr > 0U) ? fs_p.challenge(tag + ".ur", dr) : std::vector<UnitFr>{};
        const auto v_col = fs_v.challenge(tag + ".uc", dc);
        const auto v_row = (dr > 0U) ? fs_v.challenge(tag + ".ur", dr) : std::vector<UnitFr>{};
        require_true(u_col == v_col && u_row == v_row, "spot challenges equal");

        const auto res = unit_resolve_view_opening(
            v, decl.meta, decl.meta.logical_rows, decl.meta.logical_cols, u_col, u_row, 1U);
        const UnitIpaProof proof = unit_ipa_prove_gpu(
            fs_p, tag, v48.data(), v48.size(), reg.require_witness(tid),
            decl.meta.phys_rows, decl.meta.phys_cols,
            res.p_col, res.p_row, ctx.G_col, ctx.U_ipa);
        UnitTranscript fs_v_snap = fs_v;
        unit_ipa_verify(fs_v, tag, v48.data(), v48.size(), decl.row_commitments,
                        res.p_col, res.p_row, proof, G_col_cpu, ctx.U_ipa);

        // Tamper test: flipping 1 LSB in claim must fail CPU verification.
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
    require_true(fs_p.state() == fs_v.state(), "final prover/verifier transcript sync");

    // Verify Premise P1 negative test: non-zero padding in W_UP must reject!
    {
        UnitTensorRegistry bad_reg(ctx, 1U, 0U);
        const UnitTensorMeta& wup_meta = sched.tensors[kTidWUp];
        std::unique_ptr<FrTensor> bad_wup(
            new FrTensor(wup_meta.phys_rows * wup_meta.phys_cols));
        cudaMemset(bad_wup->gpu_data, 0,
                   static_cast<std::size_t>(bad_wup->size) * sizeof(Fr_t));
        const Fr_t one_fr = {1, 0, 0, 0, 0, 0, 0, 0};
        // Write non-zero entry into padding column 11008 of row 0!
        cudaMemcpy(bad_wup->gpu_data + 11008U, &one_fr, sizeof(Fr_t),
                   cudaMemcpyHostToDevice);
        require_reject_code(
            [&]() { bad_reg.register_boundary_phys(kTidWUp, std::move(bad_wup)); },
            "ERR_STATEMENT_SCHEMA", "Premise P1 non-zero padding in W_UP");
    }

    // Verify finalize_statement rejects missing boundary commitments!
    {
        UnitTensorRegistry partial_reg(ctx, 1U, 0U);
        UnitTranscript tmp_fs;
        std::array<std::uint8_t, 32> tmp_hash{};
        require_reject_code(
            [&]() {
                (void)partial_reg.finalize_statement(
                    kUnitScopeFlagSynthWeights, zero_digest, "partial", tmp_fs, tmp_hash);
            },
            "ERR_UNKNOWN_TENSOR_ID", "finalize_statement with missing boundaries");
    }

    // Verify witness release keeps commitment registered while freeing GPU RAM.
    reg.release_witness(kTidWUp);
    require_true(reg.require_committed(kTidWUp).registered,
                 "W_UP commitment remains registered after witness release");
    require_reject_code([&]() { (void)reg.require_witness(kTidWUp); },
                        "ERR_BOUNDS", "released witness access rejected");

    // Verify tampered REC_COMMIT_TENSOR frame byte is rejected on pure CPU.
    {
        std::vector<std::uint8_t> bad_stream = record_stream;
        bad_stream[bad_stream.size() - 5] ^= 1U;
        UnitByteReader br(bad_stream.data(), bad_stream.size());
        bool rejected = false;
        try {
            for (std::uint32_t seq = 0; seq < 3U; ++seq) {
                const UnitRecordFrameHeader hdr = UnitRecordFrameHeader::deserialize(br);
                std::vector<std::uint8_t> payload(hdr.payload_len);
                br.read_bytes(payload.data(), payload.size());
                UnitByteReader pr(payload.data(), payload.size());
                (void)UnitTensorDecl::deserialize(pr, 0U);
                pr.expect_eof();
            }
        } catch (const UnitProofError&) {
            rejected = true;
        }
        require_true(rejected, "tampered REC_COMMIT_TENSOR frame rejected on CPU");
    }

    RegistryRunResult out;
    out.statement_bytes = stmt_bytes;
    out.statement_sha256 = stmt_hash;
    out.record_stream = record_stream;
    out.transcript_digest = fs_v.digest_hex();
    out.commit_seconds = commit_s;
    return out;
}

}  // namespace

int main() {
    try {
        const auto t_gen0 = std::chrono::steady_clock::now();
        UnitProverContext ctx(kUnitMaxPhysCols);
        const double gen_gpu_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();

        const auto t_cpu0 = std::chrono::steady_clock::now();
        const std::vector<UnitG1Affine> G_col_cpu = derive_safe_generators(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", kUnitMaxPhysCols);
        const double gen_cpu_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cpu0).count();

        const RegistryRunResult r1 = run_boundary_and_intermediate_commit(ctx, G_col_cpu);
        const RegistryRunResult r2 = run_boundary_and_intermediate_commit(ctx, G_col_cpu);

        require_true(r1.statement_bytes == r2.statement_bytes,
                     "VLUSTM statement bytes deterministic");
        require_true(r1.statement_sha256 == r2.statement_sha256,
                     "statement_sha256 deterministic");
        require_true(r1.record_stream == r2.record_stream,
                     "REC_COMMIT_TENSOR frame bytes deterministic");
        require_true(r1.transcript_digest == r2.transcript_digest,
                     "transcript_digest deterministic");

        std::cout << "UNIT_REGISTRY_GPU_ACCEPT"
                  << " boundaries=17 intermediates=3"
                  << " stmt_bytes=" << r1.statement_bytes.size()
                  << " stream_bytes=" << r1.record_stream.size()
                  << " gen_gpu_s=" << gen_gpu_s
                  << " gen_cpu_s=" << gen_cpu_s
                  << " commit_s=" << r1.commit_seconds
                  << " statement_sha256=0x"
                  << unit_bytes_to_hex(r1.statement_sha256.data(), r1.statement_sha256.size())
                  << " transcript_digest=0x" << r1.transcript_digest << '\n';
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "UNIT_REGISTRY_GPU_REJECT " << err.what() << '\n';
        return 2;
    }
}
