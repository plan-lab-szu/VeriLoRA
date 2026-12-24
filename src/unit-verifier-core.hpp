#ifndef VERILORA_UNIT_VERIFIER_CORE_HPP
#define VERILORA_UNIT_VERIFIER_CORE_HPP

#include "unit-bls12-381.hpp"
#include "unit-ext-commit.hpp"
#include "unit-format.hpp"
#include "unit-ipa.hpp"
#include "unit-schedule.hpp"
#include "unit-transcript.hpp"
#include "unit-zk-primitives.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_unit {

struct UnitVerifyResult {
    std::uint32_t record_count = 0;
    std::size_t ipa_opening_count = 0;
    std::string transcript_digest_hex;
    double verify_s = 0.0;
};

// Pure-CPU verification session for VLUNIT v1.0 records (zero CUDA, zero GPU
// kernels, reads public commitments & proof bytes only).
// Supports both standalone record-level verification (e.g., KAT A/B and T1.4a
// per-record unit/tamper tests) and strict S1 schedule-enforced verification.
class UnitRecordVerifierSession {
   public:
    UnitRecordVerifierSession(
        const std::array<std::uint8_t, 32>& statement_sha256,
        const std::vector<UnitTensorDecl>& initial_decls,
        std::uint32_t batch_size,
        std::uint32_t layer_start,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa,
        bool batch_ipa = true);

    // Public VLUNIT v1.1 / v1.2 constructor (unconditionally validates every initial
    // boundary G1 point on curve and in the prime-order subgroup).
    UnitRecordVerifierSession(
        const std::array<std::uint8_t, 32>& statement_sha256,
        const UnitStatementV11& stmt,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa,
        bool batch_ipa = true,
        const UnitG1Affine* H_blind_opt = nullptr,
        const UnitExternalVerifyInputs* ext_opt = nullptr);

    // Verify one top-level RecordFrame from `reader`. If `expected_srec` is
    // non-null, strictly enforces exact schedule slot match (seq_idx, record_type,
    // metadata, operand views, coefficients, constants, scales, and table IDs).
    void verify_next_frame(UnitByteReader& reader,
                           const UnitScheduledRecord* expected_srec = nullptr);

    // Verify a single pre-framed record (used by streaming multi-layer file reader).
    void verify_next_frame_from_parts(const UnitRecordFrameHeader& hdr,
                                      const std::uint8_t* payload,
                                      std::size_t payload_len,
                                      const UnitScheduledRecord* expected_srec = nullptr);

    // Flush queued IPA openings for completed VLUNIT v1.1 stage `stage_idx`
    // (bound to statement_sha256 || stage_idx || fs_.state()) and evict all
    // stage-local intermediate commitments while retaining global boundaries.
    void flush_v11_stage_and_evict(std::uint32_t stage_idx);

    // Absorb ("summary.record_count", u32_le(record_count)) and assert exact
    // transcript digest match. If `batch_ipa` is enabled, also executes the
    // combined post-proof randomized IPA MSM check bound to
    // (statement_sha256 || proof_sha256 || expected_transcript_digest).
    void finalize_and_check(
        std::uint32_t record_count,
        const std::array<std::uint8_t, 32>& proof_sha256,
        const std::array<std::uint8_t, 32>& expected_transcript_digest);

    // Finalize a streaming VLUNIT v1.1 session (after all stages have flushed).
    void finalize_and_check_v11(
        std::uint32_t record_count,
        const std::array<std::uint8_t, 32>& expected_transcript_digest);

    const UnitTranscript& transcript() const noexcept { return fs_; }
    std::uint32_t next_seq() const noexcept { return next_seq_; }
    std::size_t registered_tensor_count() const noexcept { return decls_.size(); }
    std::size_t ipa_opening_count() const noexcept { return ipa_count_; }

   private:
    struct PrevalidatedStatementTag {};

    // Private constructor callable ONLY from `verify_unit_proof_bytes_internal`
    // immediately after `UnitStatement::deserialize` strictly validated every
    // boundary G1 commitment point on curve and in the prime-order subgroup.
    UnitRecordVerifierSession(
        PrevalidatedStatementTag,
        const std::array<std::uint8_t, 32>& statement_sha256,
        const std::vector<UnitTensorDecl>& initial_decls,
        std::uint32_t batch_size,
        std::uint32_t layer_start,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa,
        bool batch_ipa);

    UnitRecordVerifierSession(
        PrevalidatedStatementTag,
        const std::array<std::uint8_t, 32>& statement_sha256,
        const UnitStatementV11& stmt,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa,
        bool batch_ipa,
        const UnitG1Affine* H_blind_opt,
        const UnitExternalVerifyInputs* ext_opt);

    static UnitVerifyResult verify_unit_proof_bytes_internal(
        const std::vector<std::uint8_t>& statement_bytes,
        const std::vector<std::uint8_t>& proof_bytes,
        const std::vector<UnitG1Affine>* G_col_opt,
        const UnitG1Affine* U_ipa_opt,
        bool batch_ipa,
        std::int64_t t0_ns);

    static UnitVerifyResult verify_v11_proof_bytes_internal(
        const std::vector<std::uint8_t>& statement_bytes,
        const std::vector<std::uint8_t>& proof_bytes,
        const std::vector<UnitG1Affine>* G_col_opt,
        const UnitG1Affine* U_ipa_opt,
        const UnitG1Affine* H_blind_opt,
        const UnitExternalVerifyInputs* ext_opt,
        bool batch_ipa,
        std::int64_t t0_ns);

    static UnitVerifyResult verify_v11_proof_files_internal(
        const std::vector<std::uint8_t>& statement_bytes,
        const std::string& proof_path,
        const std::vector<UnitG1Affine>* G_col_opt,
        const UnitG1Affine* U_ipa_opt,
        const UnitG1Affine* H_blind_opt,
        const UnitExternalVerifyInputs* ext_opt,
        bool batch_ipa,
        std::int64_t t0_ns);

    friend UnitVerifyResult unit_verify_unit_proof_bytes(
        const std::vector<std::uint8_t>& statement_bytes,
        const std::vector<std::uint8_t>& proof_bytes,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa,
        bool batch_ipa);
    friend UnitVerifyResult unit_verify_unit_proof_files(
        const std::string& statement_path,
        const std::string& proof_path,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa,
        bool batch_ipa);
    friend UnitVerifyResult unit_verify_unit_proof_bytes_auto_suite(
        const std::vector<std::uint8_t>& statement_bytes,
        const std::vector<std::uint8_t>& proof_bytes,
        bool batch_ipa,
        const UnitExternalVerifyInputs* ext_opt);
    friend UnitVerifyResult unit_verify_unit_proof_files_auto_suite(
        const std::string& statement_path,
        const std::string& proof_path,
        bool batch_ipa,
        const UnitExternalVerifyInputs* ext_opt);

    void init_session(const std::vector<UnitTensorDecl>& initial_decls,
                      bool initial_decls_prevalidated);
    void init_session_v11(const UnitStatementV11& stmt,
                          bool initial_decls_prevalidated,
                          const UnitG1Affine* H_blind_opt,
                          const UnitExternalVerifyInputs* ext_opt);

    std::array<std::uint8_t, 32> statement_sha256_{};
    std::uint32_t batch_size_ = 1;
    std::uint32_t layer_start_ = 0;
    std::uint32_t num_layers_ = 1;
    std::uint32_t boundary_count_ = kUnitS1BoundaryCount;
    UnitRopeTables rope_v11_{};
    std::vector<std::uint32_t> token_ids_;
    std::vector<std::uint32_t> targets_;
    UnitEvalContext eval_ctx_{};
    const UnitPublicTables& tables_;
    const std::vector<UnitG1Affine>& G_col_;
    UnitG1Affine U_ipa_{};
    bool blinded_mode_ = false;
    bool zk_masked_mode_ = false;
    bool has_external_bindings_ = false;
    UnitG1Affine H_blind_{};
    const UnitDatasetCommit* dataset_commit_ = nullptr;
    std::array<std::uint8_t, 32> dataset_commit_sha256_{};
    std::vector<std::uint32_t> external_sample_indices_;
    bool batch_ipa_ = true;

    UnitIpaProof read_ipa_proof(UnitByteReader& r, std::size_t d) const;
    UnitIpaProof read_blind_claim_ipa_proof(UnitByteReader& r, std::size_t d) const;
    UnitBatchPoK2BaseProof read_batch_pok2(UnitByteReader& r) const;
    UnitSchnorrHProof read_schnorr_h(UnitByteReader& r) const;
    UnitPedersenMulProof read_pedersen_mul(UnitByteReader& r) const;

    UnitTranscript fs_;
    std::vector<UnitTensorDecl> decls_;
    std::vector<std::uint8_t> evicted_;
    std::size_t evict_from_tid_ = 0;
    std::vector<std::vector<UnitG1Affine>> registered_rows_;
    std::vector<std::vector<UnitG1Affine>> inline_rows_;
    UnitIpaBatchVerifier ipa_batch_;
    UnitScalarEqBatchVerifier zk_eq_batch_;
    std::uint32_t next_seq_ = 0;
    std::size_t ipa_count_ = 0;

    const UnitTensorDecl& require_decl(std::uint32_t tid) const;

    void verify_ipa_registered_bytes(const std::string& prefix,
                                     const std::uint8_t* target_bytes,
                                     std::size_t target_len,
                                     std::uint32_t tid,
                                     const std::vector<UnitFr>& p_col,
                                     const std::vector<UnitFr>& p_row,
                                     const UnitIpaProof& proof);

    void verify_ipa_registered(const std::string& prefix,
                               const std::array<std::uint8_t, 48>& view48,
                               std::uint32_t tid,
                               const std::vector<UnitFr>& p_col,
                               const std::vector<UnitFr>& p_row,
                               const UnitIpaProof& proof);

    void verify_ipa_inline_bytes(const std::string& prefix,
                                 const std::uint8_t* target_bytes,
                                 std::size_t target_len,
                                 std::uint32_t inline_id,
                                 const std::vector<UnitFr>& p_col,
                                 const std::vector<UnitFr>& p_row,
                                 const UnitIpaProof& proof);

    void verify_ipa_inline(const std::string& prefix,
                           std::uint32_t inline_id,
                           const std::vector<UnitFr>& p_col,
                           const std::vector<UnitFr>& p_row,
                           const UnitIpaProof& proof);

    void verify_commit_tensor(UnitByteReader& pr,
                              const UnitScheduledRecord* srec);
    void verify_opening(UnitByteReader& pr,
                        const UnitScheduledRecord* srec);
    void verify_affine_body(UnitByteReader& pr,
                            const std::string& prefix,
                            const std::uint32_t* exp_rows,
                            const std::uint32_t* exp_cols,
                            const UnitFr* exp_const,
                            const std::vector<UnitAffineTermSpec>* exp_terms);
    void verify_transpose(UnitByteReader& pr,
                          const UnitScheduledRecord* srec);
    void verify_rope_pair_perm(UnitByteReader& pr,
                               const UnitScheduledRecord* srec);
    void verify_hadamard(UnitByteReader& pr,
                         const UnitScheduledRecord* srec);
    void verify_mask_zero(UnitByteReader& pr,
                          const UnitScheduledRecord* srec);
    void verify_matmul(UnitByteReader& pr,
                       const UnitScheduledRecord* srec);
    void verify_lookup_range_body(UnitByteReader& pr,
                                  const std::string& prefix,
                                  const std::uint32_t* exp_query_D,
                                  const std::uint32_t* exp_table_N,
                                  const std::int32_t* exp_table_low,
                                  const UnitTensorView* exp_query,
                                  const UnitTensorView* exp_mult);
    void verify_lookup_mapping(UnitByteReader& pr,
                               const UnitScheduledRecord* srec);
    void verify_rescale(UnitByteReader& pr,
                        const UnitScheduledRecord* srec);
    void verify_layer_boundary(UnitByteReader& pr,
                               const UnitScheduledRecord* srec);
    void verify_embed_row_select(UnitByteReader& pr,
                                 const UnitScheduledRecord* srec);
    void verify_dataset_row_select(UnitByteReader& pr,
                                   const UnitScheduledRecord* srec);

    // VLUNIT v1.3 full zero-knowledge record verifiers (src/unit-verifier-v13.cpp).
    UnitScalarEqBatchVerifier* zk_batch_ptr() noexcept {
        return batch_ipa_ ? &zk_eq_batch_ : nullptr;
    }
    void verify_blind_claim_registered_bytes(const std::string& prefix,
                                             const std::uint8_t* target_bytes,
                                             std::size_t target_len,
                                             std::uint32_t tid,
                                             const std::vector<UnitFr>& p_col,
                                             const std::vector<UnitFr>& p_row,
                                             const UnitG1Affine& C_claim,
                                             const UnitIpaProof& proof);
    void verify_blind_claim_inline_bytes(const std::string& prefix,
                                         const std::uint8_t* target_bytes,
                                         std::size_t target_len,
                                         std::uint32_t inline_id,
                                         const std::vector<UnitFr>& p_col,
                                         const std::vector<UnitFr>& p_row,
                                         const UnitG1Affine& C_claim,
                                         const UnitIpaProof& proof);
    void verify_blind_claim_view(const std::string& prefix,
                                 const std::array<std::uint8_t, 48>& view48,
                                 std::uint32_t tid,
                                 const UnitResolvedViewOpening& res,
                                 const UnitG1Affine& C_view,
                                 UnitByteReader& pr);
    void verify_mask_combined_opening(const std::string& prefix,
                                      const UnitG1Affine& C_g,
                                      const UnitG1Affine& C_h,
                                      const UnitG1Affine& C_gr,
                                      UnitMaskKind kind,
                                      std::uint32_t num_vars,
                                      std::uint32_t degree,
                                      const std::vector<UnitFr>& eq_u,
                                      const std::vector<UnitFr>& r,
                                      UnitByteReader& pr);

    void verify_opening_v13(UnitByteReader& pr, const UnitScheduledRecord* srec);
    void verify_affine_body_v13(UnitByteReader& pr,
                                const std::string& prefix,
                                const std::uint32_t* exp_rows,
                                const std::uint32_t* exp_cols,
                                const UnitFr* exp_const,
                                const std::vector<UnitAffineTermSpec>* exp_terms);
    void verify_transpose_v13(UnitByteReader& pr, const UnitScheduledRecord* srec);
    void verify_rope_pair_perm_v13(UnitByteReader& pr, const UnitScheduledRecord* srec);
    void verify_hadamard_v13(UnitByteReader& pr, const UnitScheduledRecord* srec);
    void verify_mask_zero_v13(UnitByteReader& pr, const UnitScheduledRecord* srec);
    void verify_matmul_v13(UnitByteReader& pr, const UnitScheduledRecord* srec);
    void verify_lookup_range_body_v13(UnitByteReader& pr,
                                      const std::string& prefix,
                                      const std::uint32_t* exp_query_D,
                                      const std::uint32_t* exp_table_N,
                                      const std::int32_t* exp_table_low,
                                      const UnitTensorView* exp_query,
                                      const UnitTensorView* exp_mult);
    void verify_lookup_mapping_v13(UnitByteReader& pr, const UnitScheduledRecord* srec);
    void verify_dataset_row_select_v13(UnitByteReader& pr, const UnitScheduledRecord* srec);
};

// Verify a complete VLUNIT v1.0 single-layer unit proof (VLUSTM + VLUPRF bytes)
// against the frozen Section 8.3 deterministic S1 schedule on pure CPU.
UnitVerifyResult unit_verify_unit_proof_bytes(
    const std::vector<std::uint8_t>& statement_bytes,
    const std::vector<std::uint8_t>& proof_bytes,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    bool batch_ipa = true);

// Convenience file wrapper: reads both files, validates & verifies completely.
UnitVerifyResult unit_verify_unit_proof_files(
    const std::string& statement_path,
    const std::string& proof_path,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    bool batch_ipa = true);

// Single-pass standalone verifier entry points that fail-closed validate
// statement, proof header, statement_sha256, schedule record_count, body/footer
// framing, and VLUEOF magic BEFORE independently deriving suite-1 generators on
// pure CPU. `unit_verify_unit_proof_files_auto_suite` measures `verify_s`
// strictly from before opening the files through final verdict.
UnitVerifyResult unit_verify_unit_proof_bytes_auto_suite(
    const std::vector<std::uint8_t>& statement_bytes,
    const std::vector<std::uint8_t>& proof_bytes,
    bool batch_ipa = true,
    const UnitExternalVerifyInputs* ext_opt = nullptr);

UnitVerifyResult unit_verify_unit_proof_files_auto_suite(
    const std::string& statement_path,
    const std::string& proof_path,
    bool batch_ipa = true,
    const UnitExternalVerifyInputs* ext_opt = nullptr);

}  // namespace verilora_unit

#endif
