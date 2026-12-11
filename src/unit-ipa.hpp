#ifndef VERILORA_UNIT_IPA_HPP
#define VERILORA_UNIT_IPA_HPP

#include "unit-bls12-381.hpp"
#include "unit-transcript.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_unit {

enum class UnitLayoutKind : std::uint8_t {
    Padded2D = 0,
    FlatFolded = 1,
};

// Bulletproofs/Hyrax IPA opening payload (VLUNIT v1.0 Section 6.2):
// Wire layout: Fr claim | G1 L[d] | G1 R[d] | Fr a_final (64 + 192*d bytes).
struct UnitIpaProof {
    UnitFr claim{};
    std::vector<UnitG1Affine> L;
    std::vector<UnitG1Affine> R;
    UnitFr a_final{};
};

// Frozen VLUNIT v1.0 Section 2 & 4.2 tensor/IPA bounds.
constexpr std::size_t kUnitMaxIpaRounds = 15U;
constexpr std::size_t kUnitMaxRowBits = 16U;
constexpr std::size_t kUnitMaxTotalBits = 26U;
constexpr std::uint32_t kUnitMaxPhysCols = 32768U;
constexpr std::uint32_t kUnitMaxPhysRows = 65536U;
constexpr std::uint64_t kUnitMaxPhysElems = 1ULL << 26;

// LSB-first multilinear Lagrange basis weights eq(point, i) for i in [0, 2^d).
std::vector<UnitFr> unit_mle_weights(const std::vector<UnitFr>& point);

// Split logical (u_col, u_row) into physical IPA (p_col, p_row) per Section 4.2.
void unit_split_layout_point(UnitLayoutKind layout,
                             std::uint32_t phys_rows,
                             std::uint32_t phys_cols,
                             const std::vector<UnitFr>& u_col,
                             const std::vector<UnitFr>& u_row,
                             std::vector<UnitFr>& p_col_out,
                             std::vector<UnitFr>& p_row_out);

// Wire serialization / deserialization (strictly validates canonical Fr & G1 subgroup).
std::vector<std::uint8_t> unit_ipa_serialize(const UnitIpaProof& proof);
UnitIpaProof unit_ipa_deserialize(const std::uint8_t* data,
                                  std::size_t len,
                                  std::size_t d);

// Pure-CPU row commitment helper (primarily for small fixtures & CPU cross-checks).
std::vector<UnitG1Affine> unit_commit_rows_cpu(
    const std::vector<UnitG1Affine>& G_col,
    const std::vector<UnitFr>& matrix,
    std::size_t rows,
    std::size_t cols);

// Pure-CPU honest Bulletproofs/Hyrax IPA prover (VLUNIT v1.0 Section 6.2 & 7.3).
UnitIpaProof unit_ipa_prove_cpu(UnitTranscript& fs,
                                const std::string& prefix,
                                const std::uint8_t* target_bytes,
                                std::size_t target_len,
                                const std::vector<UnitFr>& matrix,
                                std::size_t rows,
                                std::size_t cols,
                                const std::vector<UnitFr>& p_col,
                                const std::vector<UnitFr>& p_row,
                                const std::vector<UnitG1Affine>& G_col,
                                const UnitG1Affine& U_ipa);

// Pure-CPU Bulletproofs/Hyrax IPA verifier (zero GPU kernels, public inputs only).
// Throws UnitProofError on any invalid point, degenerate challenge, or equation failure.
//
// TRUST CONTRACT (Generators & Transcript Precondition):
// 1. The caller MUST supply `fs` in the protocol state AFTER the public statement
//    (`statement.sha256`), `REC_COMMIT_TENSOR`, and/or inline lookup inverse
//    commitments (`lu.inv.*`, `lum.inv.*`) have already absorbed the target
//    commitment rows `C_rows` per VLUNIT v1.0 Section 7.3.
// 2. For `unit_ipa_verify`, the caller MUST supply verifier-derived suite-1
//    generators `G_col[0..2^d-1] = derive_safe_generators(1, "hyrax-col", 2^d)`
//    and `U_ipa = derive_safe_generator(1, "hyrax-ipa-u", 0)`. Never pass
//    prover-supplied generators; use `unit_ipa_verify_suite()` when no pre-derived
//    verifier generator cache is held (same transcript precondition #1 applies).
void unit_ipa_verify(UnitTranscript& fs,
                     const std::string& prefix,
                     const std::uint8_t* target_bytes,
                     std::size_t target_len,
                     const std::vector<UnitG1Affine>& C_rows,
                     const std::vector<UnitFr>& p_col,
                     const std::vector<UnitFr>& p_row,
                     const UnitIpaProof& proof,
                     const std::vector<UnitG1Affine>& G_col,
                     const UnitG1Affine& U_ipa);

// Self-deriving pure-CPU IPA verifier wrapper that validates generator_suite_id
// and derives G_col[0..2^d-1] and U_ipa internally before verifying (same
// caller transcript precondition #1 applies).
void unit_ipa_verify_suite(std::uint16_t generator_suite_id,
                           UnitTranscript& fs,
                           const std::string& prefix,
                           const std::uint8_t* target_bytes,
                           std::size_t target_len,
                           const std::vector<UnitG1Affine>& C_rows,
                           const std::vector<UnitFr>& p_col,
                           const std::vector<UnitFr>& p_row,
                           const UnitIpaProof& proof);

// Post-proof randomized batched IPA verifier (pure CPU, zero GPU kernels).
// Every opening's scalars, curve points, and §7.3 transcript absorptions &
// non-zero challenge checks are validated EAGERLY on enqueue(); the final G1
// MSM equations across all queued openings are then verified as one random
// linear combination whose 255-bit weights are derived from SHA-256 over the
// fixed (statement_sha256 || proof_sha256 || final_transcript_digest).
struct UnitDeferredIpaCheck {
    bool is_inline = false;
    std::uint32_t commit_id = 0;  // tensor_id if !is_inline; inline_idx if is_inline
    std::vector<UnitFr> p_col;
    std::vector<UnitFr> p_row;
    UnitFr w{};
    std::vector<UnitFr> xs;
    std::vector<UnitFr> xinvs;
    UnitFr claim{};
    UnitFr a_final{};
    std::vector<UnitG1Affine> L;
    std::vector<UnitG1Affine> R;
};

class UnitRecordVerifierSession;

class UnitIpaBatchVerifier {
   public:
    // Validate all proof points/scalars, replay the exact §7.3 transcript steps,
    // and queue this opening for batched final MSM verification. Public callers
    // ALWAYS validate every `proof.L[k]` and `proof.R[k]` point eagerly.
    void enqueue(UnitTranscript& fs,
                 const std::string& prefix,
                 const std::uint8_t* target_bytes,
                 std::size_t target_len,
                 bool is_inline,
                 std::uint32_t commit_id,
                 const std::vector<UnitG1Affine>& C_rows,
                 const std::vector<UnitFr>& p_col,
                 const std::vector<UnitFr>& p_row,
                 const UnitIpaProof& proof);

    std::size_t size() const noexcept { return checks_.size(); }
    void clear() noexcept { checks_.clear(); }

    // Verify all queued IPA equations via one post-proof randomized combined MSM.
    // `registered_rows[tid]` holds row commitments for tensor `tid`;
    // `inline_rows[idx]` holds inline lookup inverse row commitments.
    // Caller MUST pass verifier-derived suite-1 `G_col` and `U_ipa`.
    // Public callers ALWAYS validate every referenced commitment point in
    // `registered_rows`/`inline_rows` via `g1_validate_or_throw` before MSM.
    void verify_all(
        const std::array<std::uint8_t, 32>& statement_sha256,
        const std::array<std::uint8_t, 32>& proof_sha256,
        const std::array<std::uint8_t, 32>& final_transcript_digest,
        const std::vector<std::vector<UnitG1Affine>>& registered_rows,
        const std::vector<std::vector<UnitG1Affine>>& inline_rows,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa) const;

   private:
    friend class UnitRecordVerifierSession;

    // Private fast paths accessible ONLY to `UnitRecordVerifierSession`, which
    // strictly deserializes all proof L/R points via `unit_ipa_deserialize` and
    // all commitment rows via `UnitStatement::deserialize` /
    // `UnitTensorDecl::deserialize` / `UnitByteReader::read_g1_batch` (or
    // validates caller-supplied initial decls in its public constructor).
    void enqueue_prevalidated(UnitTranscript& fs,
                              const std::string& prefix,
                              const std::uint8_t* target_bytes,
                              std::size_t target_len,
                              bool is_inline,
                              std::uint32_t commit_id,
                              const std::vector<UnitG1Affine>& C_rows,
                              const std::vector<UnitFr>& p_col,
                              const std::vector<UnitFr>& p_row,
                              const UnitIpaProof& proof);

    void verify_all_prevalidated(
        const std::array<std::uint8_t, 32>& statement_sha256,
        const std::array<std::uint8_t, 32>& proof_sha256,
        const std::array<std::uint8_t, 32>& final_transcript_digest,
        const std::vector<std::vector<UnitG1Affine>>& registered_rows,
        const std::vector<std::vector<UnitG1Affine>>& inline_rows,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa) const;

    // Stage-scoped prevalidated batch verification for streaming multi-layer
    // VLUNIT v1.1 verification: derives independent 255-bit randomizers from
    // (statement_sha256 || stage_idx || stage_transcript_digest), where
    // stage_transcript_digest commits to every IPA proof queued in this stage.
    void verify_all_stage_prevalidated(
        const std::array<std::uint8_t, 32>& statement_sha256,
        std::uint32_t stage_idx,
        const std::array<std::uint8_t, 32>& stage_transcript_digest,
        const std::vector<std::vector<UnitG1Affine>>& registered_rows,
        const std::vector<std::vector<UnitG1Affine>>& inline_rows,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa) const;

    void verify_all_with_seed(
        const std::array<std::uint8_t, 32>& batch_seed,
        const std::vector<std::vector<UnitG1Affine>>& registered_rows,
        const std::vector<std::vector<UnitG1Affine>>& inline_rows,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa,
        bool trust_prevalidated_commits) const;

    void enqueue_impl(UnitTranscript& fs,
                      const std::string& prefix,
                      const std::uint8_t* target_bytes,
                      std::size_t target_len,
                      bool is_inline,
                      std::uint32_t commit_id,
                      const std::vector<UnitG1Affine>& C_rows,
                      const std::vector<UnitFr>& p_col,
                      const std::vector<UnitFr>& p_row,
                      const UnitIpaProof& proof,
                      bool proof_points_prevalidated);

    void verify_all_impl(
        const std::array<std::uint8_t, 32>& statement_sha256,
        const std::array<std::uint8_t, 32>& proof_sha256,
        const std::array<std::uint8_t, 32>& final_transcript_digest,
        const std::vector<std::vector<UnitG1Affine>>& registered_rows,
        const std::vector<std::vector<UnitG1Affine>>& inline_rows,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& U_ipa,
        bool trust_prevalidated_commits) const;

    std::vector<UnitDeferredIpaCheck> checks_;
};

}  // namespace verilora_unit

#endif
