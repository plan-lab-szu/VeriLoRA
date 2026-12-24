#ifndef VERILORA_UNIT_PROVER_REGISTRY_CUH
#define VERILORA_UNIT_PROVER_REGISTRY_CUH

#include "fr-tensor.cuh"
#include "g1-tensor.cuh"
#include "unit-format.hpp"
#include "unit-schedule.hpp"
#include "unit-transcript.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace verilora_gpu {

// Resident suite-1 GPU generator context (G_col[0..max_cols-1] + U_ipa) and
// frozen Section 5.2 public lookup/RoPE tables on GPU (deterministic RAII lifetime).
struct UnitProverContext {
    G1TensorJacobian G_col;
    std::vector<verilora_unit::UnitG1Affine> G_col_mask_cpu;
    verilora_unit::UnitG1Affine U_ipa{};
    verilora_unit::UnitG1Affine H_blind{};
    FrTensor pub_exp_vals;
    FrTensor pub_silu_vals;
    FrTensor pub_silu_grad_vals;
    FrTensor pub_rope_cos;
    FrTensor pub_rope_sin;
    // Stage S2 (VLUNIT v1.1) public lookup tables (table_id = 4..12).
    FrTensor pub_exp_lo_4096;
    FrTensor pub_exp_hi_4096;
    FrTensor pub_exp_hi_16384;
    FrTensor pub_silu_mid_128;
    FrTensor pub_silu_grad_mid_128;
    FrTensor pub_silu_hess_mid_128;
    FrTensor pub_log_exp_16;
    FrTensor pub_log_mant_mid_32768;
    FrTensor pub_pow2_16;

    explicit UnitProverContext(uint max_cols = verilora_unit::kUnitMaxPhysCols);

    const FrTensor& pub_table_gpu(std::uint16_t table_id) const;
};

// Checked GPU copy helper (never discards cudaMalloc/cudaMemcpy errors).
std::unique_ptr<FrTensor> unit_clone_fr_tensor_checked(const FrTensor& src);

// GPU 2D zero-padding helpers for LAYOUT_2D_PADDED tensors (Premise P1 & COMMIT_ZP).
FrTensor unit_pad_2d_zero_gpu(const FrTensor& logical,
                              uint logical_rows,
                              uint logical_cols,
                              uint phys_rows,
                              uint phys_cols);

// Verify all entries outside [0, logical_rows) x [0, logical_cols) are strictly 0.
bool unit_check_2d_zero_padded_gpu(const FrTensor& phys,
                                   uint logical_rows,
                                   uint logical_cols,
                                   uint phys_rows,
                                   uint phys_cols);

// Registered committed tensor slot (metadata + curve commitments + optional GPU witness).
struct UnitCommittedTensor {
    verilora_unit::UnitTensorDecl decl{};
    std::unique_ptr<FrTensor> gpu_witness;
    bool registered = false;
};

// Enforces T1.3 commitment discipline for VLUNIT v1.0 unit proofs:
// - Binds strictly to the frozen deterministic S1 `UnitSchedule` (`build_s1_schedule`).
// - Commits all 17 boundary tensors and every scheduled intermediate operand tensor
//   on BLS12-381 G1 using suite-1 safe generators (`sha256-tai-cofactor-v1`).
// - Emits exact `REC_COMMIT_TENSOR` (0x01) frames and absorbs commitments into
//   `UnitTranscript` with strong exception-atomicity BEFORE any challenge can
//   reference the tensor.
// - Never uses in-process SHA-256 tensor digests as proof input.
// - Hard-fails (`ERR_UNKNOWN_TENSOR_ID` / `ERR_UNEXPECTED_RECORD`) if any schedule
//   slot is skipped, mismatched, or references an uncommitted operand.
class UnitTensorRegistry {
   public:
    UnitTensorRegistry(const UnitProverContext& ctx,
                       std::uint32_t batch_size,
                       std::uint32_t layer_start = 0);
    UnitTensorRegistry(const UnitTensorRegistry&) = delete;
    UnitTensorRegistry& operator=(const UnitTensorRegistry&) = delete;

    std::uint32_t batch_size() const noexcept { return batch_size_; }
    std::uint32_t layer_start() const noexcept { return layer_start_; }
    std::uint32_t next_tid() const noexcept {
        return static_cast<std::uint32_t>(entries_.size());
    }
    std::uint32_t next_seq() const noexcept { return next_seq_; }
    bool statement_finalized() const noexcept { return statement_finalized_; }
    const verilora_unit::UnitSchedule& schedule() const noexcept { return schedule_; }

    // Read-only view of the session-bound Fiat-Shamir transcript owned exclusively
    // by this registry (throws ERR_STATEMENT_SCHEMA before finalize_statement()).
    // No mutable UnitTranscript& accessor is exposed so accumulated commitment
    // absorptions can never be replaced, reset, or rewound.
    const verilora_unit::UnitTranscript& transcript() const;

    // Append-only session transcript operations (require statement_finalized_).
    void transcript_absorb(const std::string& tag,
                           const std::uint8_t* data,
                           std::size_t len);
    void transcript_absorb_fr(const std::string& tag,
                              const verilora_unit::UnitFr& value);
    void transcript_absorb_fr_vec(const std::string& tag,
                                  const std::vector<verilora_unit::UnitFr>& values);
    void transcript_absorb_g1_aff96(const std::string& tag,
                                    const verilora_unit::UnitG1Affine& pt);
    void transcript_absorb_g1_pair_aff96(const std::string& tag,
                                         const verilora_unit::UnitG1Affine& a,
                                         const verilora_unit::UnitG1Affine& b);
    std::vector<verilora_unit::UnitFr> transcript_challenge(const std::string& tag,
                                                            std::size_t count);
    verilora_unit::UnitFr transcript_challenge_one(const std::string& tag);

    // Prove an IPA opening for a registered (committed) non-sentinel TensorView
    // directly against this registry's append-only session transcript.
    verilora_unit::UnitIpaProof prove_ipa_opening_registered(
        const std::string& prefix,
        const verilora_unit::UnitTensorView& view,
        const std::vector<verilora_unit::UnitFr>& p_col,
        const std::vector<verilora_unit::UnitFr>& p_row);

    // Prove an IPA opening for an inline lookup-inverse tensor (whose row
    // commitments were absorbed via transcript_absorb_g1_aff96) directly against
    // this registry's append-only session transcript.
    verilora_unit::UnitIpaProof prove_ipa_opening_inline(
        const std::string& prefix,
        const std::uint8_t* target_bytes,
        std::size_t target_len,
        const FrTensor& phys_tensor,
        uint phys_rows,
        uint phys_cols,
        const std::vector<verilora_unit::UnitFr>& p_col,
        const std::vector<verilora_unit::UnitFr>& p_row);

    // Register one of the 17 S1 boundary tensors (tid 0..16) from a physical-layout
    // GPU tensor. For padded 2D tensors (W_UP/W_GATE/W_DOWN), strictly enforces
    // Premise P1 zero-padding outside the logical rectangle.
    void register_boundary_phys(std::uint32_t tid, std::unique_ptr<FrTensor> phys_tensor);

    // Convenience overload: accepts a logical (M x N) tensor, zero-pads if 2D padded,
    // and registers the boundary slot.
    void register_boundary_logical(std::uint32_t tid, const FrTensor& logical_tensor);

    // Finalize VLUSTM\x01\x00 once all 17 boundaries are registered, returning the
    // serialized statement bytes, setting `statement_sha256_out`, and absorbing
    // ("statement.sha256", statement_sha256) into the session transcript atomically.
    std::vector<std::uint8_t> finalize_statement(
        std::uint32_t scope_flags,
        const std::array<std::uint8_t, 32>& model_digest,
        const std::string& model_revision,
        std::array<std::uint8_t, 32>& statement_sha256_out);

    // Commit and register the next scheduled intermediate tensor via REC_COMMIT_TENSOR:
    // enforces `seq_idx == next_seq_`, verifies `schedule_.records[seq_idx]` is a
    // `REC_COMMIT_TENSOR` whose metadata equals `expected_meta`, computes GPU G1 row
    // commitments, atomically appends the frame + absorbs into the session transcript
    // + registers `tid` + advances `next_seq_`.
    std::uint32_t commit_intermediate_phys(
        std::uint32_t seq_idx,
        const verilora_unit::UnitTensorMeta& expected_meta,
        std::unique_ptr<FrTensor> phys_tensor,
        std::vector<std::uint8_t>& record_stream_out,
        bool verify_zero_padding = false);

    // Advance the schedule cursor for a non-commit relation record after verifying:
    // (1) `seq_idx == next_seq_` and `schedule_.records[seq_idx].record_type == record_type`;
    // (2) `operand_views` equals the exact frozen scheduled operand list derived
    //     from `schedule_.records[seq_idx]` (`ERR_VIEW_MISMATCH` otherwise);
    // (3) EVERY scheduled operand view is either a valid public sentinel or
    //     already registered & committed in this registry (`ERR_UNKNOWN_TENSOR_ID`!).
    const verilora_unit::UnitScheduledRecord& consume_scheduled_relation(
        std::uint32_t seq_idx,
        std::uint16_t record_type,
        const std::vector<verilora_unit::UnitTensorView>& operand_views);

    // Check that every operand view of an arbitrary scheduled relation record is
    // already committed in this registry (throws ERR_UNKNOWN_TENSOR_ID if any
    // non-sentinel operand is missing).
    void check_record_operands_committed(
        const verilora_unit::UnitScheduledRecord& srec) const;

    // Hard-fail checks for T1.3 commitment enforcement.
    const UnitCommittedTensor& require_committed(std::uint32_t tid) const;
    void require_view_committed(const verilora_unit::UnitTensorView& view) const;
    const FrTensor& require_witness(std::uint32_t tid) const;

    // Release GPU witness tensor after downstream relations no longer need it,
    // keeping metadata & curve commitments in the registry.
    void release_witness(std::uint32_t tid);

    const UnitProverContext& ctx() const noexcept { return ctx_; }

   private:
    const UnitProverContext& ctx_;
    std::uint32_t batch_size_ = 1;
    std::uint32_t layer_start_ = 0;
    verilora_unit::UnitSchedule schedule_;
    std::vector<UnitCommittedTensor> entries_;
    verilora_unit::UnitTranscript transcript_;
    std::uint32_t next_seq_ = 0;
    bool statement_finalized_ = false;
};

}  // namespace verilora_gpu

#endif
