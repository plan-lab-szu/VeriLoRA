#ifndef VERILORA_UNIT_RELATION_PROVER_CUH
#define VERILORA_UNIT_RELATION_PROVER_CUH

#include "fr-tensor.cuh"
#include "unit-format.hpp"
#include "unit-ipa.hpp"
#include "unit-layer-driver.cuh"
#include "unit-prover-registry.cuh"
#include "unit-schedule.hpp"
#include "unit-timing.hpp"
#include "unit-transcript.hpp"
#include "unit-zk-primitives.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace verilora_gpu {

// Minimal prover backend interface satisfied by both `UnitTensorRegistry`
// (for full S1 proofs via append-only session transcript) and standalone
// test fixtures (for Record-Level KAT A/B and per-record unit/tamper tests).
class UnitProverBackend {
   public:
    virtual ~UnitProverBackend() = default;
    virtual const UnitProverContext& ctx() const = 0;
    virtual std::uint32_t batch_size() const = 0;
    virtual const verilora_unit::UnitEvalContext& eval_ctx() const;
    virtual const FrTensor& rope_cos_gpu() const { return ctx().pub_rope_cos; }
    virtual const FrTensor& rope_sin_gpu() const { return ctx().pub_rope_sin; }
    virtual const std::uint32_t* targets_gpu() const { return nullptr; }
    virtual const std::vector<std::uint32_t>* token_ids_host() const { return nullptr; }
    virtual const verilora_unit::UnitTensorMeta& meta(std::uint32_t tid) const = 0;
    virtual const FrTensor& witness(std::uint32_t tid) const = 0;
    virtual void absorb(const std::string& tag,
                        const std::uint8_t* data,
                        std::size_t len) = 0;
    virtual void absorb_fr(const std::string& tag,
                           const verilora_unit::UnitFr& value) = 0;
    virtual void absorb_fr_vec(const std::string& tag,
                               const std::vector<verilora_unit::UnitFr>& values) = 0;
    virtual void absorb_g1_aff96(const std::string& tag,
                                 const verilora_unit::UnitG1Affine& pt) = 0;
    virtual std::vector<verilora_unit::UnitFr> challenge(const std::string& tag,
                                                         std::size_t count) = 0;
    virtual verilora_unit::UnitFr challenge_one(const std::string& tag) = 0;
    virtual verilora_unit::UnitIpaProof prove_ipa_registered(
        const std::string& prefix,
        const verilora_unit::UnitTensorView& view,
        const std::vector<verilora_unit::UnitFr>& p_col,
        const std::vector<verilora_unit::UnitFr>& p_row) = 0;
    virtual verilora_unit::UnitIpaProof prove_ipa_inline(
        const std::string& prefix,
        const std::uint8_t* target_bytes,
        std::size_t target_len,
        const FrTensor& phys_tensor,
        uint phys_rows,
        uint phys_cols,
        const std::vector<verilora_unit::UnitFr>& p_col,
        const std::vector<verilora_unit::UnitFr>& p_row) = 0;
    virtual verilora_unit::UnitIpaProof prove_ipa_registered_bytes(
        const std::string& prefix,
        const std::uint8_t* target_bytes,
        std::size_t target_len,
        std::uint32_t tid,
        const std::vector<verilora_unit::UnitFr>& p_col,
        const std::vector<verilora_unit::UnitFr>& p_row);
    // Optional VLUNIT v1.2 blinding hooks (default implementations preserve
    // unblinded v1.0 / v1.1 behavior byte-for-byte).
    virtual std::vector<verilora_unit::UnitG1Affine> commit_inline_rows(
        std::uint32_t seq_idx,
        std::uint32_t sub_id,
        const FrTensor& phys_tensor,
        uint phys_rows,
        uint phys_cols,
        std::vector<verilora_unit::UnitFr>* blinders_out) const;
    virtual verilora_unit::UnitIpaProof prove_ipa_inline_blinded(
        const std::string& prefix,
        const std::uint8_t* target_bytes,
        std::size_t target_len,
        const FrTensor& phys_tensor,
        const std::vector<verilora_unit::UnitFr>& row_blinders,
        uint phys_rows,
        uint phys_cols,
        const std::vector<verilora_unit::UnitFr>& p_col,
        const std::vector<verilora_unit::UnitFr>& p_row);
    virtual const std::vector<verilora_unit::UnitFr>* tensor_blinders(
        std::uint32_t /*tid*/) const {
        return nullptr;
    }
    // Optional VLUNIT v1.3 zero-knowledge masking & T4.4 timing hooks.
    virtual bool is_zk_masked() const { return false; }
    virtual const std::string& blinding_key() const;
    virtual verilora_unit::UnitTranscript& transcript_mut();
    virtual verilora_unit::UnitTimingBreakdown* timing() const { return nullptr; }
    virtual verilora_unit::UnitIpaProof prove_ipa_blind_claim_registered_bytes(
        const std::string& prefix,
        const std::uint8_t* target_bytes,
        std::size_t target_len,
        std::uint32_t tid,
        const std::vector<verilora_unit::UnitFr>& p_col,
        const std::vector<verilora_unit::UnitFr>& p_row,
        const verilora_unit::UnitG1Affine& C_claim,
        const verilora_unit::UnitFr& claim_blinder);
    virtual verilora_unit::UnitIpaProof prove_ipa_blind_claim_inline(
        const std::string& prefix,
        const std::uint8_t* target_bytes,
        std::size_t target_len,
        const FrTensor& phys_tensor,
        const std::vector<verilora_unit::UnitFr>& row_blinders,
        uint phys_rows,
        uint phys_cols,
        const std::vector<verilora_unit::UnitFr>& p_col,
        const std::vector<verilora_unit::UnitFr>& p_row,
        const verilora_unit::UnitG1Affine& C_claim,
        const verilora_unit::UnitFr& claim_blinder);
};

// Standalone fixture backend (for KAT A/B and T1.4a per-record unit tests).
class UnitStandaloneProverBackend : public UnitProverBackend {
   public:
    UnitStandaloneProverBackend(
        const UnitProverContext& ctx,
        std::uint32_t batch_size,
        const std::array<std::uint8_t, 32>& statement_sha256);

    // Register a pre-committed tensor directly (e.g., statement boundary) without
    // emitting a REC_COMMIT_TENSOR frame. Returns the TensorDecl with G1 commitments.
    verilora_unit::UnitTensorDecl register_initial_phys(
        const verilora_unit::UnitTensorMeta& meta,
        std::unique_ptr<FrTensor> phys_tensor);

    // Commit and emit a REC_COMMIT_TENSOR (0x01) frame into `record_stream`.
    verilora_unit::UnitTensorDecl emit_commit_tensor(
        std::uint32_t seq_idx,
        const verilora_unit::UnitTensorMeta& meta,
        std::unique_ptr<FrTensor> phys_tensor,
        std::vector<std::uint8_t>& record_stream);

    const verilora_unit::UnitTranscript& transcript() const noexcept { return fs_; }

    // Absorb ("summary.record_count", u32_le(record_count)) for standalone streams.
    void absorb_summary_record_count(std::uint32_t record_count);

    const UnitProverContext& ctx() const override { return ctx_; }
    std::uint32_t batch_size() const override { return batch_size_; }
    verilora_unit::UnitTranscript& transcript_mut() override { return fs_; }
    const verilora_unit::UnitTensorMeta& meta(std::uint32_t tid) const override;
    const FrTensor& witness(std::uint32_t tid) const override;
    void absorb(const std::string& tag,
                const std::uint8_t* data,
                std::size_t len) override;
    void absorb_fr(const std::string& tag,
                   const verilora_unit::UnitFr& value) override;
    void absorb_fr_vec(const std::string& tag,
                       const std::vector<verilora_unit::UnitFr>& values) override;
    void absorb_g1_aff96(const std::string& tag,
                         const verilora_unit::UnitG1Affine& pt) override;
    std::vector<verilora_unit::UnitFr> challenge(const std::string& tag,
                                                 std::size_t count) override;
    verilora_unit::UnitFr challenge_one(const std::string& tag) override;
    verilora_unit::UnitIpaProof prove_ipa_registered(
        const std::string& prefix,
        const verilora_unit::UnitTensorView& view,
        const std::vector<verilora_unit::UnitFr>& p_col,
        const std::vector<verilora_unit::UnitFr>& p_row) override;
    verilora_unit::UnitIpaProof prove_ipa_inline(
        const std::string& prefix,
        const std::uint8_t* target_bytes,
        std::size_t target_len,
        const FrTensor& phys_tensor,
        uint phys_rows,
        uint phys_cols,
        const std::vector<verilora_unit::UnitFr>& p_col,
        const std::vector<verilora_unit::UnitFr>& p_row) override;

   private:
    struct Slot {
        verilora_unit::UnitTensorDecl decl{};
        std::unique_ptr<FrTensor> witness;
        bool present = false;
    };
    const UnitProverContext& ctx_;
    std::uint32_t batch_size_ = 1;
    verilora_unit::UnitTranscript fs_;
    std::vector<Slot> slots_;
};

// Emit typed VLUNIT v1.0 RecordFrames (0x02..0x0A, 0x0C) on GPU, matching
// docs/UNIT_PROOF_FORMAT.md Sections 6.3 and 7.3 byte-for-byte.
void unit_prove_opening_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    const verilora_unit::UnitTensorView& view,
    std::vector<std::uint8_t>& record_stream);

void unit_prove_affine_equal_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t logical_rows,
    std::uint32_t logical_cols,
    const verilora_unit::UnitFr& const_term,
    const std::vector<verilora_unit::UnitAffineTermSpec>& terms,
    std::vector<std::uint8_t>& record_stream);

void unit_prove_transpose_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t rows,
    std::uint32_t cols,
    const verilora_unit::UnitTensorView& a_view,
    const verilora_unit::UnitTensorView& b_view,
    std::vector<std::uint8_t>& record_stream);

void unit_prove_rope_pair_perm_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t num_tokens_heads,
    std::uint32_t half_hd,
    const verilora_unit::UnitTensorView& in_view,
    const verilora_unit::UnitTensorView& paired_view,
    std::vector<std::uint8_t>& record_stream);

void unit_prove_hadamard_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t logical_rows,
    std::uint32_t logical_cols,
    const verilora_unit::UnitTensorView& out_view,
    const verilora_unit::UnitTensorView& left_view,
    const verilora_unit::UnitTensorView& right_view,
    std::vector<std::uint8_t>& record_stream);

void unit_prove_mask_zero_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t logical_rows,
    std::uint32_t logical_cols,
    const verilora_unit::UnitTensorView& target_view,
    std::vector<std::uint8_t>& record_stream);

void unit_prove_matmul_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t m,
    std::uint32_t k,
    std::uint32_t n,
    const verilora_unit::UnitTensorView& a_view,
    const verilora_unit::UnitTensorView& b_view,
    const verilora_unit::UnitTensorView& c_view,
    std::vector<std::uint8_t>& record_stream);

void unit_prove_lookup_range_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t query_D,
    std::uint32_t table_N,
    std::int32_t table_low,
    const verilora_unit::UnitTensorView& query_view,
    const verilora_unit::UnitTensorView& mult_view,
    std::vector<std::uint8_t>& record_stream);

void unit_prove_lookup_mapping_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t query_D,
    std::uint32_t table_N,
    std::uint16_t table_id,
    const verilora_unit::UnitTensorView& query_in_view,
    const verilora_unit::UnitTensorView& query_out_view,
    const verilora_unit::UnitTensorView& mult_view,
    std::vector<std::uint8_t>& record_stream);

void unit_prove_rescale_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t logical_rows,
    std::uint32_t logical_cols,
    std::uint32_t scale_s,
    std::uint16_t quotient_limbs,
    const verilora_unit::UnitTensorView& input_view,
    const verilora_unit::UnitTensorView& quotient_view,
    const verilora_unit::UnitTensorView& remainder_view,
    const verilora_unit::UnitTensorView& q_limbs_view,
    const verilora_unit::UnitTensorView& rem_query_view,
    std::uint32_t rem_query_D,
    std::uint32_t rem_mult_tid,
    const verilora_unit::UnitTensorView& ql_query_view,
    std::uint32_t ql_query_D,
    std::uint32_t ql_mult_tid,
    std::vector<std::uint8_t>& record_stream);

// VLUNIT v1.1 two-limb remainder REC_RESCALE (scale_s = 1048576 = 2^20).
void unit_prove_rescale_2limb_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t logical_rows,
    std::uint32_t logical_cols,
    std::uint32_t scale_s,
    std::uint16_t quotient_limbs,
    const verilora_unit::UnitTensorView& input_view,
    const verilora_unit::UnitTensorView& quotient_view,
    const verilora_unit::UnitTensorView& remainder_view,
    const verilora_unit::UnitTensorView& r_lo_view,
    const verilora_unit::UnitTensorView& r_hi_view,
    const verilora_unit::UnitTensorView& q_limbs_view,
    const verilora_unit::UnitTensorView& r_lo_query_view,
    std::uint32_t r_lo_query_D,
    std::uint32_t r_lo_mult_tid,
    const verilora_unit::UnitTensorView& r_hi_query_view,
    std::uint32_t r_hi_query_D,
    std::uint32_t r_hi_mult_tid,
    const verilora_unit::UnitTensorView& ql_query_view,
    std::uint32_t ql_query_D,
    std::uint32_t ql_mult_tid,
    std::vector<std::uint8_t>& record_stream);

// VLUNIT v1.1 REC_LAYER_BOUNDARY (0x0B).
void unit_prove_layer_boundary_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t left_layer,
    std::uint32_t right_layer,
    std::uint32_t fwd_tid,
    std::uint32_t bwd_tid,
    std::vector<std::uint8_t>& record_stream);

// VLUNIT v1.1 REC_EMBED_ROW_SELECT (0x0D).
void unit_prove_embed_row_select_record_gpu(
    UnitProverBackend& backend,
    std::uint32_t seq_idx,
    std::uint32_t embed_tid,
    std::uint32_t out_tid,
    std::uint32_t T,
    std::uint32_t D,
    std::uint32_t V,
    std::vector<std::uint8_t>& record_stream);

// Unified dispatcher for any scheduled relation record (0x02..0x0D).
void unit_prove_scheduled_relation_gpu(
    UnitProverBackend& backend,
    const verilora_unit::UnitScheduledRecord& srec,
    std::vector<std::uint8_t>& record_stream);

// Full single-layer UnitRelationSink implementation (T1.4a / T1.4b) that emits
// exact frozen VLUNIT v1.0 relation proofs directly from `UnitTensorRegistry`'s
// append-only session transcript into `record_stream`.
class UnitProverRelationSink : public UnitRelationSink {
   public:
    std::uint32_t proved_relations = 0;
    void on_relation(UnitTensorRegistry& reg,
                     const verilora_unit::UnitScheduledRecord& srec,
                     std::vector<std::uint8_t>& record_stream) override;
};

}  // namespace verilora_gpu

#endif
