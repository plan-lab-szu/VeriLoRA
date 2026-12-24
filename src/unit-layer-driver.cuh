#ifndef VERILORA_UNIT_LAYER_DRIVER_CUH
#define VERILORA_UNIT_LAYER_DRIVER_CUH

#include "unit-format.hpp"
#include "unit-prover-registry.cuh"
#include "unit-schedule.hpp"
#include "unit-transcript.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_gpu {

struct UnitLayerRunConfig {
    std::uint32_t batch_size = 1U;
    std::uint32_t layer_start = 0U;
    std::string weight_dir;  // Empty => deterministic synthetic Q16 weights
    std::array<std::uint8_t, 32> model_digest{};
    std::string model_revision = "synthetic-s1";

    // Optional negative-test fault injector (T1.3): if >= 17, deliberately skips
    // committing the specified intermediate tensor_id to verify that the first
    // downstream relation hard-fails with ERR_UNKNOWN_TENSOR_ID or ERR_UNEXPECTED_RECORD.
    std::int32_t fault_omit_commit_tid = -1;
};

struct UnitLayerRunResult {
    std::vector<std::uint8_t> statement_bytes;
    std::array<std::uint8_t, 32> statement_sha256{};
    std::vector<std::uint8_t> record_stream;
    std::string transcript_digest;  // Pre-summary digest (before summary.record_count)
    std::array<std::uint8_t, 32> final_transcript_digest{};  // VLUEOF footer digest (after summary.record_count)
    std::uint32_t committed_tensors = 0;
    std::uint32_t processed_records = 0;
    double witness_s = 0.0;
    double boundary_commit_s = 0.0;
    double replay_s = 0.0;
};

// Pluggable callback invoked for every non-commit scheduled relation record
// AFTER `UnitTensorRegistry::consume_scheduled_relation` has enforced schedule
// order and commitment-before-challenge for every operand view. All relation
// challenges, absorptions, and IPA openings MUST proceed through `reg`'s
// append-only session transcript methods (`transcript_absorb*`,
// `transcript_challenge*`, `prove_ipa_opening_*`).
class UnitRelationSink {
   public:
    virtual ~UnitRelationSink() = default;
    virtual void on_relation(UnitTensorRegistry& reg,
                             const verilora_unit::UnitScheduledRecord& srec,
                             std::vector<std::uint8_t>& record_stream) = 0;
};

// T1.3 verification sink: checks commitment-before-challenge (zero SHA-256 tensor
// digests) and verifies every single scheduled relation's witness identity on GPU
// across all 6 stages (4591 records for B=1 / 8655 for B=2).
class UnitWitnessVerifySink : public UnitRelationSink {
   public:
    std::uint32_t verified_relations = 0;
    void on_relation(UnitTensorRegistry& reg,
                     const verilora_unit::UnitScheduledRecord& srec,
                     std::vector<std::uint8_t>& record_stream) override;
};

// Execute full single-layer forward + backward witness generation, commit all 17
// boundary tensors into VLUSTM\x01\x00, then walk the entire frozen S1 schedule
// committing all intermediate tensors via REC_COMMIT_TENSOR (0x01) on BLS12-381 G1
// and invoking `sink` for every relation record.
UnitLayerRunResult unit_run_single_layer_schedule(
    const UnitProverContext& ctx,
    const UnitLayerRunConfig& cfg,
    UnitRelationSink& sink);

// Validate rescale centered-division representability for a physical tensor
// (throws ERR_BOUNDS if any live quotient exceeds [-2^63, 2^63 - 1]).
void unit_check_rescale_representable_gpu(const FrTensor& in_phys,
                                          uint M,
                                          uint N,
                                          uint scale_s);

}  // namespace verilora_gpu

#endif
