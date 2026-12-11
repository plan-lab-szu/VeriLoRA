#ifndef VERILORA_UNIT_S2_DRIVER_CUH
#define VERILORA_UNIT_S2_DRIVER_CUH

#include "unit-format.hpp"
#include "unit-prover-registry.cuh"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_gpu {

struct UnitS2RunConfig {
    verilora_unit::UnitS2Config cfg{};
    // Empty = deterministic synthetic weights (SCOPE_FLAG_SYNTH_WEIGHTS).
    // Non-empty = directory containing exported Q16 int32 LE binary files.
    std::string weight_dir;
    std::array<std::uint8_t, 32> model_digest{};
    std::string model_revision = "synthetic-s2";
    std::vector<std::uint32_t> token_ids;
    std::vector<std::uint32_t> targets;
    std::string statement_path;
    std::string proof_path;
    // Optional diagnostic outputs (not part of the proof format).
    std::string timing_json_path;
    std::string dump_oracle_dir;
};

struct UnitS2RunResult {
    std::uint32_t total_records = 0;
    std::uint32_t total_tensors = 0;
    std::int64_t loss_mean_q = 0;
    std::uint64_t stmt_bytes = 0;
    std::uint64_t proof_bytes = 0;
    std::array<std::uint8_t, 32> statement_sha256{};
    std::array<std::uint8_t, 32> final_transcript_digest{};
    double pass1_embed_s = 0.0;
    double pass1_fwd_s = 0.0;
    double pass1_head_ce_s = 0.0;
    double pass1_bwd_s = 0.0;
    double pass2_embed_s = 0.0;
    double pass2_layers_s = 0.0;
    double pass2_head_ce_s = 0.0;
    double total_s = 0.0;
    std::size_t peak_gpu_alloc_bytes = 0;
    std::vector<double> layer_prove_s;
};

// Execute full modular multi-layer VLUNIT v1.1 unit proof generation:
// - Keeps at most ONE transformer layer resident on GPU at a time.
// - Stores inter-layer boundary activations H[0..L] and gradients GH[0..L]
//   in host RAM only (no disk exchange of activations/gradients).
// - Streams proof frames stage-by-stage directly to `cfg.proof_path`.
UnitS2RunResult unit_run_s2_multilayer_proof(const UnitProverContext& ctx,
                                             const UnitS2RunConfig& run_cfg);

}  // namespace verilora_gpu

#endif
