#ifndef VERILORA_UNIT_S2_DRIVER_CUH
#define VERILORA_UNIT_S2_DRIVER_CUH

#include "unit-ext-commit.hpp"
#include "unit-format.hpp"
#include "unit-prover-registry.cuh"
#include "unit-timing.hpp"
#include "unit-prf.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_gpu {

// Matches unit_witness_tag over the same canonical witness on the CPU.
verilora_unit::UnitWitnessTag unit_witness_tag_gpu(
    const std::string& sk, const std::string& scope, const FrTensor& tensor,
    std::uint32_t rows, std::uint32_t cols);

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

    // Optional Pass-1-only exact integer forward/backward oracle dump (no G1 commits / Pass 2).
    bool oracle_only = false;
    // Optional directory overriding per-layer LoRA A/B weights (supports
    // `layer-<l>-lora_{a,b}.i64` int64 LE or `layer-<l>-lora_{a,b}-int.bin` int32 LE).
    std::string lora_state_dir;

    // Stage S3 (VLUNIT v1.2) blinded commitments, ZK-IPA, and optional external bindings.
    bool is_v12 = false;
    // Stage S4 (VLUNIT v1.3) full zero-knowledge (Libra sumcheck masks, hidden claims, private tokens/loss).
    bool is_v13 = false;
    std::string blinding_key;
    std::uint64_t step_id = 1ULL;
    std::uint32_t unit_id = 0U;
    bool has_external_bindings = false;
    std::string base_commit_path;
    std::string dataset_commit_path;
    std::string dataset_blinding_key;
    std::vector<std::uint32_t> sample_indices;
    std::uint64_t kappa = 1ULL;
    std::array<std::uint8_t, 32> sigma_id{};
    std::array<std::uint8_t, 32> seal_chain_root{};
};

struct UnitBaseCommitTiming {
    double embed_s = 0.0;
    double layers_s = 0.0;
    double head_s = 0.0;
    double total_s = 0.0;
    std::vector<double> layer_s;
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
    verilora_unit::UnitTimingBreakdown timing{};
};

// Execute full modular multi-layer VLUNIT v1.1 / v1.2 unit proof generation:
// - Keeps at most ONE transformer layer resident on GPU at a time.
// - Stores inter-layer boundary activations H[0..L] and gradients GH[0..L]
//   in host RAM only (no disk exchange of activations/gradients).
// - Streams proof frames stage-by-stage directly to `cfg.proof_path`.
UnitS2RunResult unit_run_s2_multilayer_proof(const UnitProverContext& ctx,
                                             const UnitS2RunConfig& run_cfg);

// T3.4: One-time GPU generator for frozen base weight commitment archive (`VLUBASE\x01`).
// Uses `blinding_key` with PRF tag "ext-base" when non-empty (sets flags = 0x01),
// or produces unblinded commitments when `blinding_key` is empty (flags = 0x00).
verilora_unit::UnitBaseCommitArchive unit_commit_base_archive_gpu(
    const UnitProverContext& ctx,
    const verilora_unit::UnitS2Config& cfg,
    const std::string& weight_dir,
    const std::array<std::uint8_t, 32>& model_digest,
    const std::string& model_revision,
    const std::string& blinding_key,
    UnitBaseCommitTiming* timing_out = nullptr);

}  // namespace verilora_gpu

#endif
