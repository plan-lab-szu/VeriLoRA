#ifndef VERILORA_UNIT_LORA_COMMIT_HPP
#define VERILORA_UNIT_LORA_COMMIT_HPP

#include "unit-bls12-381.hpp"
#include "unit-format.hpp"
#include "unit-prf.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_unit {

extern const std::array<std::uint8_t, 8> kUnitLoraCommitMagic; // "VLULORA\x01"

enum class UnitLoraCommitKind : std::uint8_t {
    State = 0U,
    RawGrad = 1U,
    ScaledGrad = 2U,
};

// T3.2: Per-layer flat-folded blinded LoRA state or (raw/scaled) gradient commitment.
struct UnitLoraCommit {
    UnitLoraCommitKind kind = UnitLoraCommitKind::State;
    std::uint16_t generator_suite_id = kGeneratorSuiteSha256TaiCofactorV1;
    std::uint32_t num_layers = 0;
    std::uint32_t lora_rank = 0;
    std::uint32_t hidden_dim = 0;
    std::uint32_t lora_rows_per_mat = 1;
    std::uint64_t step_id = 0;
    std::uint32_t unit_id = 0;
    std::uint64_t kappa = 1;
    std::vector<UnitG1Affine> mat_A;  // length num_layers * lora_rows_per_mat
    std::vector<UnitG1Affine> mat_B;  // length num_layers * lora_rows_per_mat
    std::vector<UnitWitnessTag> witness_tags;  // VLULORA v2, [2*layer + matrix]

    void validate(bool verify_points = true) const;
    std::vector<std::uint8_t> serialize() const;
    static UnitLoraCommit deserialize(const std::uint8_t* data, std::size_t len);
    static UnitLoraCommit deserialize_file(const std::string& path);
};

// Pure-CPU LoRA commitment builder matching VLUNIT v1.2 §2.1 & §4.2 byte-for-byte.
// Reads per-layer `layer-<l>-lora_{a,b}.i64` (or `-int.bin`) for State, or
// `dA_<l>.i64` / `dB_<l>.i64` (fallback `layer-<l>-lora_d{a,b}.i64`) for RawGrad/ScaledGrad.
UnitLoraCommit unit_commit_lora_dir_cpu(
    UnitLoraCommitKind kind,
    const std::string& dir,
    std::uint32_t num_layers,
    std::uint32_t lora_rank,
    std::uint32_t hidden_dim,
    std::uint64_t step_id,
    std::uint32_t unit_id,
    std::uint64_t kappa,
    const std::string& blinding_key,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H_blind);

// Direct in-memory flat-folded LoRA commitment helper (useful for CPU unit tests).
UnitLoraCommit unit_commit_lora_mem_cpu(
    UnitLoraCommitKind kind,
    std::uint32_t num_layers,
    std::uint32_t lora_rank,
    std::uint32_t hidden_dim,
    std::uint64_t step_id,
    std::uint32_t unit_id,
    std::uint64_t kappa,
    const std::vector<std::vector<std::int64_t>>& vals_A,
    const std::vector<std::vector<std::int64_t>>& vals_B,
    const std::string& blinding_key,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H_blind);

}  // namespace verilora_unit

#endif
