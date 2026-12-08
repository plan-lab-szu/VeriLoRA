#ifndef VERILORA_SAFE_GENERATORS_CUH
#define VERILORA_SAFE_GENERATORS_CUH

#include "g1-tensor.cuh"
#include "unit-bls12-381.hpp"

#include <cstdint>
#include <string>

namespace verilora_gpu {

// Derive `count` safe BLS12-381 G1 generators on GPU in parallel using
// VLUNIT v1.0 Section 3 (`generator_suite_id = 1`, `sha256-tai-cofactor-v1`).
// Produces Montgomery-coordinate Jacobian points matching derive_safe_generator().
G1TensorJacobian derive_safe_generators_gpu(std::uint16_t suite_id,
                                            const std::string& family_tag,
                                            std::uint64_t start_index,
                                            uint count);

G1Jacobian_t derive_safe_generator_gpu(std::uint16_t suite_id,
                                       const std::string& family_tag,
                                       std::uint64_t index);

// Checked conversion bridges between GPU types and canonical CPU VLUNIT types.
verilora_unit::UnitG1Affine g1_jacobian_to_unit_affine_checked(
    const G1Jacobian_t& point);
G1Jacobian_t unit_affine_to_g1_jacobian(
    const verilora_unit::UnitG1Affine& point);

verilora_unit::UnitFr fr_to_unit_fr_checked(const Fr_t& value);
Fr_t unit_fr_to_fr(const verilora_unit::UnitFr& value);

}  // namespace verilora_gpu

#endif
