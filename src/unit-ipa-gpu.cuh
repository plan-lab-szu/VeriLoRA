#ifndef VERILORA_UNIT_IPA_GPU_CUH
#define VERILORA_UNIT_IPA_GPU_CUH

#include "fr-tensor.cuh"
#include "g1-tensor.cuh"
#include "unit-ipa.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_gpu {

// Commit `rows x cols` tensor on GPU using `G_col[0..cols-1]` and return
// validated canonical affine row commitments for VLUNIT v1.0 wire serialization.
// Precondition: `G_col[0..cols-1]` MUST lie in the prime-order BLS12-381 G1
// subgroup ([r]P == O), e.g., as produced by `derive_safe_generators_gpu(1, ...)`.
std::vector<verilora_unit::UnitG1Affine> unit_commit_rows_gpu(
    const G1TensorJacobian& G_col,
    const FrTensor& tensor,
    uint rows,
    uint cols);

// GPU Bulletproofs/Hyrax IPA prover matching VLUNIT v1.0 Sections 6.2 & 7.3
// byte-for-byte with the pure-CPU verifier unit_ipa_verify().
verilora_unit::UnitIpaProof unit_ipa_prove_gpu(
    verilora_unit::UnitTranscript& fs,
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    const FrTensor& tensor,
    uint rows,
    uint cols,
    const std::vector<verilora_unit::UnitFr>& p_col,
    const std::vector<verilora_unit::UnitFr>& p_row,
    const G1TensorJacobian& G_col,
    const verilora_unit::UnitG1Affine& U_ipa);

}  // namespace verilora_gpu

#endif
