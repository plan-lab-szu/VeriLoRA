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
// validated canonical affine row commitments for VLUNIT v1.0 / v1.1 wire serialization.
// Precondition: `G_col[0..cols-1]` MUST lie in the prime-order BLS12-381 G1
// subgroup ([r]P == O), e.g., as produced by `derive_safe_generators_gpu(1, ...)`.
std::vector<verilora_unit::UnitG1Affine> unit_commit_rows_gpu(
    const G1TensorJacobian& G_col,
    const FrTensor& tensor,
    uint rows,
    uint cols);

// Blinded Hyrax row commitment (VLUNIT v1.2 Section 2.2):
// C_i = sum_j [M_{i,j}] G_col[j] + [row_blinders[i]] H_blind.
std::vector<verilora_unit::UnitG1Affine> unit_commit_rows_blinded_gpu(
    const G1TensorJacobian& G_col,
    const verilora_unit::UnitG1Affine& H_blind,
    const FrTensor& tensor,
    const std::vector<verilora_unit::UnitFr>& row_blinders,
    uint rows,
    uint cols);

// GPU Bulletproofs/Hyrax IPA prover matching VLUNIT v1.0 / v1.1 Sections 6.2 & 7.3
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

// GPU Blinded ZK Bulletproofs/Hyrax IPA prover matching VLUNIT v1.2 Section 3
// byte-for-byte with unit_ipa_prove_blinded_cpu() and unit_ipa_verify().
verilora_unit::UnitIpaProof unit_ipa_prove_blinded_gpu(
    verilora_unit::UnitTranscript& fs,
    const std::string& sk,
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    const FrTensor& tensor,
    const std::vector<verilora_unit::UnitFr>& row_blinders,
    uint rows,
    uint cols,
    const std::vector<verilora_unit::UnitFr>& p_col,
    const std::vector<verilora_unit::UnitFr>& p_row,
    const G1TensorJacobian& G_col,
    const verilora_unit::UnitG1Affine& U_ipa,
    const verilora_unit::UnitG1Affine& H_blind);

// Evaluate canonical MLE of `rows x cols` tensor at `(p_col, p_row)` on GPU.
verilora_unit::UnitFr unit_eval_tensor_mle_gpu(
    const FrTensor& tensor,
    uint rows,
    uint cols,
    const std::vector<verilora_unit::UnitFr>& p_col,
    const std::vector<verilora_unit::UnitFr>& p_row);

// GPU Blinded single-row commitment for small host vectors (e.g. Libra mask
// coefficient vector of length <= 128), reusing the IPA GPU workspace with zero
// per-call cudaMalloc. Produces byte-identical results to CPU g1_msm.
verilora_unit::UnitG1Affine unit_commit_vec_blinded_gpu(
    const G1TensorJacobian& G_col,
    const verilora_unit::UnitG1Affine& H_blind,
    const std::vector<verilora_unit::UnitFr>& coeffs,
    const verilora_unit::UnitFr& blinder);

// GPU Hidden-Claim Blinded ZK IPA prover (VLUNIT v1.3 Section 3.4):
// binds C_claim = [claim]U_ipa + [claim_blinder]H_blind without revealing `claim`.
verilora_unit::UnitIpaProof unit_ipa_prove_blind_claim_gpu(
    verilora_unit::UnitTranscript& fs,
    const std::string& sk,
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    const FrTensor& tensor,
    const std::vector<verilora_unit::UnitFr>& row_blinders,
    uint rows,
    uint cols,
    const std::vector<verilora_unit::UnitFr>& p_col,
    const std::vector<verilora_unit::UnitFr>& p_row,
    const verilora_unit::UnitG1Affine& C_claim,
    const verilora_unit::UnitFr& claim_blinder,
    const G1TensorJacobian& G_col,
    const verilora_unit::UnitG1Affine& U_ipa,
    const verilora_unit::UnitG1Affine& H_blind);

// GPU Hidden-Claim Blinded ZK IPA prover for explicit weight vector `b_vec`
// (single row, e.g. Libra mask combined opening), matching
// `unit_ipa_prove_blind_claim_vec_cpu()` byte-for-byte.
verilora_unit::UnitIpaProof unit_ipa_prove_blind_claim_vec_gpu(
    verilora_unit::UnitTranscript& fs,
    const std::string& sk,
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    const std::vector<verilora_unit::UnitFr>& a_vec,
    const verilora_unit::UnitFr& row_blinder,
    const std::vector<verilora_unit::UnitFr>& b_vec,
    const verilora_unit::UnitG1Affine& C_claim,
    const verilora_unit::UnitFr& claim_blinder,
    const G1TensorJacobian& G_col,
    const verilora_unit::UnitG1Affine& U_ipa,
    const verilora_unit::UnitG1Affine& H_blind);

}  // namespace verilora_gpu

#endif
