#include "multilinear-opening.cuh"
#include "proof-file-validation.cuh"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
}

DEVICE bool multilinear_fp_equal_dev(const Fp_t& a, const Fp_t& b) {
    for (uint i = 0; i < 12; ++i)
        if (a.val[i] != b.val[i]) return false;
    return true;
}

KERNEL void multilinear_g1_projective_equal_kernel(G1Jacobian_t a,
                                               G1Jacobian_t b,
                                               int* out) {
    const bool a_zero = multilinear_fp_equal_dev(a.z, blstrs__fp__Fp_ZERO);
    const bool b_zero = multilinear_fp_equal_dev(b.z, blstrs__fp__Fp_ZERO);
    if (a_zero || b_zero) {
        *out = (a_zero && b_zero) ? 1 : 0;
        return;
    }
    const Fp_t a_z2 = blstrs__fp__Fp_mul(a.z, a.z);
    const Fp_t b_z2 = blstrs__fp__Fp_mul(b.z, b.z);
    const Fp_t a_z3 = blstrs__fp__Fp_mul(a_z2, a.z);
    const Fp_t b_z3 = blstrs__fp__Fp_mul(b_z2, b.z);
    const Fp_t lhs_x = blstrs__fp__Fp_mul(a.x, b_z2);
    const Fp_t rhs_x = blstrs__fp__Fp_mul(b.x, a_z2);
    const Fp_t lhs_y = blstrs__fp__Fp_mul(a.y, b_z3);
    const Fp_t rhs_y = blstrs__fp__Fp_mul(b.y, a_z3);
    *out = multilinear_fp_equal_dev(lhs_x, rhs_x) &&
                   multilinear_fp_equal_dev(lhs_y, rhs_y)
               ? 1
               : 0;
}

bool multilinear_g1_equal(const G1Jacobian_t& a, const G1Jacobian_t& b) {
    int* device_result = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_result),
                          sizeof(int)),
               "multilinear opening equality cudaMalloc");
    multilinear_g1_projective_equal_kernel<<<1, 1>>>(a, b, device_result);
    check_cuda(cudaGetLastError(), "multilinear opening equality kernel launch");
    check_cuda(cudaDeviceSynchronize(),
               "multilinear opening equality kernel synchronize");
    int result = 0;
    check_cuda(cudaMemcpy(&result, device_result, sizeof(int),
                          cudaMemcpyDeviceToHost),
               "multilinear opening equality cudaMemcpy");
    check_cuda(cudaFree(device_result), "multilinear opening equality cudaFree");
    return result == 1;
}

G1Jacobian_t multilinear_g1_mul(const G1Jacobian_t& point,
                          const Fr_t& scalar) {
    G1TensorJacobian point_tensor(1, point);
    FrTensor scalar_tensor(1, &scalar);
    return (point_tensor * scalar_tensor)(0);
}

G1Jacobian_t multilinear_g1_add(const G1Jacobian_t& a,
                          const G1Jacobian_t& b) {
    G1TensorJacobian lhs(1, a);
    G1TensorJacobian rhs(1, b);
    return (lhs + rhs)(0);
}

KERNEL void multilinear_fold_public_g1_kernel(
    GLOBAL const G1Jacobian_t* input,
    GLOBAL G1Jacobian_t* output,
    Fr_t u,
    uint old_size,
    uint new_size) {
    const uint gid = GET_GLOBAL_ID();
    if (gid >= new_size) return;
    const uint i0 = 2 * gid;
    const uint i1 = i0 + 1;
    const G1Jacobian_t zero = blstrs__g1__G1Affine_ZERO;
    const G1Jacobian_t g0 = i0 < old_size ? input[i0] : zero;
    const G1Jacobian_t g1 = i1 < old_size ? input[i1] : zero;
    const Fr_t one = {1, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t one_minus_u = blstrs__scalar__Scalar_sub(one, u);
    output[gid] = blstrs__g1__G1Affine_add(
        G1Jacobian_mul(g0, one_minus_u), G1Jacobian_mul(g1, u));
}

G1Jacobian_t multilinear_fold_public_g1(const G1TensorJacobian& input,
                                  const std::vector<Fr_t>& point,
                                  const char* label) {
    std::unique_ptr<G1TensorJacobian> current(
        new G1TensorJacobian(input));
    for (const Fr_t& challenge : point) {
        const uint old_size = current->size;
        const uint new_size = (old_size + 1) / 2;
        std::unique_ptr<G1TensorJacobian> next(
            new G1TensorJacobian(new_size));
        multilinear_fold_public_g1_kernel<<<
            (new_size + G1NumThread - 1) / G1NumThread, G1NumThread>>>(
            current->gpu_data, next->gpu_data, challenge, old_size,
            new_size);
        check_cuda(cudaGetLastError(), "multilinear public G1 fold kernel launch");
        check_cuda(cudaDeviceSynchronize(),
                   "multilinear public G1 fold kernel synchronize");
        current = std::move(next);
    }
    if (current->size != 1)
        throw std::runtime_error(std::string(label) +
                                 ": fold did not reduce to one point");
    return (*current)(0);
}

DEVICE Fr_t multilinear_fr_normal_mul_dev(Fr_t a, Fr_t b) {
    return blstrs__scalar__Scalar_mont(
        blstrs__scalar__Scalar_mul(a, b));
}

KERNEL void multilinear_opening_round_kernel(
    GLOBAL const Fr_t* scalars,
    GLOBAL const G1Jacobian_t* generators,
    GLOBAL G1Jacobian_t* c00,
    GLOBAL G1Jacobian_t* c01,
    GLOBAL G1Jacobian_t* c10,
    GLOBAL G1Jacobian_t* c11,
    GLOBAL Fr_t* next_scalars,
    GLOBAL G1Jacobian_t* next_generators,
    Fr_t u,
    uint old_size,
    uint new_size) {
    const uint gid = GET_GLOBAL_ID();
    if (gid >= new_size) return;
    const uint i0 = 2 * gid;
    const uint i1 = i0 + 1;
    const Fr_t zero_fr = {0, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t one = {1, 0, 0, 0, 0, 0, 0, 0};
    const G1Jacobian_t zero_g1 = blstrs__g1__G1Affine_ZERO;
    const Fr_t s0 = i0 < old_size ? scalars[i0] : zero_fr;
    const Fr_t s1 = i1 < old_size ? scalars[i1] : zero_fr;
    const G1Jacobian_t g0 = i0 < old_size ? generators[i0] : zero_g1;
    const G1Jacobian_t g1 = i1 < old_size ? generators[i1] : zero_g1;
    const Fr_t one_minus_u = blstrs__scalar__Scalar_sub(one, u);

    c00[gid] = G1Jacobian_mul(g0, s0);
    c01[gid] = G1Jacobian_mul(g0, s1);
    c10[gid] = G1Jacobian_mul(g1, s0);
    c11[gid] = G1Jacobian_mul(g1, s1);
    next_scalars[gid] = blstrs__scalar__Scalar_add(
        multilinear_fr_normal_mul_dev(one_minus_u, s0),
        multilinear_fr_normal_mul_dev(u, s1));
    next_generators[gid] = blstrs__g1__G1Affine_add(
        G1Jacobian_mul(g0, one_minus_u), G1Jacobian_mul(g1, u));
}

}  // namespace

Fr_t prove_multilinear_opening(
    const Commitment& generator,
    const FrTensor& tensor,
    const G1TensorJacobian& commitment,
    const std::vector<Fr_t>& point,
    std::vector<G1Jacobian_t>& proof) {
    const uint row_log = ceilLog2(commitment.size);
    if (point.size() < row_log)
        throw std::runtime_error(
            "prove_multilinear_opening: point too short");
    const std::vector<Fr_t> u_out(point.end() - row_log, point.end());
    const std::vector<Fr_t> u_in(point.begin(), point.end() - row_log);
    proof.clear();
    FrTensor folded = u_out.empty()
        ? FrTensor(tensor)
        : tensor.partial_me(u_out, tensor.size / commitment.size);
    if (folded.size != generator.size)
        throw std::runtime_error(
            "prove_multilinear_opening: folded shape mismatch");

    std::unique_ptr<FrTensor> scalars(new FrTensor(folded));
    std::unique_ptr<G1TensorJacobian> generators(
        new G1TensorJacobian(generator));
    for (const Fr_t& challenge : u_in) {
        const uint old_size = scalars->size;
        const uint new_size = (old_size + 1) / 2;
        G1TensorJacobian c00(new_size), c01(new_size), c10(new_size),
            c11(new_size);
        std::unique_ptr<FrTensor> next_scalars(new FrTensor(new_size));
        std::unique_ptr<G1TensorJacobian> next_generators(
            new G1TensorJacobian(new_size));
        multilinear_opening_round_kernel<<<
            (new_size + G1NumThread - 1) / G1NumThread, G1NumThread>>>(
            scalars->gpu_data, generators->gpu_data, c00.gpu_data,
            c01.gpu_data, c10.gpu_data, c11.gpu_data,
            next_scalars->gpu_data, next_generators->gpu_data, challenge,
            old_size, new_size);
        check_cuda(cudaGetLastError(), "multilinear opening prover kernel launch");
        check_cuda(cudaDeviceSynchronize(),
                   "multilinear opening prover kernel synchronize");
        proof.push_back(c00.rowwise_sum(1, new_size)(0));
        proof.push_back(c01.rowwise_sum(1, new_size)(0));
        proof.push_back(c10.rowwise_sum(1, new_size)(0));
        proof.push_back(c11.rowwise_sum(1, new_size)(0));
        scalars = std::move(next_scalars);
        generators = std::move(next_generators);
    }
    if (scalars->size != 1 || generators->size != 1)
        throw std::runtime_error(
            "prove_multilinear_opening: incomplete fold");
    proof.push_back((*generators)(0));
    return (*scalars)(0);
}

bool verify_multilinear_opening(
    const Commitment& generator,
    const G1TensorJacobian& commitment,
    const std::vector<Fr_t>& point,
    const Fr_t& opening,
    const std::vector<G1Jacobian_t>& proof) {
    const uint row_log = ceilLog2(commitment.size);
    if (point.size() < row_log)
        throw std::runtime_error(
            "verify_multilinear_opening: point too short");
    const std::vector<Fr_t> u_out(point.end() - row_log, point.end());
    const std::vector<Fr_t> u_in(point.begin(), point.end() - row_log);
    const uint rounds = u_in.size();
    if (proof.size() != 4 * rounds + 1)
        throw std::runtime_error(
            "verify_multilinear_opening: invalid proof length");

    try {
        proof_file_validation::require_canonical(opening);
        for (const Fr_t& coord : point) {
            proof_file_validation::require_canonical(coord);
        }
        std::vector<G1Jacobian_t> host_com(commitment.size);
        if (commitment.size > 0) {
            check_cuda(
                cudaMemcpy(host_com.data(), commitment.gpu_data,
                           static_cast<std::size_t>(commitment.size) *
                               sizeof(G1Jacobian_t),
                           cudaMemcpyDeviceToHost),
                "verify_multilinear_opening commitment copy");
        }
        for (const G1Jacobian_t& row : host_com) {
            proof_file_validation::require_valid_g1(row);
        }
        for (const G1Jacobian_t& elem : proof) {
            proof_file_validation::require_valid_g1(elem);
        }
    } catch (const std::exception&) {
        return false;
    }

    G1Jacobian_t current = commitment.size == 1
        ? commitment(0)
        : multilinear_fold_public_g1(commitment, u_out,
                               "multilinear row commitment");
    const Fr_t one = {1, 0, 0, 0, 0, 0, 0, 0};
    for (uint round = 0; round < rounds; ++round) {
        const G1Jacobian_t& c00 = proof[4 * round];
        const G1Jacobian_t& c01 = proof[4 * round + 1];
        const G1Jacobian_t& c10 = proof[4 * round + 2];
        const G1Jacobian_t& c11 = proof[4 * round + 3];
        if (!multilinear_g1_equal(current, multilinear_g1_add(c00, c11))) return false;
        const Fr_t u = u_in[round];
        const Fr_t one_minus_u = one - u;
        const Fr_t cross = u * one_minus_u;
        G1Jacobian_t next = multilinear_g1_mul(c00, one_minus_u * one_minus_u);
        next = multilinear_g1_add(next, multilinear_g1_mul(c01, cross));
        next = multilinear_g1_add(next, multilinear_g1_mul(c10, cross));
        next = multilinear_g1_add(next, multilinear_g1_mul(c11, u * u));
        current = next;
    }

    const G1Jacobian_t final_generator = multilinear_fold_public_g1(
        generator, u_in, "multilinear public generator");
    try {
        proof_file_validation::require_valid_g1(final_generator);
    } catch (const std::exception&) {
        return false;
    }
    if (!multilinear_g1_equal(final_generator, proof.back())) return false;
    return multilinear_g1_equal(current,
                          multilinear_g1_mul(final_generator, opening));
}
