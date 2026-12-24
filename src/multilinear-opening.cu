#include "multilinear-opening.cuh"
#include "legacy-opening-cpu.hpp"
#include "proof-file-validation.cuh"
#include "unit-bls12-381.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<verilora_unit::UnitMontJacobian> pack_mont_jacobian(
    const std::vector<G1Jacobian_t>& points) {
    std::vector<verilora_unit::UnitMontJacobian> packed(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (std::size_t limb = 0; limb < 12; ++limb) {
            packed[i].x[limb] = points[i].x.val[limb];
            packed[i].y[limb] = points[i].y.val[limb];
            packed[i].z[limb] = points[i].z.val[limb];
        }
    }
    return packed;
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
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

// Legacy in-process opening verifier: copies public commitment and generator
// buffers to host memory and performs all validation and group folding on pure
// CPU via verify_legacy_multilinear_opening_cpu() (zero GPU kernel launches).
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
    const uint rounds = static_cast<uint>(point.size() - row_log);
    if (proof.size() != 4 * rounds + 1)
        throw std::runtime_error(
            "verify_multilinear_opening: invalid proof length");

    try {
        using namespace verilora_unit;

        proof_file_validation::require_canonical(opening);
        UnitFr opening_cpu{};
        for (std::size_t i = 0; i < 8; ++i) opening_cpu.limbs[i] = opening.val[i];

        std::vector<UnitFr> point_cpu;
        point_cpu.reserve(point.size());
        for (const Fr_t& coord : point) {
            proof_file_validation::require_canonical(coord);
            UnitFr c{};
            for (std::size_t i = 0; i < 8; ++i) c.limbs[i] = coord.val[i];
            point_cpu.push_back(c);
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
        const std::vector<UnitG1Affine> com_cpu =
            g1_batch_from_mont_jacobian_checked(pack_mont_jacobian(host_com));

        const std::vector<UnitG1Affine> proof_cpu =
            g1_batch_from_mont_jacobian_checked(pack_mont_jacobian(proof));

        std::vector<G1Jacobian_t> host_gen(generator.size);
        if (generator.size > 0) {
            check_cuda(
                cudaMemcpy(host_gen.data(), generator.gpu_data,
                           static_cast<std::size_t>(generator.size) *
                               sizeof(G1Jacobian_t),
                           cudaMemcpyDeviceToHost),
                "verify_multilinear_opening generator copy");
        }
        const std::vector<UnitG1Affine> gen_cpu =
            g1_batch_from_mont_jacobian_checked(pack_mont_jacobian(host_gen));

        return verilora_legacy_cpu::verify_legacy_multilinear_opening_cpu(
            gen_cpu, com_cpu, point_cpu, opening_cpu, proof_cpu);
    } catch (const std::exception&) {
        return false;
    }
}
