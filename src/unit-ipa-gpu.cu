#include "unit-ipa-gpu.cuh"

#include "safe-generators.cuh"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace verilora_gpu {
namespace {

using verilora_unit::UnitFr;
using verilora_unit::UnitG1Affine;
using verilora_unit::UnitIpaProof;
using verilora_unit::UnitProofError;
using verilora_unit::UnitTranscript;

void check_ipa_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string("unit_ipa_gpu: ") + context + ": " +
            cudaGetErrorString(status));
    }
}

uint ipa_grid(uint n) {
    return static_cast<uint>((static_cast<std::uint64_t>(n) + 255ULL) / 256ULL);
}

__device__ inline Fr_t dev_fr_mul_std(Fr_t a, Fr_t b) {
    return blstrs__scalar__Scalar_mul(blstrs__scalar__Scalar_mont(a), b);
}

__global__ void unit_ipa_fold_rows_kernel(const Fr_t* mat,
                                          const Fr_t* w_row,
                                          Fr_t* a_out,
                                          uint rows,
                                          uint cols) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    Fr_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint r = 0; r < rows; ++r) {
        const Fr_t prod = dev_fr_mul_std(w_row[r], mat[static_cast<std::size_t>(r) * cols + c]);
        acc = blstrs__scalar__Scalar_add(acc, prod);
    }
    a_out[c] = acc;
}

__global__ void unit_ipa_cross_scalars_kernel(const Fr_t* a,
                                              const Fr_t* b,
                                              Fr_t* out_cl,
                                              Fr_t* out_cr,
                                              uint nh) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh) return;
    out_cl[i] = dev_fr_mul_std(a[i], b[nh + i]);
    out_cr[i] = dev_fr_mul_std(a[nh + i], b[i]);
}

__global__ void unit_ipa_cross_g1_kernel(const G1Jacobian_t* g,
                                         const Fr_t* a,
                                         G1Jacobian_t* out_l,
                                         G1Jacobian_t* out_r,
                                         uint nh) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh) return;
    out_l[i] = G1Jacobian_mul(g[nh + i], a[i]);
    out_r[i] = G1Jacobian_mul(g[i], a[nh + i]);
}

__global__ void unit_ipa_fold_scalars_kernel(const Fr_t* a_in,
                                             const Fr_t* b_in,
                                             Fr_t* a_out,
                                             Fr_t* b_out,
                                             Fr_t xk_mont,
                                             Fr_t xinv_mont,
                                             uint nh) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh) return;
    const Fr_t aL = a_in[i];
    const Fr_t aR = a_in[nh + i];
    const Fr_t bL = b_in[i];
    const Fr_t bR = b_in[nh + i];
    a_out[i] = blstrs__scalar__Scalar_add(
        blstrs__scalar__Scalar_mul(xk_mont, aL),
        blstrs__scalar__Scalar_mul(xinv_mont, aR));
    b_out[i] = blstrs__scalar__Scalar_add(
        blstrs__scalar__Scalar_mul(xinv_mont, bL),
        blstrs__scalar__Scalar_mul(xk_mont, bR));
}

__global__ void unit_ipa_fold_g1_kernel(const G1Jacobian_t* g_in,
                                        G1Jacobian_t* g_out,
                                        Fr_t xk,
                                        Fr_t xinv,
                                        uint nh) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh) return;
    const G1Jacobian_t left = G1Jacobian_mul(g_in[i], xinv);
    const G1Jacobian_t right = G1Jacobian_mul(g_in[nh + i], xk);
    g_out[i] = blstrs__g1__G1Affine_add(left, right);
}

__global__ void unit_ipa_to_mont_pair_kernel(Fr_t xk, Fr_t xinv, Fr_t* out_pair) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_pair[0] = blstrs__scalar__Scalar_mont(xk);
        out_pair[1] = blstrs__scalar__Scalar_mont(xinv);
    }
}

std::pair<Fr_t, Fr_t> scalar_pair_to_mont_gpu(const Fr_t& xk, const Fr_t& xinv) {
    FrTensor dev_pair(2);
    unit_ipa_to_mont_pair_kernel<<<1, 1>>>(xk, xinv, dev_pair.gpu_data);
    check_ipa_cuda(cudaGetLastError(), "to_mont_pair launch");
    check_ipa_cuda(cudaDeviceSynchronize(), "to_mont_pair sync");
    return {dev_pair(0), dev_pair(1)};
}

}  // namespace

std::vector<UnitG1Affine> unit_commit_rows_gpu(const G1TensorJacobian& G_col,
                                               const FrTensor& tensor,
                                               uint rows,
                                               uint cols) {
    if (rows == 0 || rows > verilora_unit::kUnitMaxPhysRows ||
        cols < 2 || cols > verilora_unit::kUnitMaxPhysCols ||
        (rows & (rows - 1)) != 0 || (cols & (cols - 1)) != 0 ||
        static_cast<std::uint64_t>(rows) >
            verilora_unit::kUnitMaxPhysElems / static_cast<std::uint64_t>(cols)) {
        throw UnitProofError("ERR_BOUNDS", "unit_commit_rows_gpu invalid physical dimensions");
    }
    const std::uint64_t total =
        static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(cols);
    if (cols > G_col.size || total != static_cast<std::uint64_t>(tensor.size)) {
        throw UnitProofError("ERR_BOUNDS", "unit_commit_rows_gpu shape mismatch");
    }
    G1TensorJacobian g_prefix(cols);
    check_ipa_cuda(
        cudaMemcpy(g_prefix.gpu_data, G_col.gpu_data,
                   static_cast<std::size_t>(cols) * sizeof(G1Jacobian_t),
                   cudaMemcpyDeviceToDevice),
        "commit_rows prefix copy");
    G1TensorJacobian scaled = g_prefix * tensor;
    G1TensorJacobian row_jac = scaled.rowwise_sum(rows, cols);
    std::vector<G1Jacobian_t> host_jac(rows);
    check_ipa_cuda(
        cudaMemcpy(host_jac.data(), row_jac.gpu_data,
                   static_cast<std::size_t>(rows) * sizeof(G1Jacobian_t),
                   cudaMemcpyDeviceToHost),
        "commit_rows readback");
    std::vector<UnitG1Affine> out(rows);
    for (uint r = 0; r < rows; ++r) {
        out[r] = g1_jacobian_to_unit_affine_checked(host_jac[r]);
    }
    return out;
}

UnitIpaProof unit_ipa_prove_gpu(UnitTranscript& fs,
                                const std::string& prefix,
                                const std::uint8_t* target_bytes,
                                std::size_t target_len,
                                const FrTensor& tensor,
                                uint rows,
                                uint cols,
                                const std::vector<UnitFr>& p_col,
                                const std::vector<UnitFr>& p_row,
                                const G1TensorJacobian& G_col,
                                const UnitG1Affine& U_ipa) {
    const std::size_t d = p_col.size();
    const std::size_t r_bits = p_row.size();
    if (d == 0 || d > verilora_unit::kUnitMaxIpaRounds ||
        r_bits > verilora_unit::kUnitMaxRowBits ||
        d + r_bits > verilora_unit::kUnitMaxTotalBits) {
        throw UnitProofError("ERR_BOUNDS",
                             "unit_ipa_prove_gpu dimension exceeds VLUNIT v1.0 bounds");
    }
    const std::uint64_t expected_cols = static_cast<std::uint64_t>(1) << d;
    const std::uint64_t expected_rows = static_cast<std::uint64_t>(1) << r_bits;
    const std::uint64_t total = expected_rows * expected_cols;
    if (static_cast<std::uint64_t>(cols) != expected_cols ||
        static_cast<std::uint64_t>(rows) != expected_rows ||
        total != static_cast<std::uint64_t>(tensor.size) ||
        G_col.size < cols) {
        throw UnitProofError("ERR_BOUNDS", "unit_ipa_prove_gpu shape mismatch");
    }
    verilora_unit::g1_validate_or_throw(U_ipa);
    if (U_ipa.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "U_ipa cannot be infinity");
    }

    // Step 1: Fold rows on GPU to build a^(0) of length cols.
    std::unique_ptr<FrTensor> a_cur(new FrTensor(cols));
    if (rows == 1) {
        check_ipa_cuda(
            cudaMemcpy(a_cur->gpu_data, tensor.gpu_data,
                       static_cast<std::size_t>(cols) * sizeof(Fr_t),
                       cudaMemcpyDeviceToDevice),
            "a0 single-row copy");
    } else {
        const std::vector<UnitFr> w_row_unit = verilora_unit::unit_mle_weights(p_row);
        std::vector<Fr_t> w_row_fr(rows);
        for (uint r = 0; r < rows; ++r) w_row_fr[r] = unit_fr_to_fr(w_row_unit[r]);
        FrTensor w_row_dev(rows, w_row_fr.data());
        unit_ipa_fold_rows_kernel<<<ipa_grid(cols), 256>>>(
            tensor.gpu_data, w_row_dev.gpu_data, a_cur->gpu_data, rows, cols);
        check_ipa_cuda(cudaGetLastError(), "fold_rows launch");
        check_ipa_cuda(cudaDeviceSynchronize(), "fold_rows sync");
    }

    // Step 2: Upload column weights b^(0) = eq(p_col, j) and compute claim = <a^(0), b^(0)>.
    const std::vector<UnitFr> b0_unit = verilora_unit::unit_mle_weights(p_col);
    std::vector<Fr_t> b0_fr(cols);
    for (uint j = 0; j < cols; ++j) b0_fr[j] = unit_fr_to_fr(b0_unit[j]);
    std::unique_ptr<FrTensor> b_cur(new FrTensor(cols, b0_fr.data()));

    const UnitFr claim = fr_to_unit_fr_checked(((*a_cur) * (*b_cur)).sum());

    // Step 3: Exact VLUNIT v1.0 Section 7.3 transcript absorption & w challenge.
    fs.absorb(prefix + ".target", target_bytes, target_len);
    fs.absorb_fr_vec(prefix + ".u_col", p_col);
    fs.absorb_fr_vec(prefix + ".u_row", p_row);
    fs.absorb_fr(prefix + ".claim", claim);
    const UnitFr w = fs.challenge_one(prefix + ".ipa.w");
    if (verilora_unit::fr_is_zero(w)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "IPA challenge w is zero");
    }
    const UnitG1Affine u_prime = verilora_unit::g1_mul(U_ipa, w);

    // Step 4: Copy prefix generators G_col[0..cols-1] into mutable GPU buffer.
    std::unique_ptr<G1TensorJacobian> g_cur(new G1TensorJacobian(cols));
    check_ipa_cuda(
        cudaMemcpy(g_cur->gpu_data, G_col.gpu_data,
                   static_cast<std::size_t>(cols) * sizeof(G1Jacobian_t),
                   cudaMemcpyDeviceToDevice),
        "g_cur prefix copy");

    UnitIpaProof proof{};
    proof.claim = claim;
    proof.L.resize(d);
    proof.R.resize(d);

    uint cur_len = cols;
    for (std::size_t k = 0; k < d; ++k) {
        const uint nh = cur_len >> 1;
        FrTensor cl_vec(nh), cr_vec(nh);
        unit_ipa_cross_scalars_kernel<<<ipa_grid(nh), 256>>>(
            a_cur->gpu_data, b_cur->gpu_data, cl_vec.gpu_data, cr_vec.gpu_data, nh);
        check_ipa_cuda(cudaGetLastError(), "cross_scalars launch");
        check_ipa_cuda(cudaDeviceSynchronize(), "cross_scalars sync");
        const UnitFr cL = fr_to_unit_fr_checked(cl_vec.sum());
        const UnitFr cR = fr_to_unit_fr_checked(cr_vec.sum());

        G1TensorJacobian gl_vec(nh), gr_vec(nh);
        unit_ipa_cross_g1_kernel<<<ipa_grid(nh), 256>>>(
            g_cur->gpu_data, a_cur->gpu_data, gl_vec.gpu_data, gr_vec.gpu_data, nh);
        check_ipa_cuda(cudaGetLastError(), "cross_g1 launch");
        check_ipa_cuda(cudaDeviceSynchronize(), "cross_g1 sync");
        const UnitG1Affine gL_sum = g1_jacobian_to_unit_affine_checked(gl_vec.sum());
        const UnitG1Affine gR_sum = g1_jacobian_to_unit_affine_checked(gr_vec.sum());

        proof.L[k] = verilora_unit::g1_add(gL_sum, verilora_unit::g1_mul(u_prime, cL));
        proof.R[k] = verilora_unit::g1_add(gR_sum, verilora_unit::g1_mul(u_prime, cR));

        fs.absorb_g1_pair_aff96(prefix + ".ipa.LR." + std::to_string(k),
                                proof.L[k], proof.R[k]);
        const UnitFr xk = fs.challenge_one(prefix + ".ipa.x." + std::to_string(k));
        if (verilora_unit::fr_is_zero(xk)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                                 "IPA challenge x[" + std::to_string(k) + "] is zero");
        }
        const UnitFr xinv = verilora_unit::fr_inv(xk);

        const Fr_t xk_fr = unit_fr_to_fr(xk);
        const Fr_t xinv_fr = unit_fr_to_fr(xinv);
        const auto mont_pair = scalar_pair_to_mont_gpu(xk_fr, xinv_fr);

        std::unique_ptr<FrTensor> a_next(new FrTensor(nh));
        std::unique_ptr<FrTensor> b_next(new FrTensor(nh));
        unit_ipa_fold_scalars_kernel<<<ipa_grid(nh), 256>>>(
            a_cur->gpu_data, b_cur->gpu_data, a_next->gpu_data, b_next->gpu_data,
            mont_pair.first, mont_pair.second, nh);
        check_ipa_cuda(cudaGetLastError(), "fold_scalars launch");
        check_ipa_cuda(cudaDeviceSynchronize(), "fold_scalars sync");
        a_cur = std::move(a_next);
        b_cur = std::move(b_next);

        if (nh > 1) {
            std::unique_ptr<G1TensorJacobian> g_next(new G1TensorJacobian(nh));
            unit_ipa_fold_g1_kernel<<<ipa_grid(nh), 256>>>(
                g_cur->gpu_data, g_next->gpu_data, xk_fr, xinv_fr, nh);
            check_ipa_cuda(cudaGetLastError(), "fold_g1 launch");
            check_ipa_cuda(cudaDeviceSynchronize(), "fold_g1 sync");
            g_cur = std::move(g_next);
        }
        cur_len = nh;
    }

    proof.a_final = fr_to_unit_fr_checked((*a_cur)(0));
    fs.absorb_fr(prefix + ".ipa.a", proof.a_final);
    return proof;
}

}  // namespace verilora_gpu
