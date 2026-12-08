#include "bls12-381.cuh"
#include "commitment.cuh"
#include "multilinear-opening.cuh"
#include "proof-transcript.cuh"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " +
                                 cudaGetErrorString(status));
    }
}

using U256 = std::array<uint32_t, 8>;
using U384 = std::array<uint32_t, 12>;

// Canonical BLS12-381 scalar-field modulus r and base-field modulus p (LE limbs).
const U256 kFrMod = {
    0x00000001U, 0xffffffffU, 0xfffe5bfeU, 0x53bda402U,
    0x09a1d805U, 0x3339d808U, 0x299d7d48U, 0x73eda753U};

const U384 kFpMod = {
    0xffffaaabU, 0xb9feffffU, 0xb153ffffU, 0x1eabfffeU,
    0xf6b0f624U, 0x6730d2a0U, 0xf38512bfU, 0x64774b84U,
    0x434bacd7U, 0x4b1ba7b6U, 0x397fe69aU, 0x1a0111eaU};

template <size_t N>
bool u_gte(const std::array<uint32_t, N>& a, const std::array<uint32_t, N>& b) {
    for (int i = static_cast<int>(N) - 1; i >= 0; --i) {
        if (a[i] != b[i]) return a[i] > b[i];
    }
    return true;
}

template <size_t N>
bool u_is_zero(const std::array<uint32_t, N>& a) {
    for (size_t i = 0; i < N; ++i) {
        if (a[i] != 0) return false;
    }
    return true;
}

template <size_t N>
std::array<uint32_t, N> cpu_add_mod(const std::array<uint32_t, N>& a,
                                    const std::array<uint32_t, N>& b,
                                    const std::array<uint32_t, N>& mod) {
    std::array<uint32_t, N> sum{};
    uint64_t carry = 0;
    for (size_t i = 0; i < N; ++i) {
        const uint64_t t = static_cast<uint64_t>(a[i]) + b[i] + carry;
        sum[i] = static_cast<uint32_t>(t);
        carry = t >> 32;
    }
    if (carry || u_gte(sum, mod)) {
        uint64_t borrow = 0;
        for (size_t i = 0; i < N; ++i) {
            const uint64_t sub = static_cast<uint64_t>(mod[i]) + borrow;
            if (sum[i] >= sub) {
                sum[i] = static_cast<uint32_t>(sum[i] - sub);
                borrow = 0;
            } else {
                sum[i] = static_cast<uint32_t>((uint64_t(1) << 32) + sum[i] - sub);
                borrow = 1;
            }
        }
    }
    return sum;
}

template <size_t N>
std::array<uint32_t, N> cpu_sub_mod(const std::array<uint32_t, N>& a,
                                    const std::array<uint32_t, N>& b,
                                    const std::array<uint32_t, N>& mod) {
    if (u_gte(a, b)) {
        std::array<uint32_t, N> diff{};
        uint64_t borrow = 0;
        for (size_t i = 0; i < N; ++i) {
            const uint64_t sub = static_cast<uint64_t>(b[i]) + borrow;
            if (a[i] >= sub) {
                diff[i] = static_cast<uint32_t>(a[i] - sub);
                borrow = 0;
            } else {
                diff[i] = static_cast<uint32_t>((uint64_t(1) << 32) + a[i] - sub);
                borrow = 1;
            }
        }
        return diff;
    }
    std::array<uint32_t, N> neg_b{};
    uint64_t borrow = 0;
    for (size_t i = 0; i < N; ++i) {
        const uint64_t sub = static_cast<uint64_t>(b[i]) + borrow;
        if (mod[i] >= sub) {
            neg_b[i] = static_cast<uint32_t>(mod[i] - sub);
            borrow = 0;
        } else {
            neg_b[i] = static_cast<uint32_t>((uint64_t(1) << 32) + mod[i] - sub);
            borrow = 1;
        }
    }
    return cpu_add_mod(a, neg_b, mod);
}

template <size_t N>
std::array<uint32_t, N> cpu_mul_mod(const std::array<uint32_t, N>& a,
                                    const std::array<uint32_t, N>& b,
                                    const std::array<uint32_t, N>& mod) {
    std::array<uint32_t, N> acc{};
    for (int bit = static_cast<int>(N * 32) - 1; bit >= 0; --bit) {
        acc = cpu_add_mod(acc, acc, mod);
        if ((b[bit / 32] >> (bit % 32)) & 1U) {
            acc = cpu_add_mod(acc, a, mod);
        }
    }
    return acc;
}

template <size_t N>
std::array<uint32_t, N> cpu_r_mod(const std::array<uint32_t, N>& mod) {
    std::array<uint32_t, N> acc{};
    acc[0] = 1U;
    for (size_t bit = 0; bit < N * 32; ++bit) {
        acc = cpu_add_mod(acc, acc, mod);
    }
    return acc;
}

template <size_t N>
std::array<uint32_t, N> cpu_reduce_once(std::array<uint32_t, N> x,
                                        const std::array<uint32_t, N>& mod) {
    while (u_gte(x, mod)) {
        uint64_t borrow = 0;
        for (size_t i = 0; i < N; ++i) {
            const uint64_t sub = static_cast<uint64_t>(mod[i]) + borrow;
            if (x[i] >= sub) {
                x[i] = static_cast<uint32_t>(x[i] - sub);
                borrow = 0;
            } else {
                x[i] = static_cast<uint32_t>((uint64_t(1) << 32) + x[i] - sub);
                borrow = 1;
            }
        }
    }
    return x;
}

U256 fr_to_u256(const Fr_t& x) {
    U256 out{};
    for (size_t i = 0; i < 8; ++i) out[i] = x.val[i];
    return out;
}

Fr_t u256_to_fr(const U256& x) {
    Fr_t out{};
    for (size_t i = 0; i < 8; ++i) out.val[i] = x[i];
    return out;
}

U384 fp_to_u384(const Fp_t& x) {
    U384 out{};
    for (size_t i = 0; i < 12; ++i) out[i] = x.val[i];
    return out;
}

Fp_t u384_to_fp(const U384& x) {
    Fp_t out{};
    for (size_t i = 0; i < 12; ++i) out.val[i] = x[i];
    return out;
}

U256 signed_i64_to_u256(int64_t v) {
    U256 mag{};
    if (v >= 0) {
        mag[0] = static_cast<uint32_t>(v & 0xffffffffULL);
        mag[1] = static_cast<uint32_t>((static_cast<uint64_t>(v) >> 32) & 0xffffffffULL);
        return mag;
    }
    const uint64_t abs_v = static_cast<uint64_t>(-v);
    mag[0] = static_cast<uint32_t>(abs_v & 0xffffffffULL);
    mag[1] = static_cast<uint32_t>((abs_v >> 32) & 0xffffffffULL);
    return cpu_sub_mod(U256{}, mag, kFrMod);
}

bool cpu_g1_projective_equal(const G1Jacobian_t& a, const G1Jacobian_t& b) {
    const U384 az = fp_to_u384(a.z);
    const U384 bz = fp_to_u384(b.z);
    const bool a_inf = u_is_zero(az);
    const bool b_inf = u_is_zero(bz);
    if (a_inf || b_inf) return a_inf && b_inf;
    const U384 ax = fp_to_u384(a.x);
    const U384 ay = fp_to_u384(a.y);
    const U384 bx = fp_to_u384(b.x);
    const U384 by = fp_to_u384(b.y);
    if (u_gte(ax, kFpMod) || u_gte(ay, kFpMod) || u_gte(az, kFpMod) ||
        u_gte(bx, kFpMod) || u_gte(by, kFpMod) || u_gte(bz, kFpMod)) {
        return false;
    }
    const U384 az2 = cpu_mul_mod(az, az, kFpMod);
    const U384 bz2 = cpu_mul_mod(bz, bz, kFpMod);
    const U384 az3 = cpu_mul_mod(az2, az, kFpMod);
    const U384 bz3 = cpu_mul_mod(bz2, bz, kFpMod);
    return cpu_mul_mod(ax, bz2, kFpMod) == cpu_mul_mod(bx, az2, kFpMod) &&
           cpu_mul_mod(ay, bz3, kFpMod) == cpu_mul_mod(by, az3, kFpMod);
}

__global__ void diff_fr_ops_kernel(const Fr_t* a, const Fr_t* b,
                                   Fr_t* out_mul, Fr_t* out_add, Fr_t* out_sub,
                                   uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out_mul[gid] = blstrs__scalar__Scalar_mul(a[gid], b[gid]);
    out_add[gid] = blstrs__scalar__Scalar_add(a[gid], b[gid]);
    out_sub[gid] = blstrs__scalar__Scalar_sub(a[gid], b[gid]);
}

__global__ void diff_fp_ops_kernel(const Fp_t* a, const Fp_t* b,
                                   Fp_t* out_mul, Fp_t* out_add, Fp_t* out_sub,
                                   uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out_mul[gid] = blstrs__fp__Fp_mul(a[gid], b[gid]);
    out_add[gid] = blstrs__fp__Fp_add(a[gid], b[gid]);
    out_sub[gid] = blstrs__fp__Fp_sub(a[gid], b[gid]);
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void run_fr_differential_test() {
    constexpr uint kPairs = 640;
    const U256 r_mod = cpu_r_mod(kFrMod);
    const U256 one = {1U, 0, 0, 0, 0, 0, 0, 0};
    const U256 minus_one = cpu_sub_mod(kFrMod, one, kFrMod);
    const U256 minus_two = cpu_sub_mod(minus_one, one, kFrMod);

    std::vector<U256> edge = {
        U256{}, one, minus_one, minus_two, r_mod,
        cpu_sub_mod(kFrMod, r_mod, kFrMod),
        U256{0xffffffffU, 0, 0, 0, 0, 0, 0, 0},
        U256{0, 0xffffffffU, 0, 0, 0, 0, 0, 0},
        U256{0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0, 0, 0, 0},
        U256{0, 0, 0, 0, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0x73eda752U},
        U256{0x00000000U, 0xffffffffU, 0xfffe5bfeU, 0x53bda402U,
             0x09a1d805U, 0x3339d808U, 0x299d7d48U, 0x73eda753U},
    };
    for (size_t i = 0; i < 8; ++i) {
        U256 single{};
        single[i] = (i == 7) ? 0x40000000U : 0x80000000U;
        edge.push_back(single);
    }

    std::vector<Fr_t> host_a(kPairs), host_b(kPairs);
    uint64_t seed = 0x20261208ULL;
    for (uint i = 0; i < kPairs; ++i) {
        U256 ua{}, ub{};
        if (i < edge.size() * edge.size()) {
            ua = edge[i % edge.size()];
            ub = edge[i / edge.size()];
        } else {
            for (size_t l = 0; l < 8; ++l) {
                ua[l] = static_cast<uint32_t>(splitmix64(seed));
                ub[l] = static_cast<uint32_t>(splitmix64(seed));
            }
            ua[7] &= 0x7fffffffU;
            ub[7] &= 0x7fffffffU;
            ua = cpu_reduce_once(ua, kFrMod);
            ub = cpu_reduce_once(ub, kFrMod);
        }
        host_a[i] = u256_to_fr(ua);
        host_b[i] = u256_to_fr(ub);
    }

    Fr_t *da = nullptr, *db = nullptr, *dmul = nullptr, *dadd = nullptr, *dsub = nullptr;
    const size_t bytes = sizeof(Fr_t) * kPairs;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&da), bytes), "fr diff malloc a");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&db), bytes), "fr diff malloc b");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dmul), bytes), "fr diff malloc mul");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dadd), bytes), "fr diff malloc add");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dsub), bytes), "fr diff malloc sub");
    check_cuda(cudaMemcpy(da, host_a.data(), bytes, cudaMemcpyHostToDevice), "fr diff h2d a");
    check_cuda(cudaMemcpy(db, host_b.data(), bytes, cudaMemcpyHostToDevice), "fr diff h2d b");

    diff_fr_ops_kernel<<<(kPairs + 255) / 256, 256>>>(da, db, dmul, dadd, dsub, kPairs);
    check_cuda(cudaGetLastError(), "fr diff launch");
    check_cuda(cudaDeviceSynchronize(), "fr diff sync");

    std::vector<Fr_t> gmul(kPairs), gadd(kPairs), gsub(kPairs);
    check_cuda(cudaMemcpy(gmul.data(), dmul, bytes, cudaMemcpyDeviceToHost), "fr diff d2h mul");
    check_cuda(cudaMemcpy(gadd.data(), dadd, bytes, cudaMemcpyDeviceToHost), "fr diff d2h add");
    check_cuda(cudaMemcpy(gsub.data(), dsub, bytes, cudaMemcpyDeviceToHost), "fr diff d2h sub");
    cudaFree(da);
    cudaFree(db);
    cudaFree(dmul);
    cudaFree(dadd);
    cudaFree(dsub);

    for (uint i = 0; i < kPairs; ++i) {
        const U256 ua = fr_to_u256(host_a[i]);
        const U256 ub = fr_to_u256(host_b[i]);
        const U256 gm = fr_to_u256(gmul[i]);
        const U256 ga = fr_to_u256(gadd[i]);
        const U256 gs = fr_to_u256(gsub[i]);
        if (u_gte(gm, kFrMod) ||
            cpu_mul_mod(gm, r_mod, kFrMod) != cpu_mul_mod(ua, ub, kFrMod)) {
            throw std::runtime_error("Fr GPU Scalar_mul mismatch at index " + std::to_string(i));
        }
        if (ga != cpu_add_mod(ua, ub, kFrMod)) {
            throw std::runtime_error("Fr GPU Scalar_add mismatch at index " + std::to_string(i));
        }
        if (gs != cpu_sub_mod(ua, ub, kFrMod)) {
            throw std::runtime_error("Fr GPU Scalar_sub mismatch at index " + std::to_string(i));
        }
    }
}

void run_fp_differential_test() {
    constexpr uint kPairs = 512;
    const U384 r_mod = cpu_r_mod(kFpMod);
    const U384 one = {1U, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const U384 minus_one = cpu_sub_mod(kFpMod, one, kFpMod);

    std::vector<U384> edge = {
        U384{}, one, minus_one, r_mod,
        fp_to_u384(G1_generator_x_mont),
        fp_to_u384(G1_generator_y_mont),
        fp_to_u384(G1_ONE),
        U384{0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0, 0, 0, 0, 0, 0, 0, 0},
        U384{0, 0, 0, 0, 0, 0, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0x1a0111e9U},
    };

    std::vector<Fp_t> host_a(kPairs), host_b(kPairs);
    uint64_t seed = 0x51a0f9e3ULL;
    for (uint i = 0; i < kPairs; ++i) {
        U384 ua{}, ub{};
        if (i < edge.size() * edge.size()) {
            ua = edge[i % edge.size()];
            ub = edge[(i / edge.size()) % edge.size()];
        } else {
            for (size_t l = 0; l < 12; ++l) {
                ua[l] = static_cast<uint32_t>(splitmix64(seed));
                ub[l] = static_cast<uint32_t>(splitmix64(seed));
            }
            ua[11] &= 0x1fffffffU;
            ub[11] &= 0x1fffffffU;
            ua = cpu_reduce_once(ua, kFpMod);
            ub = cpu_reduce_once(ub, kFpMod);
        }
        host_a[i] = u384_to_fp(ua);
        host_b[i] = u384_to_fp(ub);
    }

    Fp_t *da = nullptr, *db = nullptr, *dmul = nullptr, *dadd = nullptr, *dsub = nullptr;
    const size_t bytes = sizeof(Fp_t) * kPairs;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&da), bytes), "fp diff malloc a");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&db), bytes), "fp diff malloc b");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dmul), bytes), "fp diff malloc mul");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dadd), bytes), "fp diff malloc add");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&dsub), bytes), "fp diff malloc sub");
    check_cuda(cudaMemcpy(da, host_a.data(), bytes, cudaMemcpyHostToDevice), "fp diff h2d a");
    check_cuda(cudaMemcpy(db, host_b.data(), bytes, cudaMemcpyHostToDevice), "fp diff h2d b");

    diff_fp_ops_kernel<<<(kPairs + 255) / 256, 256>>>(da, db, dmul, dadd, dsub, kPairs);
    check_cuda(cudaGetLastError(), "fp diff launch");
    check_cuda(cudaDeviceSynchronize(), "fp diff sync");

    std::vector<Fp_t> gmul(kPairs), gadd(kPairs), gsub(kPairs);
    check_cuda(cudaMemcpy(gmul.data(), dmul, bytes, cudaMemcpyDeviceToHost), "fp diff d2h mul");
    check_cuda(cudaMemcpy(gadd.data(), dadd, bytes, cudaMemcpyDeviceToHost), "fp diff d2h add");
    check_cuda(cudaMemcpy(gsub.data(), dsub, bytes, cudaMemcpyDeviceToHost), "fp diff d2h sub");
    cudaFree(da);
    cudaFree(db);
    cudaFree(dmul);
    cudaFree(dadd);
    cudaFree(dsub);

    for (uint i = 0; i < kPairs; ++i) {
        const U384 ua = fp_to_u384(host_a[i]);
        const U384 ub = fp_to_u384(host_b[i]);
        const U384 gm = fp_to_u384(gmul[i]);
        const U384 ga = fp_to_u384(gadd[i]);
        const U384 gs = fp_to_u384(gsub[i]);
        if (u_gte(gm, kFpMod) ||
            cpu_mul_mod(gm, r_mod, kFpMod) != cpu_mul_mod(ua, ub, kFpMod)) {
            throw std::runtime_error("Fp GPU Fp_mul mismatch at index " + std::to_string(i));
        }
        if (ga != cpu_add_mod(ua, ub, kFpMod)) {
            throw std::runtime_error("Fp GPU Fp_add mismatch at index " + std::to_string(i));
        }
        if (gs != cpu_sub_mod(ua, ub, kFpMod)) {
            throw std::runtime_error("Fp GPU Fp_sub mismatch at index " + std::to_string(i));
        }
    }
}

U256 cpu_mle_eval(std::vector<U256> cur, const std::vector<Fr_t>& point) {
    for (const Fr_t& coord : point) {
        const U256 u = fr_to_u256(coord);
        const size_t next_size = (cur.size() + 1) / 2;
        std::vector<U256> next(next_size);
        for (size_t i = 0; i < next_size; ++i) {
            const U256 a = cur[2 * i];
            const U256 b = (2 * i + 1 < cur.size()) ? cur[2 * i + 1] : U256{};
            const U256 diff = cpu_sub_mod(b, a, kFrMod);
            next[i] = cpu_add_mod(a, cpu_mul_mod(diff, u, kFrMod), kFrMod);
        }
        cur = std::move(next);
    }
    if (cur.size() != 1) throw std::runtime_error("CPU MLE did not reduce to scalar");
    return cur[0];
}

void run_g1_me_and_rowwise_test() {
    // 1. Singleton G1TensorJacobian::operator()(empty)
    G1TensorJacobian single(1, G1Jacobian_generator);
    const G1Jacobian_t s_eval = single(std::vector<Fr_t>{});
    if (!cpu_g1_projective_equal(s_eval, G1Jacobian_generator)) {
        throw std::runtime_error("G1TensorJacobian singleton MLE mismatch");
    }

    // 2. 4-point standard-Fr G1TensorJacobian::operator()(u)
    const std::array<uint32_t, 4> coeffs = {3U, 7U, 11U, 19U};
    std::vector<Fr_t> coeff_fr(4);
    for (size_t i = 0; i < 4; ++i) {
        coeff_fr[i] = Fr_t{coeffs[i], 0, 0, 0, 0, 0, 0, 0};
    }
    G1TensorJacobian base4(4, G1Jacobian_generator);
    base4 *= FrTensor(4, coeff_fr.data());

    const Fr_t zero{0, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t one{1, 0, 0, 0, 0, 0, 0, 0};
    const std::array<std::vector<Fr_t>, 4> basis = {{
        {zero, zero},
        {one, zero},
        {zero, one},
        {one, one},
    }};
    for (size_t i = 0; i < 4; ++i) {
        if (!cpu_g1_projective_equal(base4(basis[i]), base4(static_cast<uint>(i)))) {
            throw std::runtime_error("G1TensorJacobian basis MLE mismatch at " + std::to_string(i));
        }
    }

    const std::vector<Fr_t> u = random_vec(2);
    const U256 u0 = fr_to_u256(u[0]);
    const U256 u1 = fr_to_u256(u[1]);
    const U256 one_u = {1U, 0, 0, 0, 0, 0, 0, 0};
    const U256 om0 = cpu_sub_mod(one_u, u0, kFrMod);
    const U256 om1 = cpu_sub_mod(one_u, u1, kFrMod);
    const std::array<U256, 4> w = {
        cpu_mul_mod(om0, om1, kFrMod),
        cpu_mul_mod(u0, om1, kFrMod),
        cpu_mul_mod(om0, u1, kFrMod),
        cpu_mul_mod(u0, u1, kFrMod),
    };
    U256 expected_scalar{};
    for (size_t i = 0; i < 4; ++i) {
        U256 ci{};
        ci[0] = coeffs[i];
        expected_scalar = cpu_add_mod(expected_scalar, cpu_mul_mod(w[i], ci, kFrMod), kFrMod);
    }
    const Fr_t exp_fr = u256_to_fr(expected_scalar);
    const G1Jacobian_t expected_pt = (single * FrTensor(1, &exp_fr))(0);
    const G1Jacobian_t actual_pt = base4(u);
    if (!cpu_g1_projective_equal(actual_pt, expected_pt)) {
        throw std::runtime_error("G1TensorJacobian non-Boolean MLE mismatch");
    }

    // 3. Multi-row non-power-of-two rowwise_sum(4, 17)
    constexpr uint kRows = 4;
    constexpr uint kCols = 17;
    std::vector<Fr_t> scalars(kRows * kCols);
    std::vector<Fr_t> row_sums(kRows);
    for (uint r = 0; r < kRows; ++r) {
        U256 acc{};
        for (uint c = 0; c < kCols; ++c) {
            const int64_t v = static_cast<int64_t>((r * 31 + c * 7) % 13) - 6;
            const U256 vu = signed_i64_to_u256(v);
            scalars[r * kCols + c] = u256_to_fr(vu);
            acc = cpu_add_mod(acc, vu, kFrMod);
        }
        row_sums[r] = u256_to_fr(acc);
    }
    G1TensorJacobian grid = single * FrTensor(kRows * kCols, scalars.data());
    G1TensorJacobian summed = grid.rowwise_sum(kRows, kCols);
    G1TensorJacobian expected_rows = single * FrTensor(kRows, row_sums.data());
    for (uint r = 0; r < kRows; ++r) {
        if (!cpu_g1_projective_equal(summed(r), expected_rows(r))) {
            throw std::runtime_error("G1TensorJacobian rowwise_sum mismatch at row " + std::to_string(r));
        }
    }
}

}  // namespace

int main() {
    try {
        run_fr_differential_test();
        run_fp_differential_test();

        constexpr uint kRows = 1;
        constexpr uint kCols = 32768;
        constexpr uint kSize = kRows * kCols;

        ProofTranscript transcript;
        transcript.absorb("program", "verilora-test-g1-commit-v2");
        proof_transcript_activate(transcript);

        run_g1_me_and_rowwise_test();

        Commitment generators = Commitment::random(kCols);
        check_cuda(cudaGetLastError(), "Commitment::random CUDA failure");

        // Exercise positive, zero, and negative field scalars (negative values
        // have high bits set and trigger full 256-bit G1 double-and-add chains).
        std::vector<Fr_t> pos(kSize), neg(kSize);
        std::vector<U256> cpu_values(kSize);
        for (uint i = 0; i < kSize; ++i) {
            pos[i] = Fr_t{static_cast<uint>(i % 7), 0, 0, 0, 0, 0, 0, 0};
            neg[i] = Fr_t{3, 0, 0, 0, 0, 0, 0, 0};
            cpu_values[i] = signed_i64_to_u256(static_cast<int64_t>(i % 7) - 3);
        }
        const FrTensor tensor = FrTensor(kSize, pos.data()) -
                                FrTensor(kSize, neg.data());

        G1TensorJacobian commitment = generators.commit_rows(tensor, kRows, kCols);
        check_cuda(cudaGetLastError(), "Commitment::commit_rows CUDA failure");

        const auto point = random_vec(ceilLog2(kSize));
        std::vector<G1Jacobian_t> proof;
        const Fr_t claim = prove_multilinear_opening(
            generators, tensor, commitment, point, proof);
        const U256 expected_claim = cpu_mle_eval(cpu_values, point);
        if (fr_to_u256(claim) != expected_claim) {
            throw std::runtime_error(
                "G1 commitment opening claim disagrees with independent CPU MLE oracle");
        }

        const bool ok = verify_multilinear_opening(
            generators, commitment, point, claim, proof);
        check_cuda(cudaGetLastError(), "multilinear opening CUDA failure");
        if (!ok) {
            throw std::runtime_error("G1 commitment opening verification failed");
        }

        const U256 one_u = {1U, 0, 0, 0, 0, 0, 0, 0};
        const Fr_t tampered_claim = u256_to_fr(
            cpu_add_mod(fr_to_u256(claim), one_u, kFrMod));
        if (verify_multilinear_opening(
                generators, commitment, point, tampered_claim, proof)) {
            throw std::runtime_error("Tampered claim unexpectedly verified");
        }

        // Bind outputs into transcript before reporting determinism digest.
        proof_transcript_absorb_g1("test.commitment.row0", commitment(0));
        proof_transcript_absorb_fr("test.opening.claim", claim);
        for (const G1Jacobian_t& elem : proof) {
            proof_transcript_absorb_g1("test.opening.proof", elem);
        }

        std::cout << "G1_COMMIT_ACCEPT fr_diff=640 fp_diff=512 transcript_digest="
                  << transcript.digest_hex() << '\n';
        proof_transcript_deactivate();
        return 0;
    } catch (const std::exception& error) {
        proof_transcript_deactivate();
        std::cerr << "G1_COMMIT_REJECT " << error.what() << '\n';
        return 1;
    }
}
