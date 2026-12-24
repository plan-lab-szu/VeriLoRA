#include "unit-relation-prover.cuh"

#include "safe-generators.cuh"
#include "unit-ipa-gpu.cuh"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace verilora_gpu {
namespace {

using namespace verilora_unit;

constexpr uint kRedBlock = 128U;
constexpr uint kMaxRedBlocks = 512U;

void check_rp_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("unit_relation_prover: ") + context +
                                 ": " + cudaGetErrorString(status));
    }
}

uint rp_grid(std::uint64_t n, uint block = 256U) {
    return static_cast<uint>((n + block - 1ULL) / block);
}

struct RpDevMemGuard {
    void* ptr = nullptr;
    ~RpDevMemGuard() noexcept {
        if (ptr) cudaFree(ptr);
    }
};

UnitFr fr_to_unit_fr(const Fr_t& x) noexcept {
    UnitFr out{};
    for (int i = 0; i < 8; ++i) out.limbs[i] = x.val[i];
    return out;
}

// Safe device Fr arithmetic (plain C++ limb negation avoids inline PTX earlyclobber).
__device__ inline Fr_t rp_fr_zero() { return Fr_t{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ inline Fr_t rp_fr_one() { return Fr_t{1, 0, 0, 0, 0, 0, 0, 0}; }

__device__ inline bool rp_fr_is_zero(const Fr_t& x) {
    return (x.val[0] | x.val[1] | x.val[2] | x.val[3] |
            x.val[4] | x.val[5] | x.val[6] | x.val[7]) == 0U;
}

__device__ inline Fr_t rp_fr_neg(const Fr_t& x) {
    if (rp_fr_is_zero(x)) return rp_fr_zero();
    const uint kR[8] = {
        0x00000001U, 0xffffffffU, 0xfffe5bfeU, 0x53bda402U,
        0x09a1d805U, 0x3339d808U, 0x299d7d48U, 0x73eda753U
    };
    Fr_t out{};
    std::int64_t borrow = 0;
    for (int i = 0; i < 8; ++i) {
        const std::int64_t diff =
            static_cast<std::int64_t>(kR[i]) -
            static_cast<std::int64_t>(x.val[i]) - borrow;
        if (diff < 0) {
            out.val[i] = static_cast<uint>(diff + (1LL << 32));
            borrow = 1;
        } else {
            out.val[i] = static_cast<uint>(diff);
            borrow = 0;
        }
    }
    return out;
}

__device__ inline Fr_t rp_fr_add(const Fr_t& a, const Fr_t& b) {
    return blstrs__scalar__Scalar_add(a, b);
}

__device__ inline Fr_t rp_fr_sub(const Fr_t& a, const Fr_t& b) {
    return blstrs__scalar__Scalar_add(a, rp_fr_neg(b));
}

__device__ inline Fr_t rp_fr_mul(const Fr_t& a, const Fr_t& b) {
    return blstrs__scalar__Scalar_mul(blstrs__scalar__Scalar_mont(a), b);
}

__device__ inline Fr_t rp_fr_inv(const Fr_t& a) {
    return blstrs__scalar__Scalar_unmont(
        blstrs__scalar__Scalar_inverse(blstrs__scalar__Scalar_mont(a)));
}

__device__ inline Fr_t rp_i64_to_fr(std::int64_t v) {
    if (v >= 0) {
        const std::uint64_t u = static_cast<std::uint64_t>(v);
        return Fr_t{static_cast<uint>(u & 0xFFFFFFFFULL),
                    static_cast<uint>(u >> 32), 0, 0, 0, 0, 0, 0};
    }
    const std::uint64_t mag = static_cast<std::uint64_t>(-(v + 1)) + 1ULL;
    const Fr_t pos{static_cast<uint>(mag & 0xFFFFFFFFULL),
                   static_cast<uint>(mag >> 32), 0, 0, 0, 0, 0, 0};
    return rp_fr_neg(pos);
}

// ---- GPU Eq-Table & Folding Kernels ----

__global__ void eq_expand_level_kernel(const Fr_t* prev,
                                       Fr_t* cur,
                                       uint prev_size,
                                       Fr_t one_minus_u,
                                       Fr_t u_val) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= prev_size) return;
    const Fr_t w = prev[gid];
    cur[gid] = rp_fr_mul(w, one_minus_u);
    cur[gid + prev_size] = rp_fr_mul(w, u_val);
}

// Build contiguous eq_levels of length (1 << d) - 1:
// level `lev` in [0, d-1] sits at offset `(1 << lev) - 1` with size `1 << lev`
// and stores eq(u[0..lev-1], j).
FrTensor build_eq_levels_gpu(const std::vector<UnitFr>& u) {
    const std::size_t d = u.size();
    if (d == 0U || d > kUnitMaxTotalBits) {
        throw UnitProofError("ERR_BOUNDS", "invalid eq_levels dimension");
    }
    const uint total = (1U << d) - 1U;
    FrTensor levels(total);

    const std::size_t cpu_max_lev = std::min<std::size_t>(d - 1U, 10U);
    const std::size_t cpu_total = (static_cast<std::size_t>(1U) << (cpu_max_lev + 1U)) - 1U;
    std::vector<Fr_t> host_buf(cpu_total);
    std::vector<UnitFr> cur(1U, fr_one());
    host_buf[0] = unit_fr_to_fr(cur[0]);
    const UnitFr one = fr_one();
    for (std::size_t lev = 1U; lev <= cpu_max_lev; ++lev) {
        const UnitFr ub = u[lev - 1U];
        const UnitFr omu = fr_sub(one, ub);
        const std::size_t prev_sz = cur.size();
        std::vector<UnitFr> next(prev_sz * 2U);
        const std::size_t off = (static_cast<std::size_t>(1U) << lev) - 1U;
        for (std::size_t j = 0; j < prev_sz; ++j) {
            next[j] = fr_mul(cur[j], omu);
            next[j + prev_sz] = fr_mul(cur[j], ub);
            host_buf[off + j] = unit_fr_to_fr(next[j]);
            host_buf[off + j + prev_sz] = unit_fr_to_fr(next[j + prev_sz]);
        }
        cur.swap(next);
    }
    check_rp_cuda(cudaMemcpy(levels.gpu_data, host_buf.data(),
                             sizeof(Fr_t) * cpu_total, cudaMemcpyHostToDevice),
                  "eq_levels host upload");

    for (std::size_t lev = cpu_max_lev + 1U; lev < d; ++lev) {
        const uint prev_sz = 1U << (lev - 1U);
        const uint prev_off = prev_sz - 1U;
        const uint cur_off = (1U << lev) - 1U;
        const Fr_t ub = unit_fr_to_fr(u[lev - 1U]);
        const Fr_t omu = unit_fr_to_fr(fr_sub(one, u[lev - 1U]));
        eq_expand_level_kernel<<<rp_grid(prev_sz), 256>>>(
            levels.gpu_data + prev_off, levels.gpu_data + cur_off,
            prev_sz, omu, ub);
        check_rp_cuda(cudaGetLastError(), "eq_levels expand launch");
    }
    if (d - 1U > cpu_max_lev) {
        check_rp_cuda(cudaDeviceSynchronize(), "eq_levels expand sync");
    }
    return levels;
}

// Build single eq(u, j) vector of length (1 << u.size()).
FrTensor build_eq_vec_gpu(const std::vector<UnitFr>& u) {
    const std::size_t d = u.size();
    if (d == 0U) {
        const Fr_t one_fr = {1, 0, 0, 0, 0, 0, 0, 0};
        return FrTensor(1U, &one_fr);
    }
    if (d <= 12U) {
        const std::vector<UnitFr> w = unit_mle_weights(u);
        std::vector<Fr_t> h(w.size());
        for (std::size_t i = 0; i < w.size(); ++i) h[i] = unit_fr_to_fr(w[i]);
        return FrTensor(static_cast<uint>(h.size()), h.data());
    }
    // Ping-pong two buffers of size 2^d.
    const uint full = 1U << d;
    std::vector<UnitFr> u_low(u.begin(), u.begin() + 10);
    const std::vector<UnitFr> w10 = unit_mle_weights(u_low);
    std::vector<Fr_t> h10(w10.size());
    for (std::size_t i = 0; i < w10.size(); ++i) h10[i] = unit_fr_to_fr(w10[i]);

    FrTensor buf_a(full), buf_b(full);
    check_rp_cuda(cudaMemcpy(buf_a.gpu_data, h10.data(), sizeof(Fr_t) * h10.size(),
                             cudaMemcpyHostToDevice),
                  "eq_vec upload");
    Fr_t* src = buf_a.gpu_data;
    Fr_t* dst = buf_b.gpu_data;
    const UnitFr one = fr_one();
    for (std::size_t bit = 10U; bit < d; ++bit) {
        const uint prev_sz = 1U << bit;
        const Fr_t ub = unit_fr_to_fr(u[bit]);
        const Fr_t omu = unit_fr_to_fr(fr_sub(one, u[bit]));
        eq_expand_level_kernel<<<rp_grid(prev_sz), 256>>>(src, dst, prev_sz, omu, ub);
        check_rp_cuda(cudaGetLastError(), "eq_vec expand launch");
        std::swap(src, dst);
    }
    check_rp_cuda(cudaDeviceSynchronize(), "eq_vec expand sync");
    if (src == buf_a.gpu_data) return buf_a;
    return buf_b;
}

// ---- Block-Reduced Sumcheck & Dot-Product Kernels ----

__global__ void dot_product_reduce_kernel(const Fr_t* a,
                                          const Fr_t* b,
                                          uint n,
                                          Fr_t* block_out) {
    __shared__ Fr_t smem[kRedBlock];
    Fr_t acc = rp_fr_zero();
    const uint stride = gridDim.x * blockDim.x;
    for (uint i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        acc = rp_fr_add(acc, rp_fr_mul(a[i], b[i]));
    }
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (uint off = blockDim.x >> 1; off > 0U; off >>= 1) {
        if (threadIdx.x < off) {
            smem[threadIdx.x] = rp_fr_add(smem[threadIdx.x], smem[threadIdx.x + off]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) block_out[blockIdx.x] = smem[0];
}

UnitFr dot_product_gpu(const Fr_t* a, const Fr_t* b, uint n) {
    if (n == 0U) return fr_zero();
    const uint blocks = std::min<uint>(kMaxRedBlocks, rp_grid(n, kRedBlock));
    FrTensor partials(blocks);
    dot_product_reduce_kernel<<<blocks, kRedBlock>>>(a, b, n, partials.gpu_data);
    check_rp_cuda(cudaGetLastError(), "dot_product launch");
    check_rp_cuda(cudaDeviceSynchronize(), "dot_product sync");
    std::vector<Fr_t> h(blocks);
    check_rp_cuda(cudaMemcpy(h.data(), partials.gpu_data, sizeof(Fr_t) * blocks,
                             cudaMemcpyDeviceToHost),
                  "dot_product copy");
    UnitFr sum = fr_zero();
    for (uint i = 0; i < blocks; ++i) sum = fr_add(sum, fr_to_unit_fr(h[i]));
    return sum;
}

__global__ void hadamard_round_reduce_kernel(const Fr_t* L,
                                             const Fr_t* R,
                                             const Fr_t* eq_u,
                                             uint H,
                                             Fr_t* block_out) {
    __shared__ Fr_t s0[kRedBlock];
    __shared__ Fr_t s1[kRedBlock];
    __shared__ Fr_t s2[kRedBlock];
    Fr_t a0 = rp_fr_zero(), a1 = rp_fr_zero(), a2 = rp_fr_zero();
    const uint stride = gridDim.x * blockDim.x;
    for (uint j = blockIdx.x * blockDim.x + threadIdx.x; j < H; j += stride) {
        const Fr_t l0 = L[j];
        const Fr_t l1 = rp_fr_sub(L[j + H], l0);
        const Fr_t r0 = R[j];
        const Fr_t r1 = rp_fr_sub(R[j + H], r0);
        const Fr_t w = eq_u[j];
        const Fr_t p0 = rp_fr_mul(l0, r0);
        const Fr_t p1 = rp_fr_add(rp_fr_mul(l0, r1), rp_fr_mul(l1, r0));
        const Fr_t p2 = rp_fr_mul(l1, r1);
        a0 = rp_fr_add(a0, rp_fr_mul(w, p0));
        a1 = rp_fr_add(a1, rp_fr_mul(w, p1));
        a2 = rp_fr_add(a2, rp_fr_mul(w, p2));
    }
    s0[threadIdx.x] = a0;
    s1[threadIdx.x] = a1;
    s2[threadIdx.x] = a2;
    __syncthreads();
    for (uint off = blockDim.x >> 1; off > 0U; off >>= 1) {
        if (threadIdx.x < off) {
            s0[threadIdx.x] = rp_fr_add(s0[threadIdx.x], s0[threadIdx.x + off]);
            s1[threadIdx.x] = rp_fr_add(s1[threadIdx.x], s1[threadIdx.x + off]);
            s2[threadIdx.x] = rp_fr_add(s2[threadIdx.x], s2[threadIdx.x + off]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        block_out[3U * blockIdx.x + 0U] = s0[0];
        block_out[3U * blockIdx.x + 1U] = s1[0];
        block_out[3U * blockIdx.x + 2U] = s2[0];
    }
}

__global__ void matmul_round_reduce_kernel(const Fr_t* A,
                                           const Fr_t* B,
                                           uint H,
                                           Fr_t* block_out) {
    __shared__ Fr_t s0[kRedBlock];
    __shared__ Fr_t s1[kRedBlock];
    __shared__ Fr_t s2[kRedBlock];
    Fr_t c0 = rp_fr_zero(), c1 = rp_fr_zero(), c2 = rp_fr_zero();
    const uint stride = gridDim.x * blockDim.x;
    for (uint j = blockIdx.x * blockDim.x + threadIdx.x; j < H; j += stride) {
        const Fr_t a0 = A[j];
        const Fr_t a1 = rp_fr_sub(A[j + H], a0);
        const Fr_t b0 = B[j];
        const Fr_t b1 = rp_fr_sub(B[j + H], b0);
        c0 = rp_fr_add(c0, rp_fr_mul(a0, b0));
        c1 = rp_fr_add(c1, rp_fr_add(rp_fr_mul(a0, b1), rp_fr_mul(a1, b0)));
        c2 = rp_fr_add(c2, rp_fr_mul(a1, b1));
    }
    s0[threadIdx.x] = c0;
    s1[threadIdx.x] = c1;
    s2[threadIdx.x] = c2;
    __syncthreads();
    for (uint off = blockDim.x >> 1; off > 0U; off >>= 1) {
        if (threadIdx.x < off) {
            s0[threadIdx.x] = rp_fr_add(s0[threadIdx.x], s0[threadIdx.x + off]);
            s1[threadIdx.x] = rp_fr_add(s1[threadIdx.x], s1[threadIdx.x + off]);
            s2[threadIdx.x] = rp_fr_add(s2[threadIdx.x], s2[threadIdx.x + off]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        block_out[3U * blockIdx.x + 0U] = s0[0];
        block_out[3U * blockIdx.x + 1U] = s1[0];
        block_out[3U * blockIdx.x + 2U] = s2[0];
    }
}

__global__ void fold_pair_kernel(const Fr_t* a_in,
                                 const Fr_t* b_in,
                                 Fr_t* a_out,
                                 Fr_t* b_out,
                                 Fr_t ch,
                                 uint H) {
    const uint j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    const Fr_t a0 = a_in[j];
    const Fr_t a1 = rp_fr_sub(a_in[j + H], a0);
    a_out[j] = rp_fr_add(a0, rp_fr_mul(ch, a1));
    const Fr_t b0 = b_in[j];
    const Fr_t b1 = rp_fr_sub(b_in[j + H], b0);
    b_out[j] = rp_fr_add(b0, rp_fr_mul(ch, b1));
}

__global__ void fold_quint_kernel(const Fr_t* A_in,
                                  const Fr_t* S_in,
                                  const Fr_t* B_in,
                                  const Fr_t* T_in,
                                  const Fr_t* m_in,
                                  Fr_t* A_out,
                                  Fr_t* S_out,
                                  Fr_t* B_out,
                                  Fr_t* T_out,
                                  Fr_t* m_out,
                                  Fr_t ch,
                                  uint H) {
    const uint j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    auto fold1 = [&](const Fr_t* src, Fr_t* dst) {
        const Fr_t v0 = src[j];
        const Fr_t v1 = rp_fr_sub(src[j + H], v0);
        dst[j] = rp_fr_add(v0, rp_fr_mul(ch, v1));
    };
    fold1(A_in, A_out);
    fold1(S_in, S_out);
    fold1(B_in, B_out);
    fold1(T_in, T_out);
    fold1(m_in, m_out);
}

__global__ void lookup_phase1_reduce_kernel(const Fr_t* A,
                                            const Fr_t* S,
                                            const Fr_t* eq_u,
                                            Fr_t beta,
                                            uint H,
                                            Fr_t* block_out) {
    __shared__ Fr_t sm[5][kRedBlock];
    Fr_t q0 = rp_fr_zero(), q1 = rp_fr_zero(), q2 = rp_fr_zero();
    Fr_t p0 = rp_fr_zero(), p1 = rp_fr_zero();
    const uint stride = gridDim.x * blockDim.x;
    for (uint j = blockIdx.x * blockDim.x + threadIdx.x; j < H; j += stride) {
        const Fr_t a0 = A[j];
        const Fr_t a1 = rp_fr_sub(A[j + H], a0);
        const Fr_t s0 = rp_fr_add(S[j], beta);
        const Fr_t s1 = rp_fr_sub(S[j + H], S[j]);
        const Fr_t w = eq_u[j];
        q0 = rp_fr_add(q0, rp_fr_mul(w, rp_fr_mul(a0, s0)));
        q1 = rp_fr_add(q1, rp_fr_mul(w, rp_fr_add(rp_fr_mul(a0, s1), rp_fr_mul(a1, s0))));
        q2 = rp_fr_add(q2, rp_fr_mul(w, rp_fr_mul(a1, s1)));
        p0 = rp_fr_add(p0, a0);
        p1 = rp_fr_add(p1, a1);
    }
    sm[0][threadIdx.x] = q0;
    sm[1][threadIdx.x] = q1;
    sm[2][threadIdx.x] = q2;
    sm[3][threadIdx.x] = p0;
    sm[4][threadIdx.x] = p1;
    __syncthreads();
    for (uint off = blockDim.x >> 1; off > 0U; off >>= 1) {
        if (threadIdx.x < off) {
            for (int k = 0; k < 5; ++k) {
                sm[k][threadIdx.x] = rp_fr_add(sm[k][threadIdx.x], sm[k][threadIdx.x + off]);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        for (int k = 0; k < 5; ++k) block_out[5U * blockIdx.x + k] = sm[k][0];
    }
}

__global__ void lookup_phase2_reduce_kernel(const Fr_t* A,
                                            const Fr_t* S,
                                            const Fr_t* B,
                                            const Fr_t* T,
                                            const Fr_t* m,
                                            const Fr_t* eq_u,
                                            Fr_t alpha_cur,
                                            Fr_t coef_B,
                                            Fr_t beta,
                                            uint H,
                                            Fr_t* block_out) {
    __shared__ Fr_t sm[8][kRedBlock];
    Fr_t q0 = rp_fr_zero(), q1 = rp_fr_zero(), q2 = rp_fr_zero();
    Fr_t p10 = rp_fr_zero(), p11 = rp_fr_zero();
    Fr_t p20 = rp_fr_zero(), p21 = rp_fr_zero(), p22 = rp_fr_zero();
    const uint stride = gridDim.x * blockDim.x;
    for (uint j = blockIdx.x * blockDim.x + threadIdx.x; j < H; j += stride) {
        const Fr_t a0 = A[j];
        const Fr_t a1 = rp_fr_sub(A[j + H], a0);
        const Fr_t s0 = rp_fr_add(S[j], beta);
        const Fr_t s1 = rp_fr_sub(S[j + H], S[j]);

        const Fr_t b0 = B[j];
        const Fr_t b1 = rp_fr_sub(B[j + H], b0);
        const Fr_t t0 = rp_fr_add(T[j], beta);
        const Fr_t t1 = rp_fr_sub(T[j + H], T[j]);

        const Fr_t m0 = m[j];
        const Fr_t m1 = rp_fr_sub(m[j + H], m0);

        const Fr_t w = eq_u[j];
        const Fr_t wa = rp_fr_mul(w, alpha_cur);
        const Fr_t wb = rp_fr_mul(w, coef_B);

        q0 = rp_fr_add(q0, rp_fr_add(rp_fr_mul(wa, rp_fr_mul(a0, s0)),
                                     rp_fr_mul(wb, rp_fr_mul(b0, t0))));
        q1 = rp_fr_add(q1, rp_fr_add(
                               rp_fr_mul(wa, rp_fr_add(rp_fr_mul(a0, s1), rp_fr_mul(a1, s0))),
                               rp_fr_mul(wb, rp_fr_add(rp_fr_mul(b0, t1), rp_fr_mul(b1, t0)))));
        q2 = rp_fr_add(q2, rp_fr_add(rp_fr_mul(wa, rp_fr_mul(a1, s1)),
                                     rp_fr_mul(wb, rp_fr_mul(b1, t1))));

        p10 = rp_fr_add(p10, a0);
        p11 = rp_fr_add(p11, a1);

        p20 = rp_fr_add(p20, rp_fr_mul(m0, b0));
        p21 = rp_fr_add(p21, rp_fr_add(rp_fr_mul(m0, b1), rp_fr_mul(m1, b0)));
        p22 = rp_fr_add(p22, rp_fr_mul(m1, b1));
    }
    sm[0][threadIdx.x] = q0;
    sm[1][threadIdx.x] = q1;
    sm[2][threadIdx.x] = q2;
    sm[3][threadIdx.x] = p10;
    sm[4][threadIdx.x] = p11;
    sm[5][threadIdx.x] = p20;
    sm[6][threadIdx.x] = p21;
    sm[7][threadIdx.x] = p22;
    __syncthreads();
    for (uint off = blockDim.x >> 1; off > 0U; off >>= 1) {
        if (threadIdx.x < off) {
            for (int k = 0; k < 8; ++k) {
                sm[k][threadIdx.x] = rp_fr_add(sm[k][threadIdx.x], sm[k][threadIdx.x + off]);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        for (int k = 0; k < 8; ++k) block_out[8U * blockIdx.x + k] = sm[k][0];
    }
}

// ---- Matrix Fold & Materialization Kernels ----

__global__ void fold_rows_by_eq_kernel(const Fr_t* A,
                                       const Fr_t* eq_r,
                                       Fr_t* out,
                                       uint mp,
                                       uint kp) {
    const uint j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= kp) return;
    Fr_t acc = rp_fr_zero();
    for (uint r = 0; r < mp; ++r) {
        acc = rp_fr_add(acc, rp_fr_mul(eq_r[r], A[static_cast<std::size_t>(r) * kp + j]));
    }
    out[j] = acc;
}

__global__ void fold_cols_by_eq_kernel(const Fr_t* B,
                                       const Fr_t* eq_c,
                                       Fr_t* out,
                                       uint kp,
                                       uint np) {
    const uint j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= kp) return;
    Fr_t acc = rp_fr_zero();
    const std::size_t base = static_cast<std::size_t>(j) * np;
    for (uint c = 0; c < np; ++c) {
        acc = rp_fr_add(acc, rp_fr_mul(eq_c[c], B[base + c]));
    }
    out[j] = acc;
}

__global__ void rp_materialize_direct_kernel(const Fr_t* src,
                                             Fr_t* dst,
                                             uint src_log_r,
                                             uint src_log_c,
                                             uint src_stride,
                                             uint dst_log_r,
                                             uint dst_log_c,
                                             uint dst_phys_r,
                                             uint dst_phys_c,
                                             bool transpose) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(dst_phys_r) * dst_phys_c;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / dst_phys_c);
    const uint c = static_cast<uint>(gid % dst_phys_c);
    if (r >= dst_log_r || c >= dst_log_c) {
        dst[gid] = rp_fr_zero();
        return;
    }
    const uint sr = transpose ? c : r;
    const uint sc = transpose ? r : c;
    if (sr < src_log_r && sc < src_log_c) {
        dst[gid] = src[static_cast<std::size_t>(sr) * src_stride + sc];
    } else {
        dst[gid] = rp_fr_zero();
    }
}

__global__ void rp_materialize_broadcast_kernel(const Fr_t* src_1d,
                                                Fr_t* dst,
                                                uint log_r,
                                                uint log_c,
                                                uint phys_r,
                                                uint phys_c,
                                                bool by_row) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(phys_r) * phys_c;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / phys_c);
    const uint c = static_cast<uint>(gid % phys_c);
    if (r < log_r && c < log_c) {
        dst[gid] = by_row ? src_1d[r] : src_1d[c];
    } else {
        dst[gid] = rp_fr_zero();
    }
}

__global__ void rp_materialize_head_slice_kernel(const Fr_t* parent,
                                                 Fr_t* dst,
                                                 uint b,
                                                 uint h,
                                                 uint S,
                                                 uint HD,
                                                 uint D,
                                                 bool transpose) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(S) * HD;
    if (gid >= total) return;
    const uint out_cols = transpose ? S : HD;
    const uint r = static_cast<uint>(gid / out_cols);
    const uint c = static_cast<uint>(gid % out_cols);
    const uint s = transpose ? c : r;
    const uint hd = transpose ? r : c;
    const std::size_t tok = static_cast<std::size_t>(b) * S + s;
    const std::size_t col = static_cast<std::size_t>(h) * HD + hd;
    dst[gid] = parent[tok * D + col];
}

__global__ void rp_materialize_bhs_slice_kernel(const Fr_t* parent,
                                                Fr_t* dst,
                                                uint b,
                                                uint h,
                                                uint S,
                                                uint H,
                                                bool transpose) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(S) * S;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / S);
    const uint c = static_cast<uint>(gid % S);
    const uint sr = transpose ? c : r;
    const uint sc = transpose ? r : c;
    const std::size_t base_row = (static_cast<std::size_t>(b) * H + h) * S;
    dst[gid] = parent[(base_row + sr) * S + sc];
}

__global__ void rp_materialize_row_select_kernel(const Fr_t* src,
                                                 Fr_t* dst,
                                                 uint block_idx,
                                                 uint block_rows,
                                                 uint src_log_r,
                                                 uint src_log_c,
                                                 uint src_phys_c,
                                                 uint dst_log_r,
                                                 uint dst_log_c,
                                                 uint dst_phys_r,
                                                 uint dst_phys_c,
                                                 bool transpose) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(dst_phys_r) * dst_phys_c;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / dst_phys_c);
    const uint c = static_cast<uint>(gid % dst_phys_c);
    if (r >= dst_log_r || c >= dst_log_c) {
        dst[gid] = rp_fr_zero();
        return;
    }
    const uint sr_local = transpose ? c : r;
    const uint sc = transpose ? r : c;
    const uint sr = block_idx * block_rows + sr_local;
    if (sr < src_log_r && sc < src_log_c) {
        dst[gid] = src[static_cast<std::size_t>(sr) * src_phys_c + sc];
    } else {
        dst[gid] = rp_fr_zero();
    }
}

__global__ void rp_materialize_col_select_kernel(const Fr_t* src,
                                                 Fr_t* dst,
                                                 uint block_idx,
                                                 uint block_cols,
                                                 uint src_log_r,
                                                 uint src_log_c,
                                                 uint src_phys_c,
                                                 uint dst_log_r,
                                                 uint dst_log_c,
                                                 uint dst_phys_r,
                                                 uint dst_phys_c,
                                                 bool transpose) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(dst_phys_r) * dst_phys_c;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / dst_phys_c);
    const uint c = static_cast<uint>(gid % dst_phys_c);
    if (r >= dst_log_r || c >= dst_log_c) {
        dst[gid] = rp_fr_zero();
        return;
    }
    const uint sr = transpose ? c : r;
    const uint sc_local = transpose ? r : c;
    const uint sc = block_idx * block_cols + sc_local;
    if (sr < src_log_r && sc < src_log_c) {
        dst[gid] = src[static_cast<std::size_t>(sr) * src_phys_c + sc];
    } else {
        dst[gid] = rp_fr_zero();
    }
}

__global__ void rp_materialize_const_pad_flat_kernel(const Fr_t* src,
                                                     Fr_t* dst,
                                                     uint src_log_r,
                                                     uint src_log_c,
                                                     uint src_phys_r,
                                                     uint src_phys_c,
                                                     uint flat_D,
                                                     Fr_t pad_const) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= flat_D) return;
    const std::uint64_t plane = static_cast<std::uint64_t>(src_phys_r) * src_phys_c;
    if (gid < plane) {
        const uint r = gid / src_phys_c;
        const uint c = gid % src_phys_c;
        if (r < src_log_r && c < src_log_c) {
            dst[gid] = src[gid];
            return;
        }
    }
    dst[gid] = pad_const;
}

__global__ void rp_materialize_public_kernel(Fr_t* dst,
                                             uint sentinel_tid,
                                             uint req_r,
                                             uint req_c,
                                             uint phys_r,
                                             uint phys_c,
                                             uint seq_len,
                                             uint half_hd,
                                             uint vocab_size,
                                             Fr_t rms_target,
                                             const Fr_t* rope_cos,
                                             const Fr_t* rope_sin,
                                             const uint* targets) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(phys_r) * phys_c;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / phys_c);
    const uint c = static_cast<uint>(gid % phys_c);
    if (r >= req_r || c >= req_c) {
        dst[gid] = rp_fr_zero();
        return;
    }
    if (sentinel_tid == kPubZero) {
        dst[gid] = rp_fr_zero();
    } else if (sentinel_tid == kPubOnes || sentinel_tid == kPubOnesS ||
               sentinel_tid == kPubOnesT) {
        dst[gid] = rp_fr_one();
    } else if (sentinel_tid == kPubOnesV) {
        const bool live = (req_c == 1U) ? (r < vocab_size) : (c < vocab_size);
        dst[gid] = live ? rp_fr_one() : rp_fr_zero();
    } else if (sentinel_tid == kPubVocabMask) {
        dst[gid] = (c < vocab_size) ? rp_fr_one() : rp_fr_zero();
    } else if (sentinel_tid == kPubOneHotTargets) {
        dst[gid] = (c < vocab_size && targets != nullptr && c == targets[r])
                       ? rp_fr_one()
                       : rp_fr_zero();
    } else if (sentinel_tid == kPubOneCol0 || sentinel_tid == kPubOnesTCol0) {
        dst[gid] = (c == 0U) ? rp_fr_one() : rp_fr_zero();
    } else if (sentinel_tid == kPubCausalMask) {
        dst[gid] = (r >= c) ? rp_fr_one() : rp_fr_zero();
    } else if (sentinel_tid == kPubRopeCos) {
        const uint pos = r & (seq_len - 1U);
        const uint lane = c & (half_hd - 1U);
        dst[gid] = rope_cos[pos * half_hd + lane];
    } else if (sentinel_tid == kPubRopeSinFwd || sentinel_tid == kPubRopeSinInv) {
        const uint pos = r & (seq_len - 1U);
        const uint lane = c & (half_hd - 1U);
        const Fr_t s = rope_sin[pos * half_hd + lane];
        const bool second_half = ((c / half_hd) & 1U) != 0U;
        const bool pos_sign = (sentinel_tid == kPubRopeSinFwd) ? second_half : !second_half;
        dst[gid] = pos_sign ? s : rp_fr_neg(s);
    } else if (sentinel_tid == kPubRmsTarget) {
        dst[gid] = rms_target;
    } else if (sentinel_tid == kPubColIndexV) {
        const uint idx = (req_c == 1U) ? r : c;
        dst[gid] = (idx < vocab_size) ? Fr_t{idx, 0, 0, 0, 0, 0, 0, 0} : rp_fr_zero();
    } else {
        dst[gid] = rp_fr_zero();
    }
}

__global__ void rp_embed_agg_row_kernel(const Fr_t* w_embed,
                                        const uint* token_ids,
                                        const Fr_t* w_pos,
                                        Fr_t* agg_row,
                                        uint T,
                                        uint D) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    Fr_t acc = rp_fr_zero();
    for (uint t = 0; t < T; ++t) {
        const std::size_t row = static_cast<std::size_t>(token_ids[t]);
        acc = rp_fr_add(acc, rp_fr_mul(w_pos[t], w_embed[row * D + c]));
    }
    agg_row[c] = acc;
}

__global__ void rp_materialize_mask_indicator_kernel(Fr_t* dst,
                                                     uint M,
                                                     uint N,
                                                     uint Mp,
                                                     uint Np) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(Mp) * Np;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / Np);
    const uint c = static_cast<uint>(gid % Np);
    dst[gid] = (r < M && c < N) ? rp_fr_one() : rp_fr_zero();
}

__global__ void rp_fill_range_table_kernel(Fr_t* out,
                                           std::int32_t table_low,
                                           uint table_N) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= table_N) return;
    out[i] = rp_i64_to_fr(static_cast<std::int64_t>(table_low) + static_cast<std::int64_t>(i));
}

__global__ void rp_combine_mapping_table_kernel(Fr_t* out,
                                                std::int32_t table_low,
                                                const Fr_t* dev_M,
                                                Fr_t r_c,
                                                uint table_N) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= table_N) return;
    const Fr_t x = rp_i64_to_fr(static_cast<std::int64_t>(table_low) + static_cast<std::int64_t>(i));
    out[i] = rp_fr_add(x, rp_fr_mul(r_c, dev_M[i]));
}

__global__ void rp_combine_linear_kernel(Fr_t* out,
                                         const Fr_t* a,
                                         const Fr_t* b,
                                         Fr_t r_c,
                                         uint n) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = rp_fr_add(a[i], rp_fr_mul(r_c, b[i]));
}

// Each thread holds strided prefix products of denominators. The raw
// Montgomery product a*b/R works in both passes: p[j]=p[j-1]*d[j]/R
// implies (1/p[j])*p[j-1]/R = 1/d[j]. The only inversion is in standard Fr.
template <unsigned Batch>
__global__ void rp_batch_inv_plus_beta_kernel(const Fr_t* in, Fr_t beta, Fr_t* out,
                                               uint stride, int* zero_flag) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    Fr_t prefix[Batch];
    #pragma unroll
    for (uint j = 0; j < Batch; ++j) {
        const Fr_t d = rp_fr_add(in[i + j*stride], beta);
        prefix[j] = j ? blstrs__scalar__Scalar_mul(prefix[j-1], d) : d;
    }
    if (rp_fr_is_zero(prefix[Batch-1])) {
        atomicExch(zero_flag, 1);
        return;
    }
    Fr_t inv = rp_fr_inv(prefix[Batch-1]);
    #pragma unroll
    for (int j = Batch-1; j > 0; --j) {
        const uint t = i + j*stride;
        out[t] = blstrs__scalar__Scalar_mul(inv, prefix[j-1]);
        inv = blstrs__scalar__Scalar_mul(inv, rp_fr_add(in[t], beta));
    }
    out[i] = inv;
}

std::unique_ptr<FrTensor> compute_inv_plus_beta_gpu(const FrTensor& vec,
                                                    const UnitFr& beta,
                                                    const char* label) {
    std::unique_ptr<FrTensor> out(new FrTensor(vec.size));
    RpDevMemGuard g_zero;
    check_rp_cuda(cudaMalloc(&g_zero.ptr, sizeof(int)), "inv zero_flag malloc");
    int* d_zero = static_cast<int*>(g_zero.ptr);
    check_rp_cuda(cudaMemset(d_zero, 0, sizeof(int)), "inv zero_flag memset");
    const Fr_t b = unit_fr_to_fr(beta);
    if (vec.size >= 262144U && vec.size % 32U == 0U) {
        const uint stride = vec.size / 32U;
        rp_batch_inv_plus_beta_kernel<32><<<rp_grid(stride, 128), 128>>>(
            vec.gpu_data, b, out->gpu_data, stride, d_zero);
    } else if (vec.size >= 16384U && vec.size % 8U == 0U) {
        const uint stride = vec.size / 8U;
        rp_batch_inv_plus_beta_kernel<8><<<rp_grid(stride, 128), 128>>>(
            vec.gpu_data, b, out->gpu_data, stride, d_zero);
    } else {
        rp_batch_inv_plus_beta_kernel<1><<<rp_grid(vec.size), 256>>>(
            vec.gpu_data, b, out->gpu_data, vec.size, d_zero);
    }
    check_rp_cuda(cudaGetLastError(), "inv_plus_beta launch");
    check_rp_cuda(cudaDeviceSynchronize(), "inv_plus_beta sync");
    int zero_hit = 0;
    check_rp_cuda(cudaMemcpy(&zero_hit, d_zero, sizeof(int), cudaMemcpyDeviceToHost),
                  "inv zero_flag copy");
    if (zero_hit != 0) {
        throw UnitProofError("ERR_LOOKUP_ZERO_DENOM",
                             std::string(label) + ": zero denominator encountered");
    }
    return out;
}

std::unique_ptr<FrTensor> materialize_view_2d_gpu(const UnitProverBackend& backend,
                                                  const UnitTensorView& view,
                                                  uint req_rows,
                                                  uint req_cols,
                                                  uint target_phys_rows,
                                                  uint target_phys_cols) {
    view.validate_syntax();
    if (req_rows == 0U || req_cols == 0U ||
        !unit_is_pow2(target_phys_rows) || !unit_is_pow2(target_phys_cols) ||
        target_phys_rows < req_rows || target_phys_cols < req_cols) {
        throw UnitProofError("ERR_BOUNDS", "invalid materialize_view_2d_gpu target physical dims");
    }
    const uint Mp = target_phys_rows;
    const uint Np = target_phys_cols;
    const std::uint64_t total = static_cast<std::uint64_t>(Mp) * Np;
    if (total > kUnitMaxPhysElems) {
        throw UnitProofError("ERR_BOUNDS", "materialize_view_2d_gpu total exceeds limit");
    }

    const UnitEvalContext& ectx = backend.eval_ctx();
    const std::uint32_t B = ectx.batch_size;
    const std::uint32_t S = ectx.seq_len;
    const std::uint32_t D = ectx.hidden_dim;
    const std::uint32_t H = ectx.num_heads;
    const std::uint32_t HD = ectx.head_dim;
    const std::uint32_t V = ectx.vocab_size;
    const std::uint32_t T = B * S;

    if (view.is_public_sentinel()) {
        const std::uint32_t sid = view.tensor_id;
        if (sid == kPubZero) {
            // Valid for any positive requested extent.
        } else if (sid == kPubOnes) {
            if (!((req_rows == D && req_cols == 1U) ||
                  (req_rows == 1U && req_cols == D))) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_ONES requires (D,1) or (1,D)");
            }
        } else if (sid == kPubOnesS) {
            if (!((req_rows == S && req_cols == 1U) ||
                  (req_rows == 1U && req_cols == S))) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_ONES_S requires (S,1) or (1,S)");
            }
        } else if (sid == kPubCausalMask) {
            if (req_rows != S || req_cols != S) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_CAUSAL_MASK requires (S,S)");
            }
        } else if (sid == kPubRopeCos || sid == kPubRopeSinFwd || sid == kPubRopeSinInv) {
            const bool valid_r = ectx.is_v11 ? (req_rows == T) : (req_rows == 64U || req_rows == 128U);
            if (!valid_r || req_cols != D) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_ROPE_* requires (T,D)");
            }
        } else if (sid == kPubRmsTarget) {
            const bool valid_c = ectx.is_v11 ? (req_cols == T) : (req_cols == 64U || req_cols == 128U);
            if (req_rows != 1U || !valid_c) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_RMS_TARGET requires (1,T)");
            }
        } else if (ectx.is_v11 && sid == kPubOneHotTargets) {
            const std::uint32_t Vp = unit_next_pow2_u32(V);
            if (req_rows != T || (req_cols != V && req_cols != Vp) ||
                backend.targets_gpu() == nullptr) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_ONE_HOT_TARGETS shape or GPU targets missing");
            }
        } else if (ectx.is_v11 && sid == kPubOnesV) {
            const std::uint32_t Vp = unit_next_pow2_u32(V);
            if (!(((req_rows == V || req_rows == Vp) && req_cols == 1U) ||
                  (req_rows == 1U && (req_cols == V || req_cols == Vp)))) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_ONES_V requires (V,1) or (1,V)");
            }
        } else if (ectx.is_v11 && sid == kPubOnesT) {
            if (!((req_rows == T && req_cols == 1U) ||
                  (req_rows == 1U && req_cols == T))) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_ONES_T requires (T,1) or (1,T)");
            }
        } else if (ectx.is_v11 && sid == kPubVocabMask) {
            const std::uint32_t Vp = unit_next_pow2_u32(V);
            if (req_rows != T || (req_cols != V && req_cols != Vp)) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_VOCAB_MASK requires (T,V)");
            }
        } else if (ectx.is_v11 && sid == kPubOneCol0) {
            if (req_rows != 1U || req_cols != 2U) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_ONE_COL0 requires (1,2)");
            }
        } else if (ectx.is_v11 && sid == kPubOnesTCol0) {
            if (req_rows != T || req_cols != 2U) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_ONES_T_COL0 requires (T,2)");
            }
        } else if (ectx.is_v13 && sid == kPubColIndexV) {
            const std::uint32_t Vp = unit_next_pow2_u32(V);
            if (!(((req_rows == V || req_rows == Vp) && req_cols == 1U) ||
                  (req_rows == 1U && (req_cols == V || req_cols == Vp)))) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_COL_INDEX_V requires (V,1) or (1,V)");
            }
        } else {
            throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                                 "unknown public sentinel in materialize_view_2d_gpu");
        }
        const Fr_t rms_target_fr =
            unit_fr_to_fr(unit_fr_from_u128(static_cast<unsigned __int128>(D) << 66));
        std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
        rp_materialize_public_kernel<<<rp_grid(total), 256>>>(
            out->gpu_data, view.tensor_id, req_rows, req_cols, Mp, Np,
            S, HD / 2U, V, rms_target_fr,
            backend.rope_cos_gpu().gpu_data, backend.rope_sin_gpu().gpu_data,
            backend.targets_gpu());
        check_rp_cuda(cudaGetLastError(), "rp_materialize_public launch");
        check_rp_cuda(cudaDeviceSynchronize(), "rp_materialize_public sync");
        return out;
    }

    const UnitTensorMeta& m = backend.meta(view.tensor_id);
    const FrTensor& src = backend.witness(view.tensor_id);
    const std::uint64_t src_expected_elems =
        static_cast<std::uint64_t>(m.phys_rows) * static_cast<std::uint64_t>(m.phys_cols);
    if (src_expected_elems == 0ULL || src_expected_elems > kUnitMaxPhysElems ||
        static_cast<std::uint64_t>(src.size) != src_expected_elems) {
        throw UnitProofError("ERR_BOUNDS",
                             "materialize_view_2d_gpu source witness extent mismatch");
    }
    const UnitLayoutKind layout = static_cast<UnitLayoutKind>(m.layout_kind);
    const uint eff_rows = view.is_transposed() ? req_cols : req_rows;
    const uint eff_cols = view.is_transposed() ? req_rows : req_cols;

    if (view.view_mode == kViewDirect) {
        if (eff_rows != m.logical_rows || eff_cols != m.logical_cols) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "VIEW_DIRECT logical shape mismatch in materialize_view_2d_gpu");
        }
        if (!view.is_transposed() &&
            layout == UnitLayoutKind::Padded2D &&
            m.phys_rows == Mp && m.phys_cols == Np) {
            return unit_clone_fr_tensor_checked(src);
        }
        const uint src_stride =
            (layout == UnitLayoutKind::FlatFolded) ? m.logical_cols : m.phys_cols;
        if (static_cast<std::uint64_t>(m.logical_rows) * src_stride >
            static_cast<std::uint64_t>(src.size)) {
            throw UnitProofError("ERR_BOUNDS",
                                 "VIEW_DIRECT source stride exceeds witness extent");
        }
        std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
        rp_materialize_direct_kernel<<<rp_grid(total), 256>>>(
            src.gpu_data, out->gpu_data, m.logical_rows, m.logical_cols, src_stride,
            req_rows, req_cols, Mp, Np, view.is_transposed());
        check_rp_cuda(cudaGetLastError(), "rp_materialize_direct launch");
        check_rp_cuda(cudaDeviceSynchronize(), "rp_materialize_direct sync");
        return out;
    }
    if (view.view_mode == kViewRowBroadcast || view.view_mode == kViewColBroadcast) {
        const bool is_row_bc = (view.view_mode == kViewRowBroadcast);
        const uint expected_src_len = is_row_bc ? view.param0 : view.param1;
        if (layout != UnitLayoutKind::Padded2D || m.logical_rows != 1U ||
            view.param0 != eff_rows || view.param1 != eff_cols ||
            m.logical_cols != expected_src_len ||
            static_cast<std::uint64_t>(src.size) < static_cast<std::uint64_t>(expected_src_len)) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "VIEW_ROW/COL_BROADCAST shape or source extent mismatch");
        }
        const bool by_row = is_row_bc ^ view.is_transposed();
        std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
        rp_materialize_broadcast_kernel<<<rp_grid(total), 256>>>(
            src.gpu_data, out->gpu_data, req_rows, req_cols, Mp, Np, by_row);
        check_rp_cuda(cudaGetLastError(), "rp_materialize_broadcast launch");
        check_rp_cuda(cudaDeviceSynchronize(), "rp_materialize_broadcast sync");
        return out;
    }
    if (view.view_mode == kViewHeadSlice) {
        if ((!ectx.is_v11 && B != 1U && B != 2U) || layout != UnitLayoutKind::Padded2D ||
            m.logical_rows != T || m.logical_cols != D ||
            m.phys_rows != T || m.phys_cols != D ||
            view.param0 >= B || view.param1 >= H ||
            eff_rows != S || eff_cols != HD ||
            Mp != req_rows || Np != req_cols ||
            total != static_cast<std::uint64_t>(S) * HD) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "VIEW_HEAD_SLICE shape, target extent, or (b,h) mismatch");
        }
        std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
        rp_materialize_head_slice_kernel<<<rp_grid(total), 256>>>(
            src.gpu_data, out->gpu_data, view.param0, view.param1,
            S, HD, D, view.is_transposed());
        check_rp_cuda(cudaGetLastError(), "rp_materialize_head_slice launch");
        check_rp_cuda(cudaDeviceSynchronize(), "rp_materialize_head_slice sync");
        return out;
    }
    if (view.view_mode == kViewBhsSlice) {
        if ((!ectx.is_v11 && B != 1U && B != 2U) || layout != UnitLayoutKind::Padded2D ||
            m.logical_rows != B * H * S ||
            m.logical_cols != S ||
            m.phys_rows != B * H * S ||
            m.phys_cols != S ||
            view.param0 >= B || view.param1 >= H ||
            eff_rows != S || eff_cols != S ||
            Mp != S || Np != S || total != static_cast<std::uint64_t>(S) * S) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "VIEW_BHS_SLICE shape, target extent, or (b,h) mismatch");
        }
        std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
        rp_materialize_bhs_slice_kernel<<<rp_grid(total), 256>>>(
            src.gpu_data, out->gpu_data, view.param0, view.param1,
            S, H, view.is_transposed());
        check_rp_cuda(cudaGetLastError(), "rp_materialize_bhs_slice launch");
        check_rp_cuda(cudaDeviceSynchronize(), "rp_materialize_bhs_slice sync");
        return out;
    }
    if (view.view_mode == kViewRowSelect) {
        const std::uint32_t block_idx = view.param0;
        const std::uint32_t block_rows = view.param1;
        if (layout != UnitLayoutKind::Padded2D ||
            block_rows == 0U || !unit_is_pow2(block_rows) ||
            m.phys_rows % block_rows != 0U ||
            static_cast<std::uint64_t>(block_idx) * block_rows >= m.logical_rows ||
            static_cast<std::uint64_t>(block_idx + 1U) * block_rows > m.phys_rows ||
            eff_rows > block_rows || eff_cols > m.logical_cols) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "VIEW_ROW_SELECT block or target shape mismatch");
        }
        std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
        rp_materialize_row_select_kernel<<<rp_grid(total), 256>>>(
            src.gpu_data, out->gpu_data, block_idx, block_rows,
            m.logical_rows, m.logical_cols, m.phys_cols,
            req_rows, req_cols, Mp, Np, view.is_transposed());
        check_rp_cuda(cudaGetLastError(), "rp_materialize_row_select launch");
        check_rp_cuda(cudaDeviceSynchronize(), "rp_materialize_row_select sync");
        return out;
    }
    if (view.view_mode == kViewColSelect) {
        const std::uint32_t block_idx = view.param0;
        const std::uint32_t block_cols = view.param1;
        if (!ectx.is_v13 || layout != UnitLayoutKind::Padded2D ||
            block_cols < 2U || !unit_is_pow2(block_cols) ||
            m.phys_cols % block_cols != 0U ||
            static_cast<std::uint64_t>(block_idx) * block_cols >= m.logical_cols ||
            static_cast<std::uint64_t>(block_idx + 1U) * block_cols > m.phys_cols ||
            eff_rows > m.logical_rows || eff_cols > block_cols) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "VIEW_COL_SELECT block or target shape mismatch");
        }
        std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
        rp_materialize_col_select_kernel<<<rp_grid(total), 256>>>(
            src.gpu_data, out->gpu_data, block_idx, block_cols,
            m.logical_rows, m.logical_cols, m.phys_cols,
            req_rows, req_cols, Mp, Np, view.is_transposed());
        check_rp_cuda(cudaGetLastError(), "rp_materialize_col_select launch");
        check_rp_cuda(cudaDeviceSynchronize(), "rp_materialize_col_select sync");
        return out;
    }
    if (view.view_mode == kViewConstPad) {
        if (layout != UnitLayoutKind::Padded2D ||
            view.param0 == 0U || view.param0 > kUnitMaxTotalBits) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "VIEW_CONST_PAD requires Padded2D source and valid K");
        }
        const std::uint64_t flat_D64 = 1ULL << view.param0;
        if (flat_D64 < src_expected_elems || flat_D64 != total) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "VIEW_CONST_PAD flat size mismatch in materialize_view_2d_gpu");
        }
        const uint flat_D = static_cast<uint>(flat_D64);
        std::unique_ptr<FrTensor> flat(new FrTensor(flat_D));
        rp_materialize_const_pad_flat_kernel<<<rp_grid(flat_D), 256>>>(
            src.gpu_data, flat->gpu_data, m.logical_rows, m.logical_cols,
            m.phys_rows, m.phys_cols, flat_D, unit_fr_to_fr(view.pad_const));
        check_rp_cuda(cudaGetLastError(), "rp_materialize_const_pad launch");
        check_rp_cuda(cudaDeviceSynchronize(), "rp_materialize_const_pad sync");
        if (!view.is_transposed()) return flat;
        std::unique_ptr<FrTensor> tr(new FrTensor(static_cast<uint>(total)));
        rp_materialize_direct_kernel<<<rp_grid(total), 256>>>(
            flat->gpu_data, tr->gpu_data, req_cols, req_rows, Mp,
            req_rows, req_cols, Mp, Np, true);
        check_rp_cuda(cudaGetLastError(), "rp_materialize_const_pad tr launch");
        check_rp_cuda(cudaDeviceSynchronize(), "rp_materialize_const_pad tr sync");
        return tr;
    }
    throw UnitProofError("ERR_VIEW_MISMATCH", "unsupported view_mode in relation prover");
}

std::unique_ptr<FrTensor> materialize_flat_lookup_query_gpu(
    const UnitProverBackend& backend,
    const UnitTensorView& view,
    uint query_D) {
    view.validate_syntax();
    if (view.is_public_sentinel() || view.is_transposed() ||
        !unit_is_pow2(query_D) || query_D > kUnitMaxPhysElems) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "invalid lookup query view or query_D");
    }
    const UnitTensorMeta& m = backend.meta(view.tensor_id);
    const FrTensor& src = backend.witness(view.tensor_id);
    const std::uint64_t src_expected_elems =
        static_cast<std::uint64_t>(m.phys_rows) * static_cast<std::uint64_t>(m.phys_cols);
    if (src_expected_elems == 0ULL || src_expected_elems > kUnitMaxPhysElems ||
        static_cast<std::uint64_t>(src.size) != src_expected_elems) {
        throw UnitProofError("ERR_BOUNDS",
                             "lookup query source witness extent mismatch");
    }
    if (view.view_mode == kViewDirect) {
        if (src.size != query_D) {
            throw UnitProofError("ERR_BOUNDS", "direct lookup query size != query_D");
        }
        return unit_clone_fr_tensor_checked(src);
    }
    if (view.view_mode == kViewConstPad) {
        if (m.layout_kind != static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) ||
            view.param0 == 0U || view.param0 > kUnitMaxTotalBits ||
            (1ULL << view.param0) != static_cast<std::uint64_t>(query_D) ||
            static_cast<std::uint64_t>(query_D) < src_expected_elems) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "lookup VIEW_CONST_PAD shape or K mismatch");
        }
        std::unique_ptr<FrTensor> flat(new FrTensor(query_D));
        rp_materialize_const_pad_flat_kernel<<<rp_grid(query_D), 256>>>(
            src.gpu_data, flat->gpu_data, m.logical_rows, m.logical_cols,
            m.phys_rows, m.phys_cols, query_D, unit_fr_to_fr(view.pad_const));
        check_rp_cuda(cudaGetLastError(), "rp_materialize_lookup_pad launch");
        check_rp_cuda(cudaDeviceSynchronize(), "rp_materialize_lookup_pad sync");
        return flat;
    }
    throw UnitProofError("ERR_VIEW_MISMATCH", "unsupported lookup query view_mode");
}

// ---- Serialization Helpers ----

void append_ipa_bytes(UnitByteWriter& w, const UnitIpaProof& proof) {
    const std::vector<std::uint8_t> bytes = unit_ipa_serialize(proof);
    w.write_bytes(bytes.data(), bytes.size());
}

void emit_framed_record(std::uint16_t record_type,
                        std::uint32_t seq_idx,
                        const std::vector<std::uint8_t>& payload,
                        std::vector<std::uint8_t>& record_stream) {
    UnitByteWriter frame_w;
    UnitRecordFrameHeader hdr{};
    hdr.record_type = record_type;
    hdr.record_flags = 0U;
    hdr.seq_idx = seq_idx;
    hdr.payload_len = static_cast<std::uint32_t>(payload.size());
    hdr.serialize(frame_w);
    frame_w.write_bytes(payload.data(), payload.size());
    record_stream.insert(record_stream.end(), frame_w.buf.begin(), frame_w.buf.end());
}

void absorb_rec_hdr(UnitProverBackend& backend,
                    std::uint16_t record_type,
                    std::uint32_t seq_idx) {
    UnitByteWriter rw;
    rw.write_u16(record_type);
    rw.write_u32(seq_idx);
    backend.absorb("rec.hdr", rw.buf.data(), rw.buf.size());
}

// ---- VLUNIT v1.3 Zero-Knowledge Prover Helpers ----

UnitG1Affine g1_linear_comb_cpu(const std::vector<UnitG1Affine>& pts,
                                const std::vector<UnitFr>& scalars) {
    std::vector<UnitG1Affine> nz_pts;
    std::vector<UnitFr> nz_sc;
    nz_pts.reserve(pts.size());
    nz_sc.reserve(scalars.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        if (!fr_is_zero(scalars[i]) && !pts[i].infinity) {
            nz_pts.push_back(pts[i]);
            nz_sc.push_back(scalars[i]);
        }
    }
    if (nz_pts.empty()) return g1_infinity();
    return g1_msm(nz_pts, nz_sc);
}

void append_pok2_bytes(UnitByteWriter& w, const UnitBatchPoK2BaseProof& p) {
    const auto b = p.serialize();
    w.write_bytes(b.data(), b.size());
}

void append_schnorr_h_bytes(UnitByteWriter& w, const UnitSchnorrHProof& p) {
    const auto b = p.serialize();
    w.write_bytes(b.data(), b.size());
}

void append_pedersen_mul_bytes(UnitByteWriter& w, const UnitPedersenMulProof& p) {
    const auto b = p.serialize();
    w.write_bytes(b.data(), b.size());
}

UnitScalarOpening commit_zk_scalar(UnitProverBackend& backend,
                                   const std::string& tag,
                                   const UnitFr& value) {
    UnitScopedTimer timer(backend.timing(), kCatCommit);
    const UnitProverContext& c = backend.ctx();
    UnitScalarOpening out{};
    out.value = value;
    out.blinder = unit_zk_nonce_fr(backend.blinding_key(), tag, backend.transcript_mut(), 0U);
    out.commit = unit_scalar_commit(value, out.blinder, c.U_ipa, c.H_blind);
    return out;
}

UnitFr eval_view_mle_gpu(const UnitProverBackend& backend,
                         std::uint32_t tid,
                         const UnitResolvedViewOpening& res) {
    if (fr_is_zero(res.scale)) {
        return res.addend;
    }
    const UnitTensorMeta& m = backend.meta(tid);
    const FrTensor& w = backend.witness(tid);
    const UnitFr raw = unit_eval_tensor_mle_gpu(w, m.phys_rows, m.phys_cols, res.p_col, res.p_row);
    return fr_add(fr_mul(res.scale, raw), res.addend);
}

void prove_blind_claim_view_gpu(UnitProverBackend& backend,
                                const std::string& prefix,
                                const std::array<std::uint8_t, 48>& view48,
                                std::uint32_t tid,
                                const UnitResolvedViewOpening& res,
                                const UnitScalarOpening& open_view,
                                UnitByteWriter& payload_w) {
    UnitScopedTimer timer(backend.timing(), kCatOpening);
    const UnitProverContext& c = backend.ctx();
    if (fr_is_zero(res.scale)) {
        const UnitG1Affine D = g1_linear_comb_cpu(
            {open_view.commit, c.U_ipa}, {fr_one(), fr_neg(res.addend)});
        const UnitSchnorrHProof sch = unit_zk_prove_schnorr_h(
            backend.transcript_mut(), backend.blinding_key(), prefix + ".deg0",
            D, open_view.blinder, c.H_blind);
        append_schnorr_h_bytes(payload_w, sch);
        return;
    }
    UnitG1Affine C_raw = open_view.commit;
    UnitFr gamma_raw = open_view.blinder;
    if (res.scale != fr_one() || !fr_is_zero(res.addend)) {
        const UnitFr inv_s = fr_inv(res.scale);
        C_raw = g1_linear_comb_cpu(
            {open_view.commit, c.U_ipa}, {inv_s, fr_neg(fr_mul(inv_s, res.addend))});
        gamma_raw = fr_mul(inv_s, open_view.blinder);
    }
    const UnitIpaProof open = backend.prove_ipa_blind_claim_registered_bytes(
        prefix, view48.data(), view48.size(), tid, res.p_col, res.p_row, C_raw, gamma_raw);
    append_ipa_bytes(payload_w, open);
}

UnitZkMaskPoly sample_and_commit_mask_gpu(UnitProverBackend& backend,
                                          const std::string& tag,
                                          UnitMaskKind kind,
                                          std::uint32_t num_vars,
                                          std::uint32_t degree,
                                          const std::vector<UnitFr>& eq_u) {
    UnitScopedTimer timer(backend.timing(), kCatCommit);
    const std::string& sk = backend.blinding_key();
    const UnitTranscript& fs = backend.transcript_mut();
    const UnitProverContext& c = backend.ctx();
    const std::size_t M = UnitZkMaskPoly::coeff_count(num_vars, degree);
    if (kind == UnitMaskKind::EqWeighted && eq_u.size() != num_vars) {
        throw UnitProofError("ERR_BOUNDS", "EqWeighted UnitZkMaskPoly eq_u length mismatch");
    }
    const std::size_t M_pad = UnitZkMaskPoly::padded_size(num_vars, degree);
    if (c.G_col.size < M_pad) {
        throw UnitProofError("ERR_BOUNDS", "G_col shorter than UnitZkMaskPoly padded_size");
    }
    std::vector<UnitFr> coeffs(M);
    for (std::size_t j = 0; j < M; ++j) {
        coeffs[j] = unit_zk_nonce_fr(sk, "zk-mask-c|" + tag, fs, static_cast<std::uint32_t>(j));
    }
    const UnitFr blinder =
        unit_zk_nonce_fr(sk, "zk-mask-b|" + tag, fs, static_cast<std::uint32_t>(M));

    UnitZkMaskPoly poly{};
    poly.kind = kind;
    poly.num_vars = num_vars;
    poly.degree = degree;
    poly.coeffs = std::move(coeffs);
    poly.eq_u = (kind == UnitMaskKind::EqWeighted) ? eq_u : std::vector<UnitFr>{};
    poly.blinder = blinder;
    poly.fixed_sum = poly.coeffs[0];
    poly.bound_rounds = 0U;
    poly.commit = unit_commit_vec_blinded_gpu(c.G_col, c.H_blind, poly.coeffs, blinder);
    return poly;
}

void prove_mask_combined_opening_cpu(UnitProverBackend& backend,
                                     const std::string& prefix,
                                     const UnitZkMaskPoly& mask,
                                     const UnitScalarOpening& open_h,
                                     const UnitScalarOpening& open_gr,
                                     const std::vector<UnitFr>& r,
                                     UnitByteWriter& payload_w) {
    UnitScopedTimer timer(backend.timing(), kCatOpening);
    UnitTranscript& fs = backend.transcript_mut();
    const UnitProverContext& c = backend.ctx();
    const std::vector<UnitFr> etas = fs.challenge(prefix + ".eta", 2U);
    const UnitFr& eta1 = etas[0];
    const UnitFr& eta2 = etas[1];
    const std::vector<UnitFr> wh =
        UnitZkMaskPoly::weights_h(mask.kind, mask.num_vars, mask.degree, mask.eq_u);
    const std::vector<UnitFr> wr =
        UnitZkMaskPoly::weights_r(mask.num_vars, mask.degree, r);
    const std::vector<UnitFr> wcomb = UnitZkMaskPoly::combine_weights(eta1, wh, eta2, wr);
    const UnitG1Affine C_comb =
        g1_linear_comb_cpu({open_h.commit, open_gr.commit}, {eta1, eta2});
    const UnitFr gamma_comb =
        fr_add(fr_mul(eta1, open_h.blinder), fr_mul(eta2, open_gr.blinder));
    const std::vector<UnitFr> padded = mask.padded_coeffs();
    static const char kMaskTag[] = "zk.mask.poly";
    const UnitIpaProof open_m = unit_ipa_prove_blind_claim_vec_gpu(
        fs, backend.blinding_key(), prefix + ".open",
        reinterpret_cast<const std::uint8_t*>(kMaskTag), sizeof(kMaskTag) - 1U,
        padded, mask.blinder, wcomb, C_comb, gamma_comb,
        c.G_col, c.U_ipa, c.H_blind);
    append_ipa_bytes(payload_w, open_m);
}

// ---- Core Body Provers (shared by top-level and nested REC_RESCALE) ----

void prove_affine_body_v13_gpu(UnitProverBackend& backend,
                               const std::string& prefix,
                               std::uint32_t M,
                               std::uint32_t N,
                               const UnitFr& const_term,
                               const std::vector<UnitAffineTermSpec>& terms,
                               UnitByteWriter& payload_w) {
    if (M == 0U || N == 0U || terms.empty()) {
        throw UnitProofError("ERR_BOUNDS", "invalid affine body parameters");
    }
    const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
    const std::uint32_t d_c = unit_log2_pow2(Np);
    const std::uint32_t d_r = unit_log2_pow2(Mp);
    const std::uint16_t tc = static_cast<std::uint16_t>(terms.size());

    payload_w.write_u32(M);
    payload_w.write_u32(N);
    payload_w.write_u16(tc);
    payload_w.write_u16(0U);
    payload_w.write_fr(const_term);
    for (const auto& t : terms) {
        payload_w.write_fr(t.coeff);
        t.view.serialize(payload_w);
    }

    UnitByteWriter meta_w;
    meta_w.write_u32(M);
    meta_w.write_u32(N);
    meta_w.write_u16(tc);
    meta_w.write_fr(const_term);
    backend.absorb(prefix + "aff.meta", meta_w.buf.data(), meta_w.buf.size());

    std::vector<std::array<std::uint8_t, 48>> v48s(tc);
    std::size_t priv_count = 0U;
    for (std::uint16_t i = 0; i < tc; ++i) {
        v48s[i] = terms[i].view.encode48();
        UnitByteWriter tw;
        tw.write_fr(terms[i].coeff);
        tw.write_bytes(v48s[i].data(), v48s[i].size());
        backend.absorb(prefix + "aff.term." + std::to_string(i), tw.buf.data(), tw.buf.size());
        if (!terms[i].view.is_public_sentinel()) ++priv_count;
    }

    const std::vector<UnitFr> u = backend.challenge(prefix + "aff.u", d_c + d_r);
    const std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());

    const UnitPublicTables& tables = UnitPublicTables::get();
    const UnitEvalContext& ectx = backend.eval_ctx();
    const UnitProverContext& c = backend.ctx();

    const UnitFr chi_D = fr_mul(unit_eval_prefix_indicator(M, u_r),
                                unit_eval_prefix_indicator(N, u_c));
    UnitFr pub_acc = fr_mul(const_term, chi_D);
    UnitFr total_acc = pub_acc;

    std::vector<UnitResolvedViewOpening> priv_res;
    std::vector<UnitScalarOpening> priv_openings;
    std::vector<std::uint16_t> priv_term_idx;
    priv_res.reserve(priv_count);
    priv_openings.reserve(priv_count);
    priv_term_idx.reserve(priv_count);

    for (std::uint16_t i = 0; i < tc; ++i) {
        if (terms[i].view.is_public_sentinel()) {
            const UnitFr v_pub = unit_eval_public_sentinel_ctx(
                tables, ectx, terms[i].view.tensor_id, M, N, u_c, u_r);
            pub_acc = fr_add(pub_acc, fr_mul(terms[i].coeff, v_pub));
            total_acc = fr_add(total_acc, fr_mul(terms[i].coeff, v_pub));
        } else {
            const UnitTensorMeta& m = backend.meta(terms[i].view.tensor_id);
            const UnitResolvedViewOpening res =
                unit_resolve_view_opening_ctx(terms[i].view, m, M, N, u_c, u_r, ectx);
            const UnitFr v_i = eval_view_mle_gpu(backend, terms[i].view.tensor_id, res);
            total_acc = fr_add(total_acc, fr_mul(terms[i].coeff, v_i));
            priv_res.push_back(res);
            priv_openings.push_back(
                commit_zk_scalar(backend, prefix + "aff.t." + std::to_string(i), v_i));
            priv_term_idx.push_back(i);
        }
    }
    if (!fr_is_zero(total_acc)) {
        throw UnitProofError("ERR_AFFINE_MISMATCH",
                             "prover self-check failed in prove_affine_body_v13_gpu");
    }
    if (priv_count == 0U) return;

    for (const auto& op : priv_openings) payload_w.write_g1(op.commit);
    const UnitBatchPoK2BaseProof pok = unit_zk_prove_batch_pok2(
        backend.transcript_mut(), backend.blinding_key(), prefix + "aff.pok",
        priv_openings, c.U_ipa, c.H_blind);
    append_pok2_bytes(payload_w, pok);

    std::vector<UnitG1Affine> lin_pts;
    std::vector<UnitFr> lin_sc;
    lin_pts.reserve(priv_count + 1U);
    lin_sc.reserve(priv_count + 1U);
    UnitFr delta = fr_zero();
    for (std::size_t pi = 0; pi < priv_count; ++pi) {
        const std::uint16_t i = priv_term_idx[pi];
        prove_blind_claim_view_gpu(backend, prefix + "aff.t." + std::to_string(i),
                                   v48s[i], terms[i].view.tensor_id, priv_res[pi],
                                   priv_openings[pi], payload_w);
        lin_pts.push_back(priv_openings[pi].commit);
        lin_sc.push_back(terms[i].coeff);
        delta = fr_add(delta, fr_mul(terms[i].coeff, priv_openings[pi].blinder));
    }
    if (!fr_is_zero(pub_acc)) {
        lin_pts.push_back(c.U_ipa);
        lin_sc.push_back(pub_acc);
    }
    const UnitG1Affine D = g1_linear_comb_cpu(lin_pts, lin_sc);
    const UnitSchnorrHProof sch = unit_zk_prove_schnorr_h(
        backend.transcript_mut(), backend.blinding_key(), prefix + "aff.lin",
        D, delta, c.H_blind);
    append_schnorr_h_bytes(payload_w, sch);
}

void prove_affine_body_gpu(UnitProverBackend& backend,
                           const std::string& prefix,
                           std::uint32_t M,
                           std::uint32_t N,
                           const UnitFr& const_term,
                           const std::vector<UnitAffineTermSpec>& terms,
                           UnitByteWriter& payload_w) {
    if (backend.is_zk_masked()) {
        prove_affine_body_v13_gpu(backend, prefix, M, N, const_term, terms, payload_w);
        return;
    }
    if (M == 0U || N == 0U || terms.empty()) {
        throw UnitProofError("ERR_BOUNDS", "invalid affine body parameters");
    }
    const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
    const std::uint32_t d_c = unit_log2_pow2(Np);
    const std::uint32_t d_r = unit_log2_pow2(Mp);
    const std::uint16_t tc = static_cast<std::uint16_t>(terms.size());

    payload_w.write_u32(M);
    payload_w.write_u32(N);
    payload_w.write_u16(tc);
    payload_w.write_u16(0U);
    payload_w.write_fr(const_term);
    for (const auto& t : terms) {
        payload_w.write_fr(t.coeff);
        t.view.serialize(payload_w);
    }

    UnitByteWriter meta_w;
    meta_w.write_u32(M);
    meta_w.write_u32(N);
    meta_w.write_u16(tc);
    meta_w.write_fr(const_term);
    backend.absorb(prefix + "aff.meta", meta_w.buf.data(), meta_w.buf.size());

    std::vector<std::array<std::uint8_t, 48>> v48s(tc);
    for (std::uint16_t i = 0; i < tc; ++i) {
        v48s[i] = terms[i].view.encode48();
        UnitByteWriter tw;
        tw.write_fr(terms[i].coeff);
        tw.write_bytes(v48s[i].data(), v48s[i].size());
        backend.absorb(prefix + "aff.term." + std::to_string(i), tw.buf.data(), tw.buf.size());
    }

    const std::vector<UnitFr> u = backend.challenge(prefix + "aff.u", d_c + d_r);
    const std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());

    const UnitPublicTables& tables = UnitPublicTables::get();
    const UnitEvalContext& ectx = backend.eval_ctx();
    UnitFr acc = fr_zero();
    for (std::uint16_t i = 0; i < tc; ++i) {
        UnitFr v_i{};
        if (terms[i].view.is_public_sentinel()) {
            v_i = unit_eval_public_sentinel_ctx(
                tables, ectx, terms[i].view.tensor_id, M, N, u_c, u_r);
        } else {
            const UnitTensorMeta& m = backend.meta(terms[i].view.tensor_id);
            const UnitResolvedViewOpening res = unit_resolve_view_opening_ctx(
                terms[i].view, m, M, N, u_c, u_r, ectx);
            const UnitIpaProof open = backend.prove_ipa_registered(
                prefix + "aff.t." + std::to_string(i), terms[i].view, res.p_col, res.p_row);
            append_ipa_bytes(payload_w, open);
            v_i = fr_add(fr_mul(res.scale, open.claim), res.addend);
        }
        acc = fr_add(acc, fr_mul(terms[i].coeff, v_i));
    }
    const UnitFr chi_D = fr_mul(unit_eval_prefix_indicator(M, u_r),
                                unit_eval_prefix_indicator(N, u_c));
    acc = fr_add(acc, fr_mul(const_term, chi_D));
    if (!fr_is_zero(acc)) {
        throw UnitProofError("ERR_AFFINE_MISMATCH",
                             "prover self-check failed in prove_affine_body_gpu");
    }
}

// Shared two-phase cubic lookup sumcheck prover (exact VLUNIT v1.0 Section 6.3/7.3).
struct LookupSumcheckOut {
    std::vector<std::array<UnitFr, 4>> rounds;
    UnitFr final_claim{};
    std::array<UnitFr, 5> terminal{};
    std::vector<UnitFr> v_full;
    std::vector<UnitFr> v2;
};

LookupSumcheckOut run_lookup_sumcheck_gpu(UnitProverBackend& backend,
                                          const std::string& round_prefix,
                                          const FrTensor& A_init,
                                          const FrTensor& S_init,
                                          const FrTensor& B_init,
                                          const FrTensor& T_init,
                                          const FrTensor& m_init,
                                          const UnitFr& alpha,
                                          const UnitFr& beta,
                                          const std::vector<UnitFr>& u,
                                          UnitZkMaskPoly* mask_opt = nullptr,
                                          const UnitFr* rho_opt = nullptr,
                                          const UnitFr* masked_s0_opt = nullptr) {
    UnitScopedTimer timer(backend.timing(), kCatLookup);
    const uint D = A_init.size;
    const uint N = B_init.size;
    if (!unit_is_pow2(D) || !unit_is_pow2(N) || N < 2U || D < N ||
        D > kUnitMaxPhysElems || S_init.size != D || T_init.size != N ||
        m_init.size != N) {
        throw UnitProofError("ERR_BOUNDS",
                             "run_lookup_sumcheck_gpu operand size/domain mismatch");
    }
    const uint K = unit_log2_pow2(D);
    const uint n = unit_log2_pow2(N);
    if (u.size() != K) {
        throw UnitProofError("ERR_BOUNDS",
                             "run_lookup_sumcheck_gpu challenge length u.size() != K");
    }
    const uint d1 = K - n;
    const uint d2 = n;

    const UnitFr alpha_sq_init = fr_sqr(alpha);
    const UnitFr init_claim =
        (mask_opt != nullptr && masked_s0_opt != nullptr)
            ? *masked_s0_opt
            : fr_add(alpha, alpha_sq_init);
    if (mask_opt == nullptr) {
        backend.absorb_fr(round_prefix + "init-claim", init_claim);
    }

    const UnitFr inv_ratio = fr_mul(fr_from_u64(N), fr_inv(fr_from_u64(D)));
    const UnitFr two_inv = fr_inv(fr_from_u64(2ULL));
    const UnitFr one = fr_one();

    const FrTensor eq_levels = build_eq_levels_gpu(u);

    // Ping-pong buffers for A, S (size D -> D/2 -> ... -> 1) and B, T, m (size N -> ... -> 1).
    std::unique_ptr<FrTensor> A0 = unit_clone_fr_tensor_checked(A_init);
    std::unique_ptr<FrTensor> S0 = unit_clone_fr_tensor_checked(S_init);
    FrTensor A1(std::max<uint>(1U, D >> 1));
    FrTensor S1(std::max<uint>(1U, D >> 1));
    Fr_t* A_cur = A0->gpu_data;
    Fr_t* S_cur = S0->gpu_data;
    Fr_t* A_nxt = A1.gpu_data;
    Fr_t* S_nxt = S1.gpu_data;

    std::unique_ptr<FrTensor> B0 = unit_clone_fr_tensor_checked(B_init);
    std::unique_ptr<FrTensor> T0 = unit_clone_fr_tensor_checked(T_init);
    std::unique_ptr<FrTensor> m0 = unit_clone_fr_tensor_checked(m_init);
    FrTensor B1(std::max<uint>(1U, N >> 1));
    FrTensor T1(std::max<uint>(1U, N >> 1));
    FrTensor m1(std::max<uint>(1U, N >> 1));
    Fr_t* B_cur = B0->gpu_data;
    Fr_t* T_cur = T0->gpu_data;
    Fr_t* m_cur = m0->gpu_data;
    Fr_t* B_nxt = B1.gpu_data;
    Fr_t* T_nxt = T1.gpu_data;
    Fr_t* m_nxt = m1.gpu_data;

    FrTensor partials(kMaxRedBlocks * 8U);
    std::vector<Fr_t> h_part(kMaxRedBlocks * 8U);
    const Fr_t beta_fr = unit_fr_to_fr(beta);

    LookupSumcheckOut out{};
    out.rounds.resize(K);
    std::vector<UnitFr> v1(d1);
    out.v2.resize(d2);

    UnitFr alpha_cur = alpha;
    UnitFr alpha_sq_cur = alpha_sq_init;
    UnitFr cur_claim = init_claim;

    // Phase 1: d1 = K - n rounds reducing A, S from size D down to N.
    if (d1 > 0U) {
        const UnitFr dot_bm = dot_product_gpu(B_cur, m_cur, N);
        UnitFr C_cur = fr_sub(alpha_sq_init, dot_bm);
        uint cur_sz = D;
        for (uint i = 0; i < d1; ++i) {
            const uint H = cur_sz >> 1;
            const uint u_idx = K - 1U - i;
            const UnitFr u_bit = u[u_idx];
            const uint blocks = std::min<uint>(kMaxRedBlocks, rp_grid(H, kRedBlock));
            lookup_phase1_reduce_kernel<<<blocks, kRedBlock>>>(
                A_cur, S_cur, eq_levels.gpu_data + (H - 1U), beta_fr, H, partials.gpu_data);
            check_rp_cuda(cudaGetLastError(), "lu_p1 reduce launch");
            check_rp_cuda(cudaDeviceSynchronize(), "lu_p1 reduce sync");
            check_rp_cuda(cudaMemcpy(h_part.data(), partials.gpu_data,
                                     sizeof(Fr_t) * blocks * 5U, cudaMemcpyDeviceToHost),
                          "lu_p1 reduce copy");
            UnitFr sum[5] = {fr_zero(), fr_zero(), fr_zero(), fr_zero(), fr_zero()};
            for (uint b = 0; b < blocks; ++b) {
                for (int k = 0; k < 5; ++k) {
                    sum[k] = fr_add(sum[k], fr_to_unit_fr(h_part[5U * b + k]));
                }
            }
            const UnitFr q0 = fr_mul(alpha_cur, sum[0]);
            const UnitFr q1 = fr_mul(alpha_cur, sum[1]);
            const UnitFr q2 = fr_mul(alpha_cur, sum[2]);
            const UnitFr p1_0 = sum[3];
            const UnitFr p1_1 = sum[4];
            const UnitFr e0 = fr_sub(one, u_bit);
            const UnitFr e1 = fr_sub(fr_add(u_bit, u_bit), one);
            const UnitFr half_C = fr_mul(C_cur, two_inv);

            out.rounds[i][0] = fr_add(fr_add(fr_mul(e0, q0), p1_0), half_C);
            out.rounds[i][1] = fr_add(fr_add(fr_mul(e0, q1), fr_mul(e1, q0)), p1_1);
            out.rounds[i][2] = fr_add(fr_mul(e0, q2), fr_mul(e1, q1));
            out.rounds[i][3] = fr_mul(e1, q2);
            if (mask_opt != nullptr && rho_opt != nullptr) {
                const std::vector<UnitFr> mr = mask_opt->round_poly(i);
                for (int k = 0; k < 4; ++k) {
                    out.rounds[i][k] = fr_add(out.rounds[i][k], fr_mul(*rho_opt, mr[k]));
                }
            }

            const UnitFr p0 = out.rounds[i][0];
            const UnitFr p1 = fr_add(fr_add(out.rounds[i][0], out.rounds[i][1]),
                                     fr_add(out.rounds[i][2], out.rounds[i][3]));
            if (cur_claim != fr_add(p0, p1)) {
                throw UnitProofError("ERR_SUMCHECK_ROUND",
                                     "lookup phase1 prover self-check failed at round " +
                                         std::to_string(i));
            }

            const std::vector<UnitFr> rv(out.rounds[i].begin(), out.rounds[i].end());
            backend.absorb_fr_vec(round_prefix + "round." + std::to_string(i), rv);
            const UnitFr ch = backend.challenge_one(round_prefix + "v." + std::to_string(i));
            v1[d1 - 1U - i] = ch;
            if (mask_opt != nullptr) mask_opt->bind_round(i, ch);

            cur_claim = fr_add(out.rounds[i][0],
                               fr_mul(ch, fr_add(out.rounds[i][1],
                                                 fr_mul(ch, fr_add(out.rounds[i][2],
                                                                   fr_mul(ch, out.rounds[i][3]))))));
            const UnitFr eq_step =
                fr_add(fr_mul(fr_sub(one, u_bit), fr_sub(one, ch)), fr_mul(u_bit, ch));
            alpha_cur = fr_mul(alpha_cur, eq_step);
            C_cur = half_C;

            fold_pair_kernel<<<rp_grid(H), 256>>>(A_cur, S_cur, A_nxt, S_nxt,
                                                  unit_fr_to_fr(ch), H);
            check_rp_cuda(cudaGetLastError(), "lu_p1 fold launch");
            check_rp_cuda(cudaDeviceSynchronize(), "lu_p1 fold sync");
            std::swap(A_cur, A_nxt);
            std::swap(S_cur, S_nxt);
            cur_sz = H;
        }
    }

    // Phase 2: d2 = n rounds reducing A, S, B, T, m from size N down to 1.
    uint cur_n = N;
    for (uint r = 0; r < d2; ++r) {
        const uint i = d1 + r;
        const uint H = cur_n >> 1;
        const uint u_idx = n - 1U - r;
        const UnitFr u_bit = u[u_idx];
        const UnitFr coef_B = fr_mul(inv_ratio, alpha_sq_cur);
        const uint blocks = std::min<uint>(kMaxRedBlocks, rp_grid(H, kRedBlock));
        lookup_phase2_reduce_kernel<<<blocks, kRedBlock>>>(
            A_cur, S_cur, B_cur, T_cur, m_cur,
            eq_levels.gpu_data + (H - 1U),
            unit_fr_to_fr(alpha_cur), unit_fr_to_fr(coef_B), beta_fr,
            H, partials.gpu_data);
        check_rp_cuda(cudaGetLastError(), "lu_p2 reduce launch");
        check_rp_cuda(cudaDeviceSynchronize(), "lu_p2 reduce sync");
        check_rp_cuda(cudaMemcpy(h_part.data(), partials.gpu_data,
                                 sizeof(Fr_t) * blocks * 8U, cudaMemcpyDeviceToHost),
                      "lu_p2 reduce copy");
        UnitFr sum[8];
        for (int k = 0; k < 8; ++k) sum[k] = fr_zero();
        for (uint b = 0; b < blocks; ++b) {
            for (int k = 0; k < 8; ++k) {
                sum[k] = fr_add(sum[k], fr_to_unit_fr(h_part[8U * b + k]));
            }
        }
        const UnitFr q0 = sum[0], q1 = sum[1], q2 = sum[2];
        const UnitFr p1_0 = sum[3], p1_1 = sum[4];
        const UnitFr p2_0 = sum[5], p2_1 = sum[6], p2_2 = sum[7];
        const UnitFr e0 = fr_sub(one, u_bit);
        const UnitFr e1 = fr_sub(fr_add(u_bit, u_bit), one);

        out.rounds[i][0] = fr_sub(fr_add(fr_mul(e0, q0), p1_0), fr_mul(inv_ratio, p2_0));
        out.rounds[i][1] = fr_sub(fr_add(fr_add(fr_mul(e0, q1), fr_mul(e1, q0)), p1_1),
                                  fr_mul(inv_ratio, p2_1));
        out.rounds[i][2] = fr_sub(fr_add(fr_mul(e0, q2), fr_mul(e1, q1)),
                                  fr_mul(inv_ratio, p2_2));
        out.rounds[i][3] = fr_mul(e1, q2);
        if (mask_opt != nullptr && rho_opt != nullptr) {
            const std::vector<UnitFr> mr = mask_opt->round_poly(i);
            for (int k = 0; k < 4; ++k) {
                out.rounds[i][k] = fr_add(out.rounds[i][k], fr_mul(*rho_opt, mr[k]));
            }
        }

        const UnitFr p0 = out.rounds[i][0];
        const UnitFr p1 = fr_add(fr_add(out.rounds[i][0], out.rounds[i][1]),
                                 fr_add(out.rounds[i][2], out.rounds[i][3]));
        if (cur_claim != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "lookup phase2 prover self-check failed at round " +
                                     std::to_string(i));
        }

        const std::vector<UnitFr> rv(out.rounds[i].begin(), out.rounds[i].end());
        backend.absorb_fr_vec(round_prefix + "round." + std::to_string(i), rv);
        const UnitFr ch = backend.challenge_one(round_prefix + "v." + std::to_string(i));
        out.v2[d2 - 1U - r] = ch;
        if (mask_opt != nullptr) mask_opt->bind_round(i, ch);

        cur_claim = fr_add(out.rounds[i][0],
                           fr_mul(ch, fr_add(out.rounds[i][1],
                                             fr_mul(ch, fr_add(out.rounds[i][2],
                                                               fr_mul(ch, out.rounds[i][3]))))));
        const UnitFr eq_step =
            fr_add(fr_mul(fr_sub(one, u_bit), fr_sub(one, ch)), fr_mul(u_bit, ch));
        alpha_cur = fr_mul(alpha_cur, eq_step);
        alpha_sq_cur = fr_mul(alpha_sq_cur, eq_step);

        fold_quint_kernel<<<rp_grid(H), 256>>>(
            A_cur, S_cur, B_cur, T_cur, m_cur,
            A_nxt, S_nxt, B_nxt, T_nxt, m_nxt,
            unit_fr_to_fr(ch), H);
        check_rp_cuda(cudaGetLastError(), "lu_p2 fold launch");
        check_rp_cuda(cudaDeviceSynchronize(), "lu_p2 fold sync");
        std::swap(A_cur, A_nxt);
        std::swap(S_cur, S_nxt);
        std::swap(B_cur, B_nxt);
        std::swap(T_cur, T_nxt);
        std::swap(m_cur, m_nxt);
        cur_n = H;
    }

    Fr_t t_h[5];
    check_rp_cuda(cudaMemcpy(&t_h[0], A_cur, sizeof(Fr_t), cudaMemcpyDeviceToHost), "lu term A");
    check_rp_cuda(cudaMemcpy(&t_h[1], S_cur, sizeof(Fr_t), cudaMemcpyDeviceToHost), "lu term S");
    check_rp_cuda(cudaMemcpy(&t_h[2], B_cur, sizeof(Fr_t), cudaMemcpyDeviceToHost), "lu term B");
    check_rp_cuda(cudaMemcpy(&t_h[3], T_cur, sizeof(Fr_t), cudaMemcpyDeviceToHost), "lu term T");
    check_rp_cuda(cudaMemcpy(&t_h[4], m_cur, sizeof(Fr_t), cudaMemcpyDeviceToHost), "lu term m");
    for (int k = 0; k < 5; ++k) out.terminal[k] = fr_to_unit_fr(t_h[k]);
    out.final_claim = cur_claim;

    if (mask_opt != nullptr) {
        backend.absorb_fr(round_prefix + "sf", out.final_claim);
    } else {
        const std::vector<UnitFr> term_vec(out.terminal.begin(), out.terminal.end());
        backend.absorb_fr_vec(round_prefix + "terminal", term_vec);
        backend.absorb_fr(round_prefix + "final-claim", out.final_claim);
    }

    out.v_full.reserve(K);
    out.v_full.insert(out.v_full.end(), out.v2.begin(), out.v2.end());
    out.v_full.insert(out.v_full.end(), v1.begin(), v1.end());
    return out;
}

void prove_lookup_range_body_v13_gpu(UnitProverBackend& backend,
                                     std::uint32_t seq_idx,
                                     std::uint32_t sub_id,
                                     const std::string& prefix,
                                     std::uint32_t query_D,
                                     std::uint32_t table_N,
                                     std::int32_t table_low,
                                     const UnitTensorView& query_view,
                                     const UnitTensorView& mult_view,
                                     UnitByteWriter& payload_w) {
    query_view.validate_syntax();
    mult_view.validate_syntax();
    if (!unit_is_pow2(query_D) || !unit_is_pow2(table_N) ||
        table_N < 2U || query_D < table_N || query_D > kUnitMaxPhysElems ||
        query_view.is_public_sentinel() || mult_view.is_public_sentinel()) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "invalid lookup range domain or operand view");
    }
    if (mult_view.view_mode != kViewDirect || mult_view.is_transposed()) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "lookup range mult_view must be non-transposed VIEW_DIRECT");
    }
    const UnitTensorMeta& m_meta_check = backend.meta(mult_view.tensor_id);
    const FrTensor& m_vec = backend.witness(mult_view.tensor_id);
    const std::uint64_t m_phys =
        static_cast<std::uint64_t>(m_meta_check.phys_rows) * m_meta_check.phys_cols;
    if (m_meta_check.logical_rows != 1U || m_meta_check.logical_cols != table_N ||
        m_phys != table_N || m_vec.size != table_N) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "lookup range multiplicity witness shape/size != table_N");
    }
    const std::uint32_t K = unit_log2_pow2(query_D);
    const std::uint32_t n = unit_log2_pow2(table_N);
    const std::uint32_t inv_c = std::min<std::uint32_t>(query_D, kUnitMaxPhysCols);
    const std::uint32_t inv_r = query_D / inv_c;
    const std::uint32_t d_inv_c = unit_log2_pow2(inv_c);
    const UnitProverContext& c = backend.ctx();
    UnitTranscript& fs = backend.transcript_mut();
    const std::string& sk = backend.blinding_key();

    const auto vq48 = query_view.encode48();
    const auto vm48 = mult_view.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(query_D);
    meta_w.write_u32(table_N);
    meta_w.write_i32(table_low);
    meta_w.write_bytes(vq48.data(), vq48.size());
    meta_w.write_bytes(vm48.data(), vm48.size());
    backend.absorb(prefix + "lu.meta", meta_w.buf.data(), meta_w.buf.size());

    const UnitFr beta = backend.challenge_one(prefix + "lu.beta");

    std::unique_ptr<FrTensor> S_flat;
    FrTensor T_vec(table_N);
    std::unique_ptr<FrTensor> B_vec;
    std::unique_ptr<FrTensor> A_vec;
    {
        UnitScopedTimer t_lu(backend.timing(), kCatLookup);
        S_flat = materialize_flat_lookup_query_gpu(backend, query_view, query_D);
        rp_fill_range_table_kernel<<<rp_grid(table_N), 256>>>(T_vec.gpu_data, table_low, table_N);
        check_rp_cuda(cudaGetLastError(), "lu_range fill T launch");
        check_rp_cuda(cudaDeviceSynchronize(), "lu_range fill T sync");
        B_vec = compute_inv_plus_beta_gpu(T_vec, beta, "REC_LOOKUP_RANGE T");
        A_vec = compute_inv_plus_beta_gpu(*S_flat, beta, "REC_LOOKUP_RANGE S");
    }

    std::vector<UnitFr> inv_blinders;
    std::vector<UnitG1Affine> inv_rows;
    {
        UnitScopedTimer t_cm(backend.timing(), kCatCommit);
        inv_rows = backend.commit_inline_rows(seq_idx, sub_id, *A_vec, inv_r, inv_c, &inv_blinders);
    }
    for (std::uint32_t r = 0; r < inv_r; ++r) {
        backend.absorb_g1_aff96(prefix + "lu.inv." + std::to_string(r), inv_rows[r]);
    }

    const UnitFr alpha = backend.challenge_one(prefix + "lu.alpha");
    const std::vector<UnitFr> u = backend.challenge(prefix + "lu.u", K);
    const UnitFr alpha_sq_init = fr_sqr(alpha);
    const UnitFr y_pub = fr_add(alpha, alpha_sq_init);

    UnitZkMaskPoly mask = sample_and_commit_mask_gpu(
        backend, prefix + "lu.mask", UnitMaskKind::Plain, K, 3U, {});
    const UnitScalarOpening open_h =
        commit_zk_scalar(backend, prefix + "lu.h", mask.hypercube_sum());
    backend.absorb_g1_aff96(prefix + "lu.mask.cg", mask.commit);
    const UnitBatchPoK2BaseProof init_pok = unit_zk_prove_batch_pok2(
        fs, sk, prefix + "lu.init.pok", {open_h}, c.U_ipa, c.H_blind);

    const UnitFr rho = backend.challenge_one(prefix + "lu.rho");
    if (fr_is_zero(rho)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "REC_LOOKUP_RANGE rho == 0");
    }
    const UnitFr s_0 = fr_add(y_pub, fr_mul(rho, open_h.value));
    backend.absorb_fr(prefix + "lu.s0", s_0);
    const UnitG1Affine D_0 = g1_linear_comb_cpu({open_h.commit, c.U_ipa}, {rho, fr_sub(y_pub, s_0)});
    const UnitFr delta_0 = fr_mul(rho, open_h.blinder);
    const UnitSchnorrHProof init_lin = unit_zk_prove_schnorr_h(
        fs, sk, prefix + "lu.init.lin", D_0, delta_0, c.H_blind);

    const LookupSumcheckOut sc = run_lookup_sumcheck_gpu(
        backend, prefix + "lu.", *A_vec, *S_flat, *B_vec, T_vec, m_vec,
        alpha, beta, u, &mask, &rho, &s_0);

    const UnitFr g_r = mask.eval_at(sc.v_full);
    const UnitScalarOpening open_gr = commit_zk_scalar(backend, prefix + "lu.gr", g_r);
    const UnitScalarOpening open_A = commit_zk_scalar(backend, prefix + "lu.A", sc.terminal[0]);
    const UnitScalarOpening open_m = commit_zk_scalar(backend, prefix + "lu.m", sc.terminal[4]);
    const UnitScalarOpening open_q = commit_zk_scalar(backend, prefix + "lu.q", sc.terminal[1]);
    const UnitScalarOpening open_AS =
        commit_zk_scalar(backend, prefix + "lu.AS", fr_mul(sc.terminal[0], sc.terminal[1]));

    const UnitBatchPoK2BaseProof term_pok = unit_zk_prove_batch_pok2(
        fs, sk, prefix + "lu.term.pok", {open_gr, open_m}, c.U_ipa, c.H_blind);
    const UnitPedersenMulProof mulp = unit_zk_prove_pedersen_mul(
        fs, sk, prefix + "lu.term.mul", open_A, open_q, open_AS, c.U_ipa, c.H_blind);

    payload_w.write_u32(query_D);
    payload_w.write_u32(table_N);
    payload_w.write_i32(table_low);
    query_view.serialize(payload_w);
    mult_view.serialize(payload_w);
    for (std::uint32_t r = 0; r < inv_r; ++r) payload_w.write_g1(inv_rows[r]);
    payload_w.write_g1(mask.commit);
    payload_w.write_g1(open_h.commit);
    append_pok2_bytes(payload_w, init_pok);
    payload_w.write_fr(s_0);
    append_schnorr_h_bytes(payload_w, init_lin);
    for (std::uint32_t i = 0; i < K; ++i) {
        for (int j = 0; j < 4; ++j) payload_w.write_fr(sc.rounds[i][j]);
    }
    payload_w.write_fr(sc.final_claim);
    payload_w.write_g1(open_gr.commit);
    payload_w.write_g1(open_A.commit);
    payload_w.write_g1(open_m.commit);
    payload_w.write_g1(open_AS.commit);
    payload_w.write_g1(open_q.commit);
    append_pok2_bytes(payload_w, term_pok);
    append_pedersen_mul_bytes(payload_w, mulp);

    prove_mask_combined_opening_cpu(
        backend, prefix + "lu.mask", mask, open_h, open_gr, sc.v_full, payload_w);

    const UnitEvalContext& ectx = backend.eval_ctx();
    const UnitResolvedViewOpening res_q =
        unit_resolve_flat_view_opening_ctx(query_view, backend.meta(query_view.tensor_id),
                                           sc.v_full, ectx);
    const std::vector<UnitFr> p_inv_col(
        sc.v_full.begin(), sc.v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c));
    const std::vector<UnitFr> p_inv_row(
        sc.v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c), sc.v_full.end());
    const UnitResolvedViewOpening res_m =
        unit_resolve_flat_view_opening_ctx(mult_view, backend.meta(mult_view.tensor_id),
                                           sc.v2, ectx);

    prove_blind_claim_view_gpu(backend, prefix + "lu.open.q", vq48, query_view.tensor_id,
                               res_q, open_q, payload_w);
    {
        UnitScopedTimer t_op(backend.timing(), kCatOpening);
        static const char kInlineTag[] = "inline.inv";
        const UnitIpaProof open_inv = backend.prove_ipa_blind_claim_inline(
            prefix + "lu.open.inv", reinterpret_cast<const std::uint8_t*>(kInlineTag),
            sizeof(kInlineTag) - 1U, *A_vec, inv_blinders, inv_r, inv_c,
            p_inv_col, p_inv_row, open_A.commit, open_A.blinder);
        append_ipa_bytes(payload_w, open_inv);
    }
    prove_blind_claim_view_gpu(backend, prefix + "lu.open.m", vm48, mult_view.tensor_id,
                               res_m, open_m, payload_w);

    const UnitLookupTableEval teval = unit_eval_range_table(table_low, table_N, beta, sc.v2);
    const UnitFr a1 = fr_mul(alpha, unit_eval_eq(u, sc.v_full));
    const std::vector<UnitFr> u_low(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(n));
    const UnitFr a2 = fr_mul(alpha_sq_init, unit_eval_eq(u_low, sc.v2));
    const UnitFr r_ratio = fr_mul(fr_from_u64(table_N), fr_inv(fr_from_u64(query_D)));

    const UnitFr c_A = fr_add(fr_mul(a1, beta), fr_one());
    const UnitFr c_m = fr_neg(fr_mul(r_ratio, teval.B_eval));
    const UnitFr c_U = fr_sub(
        fr_mul(fr_mul(fr_mul(r_ratio, a2), teval.B_eval), fr_add(teval.T_eval, beta)),
        sc.final_claim);
    const UnitG1Affine D_f = g1_linear_comb_cpu(
        {open_AS.commit, open_A.commit, open_m.commit, open_gr.commit, c.U_ipa},
        {a1, c_A, c_m, rho, c_U});
    const UnitFr delta_f = fr_add(
        fr_add(fr_mul(a1, open_AS.blinder), fr_mul(c_A, open_A.blinder)),
        fr_add(fr_mul(c_m, open_m.blinder), fr_mul(rho, open_gr.blinder)));
    const UnitSchnorrHProof term_lin = unit_zk_prove_schnorr_h(
        fs, sk, prefix + "lu.term.lin", D_f, delta_f, c.H_blind);
    append_schnorr_h_bytes(payload_w, term_lin);
}

void prove_lookup_range_body_gpu(UnitProverBackend& backend,
                                 std::uint32_t seq_idx,
                                 std::uint32_t sub_id,
                                 const std::string& prefix,
                                 std::uint32_t query_D,
                                 std::uint32_t table_N,
                                 std::int32_t table_low,
                                 const UnitTensorView& query_view,
                                 const UnitTensorView& mult_view,
                                 UnitByteWriter& payload_w) {
    if (backend.is_zk_masked()) {
        prove_lookup_range_body_v13_gpu(backend, seq_idx, sub_id, prefix, query_D, table_N,
                                        table_low, query_view, mult_view, payload_w);
        return;
    }
    query_view.validate_syntax();
    mult_view.validate_syntax();
    if (!unit_is_pow2(query_D) || !unit_is_pow2(table_N) ||
        table_N < 2U || query_D < table_N || query_D > kUnitMaxPhysElems ||
        query_view.is_public_sentinel() || mult_view.is_public_sentinel()) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "invalid lookup range domain or operand view");
    }
    if (mult_view.view_mode != kViewDirect || mult_view.is_transposed()) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "lookup range mult_view must be non-transposed VIEW_DIRECT");
    }
    const UnitTensorMeta& m_meta_check = backend.meta(mult_view.tensor_id);
    const FrTensor& m_vec = backend.witness(mult_view.tensor_id);
    const std::uint64_t m_phys =
        static_cast<std::uint64_t>(m_meta_check.phys_rows) * m_meta_check.phys_cols;
    if (m_meta_check.logical_rows != 1U || m_meta_check.logical_cols != table_N ||
        m_phys != table_N || m_vec.size != table_N) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "lookup range multiplicity witness shape/size != table_N");
    }
    const std::uint32_t K = unit_log2_pow2(query_D);
    const std::uint32_t inv_c = std::min<std::uint32_t>(query_D, kUnitMaxPhysCols);
    const std::uint32_t inv_r = query_D / inv_c;
    const std::uint32_t d_inv_c = unit_log2_pow2(inv_c);

    const auto vq48 = query_view.encode48();
    const auto vm48 = mult_view.encode48();
    UnitByteWriter meta_w;
    meta_w.write_u32(query_D);
    meta_w.write_u32(table_N);
    meta_w.write_i32(table_low);
    meta_w.write_bytes(vq48.data(), vq48.size());
    meta_w.write_bytes(vm48.data(), vm48.size());
    backend.absorb(prefix + "lu.meta", meta_w.buf.data(), meta_w.buf.size());

    const UnitFr beta = backend.challenge_one(prefix + "lu.beta");

    // Materialize S (size query_D), T (size table_N), compute A = (S+beta)^-1, B = (T+beta)^-1.
    std::unique_ptr<FrTensor> S_flat =
        materialize_flat_lookup_query_gpu(backend, query_view, query_D);
    FrTensor T_vec(table_N);
    rp_fill_range_table_kernel<<<rp_grid(table_N), 256>>>(T_vec.gpu_data, table_low, table_N);
    check_rp_cuda(cudaGetLastError(), "lu_range fill T launch");
    check_rp_cuda(cudaDeviceSynchronize(), "lu_range fill T sync");

    std::unique_ptr<FrTensor> B_vec = compute_inv_plus_beta_gpu(T_vec, beta, "REC_LOOKUP_RANGE T");
    std::unique_ptr<FrTensor> A_vec = compute_inv_plus_beta_gpu(*S_flat, beta, "REC_LOOKUP_RANGE S");

    // Commit inline inv_rows BEFORE alpha and u.
    std::vector<UnitFr> inv_blinders;
    const std::vector<UnitG1Affine> inv_rows =
        backend.commit_inline_rows(seq_idx, sub_id, *A_vec, inv_r, inv_c, &inv_blinders);
    for (std::uint32_t r = 0; r < inv_r; ++r) {
        backend.absorb_g1_aff96(prefix + "lu.inv." + std::to_string(r), inv_rows[r]);
    }

    const UnitFr alpha = backend.challenge_one(prefix + "lu.alpha");
    const std::vector<UnitFr> u = backend.challenge(prefix + "lu.u", K);

    const LookupSumcheckOut sc = run_lookup_sumcheck_gpu(
        backend, prefix + "lu.", *A_vec, *S_flat, *B_vec, T_vec, m_vec, alpha, beta, u);

    // Serialize header, inv_rows, rounds, final_claim, terminal.
    payload_w.write_u32(query_D);
    payload_w.write_u32(table_N);
    payload_w.write_i32(table_low);
    query_view.serialize(payload_w);
    mult_view.serialize(payload_w);
    for (std::uint32_t r = 0; r < inv_r; ++r) payload_w.write_g1(inv_rows[r]);
    for (std::uint32_t i = 0; i < K; ++i) {
        for (int j = 0; j < 4; ++j) payload_w.write_fr(sc.rounds[i][j]);
    }
    payload_w.write_fr(sc.final_claim);
    for (int k = 0; k < 5; ++k) payload_w.write_fr(sc.terminal[k]);

    // Prove 3 IPA openings in exact Section 7.3 order.
    const UnitEvalContext& ectx = backend.eval_ctx();
    const UnitTensorMeta& q_meta = backend.meta(query_view.tensor_id);
    const UnitTensorMeta& m_meta = backend.meta(mult_view.tensor_id);
    const UnitResolvedViewOpening res_q =
        unit_resolve_flat_view_opening_ctx(query_view, q_meta, sc.v_full, ectx);
    const std::vector<UnitFr> p_inv_col(
        sc.v_full.begin(), sc.v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c));
    const std::vector<UnitFr> p_inv_row(
        sc.v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c), sc.v_full.end());
    const UnitResolvedViewOpening res_m =
        unit_resolve_flat_view_opening_ctx(mult_view, m_meta, sc.v2, ectx);

    const UnitIpaProof open_q = backend.prove_ipa_registered(
        prefix + "lu.open.q", query_view, res_q.p_col, res_q.p_row);
    static const char kInlineTag[] = "inline.inv";
    const UnitIpaProof open_inv = backend.prove_ipa_inline_blinded(
        prefix + "lu.open.inv", reinterpret_cast<const std::uint8_t*>(kInlineTag),
        sizeof(kInlineTag) - 1U, *A_vec, inv_blinders, inv_r, inv_c, p_inv_col, p_inv_row);
    const UnitIpaProof open_m = backend.prove_ipa_registered(
        prefix + "lu.open.m", mult_view, res_m.p_col, res_m.p_row);

    append_ipa_bytes(payload_w, open_q);
    append_ipa_bytes(payload_w, open_inv);
    append_ipa_bytes(payload_w, open_m);
}

// Shared unweighted Hadamard sumcheck runner (0x06 REC_HADAMARD & 0x0C REC_MASK_ZERO).
struct HadamardSumcheckOut {
    std::vector<std::array<UnitFr, 3>> rounds;
    UnitFr final_claim{};
    UnitFr term_l{};
    UnitFr term_r{};
    std::vector<UnitFr> v;
};

HadamardSumcheckOut run_hadamard_sumcheck_gpu(UnitProverBackend& backend,
                                              const std::string& prefix,
                                              const FrTensor& L_init,
                                              const FrTensor& R_init,
                                              const std::vector<UnitFr>& u,
                                              const UnitFr& init_claim,
                                              UnitZkMaskPoly* mask_opt = nullptr,
                                              const UnitFr* rho_opt = nullptr) {
    UnitScopedTimer timer(backend.timing(), kCatSumcheck);
    const uint d = static_cast<uint>(u.size());
    if (d == 0U || d > kUnitMaxTotalBits) {
        throw UnitProofError("ERR_BOUNDS", "invalid Hadamard sumcheck dimension");
    }
    const std::uint64_t expected_N = static_cast<std::uint64_t>(1ULL) << d;
    if (static_cast<std::uint64_t>(L_init.size) != expected_N ||
        static_cast<std::uint64_t>(R_init.size) != expected_N) {
        throw UnitProofError("ERR_BOUNDS", "Hadamard sumcheck buffer extent mismatch");
    }
    const uint N = L_init.size;
    const FrTensor eq_levels = build_eq_levels_gpu(u);

    std::unique_ptr<FrTensor> L0 = unit_clone_fr_tensor_checked(L_init);
    std::unique_ptr<FrTensor> R0 = unit_clone_fr_tensor_checked(R_init);
    FrTensor L1(std::max<uint>(1U, N >> 1));
    FrTensor R1(std::max<uint>(1U, N >> 1));
    Fr_t* L_cur = L0->gpu_data;
    Fr_t* R_cur = R0->gpu_data;
    Fr_t* L_nxt = L1.gpu_data;
    Fr_t* R_nxt = R1.gpu_data;

    FrTensor partials(kMaxRedBlocks * 3U);
    std::vector<Fr_t> h_part(kMaxRedBlocks * 3U);

    HadamardSumcheckOut out{};
    out.rounds.resize(d);
    out.v.resize(d);

    UnitFr cur = init_claim;
    const UnitFr one = fr_one();
    uint cur_sz = N;
    for (uint i = 0; i < d; ++i) {
        const uint H = cur_sz >> 1;
        const uint idx = d - 1U - i;
        const uint blocks = std::min<uint>(kMaxRedBlocks, rp_grid(H, kRedBlock));
        hadamard_round_reduce_kernel<<<blocks, kRedBlock>>>(
            L_cur, R_cur, eq_levels.gpu_data + (H - 1U), H, partials.gpu_data);
        check_rp_cuda(cudaGetLastError(), "had reduce launch");
        check_rp_cuda(cudaDeviceSynchronize(), "had reduce sync");
        check_rp_cuda(cudaMemcpy(h_part.data(), partials.gpu_data,
                                 sizeof(Fr_t) * blocks * 3U, cudaMemcpyDeviceToHost),
                      "had reduce copy");
        UnitFr c0 = fr_zero(), c1 = fr_zero(), c2 = fr_zero();
        for (uint b = 0; b < blocks; ++b) {
            c0 = fr_add(c0, fr_to_unit_fr(h_part[3U * b + 0U]));
            c1 = fr_add(c1, fr_to_unit_fr(h_part[3U * b + 1U]));
            c2 = fr_add(c2, fr_to_unit_fr(h_part[3U * b + 2U]));
        }
        if (mask_opt != nullptr && rho_opt != nullptr) {
            const std::vector<UnitFr> mr = mask_opt->round_poly(i);
            c0 = fr_add(c0, fr_mul(*rho_opt, mr[0]));
            c1 = fr_add(c1, fr_mul(*rho_opt, mr[1]));
            c2 = fr_add(c2, fr_mul(*rho_opt, mr[2]));
        }
        out.rounds[i] = {c0, c1, c2};
        const UnitFr q0 = c0;
        const UnitFr q1 = fr_add(fr_add(c0, c1), c2);
        const UnitFr p0 = fr_mul(fr_sub(one, u[idx]), q0);
        const UnitFr p1 = fr_mul(u[idx], q1);
        if (cur != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "Hadamard prover self-check failed at round " +
                                     std::to_string(i));
        }

        const std::vector<UnitFr> rv = {c0, c1, c2};
        backend.absorb_fr_vec(prefix + "round." + std::to_string(i), rv);
        const UnitFr ch = backend.challenge_one(prefix + "v." + std::to_string(i));
        out.v[idx] = ch;
        if (mask_opt != nullptr) mask_opt->bind_round(i, ch);
        cur = fr_add(c0, fr_mul(ch, fr_add(c1, fr_mul(ch, c2))));

        fold_pair_kernel<<<rp_grid(H), 256>>>(L_cur, R_cur, L_nxt, R_nxt,
                                              unit_fr_to_fr(ch), H);
        check_rp_cuda(cudaGetLastError(), "had fold launch");
        check_rp_cuda(cudaDeviceSynchronize(), "had fold sync");
        std::swap(L_cur, L_nxt);
        std::swap(R_cur, R_nxt);
        cur_sz = H;
    }

    Fr_t l_end{}, r_end{};
    check_rp_cuda(cudaMemcpy(&l_end, L_cur, sizeof(Fr_t), cudaMemcpyDeviceToHost), "had term L");
    check_rp_cuda(cudaMemcpy(&r_end, R_cur, sizeof(Fr_t), cudaMemcpyDeviceToHost), "had term R");
    out.term_l = fr_to_unit_fr(l_end);
    out.term_r = fr_to_unit_fr(r_end);

    out.final_claim = cur;
    if (mask_opt != nullptr) {
        backend.absorb_fr(prefix + "sf", out.final_claim);
    } else {
        backend.absorb_fr(prefix + "final-claim", out.final_claim);
    }
    return out;
}

// Adapter bridging `UnitTensorRegistry`'s append-only session transcript to `UnitProverBackend`.
class UnitRegistryProverAdapter : public UnitProverBackend {
   public:
    explicit UnitRegistryProverAdapter(UnitTensorRegistry& reg) : reg_(reg) {}
    const UnitProverContext& ctx() const override { return reg_.ctx(); }
    std::uint32_t batch_size() const override { return reg_.batch_size(); }
    const UnitTensorMeta& meta(std::uint32_t tid) const override {
        return reg_.require_committed(tid).decl.meta;
    }
    const FrTensor& witness(std::uint32_t tid) const override {
        return reg_.require_witness(tid);
    }
    void absorb(const std::string& tag, const std::uint8_t* data, std::size_t len) override {
        reg_.transcript_absorb(tag, data, len);
    }
    void absorb_fr(const std::string& tag, const UnitFr& v) override {
        reg_.transcript_absorb_fr(tag, v);
    }
    void absorb_fr_vec(const std::string& tag, const std::vector<UnitFr>& vs) override {
        reg_.transcript_absorb_fr_vec(tag, vs);
    }
    void absorb_g1_aff96(const std::string& tag, const UnitG1Affine& pt) override {
        reg_.transcript_absorb_g1_aff96(tag, pt);
    }
    std::vector<UnitFr> challenge(const std::string& tag, std::size_t count) override {
        return reg_.transcript_challenge(tag, count);
    }
    UnitFr challenge_one(const std::string& tag) override {
        return reg_.transcript_challenge_one(tag);
    }
    UnitIpaProof prove_ipa_registered(const std::string& prefix,
                                      const UnitTensorView& view,
                                      const std::vector<UnitFr>& p_col,
                                      const std::vector<UnitFr>& p_row) override {
        return reg_.prove_ipa_opening_registered(prefix, view, p_col, p_row);
    }
    UnitIpaProof prove_ipa_inline(const std::string& prefix,
                                  const std::uint8_t* target_bytes,
                                  std::size_t target_len,
                                  const FrTensor& phys_tensor,
                                  uint phys_rows,
                                  uint phys_cols,
                                  const std::vector<UnitFr>& p_col,
                                  const std::vector<UnitFr>& p_row) override {
        return reg_.prove_ipa_opening_inline(prefix, target_bytes, target_len,
                                             phys_tensor, phys_rows, phys_cols, p_col, p_row);
    }

   private:
    UnitTensorRegistry& reg_;
};

}  // namespace

// ---- UnitProverBackend Defaults ----

const verilora_unit::UnitEvalContext& UnitProverBackend::eval_ctx() const {
    static thread_local verilora_unit::UnitEvalContext v10_ctx;
    v10_ctx = verilora_unit::UnitEvalContext::for_v10(batch_size());
    return v10_ctx;
}

verilora_unit::UnitIpaProof UnitProverBackend::prove_ipa_registered_bytes(
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    std::uint32_t tid,
    const std::vector<verilora_unit::UnitFr>& p_col,
    const std::vector<verilora_unit::UnitFr>& p_row) {
    const UnitTensorMeta& m = meta(tid);
    const FrTensor& w = witness(tid);
    const std::vector<UnitFr>* blinders = tensor_blinders(tid);
    if (blinders != nullptr) {
        return prove_ipa_inline_blinded(prefix, target_bytes, target_len, w,
                                        *blinders, m.phys_rows, m.phys_cols, p_col, p_row);
    }
    return prove_ipa_inline(prefix, target_bytes, target_len, w,
                            m.phys_rows, m.phys_cols, p_col, p_row);
}

std::vector<verilora_unit::UnitG1Affine> UnitProverBackend::commit_inline_rows(
    std::uint32_t /*seq_idx*/,
    std::uint32_t /*sub_id*/,
    const FrTensor& phys_tensor,
    uint phys_rows,
    uint phys_cols,
    std::vector<verilora_unit::UnitFr>* blinders_out) const {
    if (blinders_out) blinders_out->clear();
    return unit_commit_rows_gpu(ctx().G_col, phys_tensor, phys_rows, phys_cols);
}

verilora_unit::UnitIpaProof UnitProverBackend::prove_ipa_inline_blinded(
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    const FrTensor& phys_tensor,
    const std::vector<verilora_unit::UnitFr>& /*row_blinders*/,
    uint phys_rows,
    uint phys_cols,
    const std::vector<verilora_unit::UnitFr>& p_col,
    const std::vector<verilora_unit::UnitFr>& p_row) {
    return prove_ipa_inline(prefix, target_bytes, target_len, phys_tensor,
                            phys_rows, phys_cols, p_col, p_row);
}

const std::string& UnitProverBackend::blinding_key() const {
    static const std::string kEmpty;
    return kEmpty;
}

verilora_unit::UnitTranscript& UnitProverBackend::transcript_mut() {
    throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                         "transcript_mut() unsupported by this UnitProverBackend");
}

verilora_unit::UnitIpaProof UnitProverBackend::prove_ipa_blind_claim_registered_bytes(
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    std::uint32_t tid,
    const std::vector<verilora_unit::UnitFr>& p_col,
    const std::vector<verilora_unit::UnitFr>& p_row,
    const verilora_unit::UnitG1Affine& C_claim,
    const verilora_unit::UnitFr& claim_blinder) {
    const UnitTensorMeta& m = meta(tid);
    const FrTensor& w = witness(tid);
    const std::vector<UnitFr>* rb = tensor_blinders(tid);
    if (rb == nullptr) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "blind-claim IPA requires blinded tensor commitments");
    }
    return prove_ipa_blind_claim_inline(prefix, target_bytes, target_len, w, *rb,
                                        m.phys_rows, m.phys_cols, p_col, p_row,
                                        C_claim, claim_blinder);
}

verilora_unit::UnitIpaProof UnitProverBackend::prove_ipa_blind_claim_inline(
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    const FrTensor& phys_tensor,
    const std::vector<verilora_unit::UnitFr>& row_blinders,
    uint phys_rows,
    uint phys_cols,
    const std::vector<verilora_unit::UnitFr>& p_col,
    const std::vector<verilora_unit::UnitFr>& p_row,
    const verilora_unit::UnitG1Affine& C_claim,
    const verilora_unit::UnitFr& claim_blinder) {
    const UnitProverContext& c = ctx();
    return unit_ipa_prove_blind_claim_gpu(
        transcript_mut(), blinding_key(), prefix, target_bytes, target_len,
        phys_tensor, row_blinders, phys_rows, phys_cols, p_col, p_row,
        C_claim, claim_blinder, c.G_col, c.U_ipa, c.H_blind);
}

// ---- UnitStandaloneProverBackend ----

UnitStandaloneProverBackend::UnitStandaloneProverBackend(
    const UnitProverContext& ctx,
    std::uint32_t batch_size,
    const std::array<std::uint8_t, 32>& statement_sha256)
    : ctx_(ctx), batch_size_(batch_size) {
    fs_.absorb("statement.sha256", statement_sha256.data(), statement_sha256.size());
}

UnitTensorDecl UnitStandaloneProverBackend::register_initial_phys(
    const UnitTensorMeta& meta,
    std::unique_ptr<FrTensor> phys_tensor) {
    if (!phys_tensor) {
        throw UnitProofError("ERR_BOUNDS", "null standalone tensor witness");
    }
    if (meta.tensor_id >= slots_.size()) slots_.resize(meta.tensor_id + 1U);
    if (slots_[meta.tensor_id].present) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD", "duplicate standalone tensor_id");
    }
    UnitTensorDecl decl{};
    decl.meta = meta;
    decl.row_commitments = unit_commit_rows_gpu(
        ctx_.G_col, *phys_tensor, meta.phys_rows, meta.phys_cols);
    decl.validate(meta.layer_idx);
    slots_[meta.tensor_id].decl = decl;
    slots_[meta.tensor_id].witness = std::move(phys_tensor);
    slots_[meta.tensor_id].present = true;
    return decl;
}

UnitTensorDecl UnitStandaloneProverBackend::emit_commit_tensor(
    std::uint32_t seq_idx,
    const UnitTensorMeta& meta,
    std::unique_ptr<FrTensor> phys_tensor,
    std::vector<std::uint8_t>& record_stream) {
    UnitTensorDecl decl = register_initial_phys(meta, std::move(phys_tensor));
    UnitByteWriter pw;
    decl.serialize(pw);
    emit_framed_record(kRecCommitTensor, seq_idx, pw.buf, record_stream);

    absorb_rec_hdr(*this, kRecCommitTensor, seq_idx);
    UnitByteWriter mw;
    mw.write_u32(decl.meta.tensor_id);
    mw.write_u16(decl.meta.role_id);
    mw.write_u16(decl.meta.layer_idx);
    mw.write_u8(decl.meta.layout_kind);
    mw.write_u32(decl.meta.logical_rows);
    mw.write_u32(decl.meta.logical_cols);
    mw.write_u32(decl.meta.phys_rows);
    mw.write_u32(decl.meta.phys_cols);
    fs_.absorb("commit.meta", mw.buf.data(), mw.buf.size());
    for (std::size_t r = 0; r < decl.row_commitments.size(); ++r) {
        fs_.absorb_g1_aff96("commit.row." + std::to_string(r), decl.row_commitments[r]);
    }
    return decl;
}

void UnitStandaloneProverBackend::absorb_summary_record_count(std::uint32_t record_count) {
    UnitByteWriter w;
    w.write_u32(record_count);
    fs_.absorb("summary.record_count", w.buf.data(), w.buf.size());
}

const UnitTensorMeta& UnitStandaloneProverBackend::meta(std::uint32_t tid) const {
    if (tid >= slots_.size() || !slots_[tid].present) {
        throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                             "unknown standalone tid=" + std::to_string(tid));
    }
    return slots_[tid].decl.meta;
}

const FrTensor& UnitStandaloneProverBackend::witness(std::uint32_t tid) const {
    if (tid >= slots_.size() || !slots_[tid].present || !slots_[tid].witness) {
        throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                             "missing standalone witness tid=" + std::to_string(tid));
    }
    return *slots_[tid].witness;
}

void UnitStandaloneProverBackend::absorb(const std::string& tag,
                                         const std::uint8_t* data,
                                         std::size_t len) {
    fs_.absorb(tag, data, len);
}

void UnitStandaloneProverBackend::absorb_fr(const std::string& tag, const UnitFr& value) {
    fs_.absorb_fr(tag, value);
}

void UnitStandaloneProverBackend::absorb_fr_vec(const std::string& tag,
                                                const std::vector<UnitFr>& values) {
    fs_.absorb_fr_vec(tag, values);
}

void UnitStandaloneProverBackend::absorb_g1_aff96(const std::string& tag,
                                                  const UnitG1Affine& pt) {
    fs_.absorb_g1_aff96(tag, pt);
}

std::vector<UnitFr> UnitStandaloneProverBackend::challenge(const std::string& tag,
                                                           std::size_t count) {
    return fs_.challenge(tag, count);
}

UnitFr UnitStandaloneProverBackend::challenge_one(const std::string& tag) {
    return fs_.challenge_one(tag);
}

UnitIpaProof UnitStandaloneProverBackend::prove_ipa_registered(
    const std::string& prefix,
    const UnitTensorView& view,
    const std::vector<UnitFr>& p_col,
    const std::vector<UnitFr>& p_row) {
    const UnitTensorMeta& m = meta(view.tensor_id);
    const FrTensor& w = witness(view.tensor_id);
    const auto v48 = view.encode48();
    return unit_ipa_prove_gpu(fs_, prefix, v48.data(), v48.size(), w,
                              m.phys_rows, m.phys_cols, p_col, p_row,
                              ctx_.G_col, ctx_.U_ipa);
}

UnitIpaProof UnitStandaloneProverBackend::prove_ipa_inline(
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    const FrTensor& phys_tensor,
    uint phys_rows,
    uint phys_cols,
    const std::vector<UnitFr>& p_col,
    const std::vector<UnitFr>& p_row) {
    return unit_ipa_prove_gpu(fs_, prefix, target_bytes, target_len, phys_tensor,
                              phys_rows, phys_cols, p_col, p_row,
                              ctx_.G_col, ctx_.U_ipa);
}

// ---- Top-Level Typed Record Provers (0x02..0x0A, 0x0C) ----

void unit_prove_opening_record_gpu(UnitProverBackend& backend,
                                   std::uint32_t seq_idx,
                                   const UnitTensorView& view,
                                   std::vector<std::uint8_t>& record_stream) {
    view.validate_syntax();
    if (view.is_public_sentinel()) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "REC_OPENING requires non-sentinel view");
    }
    const UnitEvalContext& ectx = backend.eval_ctx();
    const UnitTensorMeta& m = backend.meta(view.tensor_id);
    std::uint32_t req_r = 0, req_c = 0, d_c = 0, d_r = 0;
    bool is_flat_cp = false;
    switch (view.view_mode) {
        case kViewDirect:
            req_r = m.logical_rows;
            req_c = m.logical_cols;
            break;
        case kViewRowBroadcast:
        case kViewColBroadcast:
            req_r = view.param0;
            req_c = view.param1;
            break;
        case kViewConstPad:
            if (view.is_transposed() || view.param0 == 0U ||
                view.param0 > kUnitMaxTotalBits) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "REC_OPENING VIEW_CONST_PAD requires untransposed 1<=K<=26");
            }
            is_flat_cp = true;
            d_c = view.param0;
            d_r = 0U;
            break;
        case kViewHeadSlice:
            req_r = ectx.seq_len;
            req_c = ectx.head_dim;
            break;
        case kViewBhsSlice:
            req_r = ectx.seq_len;
            req_c = ectx.seq_len;
            break;
        case kViewRowSelect:
            req_r = view.param1;
            req_c = m.logical_cols;
            break;
        case kViewColSelect:
            req_r = m.logical_rows;
            req_c = view.param1;
            break;
        default:
            throw UnitProofError("ERR_VIEW_MISMATCH", "unsupported view_mode in REC_OPENING");
    }
    if (!is_flat_cp) {
        const bool folded = view.view_mode == kViewDirect &&
            m.layout_kind == static_cast<std::uint8_t>(UnitLayoutKind::FlatFolded);
        const std::uint32_t cols_p = unit_next_pow2_u32(req_c);
        d_c = unit_log2_pow2(folded ? cols_p : std::max<std::uint32_t>(2U, cols_p));
        d_r = unit_log2_pow2(unit_next_pow2_u32(req_r));
        if (view.is_transposed()) {
            std::swap(req_r, req_c);
            std::swap(d_r, d_c);
        }
    }
    const std::uint32_t point_len = d_c + d_r;
    absorb_rec_hdr(backend, kRecOpening, seq_idx);

    const auto v48 = view.encode48();
    UnitByteWriter mw;
    mw.write_bytes(v48.data(), v48.size());
    mw.write_u8(0U);
    mw.write_u32(point_len);
    backend.absorb("open.meta", mw.buf.data(), mw.buf.size());

    const std::vector<UnitFr> u = backend.challenge("open.u", point_len);
    UnitResolvedViewOpening res{};
    if (is_flat_cp) {
        res = unit_resolve_flat_view_opening_ctx(view, m, u, ectx);
    } else {
        const std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
        const std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());
        res = unit_resolve_view_opening_ctx(view, m, req_r, req_c, u_c, u_r, ectx);
    }

    UnitByteWriter pw;
    view.serialize(pw);
    pw.write_u8(0U);
    pw.write_u8(0U);
    pw.write_u8(0U);
    pw.write_u8(0U);
    pw.write_u32(point_len);
    if (backend.is_zk_masked()) {
        const UnitProverContext& c = backend.ctx();
        const UnitFr v = eval_view_mle_gpu(backend, view.tensor_id, res);
        const UnitScalarOpening open_v = commit_zk_scalar(backend, "open.v", v);
        const UnitBatchPoK2BaseProof pok = unit_zk_prove_batch_pok2(
            backend.transcript_mut(), backend.blinding_key(), "open.pok",
            {open_v}, c.U_ipa, c.H_blind);
        pw.write_g1(open_v.commit);
        append_pok2_bytes(pw, pok);
        prove_blind_claim_view_gpu(backend, "open", v48, view.tensor_id, res, open_v, pw);
    } else {
        const UnitIpaProof open = backend.prove_ipa_registered("open", view, res.p_col, res.p_row);
        append_ipa_bytes(pw, open);
    }
    emit_framed_record(kRecOpening, seq_idx, pw.buf, record_stream);
}

void unit_prove_affine_equal_record_gpu(UnitProverBackend& backend,
                                        std::uint32_t seq_idx,
                                        std::uint32_t logical_rows,
                                        std::uint32_t logical_cols,
                                        const UnitFr& const_term,
                                        const std::vector<UnitAffineTermSpec>& terms,
                                        std::vector<std::uint8_t>& record_stream) {
    absorb_rec_hdr(backend, kRecAffineEqual, seq_idx);
    UnitByteWriter pw;
    prove_affine_body_gpu(backend, "", logical_rows, logical_cols, const_term, terms, pw);
    emit_framed_record(kRecAffineEqual, seq_idx, pw.buf, record_stream);
}

void unit_prove_transpose_record_gpu(UnitProverBackend& backend,
                                     std::uint32_t seq_idx,
                                     std::uint32_t rows,
                                     std::uint32_t cols,
                                     const UnitTensorView& a_view,
                                     const UnitTensorView& b_view,
                                     std::vector<std::uint8_t>& record_stream) {
    if (rows < 2U || cols < 2U || a_view.is_public_sentinel() || b_view.is_public_sentinel()) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "invalid REC_TRANSPOSE dims or views");
    }
    const std::uint32_t d_r = unit_log2_pow2(unit_next_pow2_u32(rows));
    const std::uint32_t d_c = unit_log2_pow2(unit_next_pow2_u32(cols));
    absorb_rec_hdr(backend, kRecTranspose, seq_idx);

    const auto va48 = a_view.encode48();
    const auto vb48 = b_view.encode48();
    UnitByteWriter mw;
    mw.write_u32(rows);
    mw.write_u32(cols);
    mw.write_bytes(va48.data(), va48.size());
    mw.write_bytes(vb48.data(), vb48.size());
    backend.absorb("tr.meta", mw.buf.data(), mw.buf.size());

    const std::vector<UnitFr> u_c = backend.challenge("tr.uc", d_c);
    const std::vector<UnitFr> u_r = backend.challenge("tr.ur", d_r);

    const UnitEvalContext& ectx = backend.eval_ctx();
    const UnitResolvedViewOpening res_a = unit_resolve_view_opening_ctx(
        a_view, backend.meta(a_view.tensor_id), rows, cols, u_c, u_r, ectx);
    const UnitResolvedViewOpening res_b = unit_resolve_view_opening_ctx(
        b_view, backend.meta(b_view.tensor_id), cols, rows, u_r, u_c, ectx);

    UnitByteWriter pw;
    pw.write_u32(rows);
    pw.write_u32(cols);
    a_view.serialize(pw);
    b_view.serialize(pw);
    if (backend.is_zk_masked()) {
        const UnitProverContext& c = backend.ctx();
        const UnitFr v_a = eval_view_mle_gpu(backend, a_view.tensor_id, res_a);
        const UnitFr v_b = eval_view_mle_gpu(backend, b_view.tensor_id, res_b);
        if (v_a != v_b) {
            throw UnitProofError("ERR_PERM_MISMATCH", "REC_TRANSPOSE v1.3 self-check failed");
        }
        const UnitScalarOpening oa = commit_zk_scalar(backend, "tr.a", v_a);
        const UnitScalarOpening ob = commit_zk_scalar(backend, "tr.b", v_b);
        const UnitBatchPoK2BaseProof pok = unit_zk_prove_batch_pok2(
            backend.transcript_mut(), backend.blinding_key(), "tr.pok",
            {oa, ob}, c.U_ipa, c.H_blind);
        pw.write_g1(oa.commit);
        pw.write_g1(ob.commit);
        append_pok2_bytes(pw, pok);
        prove_blind_claim_view_gpu(backend, "tr.a", va48, a_view.tensor_id, res_a, oa, pw);
        prove_blind_claim_view_gpu(backend, "tr.b", vb48, b_view.tensor_id, res_b, ob, pw);
        const UnitG1Affine D = g1_linear_comb_cpu({oa.commit, ob.commit}, {fr_one(), fr_neg(fr_one())});
        const UnitSchnorrHProof sch = unit_zk_prove_schnorr_h(
            backend.transcript_mut(), backend.blinding_key(), "tr.eq",
            D, fr_sub(oa.blinder, ob.blinder), c.H_blind);
        append_schnorr_h_bytes(pw, sch);
    } else {
        const UnitIpaProof open_a =
            backend.prove_ipa_registered("tr.a", a_view, res_a.p_col, res_a.p_row);
        const UnitIpaProof open_b =
            backend.prove_ipa_registered("tr.b", b_view, res_b.p_col, res_b.p_row);

        const UnitFr v_a = fr_add(fr_mul(res_a.scale, open_a.claim), res_a.addend);
        const UnitFr v_b = fr_add(fr_mul(res_b.scale, open_b.claim), res_b.addend);
        if (v_a != v_b) {
            throw UnitProofError("ERR_PERM_MISMATCH", "REC_TRANSPOSE prover self-check failed");
        }
        append_ipa_bytes(pw, open_a);
        append_ipa_bytes(pw, open_b);
    }
    emit_framed_record(kRecTranspose, seq_idx, pw.buf, record_stream);
}

void unit_prove_rope_pair_perm_record_gpu(UnitProverBackend& backend,
                                          std::uint32_t seq_idx,
                                          std::uint32_t num_tokens_heads,
                                          std::uint32_t half_hd,
                                          const UnitTensorView& in_view,
                                          const UnitTensorView& paired_view,
                                          std::vector<std::uint8_t>& record_stream) {
    if (!unit_is_pow2(num_tokens_heads) || !unit_is_pow2(half_hd) ||
        in_view.is_public_sentinel() || paired_view.is_public_sentinel()) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "invalid REC_ROPE_PAIR_PERM dims or views");
    }
    const std::uint32_t d_l = unit_log2_pow2(half_hd);
    const std::uint32_t d_t = unit_log2_pow2(num_tokens_heads);
    absorb_rec_hdr(backend, kRecRopePairPerm, seq_idx);

    const auto vin48 = in_view.encode48();
    const auto vpr48 = paired_view.encode48();
    UnitByteWriter mw;
    mw.write_u32(num_tokens_heads);
    mw.write_u32(half_hd);
    mw.write_bytes(vin48.data(), vin48.size());
    mw.write_bytes(vpr48.data(), vpr48.size());
    backend.absorb("rope.meta", mw.buf.data(), mw.buf.size());

    const std::vector<UnitFr> u_lane = backend.challenge("rope.ulane", d_l);
    const UnitFr u_half = backend.challenge_one("rope.uhalf");
    const std::vector<UnitFr> u_th = backend.challenge("rope.uth", d_t);

    std::vector<UnitFr> p_in, p_pair;
    p_in.reserve(d_l + 1U + d_t);
    p_pair.reserve(d_l + 1U + d_t);
    p_in.insert(p_in.end(), u_lane.begin(), u_lane.end());
    p_in.push_back(fr_sub(fr_one(), u_half));
    p_in.insert(p_in.end(), u_th.begin(), u_th.end());
    p_pair.insert(p_pair.end(), u_lane.begin(), u_lane.end());
    p_pair.push_back(u_half);
    p_pair.insert(p_pair.end(), u_th.begin(), u_th.end());

    const std::uint32_t dc_in = unit_log2_pow2(backend.meta(in_view.tensor_id).phys_cols);
    const std::uint32_t dc_pr = unit_log2_pow2(backend.meta(paired_view.tensor_id).phys_cols);
    const std::vector<UnitFr> p_col_in(
        p_in.begin(), p_in.begin() + static_cast<std::ptrdiff_t>(dc_in));
    const std::vector<UnitFr> p_row_in(
        p_in.begin() + static_cast<std::ptrdiff_t>(dc_in), p_in.end());
    const std::vector<UnitFr> p_col_pr(
        p_pair.begin(), p_pair.begin() + static_cast<std::ptrdiff_t>(dc_pr));
    const std::vector<UnitFr> p_row_pr(
        p_pair.begin() + static_cast<std::ptrdiff_t>(dc_pr), p_pair.end());

    UnitByteWriter pw;
    pw.write_u32(num_tokens_heads);
    pw.write_u32(half_hd);
    in_view.serialize(pw);
    paired_view.serialize(pw);
    if (backend.is_zk_masked()) {
        const UnitProverContext& c = backend.ctx();
        const UnitTensorMeta& m_in = backend.meta(in_view.tensor_id);
        const UnitTensorMeta& m_pr = backend.meta(paired_view.tensor_id);
        const UnitFr v_in = unit_eval_tensor_mle_gpu(
            backend.witness(in_view.tensor_id), m_in.phys_rows, m_in.phys_cols, p_col_in, p_row_in);
        const UnitFr v_pr = unit_eval_tensor_mle_gpu(
            backend.witness(paired_view.tensor_id), m_pr.phys_rows, m_pr.phys_cols, p_col_pr, p_row_pr);
        if (v_in != v_pr) {
            throw UnitProofError("ERR_PERM_MISMATCH",
                                 "REC_ROPE_PAIR_PERM v1.3 prover self-check failed");
        }
        const UnitScalarOpening oin = commit_zk_scalar(backend, "rope.in", v_in);
        const UnitScalarOpening opr = commit_zk_scalar(backend, "rope.pair", v_pr);
        const UnitBatchPoK2BaseProof pok = unit_zk_prove_batch_pok2(
            backend.transcript_mut(), backend.blinding_key(), "rope.pok",
            {oin, opr}, c.U_ipa, c.H_blind);
        pw.write_g1(oin.commit);
        pw.write_g1(opr.commit);
        append_pok2_bytes(pw, pok);
        {
            UnitScopedTimer t_op(backend.timing(), kCatOpening);
            const UnitIpaProof open_in = backend.prove_ipa_blind_claim_registered_bytes(
                "rope.in", vin48.data(), vin48.size(), in_view.tensor_id,
                p_col_in, p_row_in, oin.commit, oin.blinder);
            const UnitIpaProof open_pr = backend.prove_ipa_blind_claim_registered_bytes(
                "rope.pair", vpr48.data(), vpr48.size(), paired_view.tensor_id,
                p_col_pr, p_row_pr, opr.commit, opr.blinder);
            append_ipa_bytes(pw, open_in);
            append_ipa_bytes(pw, open_pr);
        }
        const UnitG1Affine D = g1_linear_comb_cpu(
            {oin.commit, opr.commit}, {fr_one(), fr_neg(fr_one())});
        const UnitSchnorrHProof sch = unit_zk_prove_schnorr_h(
            backend.transcript_mut(), backend.blinding_key(), "rope.eq",
            D, fr_sub(oin.blinder, opr.blinder), c.H_blind);
        append_schnorr_h_bytes(pw, sch);
    } else {
        const UnitIpaProof open_in =
            backend.prove_ipa_registered("rope.in", in_view, p_col_in, p_row_in);
        const UnitIpaProof open_pr =
            backend.prove_ipa_registered("rope.pair", paired_view, p_col_pr, p_row_pr);
        if (open_in.claim != open_pr.claim) {
            throw UnitProofError("ERR_PERM_MISMATCH",
                                 "REC_ROPE_PAIR_PERM prover self-check failed");
        }
        append_ipa_bytes(pw, open_in);
        append_ipa_bytes(pw, open_pr);
    }
    emit_framed_record(kRecRopePairPerm, seq_idx, pw.buf, record_stream);
}

void unit_prove_hadamard_record_gpu(UnitProverBackend& backend,
                                    std::uint32_t seq_idx,
                                    std::uint32_t M,
                                    std::uint32_t N,
                                    const UnitTensorView& out_view,
                                    const UnitTensorView& left_view,
                                    const UnitTensorView& right_view,
                                    std::vector<std::uint8_t>& record_stream) {
    if (M == 0U || N == 0U) {
        throw UnitProofError("ERR_BOUNDS", "REC_HADAMARD requires positive M and N");
    }
    const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
    const std::uint64_t expected_elems = static_cast<std::uint64_t>(Mp) * Np;
    if (expected_elems > kUnitMaxPhysElems) {
        throw UnitProofError("ERR_BOUNDS", "REC_HADAMARD physical size exceeds limit");
    }
    const std::uint32_t d_c = unit_log2_pow2(Np);
    const std::uint32_t d_r = unit_log2_pow2(Mp);
    const std::uint32_t d = d_c + d_r;
    absorb_rec_hdr(backend, kRecHadamard, seq_idx);

    const auto vo48 = out_view.encode48();
    const auto vl48 = left_view.encode48();
    const auto vr48 = right_view.encode48();
    UnitByteWriter mw;
    mw.write_u32(M);
    mw.write_u32(N);
    mw.write_bytes(vo48.data(), vo48.size());
    mw.write_bytes(vl48.data(), vl48.size());
    mw.write_bytes(vr48.data(), vr48.size());
    backend.absorb("had.meta", mw.buf.data(), mw.buf.size());

    const std::vector<UnitFr> u = backend.challenge("had.u", d);
    const std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());

    // Materialize left & right with explicit physical (Mp x Np), Np >= 2, and evaluate init_claim.
    auto L_mat = materialize_view_2d_gpu(backend, left_view, M, N, Mp, Np);
    auto R_mat = materialize_view_2d_gpu(backend, right_view, M, N, Mp, Np);
    if (static_cast<std::uint64_t>(L_mat->size) != expected_elems ||
        static_cast<std::uint64_t>(R_mat->size) != expected_elems) {
        throw UnitProofError("ERR_BOUNDS", "REC_HADAMARD L/R materialized extent mismatch");
    }
    const UnitEvalContext& ectx = backend.eval_ctx();
    UnitFr init_claim{};
    if (out_view.is_public_sentinel()) {
        init_claim = unit_eval_public_sentinel_ctx(
            UnitPublicTables::get(), ectx, out_view.tensor_id, M, N, u_c, u_r);
    } else {
        auto O_mat = materialize_view_2d_gpu(backend, out_view, M, N, Mp, Np);
        const FrTensor eq_u = build_eq_vec_gpu(u);
        if (static_cast<std::uint64_t>(O_mat->size) != expected_elems ||
            O_mat->size != eq_u.size) {
            throw UnitProofError("ERR_BOUNDS", "REC_HADAMARD out materialized extent mismatch");
        }
        init_claim = dot_product_gpu(O_mat->gpu_data, eq_u.gpu_data, O_mat->size);
    }
    if (backend.is_zk_masked()) {
        const UnitProverContext& c = backend.ctx();
        UnitTranscript& fs = backend.transcript_mut();
        const std::string& sk = backend.blinding_key();
        const bool out_pub = out_view.is_public_sentinel();
        const bool l_pub = left_view.is_public_sentinel();
        const bool r_pub = right_view.is_public_sentinel();
        const bool both_priv = (!l_pub && !r_pub);

        UnitScalarOpening open_y{};
        if (!out_pub) open_y = commit_zk_scalar(backend, "had.y", init_claim);
        UnitZkMaskPoly mask = sample_and_commit_mask_gpu(
            backend, "had.mask", UnitMaskKind::EqWeighted, d, 2U, u);
        const UnitScalarOpening open_h = commit_zk_scalar(backend, "had.h", mask.hypercube_sum());
        backend.absorb_g1_aff96("had.mask.cg", mask.commit);

        const std::vector<UnitScalarOpening> init_pok_ops =
            out_pub ? std::vector<UnitScalarOpening>{open_h}
                    : std::vector<UnitScalarOpening>{open_y, open_h};
        const UnitBatchPoK2BaseProof init_pok = unit_zk_prove_batch_pok2(
            fs, sk, "had.init.pok", init_pok_ops, c.U_ipa, c.H_blind);

        const UnitFr rho = backend.challenge_one("had.rho");
        if (fr_is_zero(rho)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "REC_HADAMARD rho == 0");
        }
        const UnitFr s_0 = fr_add(init_claim, fr_mul(rho, open_h.value));
        backend.absorb_fr("had.s0", s_0);
        const UnitG1Affine D_0 = out_pub
            ? g1_linear_comb_cpu({open_h.commit, c.U_ipa}, {rho, fr_sub(init_claim, s_0)})
            : g1_linear_comb_cpu({open_y.commit, open_h.commit, c.U_ipa},
                                 {fr_one(), rho, fr_neg(s_0)});
        const UnitFr delta_0 = out_pub
            ? fr_mul(rho, open_h.blinder)
            : fr_add(open_y.blinder, fr_mul(rho, open_h.blinder));
        const UnitSchnorrHProof init_lin = unit_zk_prove_schnorr_h(
            fs, sk, "had.init.lin", D_0, delta_0, c.H_blind);

        const HadamardSumcheckOut sc = run_hadamard_sumcheck_gpu(
            backend, "had.", *L_mat, *R_mat, u, s_0, &mask, &rho);

        const std::vector<UnitFr> v_c(sc.v.begin(), sc.v.begin() + static_cast<std::ptrdiff_t>(d_c));
        const std::vector<UnitFr> v_r(sc.v.begin() + static_cast<std::ptrdiff_t>(d_c), sc.v.end());

        const UnitScalarOpening open_gr = commit_zk_scalar(backend, "had.gr", mask.eval_at(sc.v));
        UnitScalarOpening open_l{}, open_r{}, open_prod{};
        if (!l_pub) open_l = commit_zk_scalar(backend, "had.l", sc.term_l);
        if (!r_pub) open_r = commit_zk_scalar(backend, "had.r", sc.term_r);
        if (both_priv) {
            open_prod = commit_zk_scalar(backend, "had.prod", fr_mul(sc.term_l, sc.term_r));
        }

        std::vector<UnitScalarOpening> term_pok_ops = {open_gr};
        if (!l_pub && r_pub) term_pok_ops.push_back(open_l);
        if (l_pub && !r_pub) term_pok_ops.push_back(open_r);
        const UnitBatchPoK2BaseProof term_pok = unit_zk_prove_batch_pok2(
            fs, sk, "had.term.pok", term_pok_ops, c.U_ipa, c.H_blind);
        UnitPedersenMulProof mulp{};
        if (both_priv) {
            mulp = unit_zk_prove_pedersen_mul(
                fs, sk, "had.term.mul", open_l, open_r, open_prod, c.U_ipa, c.H_blind);
        }

        UnitByteWriter pw;
        pw.write_u32(M);
        pw.write_u32(N);
        out_view.serialize(pw);
        left_view.serialize(pw);
        right_view.serialize(pw);
        if (!out_pub) pw.write_g1(open_y.commit);
        pw.write_g1(mask.commit);
        pw.write_g1(open_h.commit);
        append_pok2_bytes(pw, init_pok);
        pw.write_fr(s_0);
        append_schnorr_h_bytes(pw, init_lin);
        for (std::uint32_t i = 0; i < d; ++i) {
            for (int j = 0; j < 3; ++j) pw.write_fr(sc.rounds[i][j]);
        }
        pw.write_fr(sc.final_claim);
        pw.write_g1(open_gr.commit);
        if (!l_pub) pw.write_g1(open_l.commit);
        if (!r_pub) pw.write_g1(open_r.commit);
        if (both_priv) pw.write_g1(open_prod.commit);
        append_pok2_bytes(pw, term_pok);
        if (both_priv) append_pedersen_mul_bytes(pw, mulp);

        prove_mask_combined_opening_cpu(backend, "had.mask", mask, open_h, open_gr, sc.v, pw);

        if (!out_pub) {
            const UnitResolvedViewOpening res_o = unit_resolve_view_opening_ctx(
                out_view, backend.meta(out_view.tensor_id), M, N, u_c, u_r, ectx);
            prove_blind_claim_view_gpu(backend, "had.open.out", vo48, out_view.tensor_id,
                                       res_o, open_y, pw);
        }
        if (!l_pub) {
            const UnitResolvedViewOpening res_l = unit_resolve_view_opening_ctx(
                left_view, backend.meta(left_view.tensor_id), M, N, v_c, v_r, ectx);
            prove_blind_claim_view_gpu(backend, "had.open.left", vl48, left_view.tensor_id,
                                       res_l, open_l, pw);
        }
        if (!r_pub) {
            const UnitResolvedViewOpening res_r = unit_resolve_view_opening_ctx(
                right_view, backend.meta(right_view.tensor_id), M, N, v_c, v_r, ectx);
            prove_blind_claim_view_gpu(backend, "had.open.right", vr48, right_view.tensor_id,
                                       res_r, open_r, pw);
        }

        UnitG1Affine D_f{};
        UnitFr delta_f{};
        if (both_priv) {
            D_f = g1_linear_comb_cpu({open_prod.commit, open_gr.commit, c.U_ipa},
                                     {fr_one(), rho, fr_neg(sc.final_claim)});
            delta_f = fr_add(open_prod.blinder, fr_mul(rho, open_gr.blinder));
        } else if (!l_pub && r_pub) {
            D_f = g1_linear_comb_cpu({open_l.commit, open_gr.commit, c.U_ipa},
                                     {sc.term_r, rho, fr_neg(sc.final_claim)});
            delta_f = fr_add(fr_mul(sc.term_r, open_l.blinder), fr_mul(rho, open_gr.blinder));
        } else if (l_pub && !r_pub) {
            D_f = g1_linear_comb_cpu({open_r.commit, open_gr.commit, c.U_ipa},
                                     {sc.term_l, rho, fr_neg(sc.final_claim)});
            delta_f = fr_add(fr_mul(sc.term_l, open_r.blinder), fr_mul(rho, open_gr.blinder));
        } else {
            D_f = g1_linear_comb_cpu(
                {open_gr.commit, c.U_ipa},
                {rho, fr_sub(fr_mul(sc.term_l, sc.term_r), sc.final_claim)});
            delta_f = fr_mul(rho, open_gr.blinder);
        }
        const UnitSchnorrHProof term_lin = unit_zk_prove_schnorr_h(
            fs, sk, "had.term.lin", D_f, delta_f, c.H_blind);
        append_schnorr_h_bytes(pw, term_lin);
        emit_framed_record(kRecHadamard, seq_idx, pw.buf, record_stream);
        return;
    }

    backend.absorb_fr("had.init-claim", init_claim);

    const HadamardSumcheckOut sc =
        run_hadamard_sumcheck_gpu(backend, "had.", *L_mat, *R_mat, u, init_claim);

    const std::vector<UnitFr> v_c(sc.v.begin(), sc.v.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> v_r(sc.v.begin() + static_cast<std::ptrdiff_t>(d_c), sc.v.end());

    UnitByteWriter pw;
    pw.write_u32(M);
    pw.write_u32(N);
    out_view.serialize(pw);
    left_view.serialize(pw);
    right_view.serialize(pw);
    for (std::uint32_t i = 0; i < d; ++i) {
        for (int j = 0; j < 3; ++j) pw.write_fr(sc.rounds[i][j]);
    }
    pw.write_fr(sc.final_claim);

    if (!out_view.is_public_sentinel()) {
        const UnitResolvedViewOpening res_o = unit_resolve_view_opening_ctx(
            out_view, backend.meta(out_view.tensor_id), M, N, u_c, u_r, ectx);
        const UnitIpaProof open_o =
            backend.prove_ipa_registered("had.open.out", out_view, res_o.p_col, res_o.p_row);
        if (fr_add(fr_mul(res_o.scale, open_o.claim), res_o.addend) != init_claim) {
            throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                                 "REC_HADAMARD open_out != init_claim");
        }
        append_ipa_bytes(pw, open_o);
    }
    if (!left_view.is_public_sentinel()) {
        const UnitResolvedViewOpening res_l = unit_resolve_view_opening_ctx(
            left_view, backend.meta(left_view.tensor_id), M, N, v_c, v_r, ectx);
        const UnitIpaProof open_l =
            backend.prove_ipa_registered("had.open.left", left_view, res_l.p_col, res_l.p_row);
        append_ipa_bytes(pw, open_l);
    }
    if (!right_view.is_public_sentinel()) {
        const UnitResolvedViewOpening res_r = unit_resolve_view_opening_ctx(
            right_view, backend.meta(right_view.tensor_id), M, N, v_c, v_r, ectx);
        const UnitIpaProof open_r =
            backend.prove_ipa_registered("had.open.right", right_view, res_r.p_col, res_r.p_row);
        append_ipa_bytes(pw, open_r);
    }
    emit_framed_record(kRecHadamard, seq_idx, pw.buf, record_stream);
}

void unit_prove_mask_zero_record_gpu(UnitProverBackend& backend,
                                     std::uint32_t seq_idx,
                                     std::uint32_t M,
                                     std::uint32_t N,
                                     const UnitTensorView& target_view,
                                     std::vector<std::uint8_t>& record_stream) {
    if (M == 0U || N == 0U || target_view.is_public_sentinel()) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "REC_MASK_ZERO requires positive dims and committed target");
    }
    const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const std::uint32_t Np = std::max<std::uint32_t>(2U, unit_next_pow2_u32(N));
    const std::uint64_t expected_elems = static_cast<std::uint64_t>(Mp) * Np;
    if (expected_elems > kUnitMaxPhysElems) {
        throw UnitProofError("ERR_BOUNDS", "REC_MASK_ZERO physical size exceeds limit");
    }
    const std::uint32_t d_c = unit_log2_pow2(Np);
    const std::uint32_t d_r = unit_log2_pow2(Mp);
    const std::uint32_t d = d_c + d_r;
    absorb_rec_hdr(backend, kRecMaskZero, seq_idx);

    const auto vt48 = target_view.encode48();
    UnitByteWriter mw;
    mw.write_u32(M);
    mw.write_u32(N);
    mw.write_bytes(vt48.data(), vt48.size());
    backend.absorb("mz.meta", mw.buf.data(), mw.buf.size());

    const std::vector<UnitFr> u = backend.challenge("mz.u", d);
    const std::vector<UnitFr> u_c(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> u_r(u.begin() + static_cast<std::ptrdiff_t>(d_c), u.end());

    auto T_mat = materialize_view_2d_gpu(backend, target_view, M, N, Mp, Np);
    const FrTensor eq_u = build_eq_vec_gpu(u);
    if (static_cast<std::uint64_t>(T_mat->size) != expected_elems ||
        T_mat->size != eq_u.size) {
        throw UnitProofError("ERR_BOUNDS", "REC_MASK_ZERO target materialized extent mismatch");
    }
    FrTensor mask_mat(static_cast<uint>(expected_elems));
    rp_materialize_mask_indicator_kernel<<<rp_grid(expected_elems), 256>>>(
        mask_mat.gpu_data, M, N, Mp, Np);
    check_rp_cuda(cudaGetLastError(), "mz mask launch");
    check_rp_cuda(cudaDeviceSynchronize(), "mz mask sync");

    const UnitFr init_claim = dot_product_gpu(T_mat->gpu_data, eq_u.gpu_data, T_mat->size);
    if (backend.is_zk_masked()) {
        const UnitProverContext& c = backend.ctx();
        UnitTranscript& fs = backend.transcript_mut();
        const std::string& sk = backend.blinding_key();

        const UnitScalarOpening open_y = commit_zk_scalar(backend, "mz.y", init_claim);
        UnitZkMaskPoly mask = sample_and_commit_mask_gpu(
            backend, "mz.mask", UnitMaskKind::EqWeighted, d, 2U, u);
        const UnitScalarOpening open_h = commit_zk_scalar(backend, "mz.h", mask.hypercube_sum());
        backend.absorb_g1_aff96("mz.mask.cg", mask.commit);

        const UnitBatchPoK2BaseProof init_pok = unit_zk_prove_batch_pok2(
            fs, sk, "mz.init.pok", {open_y, open_h}, c.U_ipa, c.H_blind);
        const UnitFr rho = backend.challenge_one("mz.rho");
        if (fr_is_zero(rho)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "REC_MASK_ZERO rho == 0");
        }
        const UnitFr s_0 = fr_add(init_claim, fr_mul(rho, open_h.value));
        backend.absorb_fr("mz.s0", s_0);
        const UnitG1Affine D_0 = g1_linear_comb_cpu(
            {open_y.commit, open_h.commit, c.U_ipa}, {fr_one(), rho, fr_neg(s_0)});
        const UnitFr delta_0 = fr_add(open_y.blinder, fr_mul(rho, open_h.blinder));
        const UnitSchnorrHProof init_lin = unit_zk_prove_schnorr_h(
            fs, sk, "mz.init.lin", D_0, delta_0, c.H_blind);

        const HadamardSumcheckOut sc = run_hadamard_sumcheck_gpu(
            backend, "mz.", *T_mat, mask_mat, u, s_0, &mask, &rho);

        const UnitScalarOpening open_gr = commit_zk_scalar(backend, "mz.gr", mask.eval_at(sc.v));
        const UnitScalarOpening open_in = commit_zk_scalar(backend, "mz.in", sc.term_l);
        const UnitBatchPoK2BaseProof term_pok = unit_zk_prove_batch_pok2(
            fs, sk, "mz.term.pok", {open_gr, open_in}, c.U_ipa, c.H_blind);

        UnitByteWriter pw;
        pw.write_u32(M);
        pw.write_u32(N);
        target_view.serialize(pw);
        pw.write_g1(open_y.commit);
        pw.write_g1(mask.commit);
        pw.write_g1(open_h.commit);
        append_pok2_bytes(pw, init_pok);
        pw.write_fr(s_0);
        append_schnorr_h_bytes(pw, init_lin);
        for (std::uint32_t i = 0; i < d; ++i) {
            for (int j = 0; j < 3; ++j) pw.write_fr(sc.rounds[i][j]);
        }
        pw.write_fr(sc.final_claim);
        pw.write_g1(open_gr.commit);
        pw.write_g1(open_in.commit);
        append_pok2_bytes(pw, term_pok);

        prove_mask_combined_opening_cpu(backend, "mz.mask", mask, open_h, open_gr, sc.v, pw);

        const std::vector<UnitFr> v_c(sc.v.begin(), sc.v.begin() + static_cast<std::ptrdiff_t>(d_c));
        const std::vector<UnitFr> v_r(sc.v.begin() + static_cast<std::ptrdiff_t>(d_c), sc.v.end());
        const UnitEvalContext& ectx = backend.eval_ctx();
        const UnitTensorMeta& tm = backend.meta(target_view.tensor_id);
        const UnitResolvedViewOpening res_out =
            unit_resolve_view_opening_ctx(target_view, tm, M, N, u_c, u_r, ectx);
        const UnitResolvedViewOpening res_in =
            unit_resolve_view_opening_ctx(target_view, tm, M, N, v_c, v_r, ectx);
        prove_blind_claim_view_gpu(backend, "mz.open.out", vt48, target_view.tensor_id,
                                   res_out, open_y, pw);
        prove_blind_claim_view_gpu(backend, "mz.open.in", vt48, target_view.tensor_id,
                                   res_in, open_in, pw);

        const UnitFr v_mask = fr_mul(unit_eval_prefix_indicator(N, v_c),
                                     unit_eval_prefix_indicator(M, v_r));
        const UnitG1Affine D_f = g1_linear_comb_cpu(
            {open_in.commit, open_gr.commit, c.U_ipa},
            {v_mask, rho, fr_neg(sc.final_claim)});
        const UnitFr delta_f = fr_add(fr_mul(v_mask, open_in.blinder), fr_mul(rho, open_gr.blinder));
        const UnitSchnorrHProof term_lin = unit_zk_prove_schnorr_h(
            fs, sk, "mz.term.lin", D_f, delta_f, c.H_blind);
        append_schnorr_h_bytes(pw, term_lin);
        emit_framed_record(kRecMaskZero, seq_idx, pw.buf, record_stream);
        return;
    }

    backend.absorb_fr("mz.init-claim", init_claim);

    const HadamardSumcheckOut sc =
        run_hadamard_sumcheck_gpu(backend, "mz.", *T_mat, mask_mat, u, init_claim);

    const std::vector<UnitFr> v_c(sc.v.begin(), sc.v.begin() + static_cast<std::ptrdiff_t>(d_c));
    const std::vector<UnitFr> v_r(sc.v.begin() + static_cast<std::ptrdiff_t>(d_c), sc.v.end());

    const UnitEvalContext& ectx = backend.eval_ctx();
    const UnitTensorMeta& tm = backend.meta(target_view.tensor_id);
    const UnitResolvedViewOpening res_out =
        unit_resolve_view_opening_ctx(target_view, tm, M, N, u_c, u_r, ectx);
    const UnitResolvedViewOpening res_in =
        unit_resolve_view_opening_ctx(target_view, tm, M, N, v_c, v_r, ectx);

    const UnitIpaProof open_out =
        backend.prove_ipa_registered("mz.open.out", target_view, res_out.p_col, res_out.p_row);
    if (fr_add(fr_mul(res_out.scale, open_out.claim), res_out.addend) != init_claim) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL", "REC_MASK_ZERO open_out != init_claim");
    }
    const UnitIpaProof open_in =
        backend.prove_ipa_registered("mz.open.in", target_view, res_in.p_col, res_in.p_row);

    UnitByteWriter pw;
    pw.write_u32(M);
    pw.write_u32(N);
    target_view.serialize(pw);
    for (std::uint32_t i = 0; i < d; ++i) {
        for (int j = 0; j < 3; ++j) pw.write_fr(sc.rounds[i][j]);
    }
    pw.write_fr(sc.final_claim);
    append_ipa_bytes(pw, open_out);
    append_ipa_bytes(pw, open_in);
    emit_framed_record(kRecMaskZero, seq_idx, pw.buf, record_stream);
}

void unit_prove_matmul_record_gpu(UnitProverBackend& backend,
                                  std::uint32_t seq_idx,
                                  std::uint32_t m,
                                  std::uint32_t k,
                                  std::uint32_t n,
                                  const UnitTensorView& a_view,
                                  const UnitTensorView& b_view,
                                  const UnitTensorView& c_view,
                                  std::vector<std::uint8_t>& record_stream) {
    if (m == 0U || k == 0U || n == 0U || a_view.is_public_sentinel() ||
        (n == 1U && m < 2U)) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "invalid REC_MATMUL dims or operand a");
    }
    const std::uint32_t mp = (m == 1U) ? 1U : unit_next_pow2_u32(m);
    const std::uint32_t kp = std::max<std::uint32_t>(2U, unit_next_pow2_u32(k));
    const std::uint32_t np = (n == 1U) ? 1U : std::max<std::uint32_t>(2U, unit_next_pow2_u32(n));
    const std::uint32_t d_m = unit_log2_pow2(mp);
    const std::uint32_t d_k = unit_log2_pow2(kp);
    const std::uint32_t d_n = (n == 1U) ? 0U : unit_log2_pow2(np);
    absorb_rec_hdr(backend, kRecMatmul, seq_idx);

    const auto va48 = a_view.encode48();
    const auto vb48 = b_view.encode48();
    const auto vc48 = c_view.encode48();
    UnitByteWriter mw;
    mw.write_u32(m);
    mw.write_u32(k);
    mw.write_u32(n);
    mw.write_bytes(va48.data(), va48.size());
    mw.write_bytes(vb48.data(), vb48.size());
    mw.write_bytes(vc48.data(), vc48.size());
    backend.absorb("mm.meta", mw.buf.data(), mw.buf.size());

    const std::vector<UnitFr> u_batch = backend.challenge("mm.ubatch", d_m);
    const std::vector<UnitFr> u_out =
        (d_n > 0U) ? backend.challenge("mm.uout", d_n) : std::vector<UnitFr>{};

    // Fold A with explicit physical (mp x kp), kp >= 2, along u_batch -> fa (kp).
    auto A_mat = materialize_view_2d_gpu(backend, a_view, m, k, mp, kp);
    if (static_cast<std::uint64_t>(A_mat->size) != static_cast<std::uint64_t>(mp) * kp) {
        throw UnitProofError("ERR_BOUNDS", "REC_MATMUL A materialized buffer size mismatch");
    }
    FrTensor fa(kp);
    const FrTensor eq_batch = build_eq_vec_gpu(u_batch);
    fold_rows_by_eq_kernel<<<rp_grid(kp), 256>>>(
        A_mat->gpu_data, eq_batch.gpu_data, fa.gpu_data, mp, kp);
    check_rp_cuda(cudaGetLastError(), "mm fold A launch");
    check_rp_cuda(cudaDeviceSynchronize(), "mm fold A sync");
    A_mat.reset();

    // Fold B with explicit physical dims along u_out -> fb (kp).
    FrTensor fb(kp);
    if (n == 1U) {
        if (b_view.is_public_sentinel()) {
            // Preserve 1-column public B layout (kp x 1) for n == 1 reduction.
            auto B_mat = materialize_view_2d_gpu(backend, b_view, k, 1U, kp, 1U);
            if (B_mat->size != kp) {
                throw UnitProofError("ERR_BOUNDS", "REC_MATMUL public B n==1 size mismatch");
            }
            check_rp_cuda(cudaMemcpy(fb.gpu_data, B_mat->gpu_data, sizeof(Fr_t) * kp,
                                     cudaMemcpyDeviceToDevice),
                          "mm copy B_pub n==1");
        } else {
            auto B_mat = materialize_view_2d_gpu(backend, b_view, 1U, k, 1U, kp);
            if (B_mat->size != kp) {
                throw UnitProofError("ERR_BOUNDS", "REC_MATMUL committed B n==1 size mismatch");
            }
            check_rp_cuda(cudaMemcpy(fb.gpu_data, B_mat->gpu_data, sizeof(Fr_t) * kp,
                                     cudaMemcpyDeviceToDevice),
                          "mm copy B_vec n==1");
        }
    } else {
        auto B_mat = materialize_view_2d_gpu(backend, b_view, k, n, kp, np);
        if (static_cast<std::uint64_t>(B_mat->size) != static_cast<std::uint64_t>(kp) * np) {
            throw UnitProofError("ERR_BOUNDS", "REC_MATMUL B materialized buffer size mismatch");
        }
        const FrTensor eq_out = build_eq_vec_gpu(u_out);
        fold_cols_by_eq_kernel<<<rp_grid(kp), 256>>>(
            B_mat->gpu_data, eq_out.gpu_data, fb.gpu_data, kp, np);
        check_rp_cuda(cudaGetLastError(), "mm fold B launch");
        check_rp_cuda(cudaDeviceSynchronize(), "mm fold B sync");
    }

    const UnitFr init_claim = dot_product_gpu(fa.gpu_data, fb.gpu_data, kp);

    if (backend.is_zk_masked()) {
        const UnitProverContext& c = backend.ctx();
        UnitTranscript& fs = backend.transcript_mut();
        const std::string& sk = backend.blinding_key();
        const bool c_pub = c_view.is_public_sentinel();
        const bool b_pub = b_view.is_public_sentinel();

        UnitScalarOpening open_y{};
        if (!c_pub) open_y = commit_zk_scalar(backend, "mm.y", init_claim);
        UnitZkMaskPoly mask = sample_and_commit_mask_gpu(
            backend, "mm.mask", UnitMaskKind::Plain, d_k, 2U, {});
        const UnitScalarOpening open_h = commit_zk_scalar(backend, "mm.h", mask.hypercube_sum());
        backend.absorb_g1_aff96("mm.mask.cg", mask.commit);

        const std::vector<UnitScalarOpening> init_pok_ops =
            c_pub ? std::vector<UnitScalarOpening>{open_h}
                  : std::vector<UnitScalarOpening>{open_y, open_h};
        const UnitBatchPoK2BaseProof init_pok = unit_zk_prove_batch_pok2(
            fs, sk, "mm.init.pok", init_pok_ops, c.U_ipa, c.H_blind);

        const UnitFr rho = backend.challenge_one("mm.rho");
        if (fr_is_zero(rho)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "REC_MATMUL rho == 0");
        }
        const UnitFr s_0 = fr_add(init_claim, fr_mul(rho, open_h.value));
        backend.absorb_fr("mm.s0", s_0);
        const UnitG1Affine D_0 = c_pub
            ? g1_linear_comb_cpu({open_h.commit, c.U_ipa}, {rho, fr_sub(init_claim, s_0)})
            : g1_linear_comb_cpu({open_y.commit, open_h.commit, c.U_ipa},
                                 {fr_one(), rho, fr_neg(s_0)});
        const UnitFr delta_0 = c_pub
            ? fr_mul(rho, open_h.blinder)
            : fr_add(open_y.blinder, fr_mul(rho, open_h.blinder));
        const UnitSchnorrHProof init_lin = unit_zk_prove_schnorr_h(
            fs, sk, "mm.init.lin", D_0, delta_0, c.H_blind);

        std::vector<std::array<UnitFr, 3>> rounds(d_k);
        std::vector<UnitFr> u_k(d_k);
        UnitFr cur = s_0;
        Fr_t a_end{}, b_end{};
        {
            UnitScopedTimer t_sc(backend.timing(), kCatSumcheck);
            FrTensor fa1(std::max<uint>(1U, kp >> 1));
            FrTensor fb1(std::max<uint>(1U, kp >> 1));
            Fr_t* A_cur = fa.gpu_data;
            Fr_t* B_cur = fb.gpu_data;
            Fr_t* A_nxt = fa1.gpu_data;
            Fr_t* B_nxt = fb1.gpu_data;
            FrTensor partials(kMaxRedBlocks * 3U);
            std::vector<Fr_t> h_part(kMaxRedBlocks * 3U);

            uint cur_sz = kp;
            for (uint i = 0; i < d_k; ++i) {
                const uint H = cur_sz >> 1;
                const uint idx = d_k - 1U - i;
                const uint blocks = std::min<uint>(kMaxRedBlocks, rp_grid(H, kRedBlock));
                matmul_round_reduce_kernel<<<blocks, kRedBlock>>>(A_cur, B_cur, H, partials.gpu_data);
                check_rp_cuda(cudaGetLastError(), "mm v13 reduce launch");
                check_rp_cuda(cudaDeviceSynchronize(), "mm v13 reduce sync");
                check_rp_cuda(cudaMemcpy(h_part.data(), partials.gpu_data,
                                         sizeof(Fr_t) * blocks * 3U, cudaMemcpyDeviceToHost),
                              "mm v13 reduce copy");
                UnitFr c0 = fr_zero(), c1 = fr_zero(), c2 = fr_zero();
                for (uint b = 0; b < blocks; ++b) {
                    c0 = fr_add(c0, fr_to_unit_fr(h_part[3U * b + 0U]));
                    c1 = fr_add(c1, fr_to_unit_fr(h_part[3U * b + 1U]));
                    c2 = fr_add(c2, fr_to_unit_fr(h_part[3U * b + 2U]));
                }
                const std::vector<UnitFr> mr = mask.round_poly(i);
                c0 = fr_add(c0, fr_mul(rho, mr[0]));
                c1 = fr_add(c1, fr_mul(rho, mr[1]));
                c2 = fr_add(c2, fr_mul(rho, mr[2]));
                rounds[i] = {c0, c1, c2};
                const UnitFr p0 = c0;
                const UnitFr p1 = fr_add(fr_add(c0, c1), c2);
                if (cur != fr_add(p0, p1)) {
                    throw UnitProofError("ERR_SUMCHECK_ROUND",
                                         "REC_MATMUL v1.3 prover self-check failed at round " +
                                             std::to_string(i));
                }
                const std::vector<UnitFr> rv = {c0, c1, c2};
                backend.absorb_fr_vec("mm.round." + std::to_string(i), rv);
                const UnitFr ch = backend.challenge_one("mm.uk." + std::to_string(i));
                u_k[idx] = ch;
                mask.bind_round(i, ch);
                cur = fr_add(c0, fr_mul(ch, fr_add(c1, fr_mul(ch, c2))));

                fold_pair_kernel<<<rp_grid(H), 256>>>(A_cur, B_cur, A_nxt, B_nxt,
                                                      unit_fr_to_fr(ch), H);
                check_rp_cuda(cudaGetLastError(), "mm v13 fold launch");
                check_rp_cuda(cudaDeviceSynchronize(), "mm v13 fold sync");
                std::swap(A_cur, A_nxt);
                std::swap(B_cur, B_nxt);
                cur_sz = H;
            }
            check_rp_cuda(cudaMemcpy(&a_end, A_cur, sizeof(Fr_t), cudaMemcpyDeviceToHost), "mm term A");
            check_rp_cuda(cudaMemcpy(&b_end, B_cur, sizeof(Fr_t), cudaMemcpyDeviceToHost), "mm term B");
        }
        const UnitFr s_f = cur;
        backend.absorb_fr("mm.sf", s_f);
        const UnitFr v_a = fr_to_unit_fr(a_end);
        const UnitFr v_b = fr_to_unit_fr(b_end);

        const UnitScalarOpening open_gr = commit_zk_scalar(backend, "mm.gr", mask.eval_at(u_k));
        const UnitScalarOpening open_a = commit_zk_scalar(backend, "mm.a", v_a);
        UnitScalarOpening open_b{}, open_prod{};
        if (!b_pub) {
            open_b = commit_zk_scalar(backend, "mm.b", v_b);
            open_prod = commit_zk_scalar(backend, "mm.prod", fr_mul(v_a, v_b));
        }

        const std::vector<UnitScalarOpening> term_pok_ops =
            b_pub ? std::vector<UnitScalarOpening>{open_gr, open_a}
                  : std::vector<UnitScalarOpening>{open_gr};
        const UnitBatchPoK2BaseProof term_pok = unit_zk_prove_batch_pok2(
            fs, sk, "mm.term.pok", term_pok_ops, c.U_ipa, c.H_blind);
        UnitPedersenMulProof mulp{};
        if (!b_pub) {
            mulp = unit_zk_prove_pedersen_mul(
                fs, sk, "mm.term.mul", open_a, open_b, open_prod, c.U_ipa, c.H_blind);
        }

        UnitByteWriter pw;
        pw.write_u32(m);
        pw.write_u32(k);
        pw.write_u32(n);
        a_view.serialize(pw);
        b_view.serialize(pw);
        c_view.serialize(pw);
        if (!c_pub) pw.write_g1(open_y.commit);
        pw.write_g1(mask.commit);
        pw.write_g1(open_h.commit);
        append_pok2_bytes(pw, init_pok);
        pw.write_fr(s_0);
        append_schnorr_h_bytes(pw, init_lin);
        for (uint i = 0; i < d_k; ++i) {
            for (int j = 0; j < 3; ++j) pw.write_fr(rounds[i][j]);
        }
        pw.write_fr(s_f);
        pw.write_g1(open_gr.commit);
        pw.write_g1(open_a.commit);
        if (!b_pub) {
            pw.write_g1(open_b.commit);
            pw.write_g1(open_prod.commit);
        }
        append_pok2_bytes(pw, term_pok);
        if (!b_pub) append_pedersen_mul_bytes(pw, mulp);

        prove_mask_combined_opening_cpu(backend, "mm.mask", mask, open_h, open_gr, u_k, pw);

        const UnitEvalContext& ectx = backend.eval_ctx();
        const std::vector<UnitFr> empty_u;
        if (!c_pub) {
            const std::uint32_t c_r = (n == 1U) ? 1U : m;
            const std::uint32_t c_c = (n == 1U) ? m : n;
            const auto& c_uc = (n == 1U) ? u_batch : u_out;
            const auto& c_ur = (n == 1U) ? empty_u : u_batch;
            const UnitResolvedViewOpening res_c = unit_resolve_view_opening_ctx(
                c_view, backend.meta(c_view.tensor_id), c_r, c_c, c_uc, c_ur, ectx);
            prove_blind_claim_view_gpu(backend, "mm.open.c", vc48, c_view.tensor_id,
                                       res_c, open_y, pw);
        }
        const UnitResolvedViewOpening res_a = unit_resolve_view_opening_ctx(
            a_view, backend.meta(a_view.tensor_id), m, k, u_k, u_batch, ectx);
        prove_blind_claim_view_gpu(backend, "mm.open.a", va48, a_view.tensor_id,
                                   res_a, open_a, pw);

        UnitG1Affine D_f{};
        UnitFr delta_f{};
        if (b_pub) {
            D_f = g1_linear_comb_cpu({open_a.commit, open_gr.commit, c.U_ipa},
                                     {v_b, rho, fr_neg(s_f)});
            delta_f = fr_add(fr_mul(v_b, open_a.blinder), fr_mul(rho, open_gr.blinder));
        } else {
            const UnitResolvedViewOpening res_b =
                (n == 1U)
                    ? unit_resolve_view_opening_ctx(b_view, backend.meta(b_view.tensor_id),
                                                    1U, k, u_k, empty_u, ectx)
                    : unit_resolve_view_opening_ctx(b_view, backend.meta(b_view.tensor_id),
                                                    k, n, u_out, u_k, ectx);
            prove_blind_claim_view_gpu(backend, "mm.open.b", vb48, b_view.tensor_id,
                                       res_b, open_b, pw);
            D_f = g1_linear_comb_cpu({open_prod.commit, open_gr.commit, c.U_ipa},
                                     {fr_one(), rho, fr_neg(s_f)});
            delta_f = fr_add(open_prod.blinder, fr_mul(rho, open_gr.blinder));
        }
        const UnitSchnorrHProof term_lin = unit_zk_prove_schnorr_h(
            fs, sk, "mm.term.lin", D_f, delta_f, c.H_blind);
        append_schnorr_h_bytes(pw, term_lin);
        emit_framed_record(kRecMatmul, seq_idx, pw.buf, record_stream);
        return;
    }

    backend.absorb_fr("mm.init-claim", init_claim);

    // Quadratic inner-product sumcheck over d_k rounds (MSB-first).
    FrTensor fa1(std::max<uint>(1U, kp >> 1));
    FrTensor fb1(std::max<uint>(1U, kp >> 1));
    Fr_t* A_cur = fa.gpu_data;
    Fr_t* B_cur = fb.gpu_data;
    Fr_t* A_nxt = fa1.gpu_data;
    Fr_t* B_nxt = fb1.gpu_data;

    FrTensor partials(kMaxRedBlocks * 3U);
    std::vector<Fr_t> h_part(kMaxRedBlocks * 3U);

    std::vector<std::array<UnitFr, 3>> rounds(d_k);
    std::vector<UnitFr> u_k(d_k);
    UnitFr cur = init_claim;
    uint cur_sz = kp;
    for (uint i = 0; i < d_k; ++i) {
        const uint H = cur_sz >> 1;
        const uint idx = d_k - 1U - i;
        const uint blocks = std::min<uint>(kMaxRedBlocks, rp_grid(H, kRedBlock));
        matmul_round_reduce_kernel<<<blocks, kRedBlock>>>(A_cur, B_cur, H, partials.gpu_data);
        check_rp_cuda(cudaGetLastError(), "mm reduce launch");
        check_rp_cuda(cudaDeviceSynchronize(), "mm reduce sync");
        check_rp_cuda(cudaMemcpy(h_part.data(), partials.gpu_data,
                                 sizeof(Fr_t) * blocks * 3U, cudaMemcpyDeviceToHost),
                      "mm reduce copy");
        UnitFr c0 = fr_zero(), c1 = fr_zero(), c2 = fr_zero();
        for (uint b = 0; b < blocks; ++b) {
            c0 = fr_add(c0, fr_to_unit_fr(h_part[3U * b + 0U]));
            c1 = fr_add(c1, fr_to_unit_fr(h_part[3U * b + 1U]));
            c2 = fr_add(c2, fr_to_unit_fr(h_part[3U * b + 2U]));
        }
        rounds[i] = {c0, c1, c2};
        const UnitFr p0 = c0;
        const UnitFr p1 = fr_add(fr_add(c0, c1), c2);
        if (cur != fr_add(p0, p1)) {
            throw UnitProofError("ERR_SUMCHECK_ROUND",
                                 "REC_MATMUL prover self-check failed at round " +
                                     std::to_string(i));
        }

        const std::vector<UnitFr> rv = {c0, c1, c2};
        backend.absorb_fr_vec("mm.round." + std::to_string(i), rv);
        const UnitFr ch = backend.challenge_one("mm.uk." + std::to_string(i));
        u_k[idx] = ch;
        cur = fr_add(c0, fr_mul(ch, fr_add(c1, fr_mul(ch, c2))));

        fold_pair_kernel<<<rp_grid(H), 256>>>(A_cur, B_cur, A_nxt, B_nxt,
                                              unit_fr_to_fr(ch), H);
        check_rp_cuda(cudaGetLastError(), "mm fold launch");
        check_rp_cuda(cudaDeviceSynchronize(), "mm fold sync");
        std::swap(A_cur, A_nxt);
        std::swap(B_cur, B_nxt);
        cur_sz = H;
    }

    const UnitFr final_claim = cur;
    backend.absorb_fr("mm.final-claim", final_claim);

    UnitByteWriter pw;
    pw.write_u32(m);
    pw.write_u32(k);
    pw.write_u32(n);
    a_view.serialize(pw);
    b_view.serialize(pw);
    c_view.serialize(pw);
    for (uint i = 0; i < d_k; ++i) {
        for (int j = 0; j < 3; ++j) pw.write_fr(rounds[i][j]);
    }
    pw.write_fr(final_claim);

    const UnitEvalContext& ectx = backend.eval_ctx();
    const std::vector<UnitFr> empty_u;
    if (!c_view.is_public_sentinel()) {
        const std::uint32_t c_r = (n == 1U) ? 1U : m;
        const std::uint32_t c_c = (n == 1U) ? m : n;
        const auto& c_uc = (n == 1U) ? u_batch : u_out;
        const auto& c_ur = (n == 1U) ? empty_u : u_batch;
        const UnitResolvedViewOpening res_c = unit_resolve_view_opening_ctx(
            c_view, backend.meta(c_view.tensor_id), c_r, c_c, c_uc, c_ur, ectx);
        const UnitIpaProof open_c =
            backend.prove_ipa_registered("mm.open.c", c_view, res_c.p_col, res_c.p_row);
        if (fr_add(fr_mul(res_c.scale, open_c.claim), res_c.addend) != init_claim) {
            throw UnitProofError("ERR_SUMCHECK_TERMINAL", "REC_MATMUL open_c != init_claim");
        }
        append_ipa_bytes(pw, open_c);
    }

    const UnitResolvedViewOpening res_a = unit_resolve_view_opening_ctx(
        a_view, backend.meta(a_view.tensor_id), m, k, u_k, u_batch, ectx);
    const UnitIpaProof open_a =
        backend.prove_ipa_registered("mm.open.a", a_view, res_a.p_col, res_a.p_row);
    append_ipa_bytes(pw, open_a);

    if (!b_view.is_public_sentinel()) {
        const UnitResolvedViewOpening res_b =
            (n == 1U)
                ? unit_resolve_view_opening_ctx(b_view, backend.meta(b_view.tensor_id),
                                                1U, k, u_k, empty_u, ectx)
                : unit_resolve_view_opening_ctx(b_view, backend.meta(b_view.tensor_id),
                                                k, n, u_out, u_k, ectx);
        const UnitIpaProof open_b =
            backend.prove_ipa_registered("mm.open.b", b_view, res_b.p_col, res_b.p_row);
        append_ipa_bytes(pw, open_b);
    }
    emit_framed_record(kRecMatmul, seq_idx, pw.buf, record_stream);
}

void unit_prove_lookup_range_record_gpu(UnitProverBackend& backend,
                                        std::uint32_t seq_idx,
                                        std::uint32_t query_D,
                                        std::uint32_t table_N,
                                        std::int32_t table_low,
                                        const UnitTensorView& query_view,
                                        const UnitTensorView& mult_view,
                                        std::vector<std::uint8_t>& record_stream) {
    absorb_rec_hdr(backend, kRecLookupRange, seq_idx);
    UnitByteWriter pw;
    prove_lookup_range_body_gpu(backend, seq_idx, 0U, "", query_D, table_N, table_low,
                                query_view, mult_view, pw);
    emit_framed_record(kRecLookupRange, seq_idx, pw.buf, record_stream);
}

void unit_prove_lookup_mapping_record_gpu(UnitProverBackend& backend,
                                          std::uint32_t seq_idx,
                                          std::uint32_t query_D,
                                          std::uint32_t table_N,
                                          std::uint16_t table_id,
                                          const UnitTensorView& query_in_view,
                                          const UnitTensorView& query_out_view,
                                          const UnitTensorView& mult_view,
                                          std::vector<std::uint8_t>& record_stream) {
    const UnitPublicTables& tables = UnitPublicTables::get();
    const UnitEvalContext& ectx = backend.eval_ctx();
    query_in_view.validate_syntax();
    query_out_view.validate_syntax();
    mult_view.validate_syntax();
    if (!tables.is_valid_table_id(table_id, ectx.is_v11)) {
        throw UnitProofError("ERR_LOOKUP_TABLE_EVAL",
                             "invalid table_id in unit_prove_lookup_mapping_record_gpu");
    }
    if (table_N != tables.table_size(table_id) || !unit_is_pow2(query_D) ||
        query_D < table_N || query_D > kUnitMaxPhysElems ||
        query_in_view.is_public_sentinel() || query_out_view.is_public_sentinel() ||
        mult_view.is_public_sentinel()) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "table_N/query_D/view mismatch in unit_prove_lookup_mapping_record_gpu");
    }
    if (mult_view.view_mode != kViewDirect || mult_view.is_transposed()) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "lookup mapping mult_view must be non-transposed VIEW_DIRECT");
    }
    const UnitTensorMeta& m_meta_check = backend.meta(mult_view.tensor_id);
    const FrTensor& m_vec = backend.witness(mult_view.tensor_id);
    const std::uint64_t m_phys =
        static_cast<std::uint64_t>(m_meta_check.phys_rows) * m_meta_check.phys_cols;
    if (m_meta_check.logical_rows != 1U || m_meta_check.logical_cols != table_N ||
        m_phys != table_N || m_vec.size != table_N) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "lookup mapping multiplicity witness shape/size != table_N");
    }
    const std::int32_t table_low = tables.table_low(table_id);
    const std::uint32_t K = unit_log2_pow2(query_D);
    const std::uint32_t inv_c = std::min<std::uint32_t>(query_D, kUnitMaxPhysCols);
    const std::uint32_t inv_r = query_D / inv_c;
    const std::uint32_t d_inv_c = unit_log2_pow2(inv_c);
    absorb_rec_hdr(backend, kRecLookupMapping, seq_idx);

    const auto vin48 = query_in_view.encode48();
    const auto vout48 = query_out_view.encode48();
    const auto vm48 = mult_view.encode48();
    UnitByteWriter mw;
    mw.write_u32(query_D);
    mw.write_u32(table_N);
    mw.write_u16(table_id);
    mw.write_bytes(vin48.data(), vin48.size());
    mw.write_bytes(vout48.data(), vout48.size());
    mw.write_bytes(vm48.data(), vm48.size());
    backend.absorb("lum.meta", mw.buf.data(), mw.buf.size());

    const UnitFr r_c = backend.challenge_one("lum.rc");
    const UnitFr beta = backend.challenge_one("lum.beta");

    const FrTensor& dev_M = backend.ctx().pub_table_gpu(table_id);

    FrTensor T_com(table_N);
    FrTensor S_com(query_D);
    std::unique_ptr<FrTensor> B_vec;
    std::unique_ptr<FrTensor> A_vec;
    {
        UnitScopedTimer t_lu(backend.timing(), kCatLookup);
        rp_combine_mapping_table_kernel<<<rp_grid(table_N), 256>>>(
            T_com.gpu_data, table_low, dev_M.gpu_data, unit_fr_to_fr(r_c), table_N);
        check_rp_cuda(cudaGetLastError(), "lum combine T launch");
        check_rp_cuda(cudaDeviceSynchronize(), "lum combine T sync");

        auto q_in_flat = materialize_flat_lookup_query_gpu(backend, query_in_view, query_D);
        auto q_out_flat = materialize_flat_lookup_query_gpu(backend, query_out_view, query_D);
        rp_combine_linear_kernel<<<rp_grid(query_D), 256>>>(
            S_com.gpu_data, q_in_flat->gpu_data, q_out_flat->gpu_data,
            unit_fr_to_fr(r_c), query_D);
        check_rp_cuda(cudaGetLastError(), "lum combine S launch");
        check_rp_cuda(cudaDeviceSynchronize(), "lum combine S sync");
        q_in_flat.reset();
        q_out_flat.reset();

        B_vec = compute_inv_plus_beta_gpu(T_com, beta, "REC_LOOKUP_MAPPING T_com");
        A_vec = compute_inv_plus_beta_gpu(S_com, beta, "REC_LOOKUP_MAPPING S_com");
    }

    std::vector<UnitFr> inv_blinders;
    std::vector<UnitG1Affine> inv_rows;
    {
        UnitScopedTimer t_cm(backend.timing(), kCatCommit);
        inv_rows = backend.commit_inline_rows(seq_idx, 0U, *A_vec, inv_r, inv_c, &inv_blinders);
    }
    for (std::uint32_t r = 0; r < inv_r; ++r) {
        backend.absorb_g1_aff96("lum.inv." + std::to_string(r), inv_rows[r]);
    }

    const UnitFr alpha = backend.challenge_one("lum.alpha");
    const std::vector<UnitFr> u = backend.challenge("lum.u", K);

    if (backend.is_zk_masked()) {
        const UnitProverContext& c = backend.ctx();
        UnitTranscript& fs = backend.transcript_mut();
        const std::string& sk = backend.blinding_key();
        const std::uint32_t n = unit_log2_pow2(table_N);
        const UnitFr alpha_sq_init = fr_sqr(alpha);
        const UnitFr y_pub = fr_add(alpha, alpha_sq_init);

        UnitZkMaskPoly mask = sample_and_commit_mask_gpu(
            backend, "lum.mask", UnitMaskKind::Plain, K, 3U, {});
        const UnitScalarOpening open_h = commit_zk_scalar(backend, "lum.h", mask.hypercube_sum());
        backend.absorb_g1_aff96("lum.mask.cg", mask.commit);
        const UnitBatchPoK2BaseProof init_pok = unit_zk_prove_batch_pok2(
            fs, sk, "lum.init.pok", {open_h}, c.U_ipa, c.H_blind);

        const UnitFr rho = backend.challenge_one("lum.rho");
        if (fr_is_zero(rho)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "REC_LOOKUP_MAPPING rho == 0");
        }
        const UnitFr s_0 = fr_add(y_pub, fr_mul(rho, open_h.value));
        backend.absorb_fr("lum.s0", s_0);
        const UnitG1Affine D_0 = g1_linear_comb_cpu({open_h.commit, c.U_ipa},
                                                    {rho, fr_sub(y_pub, s_0)});
        const UnitSchnorrHProof init_lin = unit_zk_prove_schnorr_h(
            fs, sk, "lum.init.lin", D_0, fr_mul(rho, open_h.blinder), c.H_blind);

        const LookupSumcheckOut sc = run_lookup_sumcheck_gpu(
            backend, "lum.", *A_vec, S_com, *B_vec, T_com, m_vec,
            alpha, beta, u, &mask, &rho, &s_0);

        const UnitResolvedViewOpening res_in = unit_resolve_flat_view_opening_ctx(
            query_in_view, backend.meta(query_in_view.tensor_id), sc.v_full, ectx);
        const UnitResolvedViewOpening res_out = unit_resolve_flat_view_opening_ctx(
            query_out_view, backend.meta(query_out_view.tensor_id), sc.v_full, ectx);
        const UnitFr v_qin = eval_view_mle_gpu(backend, query_in_view.tensor_id, res_in);
        const UnitFr v_qout = eval_view_mle_gpu(backend, query_out_view.tensor_id, res_out);
        if (fr_add(v_qin, fr_mul(r_c, v_qout)) != sc.terminal[1]) {
            throw UnitProofError("ERR_LOOKUP_TERMINAL",
                                 "REC_LOOKUP_MAPPING v1.3 v_qin + r_c*v_qout != S_com(v)");
        }

        const UnitScalarOpening open_gr = commit_zk_scalar(backend, "lum.gr", mask.eval_at(sc.v_full));
        const UnitScalarOpening open_A = commit_zk_scalar(backend, "lum.A", sc.terminal[0]);
        const UnitScalarOpening open_m = commit_zk_scalar(backend, "lum.m", sc.terminal[4]);
        const UnitScalarOpening open_qin = commit_zk_scalar(backend, "lum.qin", v_qin);
        const UnitScalarOpening open_qout = commit_zk_scalar(backend, "lum.qout", v_qout);
        UnitScalarOpening open_S{};
        open_S.value = sc.terminal[1];
        open_S.blinder = fr_add(open_qin.blinder, fr_mul(r_c, open_qout.blinder));
        open_S.commit = g1_linear_comb_cpu({open_qin.commit, open_qout.commit}, {fr_one(), r_c});
        const UnitScalarOpening open_AS =
            commit_zk_scalar(backend, "lum.AS", fr_mul(sc.terminal[0], sc.terminal[1]));

        const UnitBatchPoK2BaseProof term_pok = unit_zk_prove_batch_pok2(
            fs, sk, "lum.term.pok", {open_gr, open_m, open_qin, open_qout}, c.U_ipa, c.H_blind);
        const UnitPedersenMulProof mulp = unit_zk_prove_pedersen_mul(
            fs, sk, "lum.term.mul", open_A, open_S, open_AS, c.U_ipa, c.H_blind);

        UnitByteWriter pw;
        pw.write_u32(query_D);
        pw.write_u32(table_N);
        pw.write_u16(table_id);
        pw.write_u16(0U);
        query_in_view.serialize(pw);
        query_out_view.serialize(pw);
        mult_view.serialize(pw);
        for (std::uint32_t r = 0; r < inv_r; ++r) pw.write_g1(inv_rows[r]);
        pw.write_g1(mask.commit);
        pw.write_g1(open_h.commit);
        append_pok2_bytes(pw, init_pok);
        pw.write_fr(s_0);
        append_schnorr_h_bytes(pw, init_lin);
        for (std::uint32_t i = 0; i < K; ++i) {
            for (int j = 0; j < 4; ++j) pw.write_fr(sc.rounds[i][j]);
        }
        pw.write_fr(sc.final_claim);
        pw.write_g1(open_gr.commit);
        pw.write_g1(open_A.commit);
        pw.write_g1(open_m.commit);
        pw.write_g1(open_AS.commit);
        pw.write_g1(open_qin.commit);
        pw.write_g1(open_qout.commit);
        append_pok2_bytes(pw, term_pok);
        append_pedersen_mul_bytes(pw, mulp);

        prove_mask_combined_opening_cpu(backend, "lum.mask", mask, open_h, open_gr, sc.v_full, pw);

        const std::vector<UnitFr> p_inv_col(
            sc.v_full.begin(), sc.v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c));
        const std::vector<UnitFr> p_inv_row(
            sc.v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c), sc.v_full.end());
        const UnitResolvedViewOpening res_m = unit_resolve_flat_view_opening_ctx(
            mult_view, backend.meta(mult_view.tensor_id), sc.v2, ectx);

        prove_blind_claim_view_gpu(backend, "lum.open.in", vin48, query_in_view.tensor_id,
                                   res_in, open_qin, pw);
        prove_blind_claim_view_gpu(backend, "lum.open.out", vout48, query_out_view.tensor_id,
                                   res_out, open_qout, pw);
        {
            UnitScopedTimer t_op(backend.timing(), kCatOpening);
            static const char kInlineTag[] = "inline.inv";
            const UnitIpaProof open_inv = backend.prove_ipa_blind_claim_inline(
                "lum.open.inv", reinterpret_cast<const std::uint8_t*>(kInlineTag),
                sizeof(kInlineTag) - 1U, *A_vec, inv_blinders, inv_r, inv_c,
                p_inv_col, p_inv_row, open_A.commit, open_A.blinder);
            append_ipa_bytes(pw, open_inv);
        }
        prove_blind_claim_view_gpu(backend, "lum.open.m", vm48, mult_view.tensor_id,
                                   res_m, open_m, pw);

        const UnitLookupTableEval teval =
            unit_eval_mapping_table(tables, table_id, r_c, beta, sc.v2);
        const UnitFr a1 = fr_mul(alpha, unit_eval_eq(u, sc.v_full));
        const std::vector<UnitFr> u_low(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(n));
        const UnitFr a2 = fr_mul(alpha_sq_init, unit_eval_eq(u_low, sc.v2));
        const UnitFr r_ratio = fr_mul(fr_from_u64(table_N), fr_inv(fr_from_u64(query_D)));

        const UnitFr c_A = fr_add(fr_mul(a1, beta), fr_one());
        const UnitFr c_m = fr_neg(fr_mul(r_ratio, teval.B_eval));
        const UnitFr c_U = fr_sub(
            fr_mul(fr_mul(fr_mul(r_ratio, a2), teval.B_eval), fr_add(teval.T_eval, beta)),
            sc.final_claim);
        const UnitG1Affine D_f = g1_linear_comb_cpu(
            {open_AS.commit, open_A.commit, open_m.commit, open_gr.commit, c.U_ipa},
            {a1, c_A, c_m, rho, c_U});
        const UnitFr delta_f = fr_add(
            fr_add(fr_mul(a1, open_AS.blinder), fr_mul(c_A, open_A.blinder)),
            fr_add(fr_mul(c_m, open_m.blinder), fr_mul(rho, open_gr.blinder)));
        const UnitSchnorrHProof term_lin = unit_zk_prove_schnorr_h(
            fs, sk, "lum.term.lin", D_f, delta_f, c.H_blind);
        append_schnorr_h_bytes(pw, term_lin);
        emit_framed_record(kRecLookupMapping, seq_idx, pw.buf, record_stream);
        return;
    }

    const LookupSumcheckOut sc = run_lookup_sumcheck_gpu(
        backend, "lum.", *A_vec, S_com, *B_vec, T_com, m_vec, alpha, beta, u);

    UnitByteWriter pw;
    pw.write_u32(query_D);
    pw.write_u32(table_N);
    pw.write_u16(table_id);
    pw.write_u16(0U);
    query_in_view.serialize(pw);
    query_out_view.serialize(pw);
    mult_view.serialize(pw);
    for (std::uint32_t r = 0; r < inv_r; ++r) pw.write_g1(inv_rows[r]);
    for (std::uint32_t i = 0; i < K; ++i) {
        for (int j = 0; j < 4; ++j) pw.write_fr(sc.rounds[i][j]);
    }
    pw.write_fr(sc.final_claim);
    for (int k = 0; k < 5; ++k) pw.write_fr(sc.terminal[k]);

    const UnitResolvedViewOpening res_in = unit_resolve_flat_view_opening_ctx(
        query_in_view, backend.meta(query_in_view.tensor_id), sc.v_full, ectx);
    const UnitResolvedViewOpening res_out = unit_resolve_flat_view_opening_ctx(
        query_out_view, backend.meta(query_out_view.tensor_id), sc.v_full, ectx);
    const std::vector<UnitFr> p_inv_col(
        sc.v_full.begin(), sc.v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c));
    const std::vector<UnitFr> p_inv_row(
        sc.v_full.begin() + static_cast<std::ptrdiff_t>(d_inv_c), sc.v_full.end());
    const UnitResolvedViewOpening res_m = unit_resolve_flat_view_opening_ctx(
        mult_view, backend.meta(mult_view.tensor_id), sc.v2, ectx);

    const UnitIpaProof open_in =
        backend.prove_ipa_registered("lum.open.in", query_in_view, res_in.p_col, res_in.p_row);
    const UnitIpaProof open_out =
        backend.prove_ipa_registered("lum.open.out", query_out_view, res_out.p_col, res_out.p_row);
    static const char kInlineTag[] = "inline.inv";
    const UnitIpaProof open_inv = backend.prove_ipa_inline_blinded(
        "lum.open.inv", reinterpret_cast<const std::uint8_t*>(kInlineTag),
        sizeof(kInlineTag) - 1U, *A_vec, inv_blinders, inv_r, inv_c, p_inv_col, p_inv_row);
    const UnitIpaProof open_m =
        backend.prove_ipa_registered("lum.open.m", mult_view, res_m.p_col, res_m.p_row);

    append_ipa_bytes(pw, open_in);
    append_ipa_bytes(pw, open_out);
    append_ipa_bytes(pw, open_inv);
    append_ipa_bytes(pw, open_m);
    emit_framed_record(kRecLookupMapping, seq_idx, pw.buf, record_stream);
}

void unit_prove_rescale_record_gpu(UnitProverBackend& backend,
                                   std::uint32_t seq_idx,
                                   std::uint32_t M,
                                   std::uint32_t N,
                                   std::uint32_t scale_s,
                                   std::uint16_t quotient_limbs,
                                   const UnitTensorView& input_view,
                                   const UnitTensorView& quotient_view,
                                   const UnitTensorView& remainder_view,
                                   const UnitTensorView& q_limbs_view,
                                   const UnitTensorView& rem_query_view,
                                   std::uint32_t rem_query_D,
                                   std::uint32_t rem_mult_tid,
                                   const UnitTensorView& ql_query_view,
                                   std::uint32_t ql_query_D,
                                   std::uint32_t ql_mult_tid,
                                   std::vector<std::uint8_t>& record_stream) {
    if (M == 0U || N == 0U || quotient_limbs != 4U ||
        scale_s < 2U || scale_s > kUnitS1FixedPointQ || !unit_is_pow2(scale_s)) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "invalid REC_RESCALE parameters");
    }
    const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    absorb_rec_hdr(backend, kRecRescale, seq_idx);

    const auto vin48 = input_view.encode48();
    const auto vq48 = quotient_view.encode48();
    const auto vrem48 = remainder_view.encode48();
    const auto vql48 = q_limbs_view.encode48();
    UnitByteWriter mw;
    mw.write_u32(M);
    mw.write_u32(N);
    mw.write_u32(scale_s);
    mw.write_u16(quotient_limbs);
    mw.write_bytes(vin48.data(), vin48.size());
    mw.write_bytes(vq48.data(), vq48.size());
    mw.write_bytes(vrem48.data(), vrem48.size());
    mw.write_bytes(vql48.data(), vql48.size());
    backend.absorb("rs.meta", mw.buf.data(), mw.buf.size());

    UnitByteWriter pw;
    pw.write_u32(M);
    pw.write_u32(N);
    pw.write_u32(scale_s);
    pw.write_u16(quotient_limbs);
    pw.write_u16(0U);
    input_view.serialize(pw);
    quotient_view.serialize(pw);
    remainder_view.serialize(pw);
    q_limbs_view.serialize(pw);

    // Sub-body 1: rs.eq.
    const std::vector<UnitAffineTermSpec> eq_terms = {
        {fr_one(), input_view},
        {fr_neg(fr_from_u64(scale_s)), quotient_view},
        {fr_neg(fr_one()), remainder_view},
    };
    prove_affine_body_gpu(backend, "rs.eq.", M, N, fr_zero(), eq_terms, pw);

    // Sub-body 2: rs.rem.
    const std::int32_t rem_low = -static_cast<std::int32_t>(scale_s >> 1);
    prove_lookup_range_body_gpu(backend, seq_idx, 0U, "rs.rem.", rem_query_D, scale_s, rem_low,
                                rem_query_view, view_direct(rem_mult_tid), pw);

    // Sub-body 3: rs.qrec.
    std::vector<UnitAffineTermSpec> qrec_terms;
    qrec_terms.reserve(1U + quotient_limbs);
    qrec_terms.push_back({fr_one(), quotient_view});
    const UnitFr base16 = fr_from_u64(65536ULL);
    UnitFr pow_val = fr_one();
    for (std::uint16_t l = 0; l < quotient_limbs; ++l) {
        qrec_terms.push_back({fr_neg(pow_val), view_row_select(q_limbs_view.tensor_id, l, Mp)});
        pow_val = fr_mul(pow_val, base16);
    }
    prove_affine_body_gpu(backend, "rs.qrec.", M, N, fr_from_u64(1ULL << 63), qrec_terms, pw);

    // Sub-body 4: rs.qlimb.
    prove_lookup_range_body_gpu(backend, seq_idx, 1U, "rs.qlimb.", ql_query_D, 65536U, 0,
                                ql_query_view, view_direct(ql_mult_tid), pw);

    emit_framed_record(kRecRescale, seq_idx, pw.buf, record_stream);
}

void unit_prove_rescale_2limb_record_gpu(UnitProverBackend& backend,
                                         std::uint32_t seq_idx,
                                         std::uint32_t M,
                                         std::uint32_t N,
                                         std::uint32_t scale_s,
                                         std::uint16_t quotient_limbs,
                                         const UnitTensorView& input_view,
                                         const UnitTensorView& quotient_view,
                                         const UnitTensorView& remainder_view,
                                         const UnitTensorView& r_lo_view,
                                         const UnitTensorView& r_hi_view,
                                         const UnitTensorView& q_limbs_view,
                                         const UnitTensorView& r_lo_query_view,
                                         std::uint32_t r_lo_query_D,
                                         std::uint32_t r_lo_mult_tid,
                                         const UnitTensorView& r_hi_query_view,
                                         std::uint32_t r_hi_query_D,
                                         std::uint32_t r_hi_mult_tid,
                                         const UnitTensorView& ql_query_view,
                                         std::uint32_t ql_query_D,
                                         std::uint32_t ql_mult_tid,
                                         std::vector<std::uint8_t>& record_stream) {
    if (!backend.eval_ctx().is_v11 || M == 0U || N == 0U ||
        scale_s != kUnitS2ProbScaleP || quotient_limbs != 4U) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "invalid two-limb REC_RESCALE parameters");
    }
    const std::uint32_t Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    absorb_rec_hdr(backend, kRecRescale, seq_idx);

    const auto vin48 = input_view.encode48();
    const auto vq48 = quotient_view.encode48();
    const auto vrem48 = remainder_view.encode48();
    const auto vrlo48 = r_lo_view.encode48();
    const auto vrhi48 = r_hi_view.encode48();
    const auto vql48 = q_limbs_view.encode48();
    UnitByteWriter mw;
    mw.write_u32(M);
    mw.write_u32(N);
    mw.write_u32(scale_s);
    mw.write_u16(quotient_limbs);
    mw.write_u16(0U);
    mw.write_bytes(vin48.data(), vin48.size());
    mw.write_bytes(vq48.data(), vq48.size());
    mw.write_bytes(vrem48.data(), vrem48.size());
    mw.write_bytes(vrlo48.data(), vrlo48.size());
    mw.write_bytes(vrhi48.data(), vrhi48.size());
    mw.write_bytes(vql48.data(), vql48.size());
    backend.absorb("rescale.meta", mw.buf.data(), mw.buf.size());

    UnitByteWriter pw;
    pw.write_u32(M);
    pw.write_u32(N);
    pw.write_u32(scale_s);
    pw.write_u16(quotient_limbs);
    pw.write_u16(0U);
    input_view.serialize(pw);
    quotient_view.serialize(pw);
    remainder_view.serialize(pw);
    r_lo_view.serialize(pw);
    r_hi_view.serialize(pw);
    q_limbs_view.serialize(pw);

    const std::vector<UnitAffineTermSpec> eq_terms = {
        {fr_one(), input_view},
        {fr_neg(fr_from_u64(scale_s)), quotient_view},
        {fr_neg(fr_one()), remainder_view},
    };
    prove_affine_body_gpu(backend, "rescale.eq.", M, N, fr_zero(), eq_terms, pw);

    const std::vector<UnitAffineTermSpec> rem_terms = {
        {fr_one(), remainder_view},
        {fr_neg(fr_one()), r_lo_view},
        {fr_neg(fr_from_u64(65536ULL)), r_hi_view},
    };
    prove_affine_body_gpu(backend, "rescale.rem_decomp.", M, N,
                          fr_from_u64(524288ULL), rem_terms, pw);

    prove_lookup_range_body_gpu(backend, seq_idx, 0U, "rescale.rem_lo.", r_lo_query_D, 65536U, 0,
                                r_lo_query_view, view_direct(r_lo_mult_tid), pw);

    prove_lookup_range_body_gpu(backend, seq_idx, 1U, "rescale.rem_hi.", r_hi_query_D, 16U, 0,
                                r_hi_query_view, view_direct(r_hi_mult_tid), pw);

    std::vector<UnitAffineTermSpec> qrec_terms;
    qrec_terms.reserve(1U + quotient_limbs);
    qrec_terms.push_back({fr_one(), quotient_view});
    const UnitFr base16 = fr_from_u64(65536ULL);
    UnitFr pow_val = fr_one();
    for (std::uint16_t l = 0; l < quotient_limbs; ++l) {
        qrec_terms.push_back({fr_neg(pow_val), view_row_select(q_limbs_view.tensor_id, l, Mp)});
        pow_val = fr_mul(pow_val, base16);
    }
    prove_affine_body_gpu(backend, "rescale.ql_eq.", M, N,
                          fr_from_u64(1ULL << 63), qrec_terms, pw);

    prove_lookup_range_body_gpu(backend, seq_idx, 2U, "rescale.ql_range.", ql_query_D, 65536U, 0,
                                ql_query_view, view_direct(ql_mult_tid), pw);

    emit_framed_record(kRecRescale, seq_idx, pw.buf, record_stream);
}

void unit_prove_layer_boundary_record_gpu(UnitProverBackend& backend,
                                          std::uint32_t seq_idx,
                                          std::uint32_t left_layer,
                                          std::uint32_t right_layer,
                                          std::uint32_t fwd_tid,
                                          std::uint32_t bwd_tid,
                                          std::vector<std::uint8_t>& record_stream) {
    if (!backend.eval_ctx().is_v11 || right_layer != left_layer + 1U) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD", "invalid REC_LAYER_BOUNDARY");
    }
    absorb_rec_hdr(backend, kRecLayerBoundary, seq_idx);
    UnitByteWriter pw;
    pw.write_u32(left_layer);
    pw.write_u32(right_layer);
    pw.write_u32(fwd_tid);
    pw.write_u32(fwd_tid);
    pw.write_u32(bwd_tid);
    pw.write_u32(bwd_tid);
    backend.absorb("boundary.link", pw.buf.data(), pw.buf.size());
    emit_framed_record(kRecLayerBoundary, seq_idx, pw.buf, record_stream);
}

void unit_prove_embed_row_select_record_gpu(UnitProverBackend& backend,
                                            std::uint32_t seq_idx,
                                            std::uint32_t embed_tid,
                                            std::uint32_t out_tid,
                                            std::uint32_t T,
                                            std::uint32_t D,
                                            std::uint32_t V,
                                            std::vector<std::uint8_t>& record_stream) {
    if (backend.is_zk_masked()) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "REC_EMBED_ROW_SELECT is forbidden in VLUNIT v1.3");
    }
    const UnitEvalContext& ectx = backend.eval_ctx();
    const std::vector<std::uint32_t>* tok_ptr = backend.token_ids_host();
    if (!ectx.is_v11 || tok_ptr == nullptr || tok_ptr->size() != T ||
        embed_tid != 0U || out_tid != 3U ||
        T != ectx.batch_size * ectx.seq_len || D != ectx.hidden_dim ||
        V != ectx.vocab_size) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "invalid REC_EMBED_ROW_SELECT metadata or token_ids");
    }
    const UnitTensorMeta& m_emb = backend.meta(embed_tid);
    const UnitTensorMeta& m_out = backend.meta(out_tid);
    if (m_emb.logical_rows != V || m_emb.logical_cols != D || m_emb.phys_cols != D ||
        m_out.logical_rows != T || m_out.logical_cols != D ||
        m_out.phys_rows != T || m_out.phys_cols != D) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "REC_EMBED_ROW_SELECT tensor shape mismatch");
    }

    absorb_rec_hdr(backend, kRecEmbedRowSelect, seq_idx);

    UnitByteWriter mw;
    mw.write_u32(embed_tid);
    mw.write_u32(out_tid);
    mw.write_u32(T);
    mw.write_u32(D);
    mw.write_u32(V);
    backend.absorb("embed.meta", mw.buf.data(), mw.buf.size());

    UnitByteWriter tw;
    tw.buf.reserve(static_cast<std::size_t>(T) * 4U);
    for (std::uint32_t tok : *tok_ptr) {
        if (tok >= V) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "REC_EMBED_ROW_SELECT token_id >= vocab_size");
        }
        tw.write_u32(tok);
    }
    const std::array<std::uint8_t, 32> tok_sha =
        unit_sha256_bytes(tw.buf.data(), tw.buf.size());
    backend.absorb("embed.tokens_sha256", tok_sha.data(), tok_sha.size());

    const std::uint32_t d_t = unit_log2_pow2(T);
    const std::uint32_t d_d = unit_log2_pow2(D);
    const std::vector<UnitFr> r_pos = backend.challenge("embed.r_pos", d_t);
    const std::vector<UnitFr> r_col = backend.challenge("embed.r_col", d_d);
    const std::vector<UnitFr> w_pos = unit_mle_weights(r_pos);

    std::vector<Fr_t> h_wpos(T);
    for (std::uint32_t t = 0; t < T; ++t) h_wpos[t] = unit_fr_to_fr(w_pos[t]);

    FrTensor d_wpos(T, h_wpos.data());
    RpDevMemGuard g_toks;
    check_rp_cuda(cudaMalloc(&g_toks.ptr, static_cast<std::size_t>(T) * sizeof(uint)),
                  "embed token_ids malloc");
    check_rp_cuda(cudaMemcpy(g_toks.ptr, tok_ptr->data(),
                             static_cast<std::size_t>(T) * sizeof(uint),
                             cudaMemcpyHostToDevice),
                  "embed token_ids upload");

    FrTensor agg_row(D);
    const FrTensor& w_embed = backend.witness(embed_tid);
    rp_embed_agg_row_kernel<<<rp_grid(D), 256>>>(
        w_embed.gpu_data, static_cast<const uint*>(g_toks.ptr),
        d_wpos.gpu_data, agg_row.gpu_data, T, D);
    check_rp_cuda(cudaGetLastError(), "embed agg_row launch");
    check_rp_cuda(cudaDeviceSynchronize(), "embed agg_row sync");

    UnitByteWriter out_tgt;
    out_tgt.write_u32(out_tid);
    const UnitIpaProof open_out = backend.prove_ipa_registered_bytes(
        "embed.open_out", out_tgt.buf.data(), out_tgt.buf.size(), out_tid, r_col, r_pos);

    UnitByteWriter emb_tgt;
    static const char kAggPrefix[] = "embed.agg";
    emb_tgt.write_bytes(kAggPrefix, sizeof(kAggPrefix) - 1U);
    emb_tgt.write_u32(embed_tid);
    UnitIpaProof open_emb{};
    const std::vector<UnitFr>* emb_blinders = backend.tensor_blinders(embed_tid);
    if (emb_blinders != nullptr) {
        UnitFr agg_rho = fr_zero();
        for (std::uint32_t t = 0; t < T; ++t) {
            const std::uint32_t v = (*tok_ptr)[t];
            if (v >= emb_blinders->size()) {
                throw UnitProofError("ERR_BOUNDS",
                                     "REC_EMBED_ROW_SELECT token_id >= embed blinders size");
            }
            agg_rho = fr_add(agg_rho, fr_mul(w_pos[t], (*emb_blinders)[v]));
        }
        open_emb = backend.prove_ipa_inline_blinded(
            "embed.open_emb", emb_tgt.buf.data(), emb_tgt.buf.size(),
            agg_row, std::vector<UnitFr>{agg_rho}, 1U, D, r_col, {});
    } else {
        open_emb = backend.prove_ipa_inline(
            "embed.open_emb", emb_tgt.buf.data(), emb_tgt.buf.size(),
            agg_row, 1U, D, r_col, {});
    }

    if (open_out.claim != open_emb.claim) {
        throw UnitProofError("ERR_PERM_MISMATCH",
                             "REC_EMBED_ROW_SELECT prover self-check y_out != y_emb");
    }

    UnitByteWriter pw;
    pw.write_bytes(mw.buf.data(), mw.buf.size());
    append_ipa_bytes(pw, open_out);
    append_ipa_bytes(pw, open_emb);
    emit_framed_record(kRecEmbedRowSelect, seq_idx, pw.buf, record_stream);
}

void unit_prove_scheduled_relation_gpu(UnitProverBackend& backend,
                                       const UnitScheduledRecord& srec,
                                       std::vector<std::uint8_t>& record_stream) {
    switch (srec.record_type) {
        case kRecMaskZero:
            unit_prove_mask_zero_record_gpu(
                backend, srec.seq_idx, srec.rows, srec.cols, srec.had_out, record_stream);
            break;
        case kRecAffineEqual:
            unit_prove_affine_equal_record_gpu(
                backend, srec.seq_idx, srec.rows, srec.cols,
                srec.const_term, srec.affine_terms, record_stream);
            break;
        case kRecRopePairPerm:
            unit_prove_rope_pair_perm_record_gpu(
                backend, srec.seq_idx, srec.num_tokens_heads, srec.half_hd,
                srec.perm_in, srec.perm_paired, record_stream);
            break;
        case kRecHadamard:
            unit_prove_hadamard_record_gpu(
                backend, srec.seq_idx, srec.rows, srec.cols,
                srec.had_out, srec.had_left, srec.had_right, record_stream);
            break;
        case kRecMatmul:
            unit_prove_matmul_record_gpu(
                backend, srec.seq_idx, srec.mm_m, srec.mm_k, srec.mm_n,
                srec.mm_a, srec.mm_b, srec.mm_c, record_stream);
            break;
        case kRecLookupRange:
            unit_prove_lookup_range_record_gpu(
                backend, srec.seq_idx, srec.lu_query_D, srec.lu_table_N,
                srec.lu_table_low, srec.lu_query_in, srec.lu_mult, record_stream);
            break;
        case kRecLookupMapping:
            unit_prove_lookup_mapping_record_gpu(
                backend, srec.seq_idx, srec.lu_query_D, srec.lu_table_N,
                srec.lu_table_id, srec.lu_query_in, srec.lu_query_out,
                srec.lu_mult, record_stream);
            break;
        case kRecRescale:
            if (srec.rs_scale_s == kUnitS2ProbScaleP) {
                unit_prove_rescale_2limb_record_gpu(
                    backend, srec.seq_idx, srec.rows, srec.cols,
                    srec.rs_scale_s, srec.rs_quotient_limbs,
                    srec.rs_input, srec.rs_quotient, srec.rs_remainder,
                    srec.rs_r_lo, srec.rs_r_hi, srec.rs_q_limbs,
                    srec.rs_r_lo_query_view, srec.rs_r_lo_query_D, srec.rs_r_lo_mult_tid,
                    srec.rs_r_hi_query_view, srec.rs_r_hi_query_D, srec.rs_r_hi_mult_tid,
                    srec.rs_ql_query_view, srec.rs_ql_query_D, srec.rs_ql_mult_tid,
                    record_stream);
            } else {
                unit_prove_rescale_record_gpu(
                    backend, srec.seq_idx, srec.rows, srec.cols,
                    srec.rs_scale_s, srec.rs_quotient_limbs,
                    srec.rs_input, srec.rs_quotient, srec.rs_remainder, srec.rs_q_limbs,
                    srec.rs_rem_query_view, srec.rs_rem_query_D, srec.rs_rem_mult_tid,
                    srec.rs_ql_query_view, srec.rs_ql_query_D, srec.rs_ql_mult_tid,
                    record_stream);
            }
            break;
        case kRecLayerBoundary:
            unit_prove_layer_boundary_record_gpu(
                backend, srec.seq_idx, srec.lb_left_layer, srec.lb_right_layer,
                srec.lb_fwd_tid, srec.lb_bwd_tid, record_stream);
            break;
        case kRecEmbedRowSelect:
            unit_prove_embed_row_select_record_gpu(
                backend, srec.seq_idx, srec.emb_tid, srec.emb_out_tid,
                srec.emb_T, srec.emb_D, srec.emb_V, record_stream);
            break;
        default:
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "unsupported record_type in unit_prove_scheduled_relation_gpu");
    }
}

// ---- Full Single-Layer Prover Relation Sink ----

void UnitProverRelationSink::on_relation(UnitTensorRegistry& reg,
                                         const UnitScheduledRecord& srec,
                                         std::vector<std::uint8_t>& record_stream) {
    UnitRegistryProverAdapter adapter(reg);
    unit_prove_scheduled_relation_gpu(adapter, srec, record_stream);
    ++proved_relations;
}

}  // namespace verilora_gpu
