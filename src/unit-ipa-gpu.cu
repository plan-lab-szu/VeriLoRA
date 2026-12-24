#include "unit-ipa-gpu.cuh"

#include "safe-generators.cuh"
#include "unit-prf.hpp"

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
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

template <typename T>
class ReusableDeviceBuf {
 public:
    ReusableDeviceBuf() = default;
    ~ReusableDeviceBuf() noexcept { release_noexcept(); }
    ReusableDeviceBuf(const ReusableDeviceBuf&) = delete;
    ReusableDeviceBuf& operator=(const ReusableDeviceBuf&) = delete;

    bool try_ensure(std::size_t count, const char* context) {
        if (count <= cap_) return true;
        T* next_ptr = nullptr;
        const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&next_ptr), count * sizeof(T));
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            return false;
        }
        check_ipa_cuda(status, context);
        if (ptr_) {
            (void)cudaFree(ptr_);
        }
        ptr_ = next_ptr;
        cap_ = count;
        return true;
    }

    void ensure(std::size_t count, const char* context) {
        if (!try_ensure(count, context)) check_ipa_cuda(cudaErrorMemoryAllocation, context);
    }

    void release_noexcept() noexcept {
        if (ptr_) {
            (void)cudaFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    // Drop cached pointer without calling cudaFree (used ONLY when
    // cudaPointerGetAttributes reports the pointer is no longer valid in the
    // active CUDA context, e.g. after cudaDeviceReset()).
    void detach_noexcept() noexcept {
        ptr_ = nullptr;
        cap_ = 0;
    }

    T* get() const noexcept { return ptr_; }

 private:
    T* ptr_ = nullptr;
    std::size_t cap_ = 0;
};

constexpr uint kIpaPippWinBits = 4U;
constexpr uint kIpaPippBuckets = 8U;   // Signed 4-bit Booth digits in [-8, +8] -> buckets 1..8
constexpr uint kIpaPippWindows = 64U;  // 64 * 4 = 256 bits (canonical Fr < 2^255 => carry_64 == 0)
constexpr uint kIpaPippBlock = 32U;
constexpr uint kIpaReduceBlock = 128U;
constexpr uint kIpaFrReduceBlock = 256U;
constexpr uint kIpaFrFinalBlock = 64U;
constexpr uint kIpaMaxFrReduceBlocks = 64U;
constexpr uint kCommitBlock = 128U;

struct IpaEqFactors {
    Fr_t f0[verilora_unit::kUnitMaxRowBits];
    Fr_t f1[verilora_unit::kUnitMaxRowBits];
};

struct IpaRoundGpuOut {
    Fr_t c_lr[2];
    G1Jacobian_t win_out[2U * kIpaPippWindows];
};

struct IpaClaimGpuOut {
    Fr_t claim;
    int noncanonical;
};

static_assert(std::is_trivially_copyable<IpaRoundGpuOut>::value &&
                  std::is_trivially_copyable<IpaClaimGpuOut>::value,
              "GPU IPA readback structs must be trivially copyable");

// A 16-bit signed window needs buckets for magnitudes 1..32768. Index zero
// represents 32768. Keep the two sides separate through every reduction.
constexpr uint kBucketCount = 1U << 15;
constexpr uint kBucketSlots = 32;
struct LrBuckets {
    uint overflow;
    uint counts[2*kBucketCount];
    uint slots[kBucketSlots][2*kBucketCount];
    G1Jacobian_t sums[2*kBucketCount];
    G1Jacobian_t digits[2*(256+128)];
};

struct IpaWorkspace {
    std::mutex mu;
    int device = -1;

    ReusableDeviceBuf<int> d_ctx_probe;
    ReusableDeviceBuf<Fr_t> d_w_row;
    ReusableDeviceBuf<Fr_t> d_a[2];
    ReusableDeviceBuf<Fr_t> d_b[2];
    ReusableDeviceBuf<Fr_t> d_s[2];
    ReusableDeviceBuf<Fr_t> d_sc_l;
    ReusableDeviceBuf<Fr_t> d_sc_r;
    ReusableDeviceBuf<G1Jacobian_t> d_grp_win;
    ReusableDeviceBuf<IpaRoundGpuOut> d_round_out;
    ReusableDeviceBuf<IpaClaimGpuOut> d_claim_out;
    ReusableDeviceBuf<Fr_t> d_partial_fr_l;
    ReusableDeviceBuf<Fr_t> d_partial_fr_r;

    ReusableDeviceBuf<G1Jacobian_t> d_commit_partial;
    ReusableDeviceBuf<G1Jacobian_t> d_commit_rows;
    ReusableDeviceBuf<G1Affine_t> d_multiples;
    ReusableDeviceBuf<G1Jacobian_t> d_basis;
    uint basis_cols = 0;
    ReusableDeviceBuf<LrBuckets> d_buckets;

    bool has_cached_hblind = false;
    UnitG1Affine cached_hblind{};
    verilora_unit::UnitIpaUPrimeTable cached_hblind_tbl{};

    void bind_current_device() {
        int cur = 0;
        check_ipa_cuda(cudaGetDevice(&cur), "workspace cudaGetDevice");
        if (device != cur) {
            release_all_noexcept();
            (void)cudaGetLastError();
            device = cur;
        } else if (d_ctx_probe.get() != nullptr) {
            cudaPointerAttributes attr{};
            const cudaError_t pst =
                cudaPointerGetAttributes(&attr, d_ctx_probe.get());
            if (pst != cudaSuccess || attr.type != cudaMemoryTypeDevice) {
                (void)cudaGetLastError();
                detach_all_noexcept();
            } else if (attr.device != cur) {
                release_all_noexcept();
                (void)cudaGetLastError();
            }
        }
        d_ctx_probe.ensure(1U, "workspace d_ctx_probe cudaMalloc");
    }

    void release_all_noexcept() noexcept {
        d_multiples.release_noexcept();
        d_basis.release_noexcept();
        d_buckets.release_noexcept();
        basis_cols = 0;
        d_ctx_probe.release_noexcept();
        d_w_row.release_noexcept();
        d_a[0].release_noexcept();
        d_a[1].release_noexcept();
        d_b[0].release_noexcept();
        d_b[1].release_noexcept();
        d_s[0].release_noexcept();
        d_s[1].release_noexcept();
        d_sc_l.release_noexcept();
        d_sc_r.release_noexcept();
        d_grp_win.release_noexcept();
        d_round_out.release_noexcept();
        d_claim_out.release_noexcept();
        d_partial_fr_l.release_noexcept();
        d_partial_fr_r.release_noexcept();
        d_commit_partial.release_noexcept();
        d_commit_rows.release_noexcept();
    }

    void detach_all_noexcept() noexcept {
        d_multiples.detach_noexcept();
        d_basis.detach_noexcept();
        d_buckets.detach_noexcept();
        basis_cols = 0;
        d_ctx_probe.detach_noexcept();
        d_w_row.detach_noexcept();
        d_a[0].detach_noexcept();
        d_a[1].detach_noexcept();
        d_b[0].detach_noexcept();
        d_b[1].detach_noexcept();
        d_s[0].detach_noexcept();
        d_s[1].detach_noexcept();
        d_sc_l.detach_noexcept();
        d_sc_r.detach_noexcept();
        d_grp_win.detach_noexcept();
        d_round_out.detach_noexcept();
        d_claim_out.detach_noexcept();
        d_partial_fr_l.detach_noexcept();
        d_partial_fr_r.detach_noexcept();
        d_commit_partial.detach_noexcept();
        d_commit_rows.detach_noexcept();
    }
};

IpaWorkspace& get_ipa_workspace() {
    static IpaWorkspace ws;
    return ws;
}

__device__ inline bool dev_fr_is_canonical(const Fr_t& s) {
    const uint kR[8] = {
        0x00000001U, 0xffffffffU, 0xfffe5bfeU, 0x53bda402U,
        0x09a1d805U, 0x3339d808U, 0x299d7d48U, 0x73eda753U
    };
    for (int limb = 7; limb >= 0; --limb) {
        if (s.val[limb] < kR[limb]) return true;
        if (s.val[limb] > kR[limb]) return false;
    }
    return false;
}

__device__ inline Fr_t dev_fr_mul_std(Fr_t a, Fr_t b) {
    return blstrs__scalar__Scalar_mul(blstrs__scalar__Scalar_mont(a), b);
}

__global__ void unit_ipa_eq_expand_kernel(IpaEqFactors factors,
                                          Fr_t* out,
                                          uint bits,
                                          int* clear_flag) {
    __shared__ Fr_t s_f0_m[verilora_unit::kUnitMaxRowBits];
    __shared__ Fr_t s_f1_m[verilora_unit::kUnitMaxRowBits];
    if (threadIdx.x < bits) {
        s_f0_m[threadIdx.x] = blstrs__scalar__Scalar_mont(factors.f0[threadIdx.x]);
        s_f1_m[threadIdx.x] = blstrs__scalar__Scalar_mont(factors.f1[threadIdx.x]);
    }
    __syncthreads();

    const uint n = 1U << bits;
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0U && clear_flag != nullptr) {
        *clear_flag = 0;
    }
    if (idx >= n) return;

    // Standard-form 1 (blstrs__scalar__Scalar_ONE is in Montgomery form).
    Fr_t acc = {1U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
    for (uint b = 0U; b < bits; ++b) {
        const Fr_t factor_m = ((idx >> b) & 1U) ? s_f1_m[b] : s_f0_m[b];
        acc = blstrs__scalar__Scalar_mul(factor_m, acc);
    }
    out[idx] = acc;
}

__global__ void unit_ipa_fold_rows_kernel(const Fr_t* mat,
                                          const Fr_t* w_row,
                                          Fr_t* a_out,
                                          uint rows,
                                          uint cols,
                                          int* noncanonical_flag) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    Fr_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint r = 0; r < rows; ++r) {
        const Fr_t v = mat[static_cast<std::size_t>(r) * cols + c];
        if (!dev_fr_is_canonical(v)) {
            atomicExch(noncanonical_flag, 1);
        }
        const Fr_t prod = dev_fr_mul_std(w_row[r], v);
        acc = blstrs__scalar__Scalar_add(acc, prod);
    }
    a_out[c] = acc;
}

__global__ void unit_ipa_claim_dot_kernel(const Fr_t* a,
                                          const Fr_t* b,
                                          Fr_t* out,
                                          uint n,
                                          int* noncanonical_flag) {
    const uint tid = threadIdx.x;
    const uint stride = gridDim.x * kIpaFrReduceBlock;
    Fr_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint j = blockIdx.x * kIpaFrReduceBlock + tid; j < n; j += stride) {
        const Fr_t aj = a[j];
        if (!dev_fr_is_canonical(aj)) {
            atomicExch(noncanonical_flag, 1);
        }
        acc = blstrs__scalar__Scalar_add(acc, dev_fr_mul_std(aj, b[j]));
    }
    __shared__ Fr_t smem[kIpaFrReduceBlock];
    smem[tid] = acc;
    __syncthreads();
    for (uint s = kIpaFrReduceBlock >> 1; s > 0U; s >>= 1) {
        if (tid < s) {
            smem[tid] = blstrs__scalar__Scalar_add(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        out[blockIdx.x] = smem[0];
    }
}

__global__ void unit_ipa_fr_reduce_final_kernel(const Fr_t* partial,
                                                Fr_t* out,
                                                uint count) {
    const uint tid = threadIdx.x;
    Fr_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = tid; i < count; i += kIpaFrFinalBlock) {
        acc = blstrs__scalar__Scalar_add(acc, partial[i]);
    }
    __shared__ Fr_t smem[kIpaFrFinalBlock];
    smem[tid] = acc;
    __syncthreads();
    for (uint s = kIpaFrFinalBlock >> 1; s > 0U; s >>= 1) {
        if (tid < s) {
            smem[tid] = blstrs__scalar__Scalar_add(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        out[0] = smem[0];
    }
}

__global__ void unit_ipa_lr_dots_kernel(const Fr_t* a,
                                        const Fr_t* b,
                                        Fr_t* out_l,
                                        Fr_t* out_r,
                                        uint nh) {
    const uint tid = threadIdx.x;
    const uint stride = gridDim.x * kIpaFrReduceBlock;
    Fr_t acc_l = {0, 0, 0, 0, 0, 0, 0, 0};
    Fr_t acc_r = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = blockIdx.x * kIpaFrReduceBlock + tid; i < nh; i += stride) {
        acc_l = blstrs__scalar__Scalar_add(acc_l, dev_fr_mul_std(a[i], b[nh + i]));
        acc_r = blstrs__scalar__Scalar_add(acc_r, dev_fr_mul_std(a[nh + i], b[i]));
    }
    __shared__ Fr_t smem_l[kIpaFrReduceBlock];
    __shared__ Fr_t smem_r[kIpaFrReduceBlock];
    smem_l[tid] = acc_l;
    smem_r[tid] = acc_r;
    __syncthreads();
    for (uint s = kIpaFrReduceBlock >> 1; s > 0U; s >>= 1) {
        if (tid < s) {
            smem_l[tid] = blstrs__scalar__Scalar_add(smem_l[tid], smem_l[tid + s]);
            smem_r[tid] = blstrs__scalar__Scalar_add(smem_r[tid], smem_r[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        out_l[blockIdx.x] = smem_l[0];
        out_r[blockIdx.x] = smem_r[0];
    }
}

__global__ void unit_ipa_fr2_reduce_final_kernel(const Fr_t* partial_l,
                                                 const Fr_t* partial_r,
                                                 Fr_t* out_pair,
                                                 uint count) {
    const uint tid = threadIdx.x;
    Fr_t acc_l = {0, 0, 0, 0, 0, 0, 0, 0};
    Fr_t acc_r = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = tid; i < count; i += kIpaFrFinalBlock) {
        acc_l = blstrs__scalar__Scalar_add(acc_l, partial_l[i]);
        acc_r = blstrs__scalar__Scalar_add(acc_r, partial_r[i]);
    }
    __shared__ Fr_t smem_l[kIpaFrFinalBlock];
    __shared__ Fr_t smem_r[kIpaFrFinalBlock];
    smem_l[tid] = acc_l;
    smem_r[tid] = acc_r;
    __syncthreads();
    for (uint s = kIpaFrFinalBlock >> 1; s > 0U; s >>= 1) {
        if (tid < s) {
            smem_l[tid] = blstrs__scalar__Scalar_add(smem_l[tid], smem_l[tid + s]);
            smem_r[tid] = blstrs__scalar__Scalar_add(smem_r[tid], smem_r[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        out_pair[0] = smem_l[0];
        out_pair[1] = smem_r[0];
    }
}

__global__ void unit_ipa_expand_scalars_kernel(const Fr_t* a,
                                               const Fr_t* s,
                                               Fr_t* sc_l,
                                               Fr_t* sc_r,
                                               uint half_w,
                                               uint nh_shift) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= half_w) return;
    const uint nh = 1U << nh_shift;
    if (s == nullptr) {
        // Round k == 0: s = [1], m = 0, i = idx.
        sc_l[idx] = a[idx];
        sc_r[idx] = a[nh + idx];
        return;
    }
    const uint m = idx >> nh_shift;
    const uint i = idx & (nh - 1U);
    const Fr_t sm_mont = blstrs__scalar__Scalar_mont(s[m]);
    sc_l[idx] = blstrs__scalar__Scalar_mul(sm_mont, a[i]);
    sc_r[idx] = blstrs__scalar__Scalar_mul(sm_mont, a[nh + i]);
}

__device__ inline Fp_t dev_fp_neg_canonical(const Fp_t& y) {
    const uint kP[12] = {
        0xffffaaabU, 0xb9feffffU, 0xb153ffffU, 0x1eabfffeU,
        0xf6b0f624U, 0x6730d2a0U, 0xf38512bfU, 0x64774b84U,
        0x434bacd7U, 0x4b1ba7b6U, 0x397fe69aU, 0x1a0111eaU
    };
    uint acc = 0U;
    for (int i = 0; i < 12; ++i) acc |= y.val[i];
    if (acc == 0U) return y;
    Fp_t out{};
    std::int64_t borrow = 0;
    for (int i = 0; i < 12; ++i) {
        const std::int64_t diff =
            static_cast<std::int64_t>(kP[i]) -
            static_cast<std::int64_t>(y.val[i]) - borrow;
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

__device__ inline G1Jacobian_t dev_g1_neg_canonical(const G1Jacobian_t& a) {
    if (blstrs__fp__Fp_eq(a.z, blstrs__fp__Fp_ZERO)) {
        return blstrs__g1__G1Affine_ZERO;
    }
    return G1Jacobian_t{a.x, dev_fp_neg_canonical(a.y), a.z};
}

// Signed 4-bit non-propagating Booth Pippenger kernel (64 windows x 8 buckets).
// For canonical 0 <= s < r < 2^255: carry_in(w) = bit(4*w - 1), digit in [-8, +8].
// When num_groups == 1, writes directly into `out_buf` (which is d_round_out->win_out)
// and skips the separate window reduction kernel launch completely.
__global__ void unit_ipa_pippenger_w4_smem_lr_kernel(const G1Jacobian_t* g_col,
                                                     const Fr_t* sc_l,
                                                     const Fr_t* sc_r,
                                                     G1Jacobian_t* out_buf,
                                                     uint half_w,
                                                     uint nh_shift,
                                                     uint num_groups) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint half_threads = num_groups * kIpaPippWindows;
    if (gid >= 2U * half_threads) return;

    const uint is_r = gid / half_threads;
    const uint rem = gid - is_r * half_threads;
    const uint grp = rem / kIpaPippWindows;
    const uint win = rem - grp * kIpaPippWindows;
    const uint tid = threadIdx.x;

    // 32 * 8 * 144 B = 36,864 B per block (fits default 48 KB shared memory).
    __shared__ G1Jacobian_t smem_bkt[kIpaPippBlock][kIpaPippBuckets];
    for (uint b = 0U; b < kIpaPippBuckets; ++b) {
        smem_bkt[tid][b] = blstrs__g1__G1Affine_ZERO;
    }

    const uint start = static_cast<uint>(
        (static_cast<std::uint64_t>(grp) * static_cast<std::uint64_t>(half_w)) /
        static_cast<std::uint64_t>(num_groups));
    const uint end = static_cast<uint>(
        (static_cast<std::uint64_t>(grp + 1U) * static_cast<std::uint64_t>(half_w)) /
        static_cast<std::uint64_t>(num_groups));

    const Fr_t* sc = (is_r == 0U) ? sc_l : sc_r;
    const uint bit_off = win << 2;
    const uint limb = bit_off >> 5;
    const uint shift = bit_off & 31U;
    const uint prev_bit = (win > 0U) ? (bit_off - 1U) : 0U;
    const uint prev_limb = prev_bit >> 5;
    const uint prev_shift = prev_bit & 31U;
    const uint nh = 1U << nh_shift;
    const uint nh_mask = nh - 1U;
    const Fp_t fp_one = blstrs__fp__Fp_ONE;
    const Fp_t fp_zero = blstrs__fp__Fp_ZERO;

    for (uint idx = start; idx < end; ++idx) {
        const Fr_t sv = sc[idx];
        const uint u_k = (sv.val[limb] >> shift) & 15U;
        const uint carry_in =
            (win > 0U) ? ((sv.val[prev_limb] >> prev_shift) & 1U) : 0U;
        const int raw = static_cast<int>(u_k + carry_in);
        const int digit = (u_k >= 8U) ? (raw - 16) : raw;
        if (digit == 0) continue;
        const uint m = idx >> nh_shift;
        const uint i = idx & nh_mask;
        const uint g_idx = (((m << 1) | (is_r ^ 1U)) << nh_shift) | i;
        const G1Jacobian_t g = g_col[g_idx];
        if (blstrs__fp__Fp_eq(g.z, fp_zero)) continue;
        const uint bi = static_cast<uint>((digit > 0) ? (digit - 1) : (-digit - 1));
        if (blstrs__fp__Fp_eq(g.z, fp_one)) {
            const G1Affine_t ga{g.x, (digit > 0) ? g.y : dev_fp_neg_canonical(g.y)};
            smem_bkt[tid][bi] = blstrs__g1__G1Affine_add_mixed(smem_bkt[tid][bi], ga);
        } else {
            const G1Jacobian_t gp = (digit > 0) ? g : dev_g1_neg_canonical(g);
            smem_bkt[tid][bi] = blstrs__g1__G1Affine_add(smem_bkt[tid][bi], gp);
        }
    }

    G1Jacobian_t running = blstrs__g1__G1Affine_ZERO;
    G1Jacobian_t win_sum = blstrs__g1__G1Affine_ZERO;
    for (int b = static_cast<int>(kIpaPippBuckets) - 1; b >= 0; --b) {
        running = blstrs__g1__G1Affine_add(running, smem_bkt[tid][b]);
        win_sum = blstrs__g1__G1Affine_add(win_sum, running);
    }
    const std::size_t out_idx =
        static_cast<std::size_t>(is_r * kIpaPippWindows + win) *
            static_cast<std::size_t>(num_groups) +
        static_cast<std::size_t>(grp);
    out_buf[out_idx] = win_sum;
}

// Unscaled Jacobian coordinates are confined to the MSM workspace. As on
// the CPU, use Z3 = Z1*Z2*H (Z2=1 for a mixed add) instead of 2*Z1*Z2*H.
__device__ __forceinline__ bool ipa_fp_zero(const Fp_t& v) {
    uint bits = 0;
    #pragma unroll
    for (int i = 0; i < 12; ++i) bits |= v.val[i];
    return bits == 0;
}

template <bool Mixed>
__device__ G1Jacobian_t ipa_add_impl(G1Jacobian_t a, G1Jacobian_t b) {
    if (ipa_fp_zero(a.z)) return b;
    if (!Mixed && ipa_fp_zero(b.z)) return a;
    const auto z1sq = blstrs__fp__Fp_mul(a.z, a.z);
    const auto u2 = blstrs__fp__Fp_mul(b.x, z1sq);
    const auto s2 = blstrs__fp__Fp_mul(blstrs__fp__Fp_mul(b.y, a.z), z1sq);
    if (!Mixed) {
        const auto z2sq = blstrs__fp__Fp_mul(b.z, b.z);
        a.x = blstrs__fp__Fp_mul(a.x, z2sq);
        a.y = blstrs__fp__Fp_mul(blstrs__fp__Fp_mul(a.y, b.z), z2sq);
    }
    const auto h = blstrs__fp__Fp_sub(u2, a.x);
    const auto r = blstrs__fp__Fp_sub(s2, a.y);
    if (ipa_fp_zero(h)) {
        // For a full add, b is the original (unscaled) equal point.
        if (ipa_fp_zero(r)) return blstrs__g1__G1Affine_double(b);
        return blstrs__g1__G1Affine_ZERO;
    }
    const auto hh = blstrs__fp__Fp_mul(h, h);
    const auto j = blstrs__fp__Fp_mul(hh, h);
    const auto v = blstrs__fp__Fp_mul(a.x, hh);
    a.x = blstrs__fp__Fp_sub(blstrs__fp__Fp_sub(
        blstrs__fp__Fp_sub(blstrs__fp__Fp_mul(r, r), j), v), v);
    a.y = blstrs__fp__Fp_sub(blstrs__fp__Fp_mul(blstrs__fp__Fp_sub(v, a.x), r),
                               blstrs__fp__Fp_mul(a.y, j));
    if (!Mixed) a.z = blstrs__fp__Fp_mul(a.z, b.z);
    a.z = blstrs__fp__Fp_mul(a.z, h);
    return a;
}

__device__ __forceinline__ G1Jacobian_t ipa_add(G1Jacobian_t a, G1Jacobian_t b) {
    return ipa_add_impl<false>(a, b);
}

__device__ __forceinline__ G1Jacobian_t ipa_add_mixed(G1Jacobian_t a, G1Affine_t b) {
    return ipa_add_impl<true>(a, G1Jacobian_t{b.x, b.y, blstrs__fp__Fp_ONE});
}

__global__ void unit_ipa_reduce_w3_windows_kernel(const G1Jacobian_t* grp_win,
                                                  G1Jacobian_t* win_out,
                                                  uint num_groups) {
    const uint bid = blockIdx.x;
    const uint tid = threadIdx.x;
    const G1Jacobian_t* row =
        grp_win + static_cast<std::size_t>(bid) * static_cast<std::size_t>(num_groups);

    G1Jacobian_t acc = blstrs__g1__G1Affine_ZERO;
    for (uint g = tid; g < num_groups; g += kIpaReduceBlock) {
        acc = ipa_add(acc, row[g]);
    }

    __shared__ G1Jacobian_t smem[kIpaReduceBlock];
    smem[tid] = acc;
    __syncthreads();

    for (uint stride = kIpaReduceBlock >> 1; stride > 0U; stride >>= 1) {
        if (tid < stride) {
            smem[tid] = ipa_add(smem[tid], smem[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        win_out[bid] = smem[0];
    }
}

__global__ void unit_ipa_fold_round_kernel(const Fr_t* a_cur,
                                           const Fr_t* b_cur,
                                           const Fr_t* s_cur,
                                           Fr_t* a_next,
                                           Fr_t* b_next,
                                           Fr_t* s_next,
                                           uint nh,
                                           uint m_len,
                                           bool update_s,
                                           Fr_t xk_std,
                                           Fr_t xinv_std) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint fold_n = update_s ? ((nh > m_len) ? nh : m_len) : nh;
    if (idx >= fold_n) return;

    const Fr_t xk_m = blstrs__scalar__Scalar_mont(xk_std);
    const Fr_t xinv_m = blstrs__scalar__Scalar_mont(xinv_std);

    if (idx < nh) {
        a_next[idx] = blstrs__scalar__Scalar_add(
            blstrs__scalar__Scalar_mul(xk_m, a_cur[idx]),
            blstrs__scalar__Scalar_mul(xinv_m, a_cur[nh + idx]));
        b_next[idx] = blstrs__scalar__Scalar_add(
            blstrs__scalar__Scalar_mul(xinv_m, b_cur[idx]),
            blstrs__scalar__Scalar_mul(xk_m, b_cur[nh + idx]));
    }
    if (update_s && idx < m_len) {
        if (s_cur == nullptr) {
            // Round k == 0: s_cur = [1], so s_next = [xinv, xk].
            s_next[0] = xinv_std;
            s_next[1] = xk_std;
        } else {
            const Fr_t sm = s_cur[idx];
            s_next[2U * idx] = blstrs__scalar__Scalar_mul(xinv_m, sm);
            s_next[2U * idx + 1U] = blstrs__scalar__Scalar_mul(xk_m, sm);
        }
    }
}

__device__ inline int dev_fr_msb(const Fr_t& s) {
    for (int limb = 7; limb >= 0; --limb) {
        const uint w = s.val[limb];
        if (w != 0U) {
            return limb * 32 + (31 - __clz(w));
        }
    }
    return -1;
}

// Exact plain-C++ `r - s` when 0 < s < r (avoids PTX register aliasing when
// subtracting from constant zero). Returns false if s >= r.
__device__ inline bool dev_fr_neg_canonical(const Fr_t& s, Fr_t& neg_out) {
    const uint kR[8] = {
        0x00000001U, 0xffffffffU, 0xfffe5bfeU, 0x53bda402U,
        0x09a1d805U, 0x3339d808U, 0x299d7d48U, 0x73eda753U
    };
    std::int64_t borrow = 0;
    for (int i = 0; i < 8; ++i) {
        const std::int64_t diff =
            static_cast<std::int64_t>(kR[i]) -
            static_cast<std::int64_t>(s.val[i]) - borrow;
        if (diff < 0) {
            neg_out.val[i] = static_cast<uint>(diff + (1LL << 32));
            borrow = 1;
        } else {
            neg_out.val[i] = static_cast<uint>(diff);
            borrow = 0;
        }
    }
    return borrow == 0 && dev_fr_msb(neg_out) >= 0;
}

// Fast subgroup scalar multiplication for prime-order G1 points ([r]P == O):
// skips zero scalars and infinity points, handles +/-1 in O(1), and scans from
// the top bit of min_bitlen(s, r - s) instead of all 256 bits.
__device__ inline G1Jacobian_t dev_g1_mul_subgroup_fast(const G1Jacobian_t& p,
                                                        Fr_t s) {
    if (blstrs__fp__Fp_eq(p.z, blstrs__fp__Fp_ZERO)) return blstrs__g1__G1Affine_ZERO;
    int msb = dev_fr_msb(s);
    if (msb < 0) return blstrs__g1__G1Affine_ZERO;
    Fr_t neg_s{};
    bool negate = false;
    if (dev_fr_neg_canonical(s, neg_s)) {
        const int neg_msb = dev_fr_msb(neg_s);
        if (neg_msb >= 0 && neg_msb < msb) {
            s = neg_s;
            msb = neg_msb;
            negate = true;
        }
    }
    const bool is_aff = blstrs__fp__Fp_eq(p.z, blstrs__fp__Fp_ONE);
    const G1Affine_t p_aff{p.x, p.y};
    G1Jacobian_t acc = p;
    for (int bit = msb - 1; bit >= 0; --bit) {
        acc = blstrs__g1__G1Affine_double(acc);
        if ((s.val[bit >> 5] >> (bit & 31)) & 1U) {
            acc = is_aff ? ipa_add_mixed(acc, p_aff)
                         : ipa_add(acc, p);
        }
    }
    return negate ? dev_g1_neg_canonical(acc) : acc;
}

// Signed radix 256 for the low 16 bits (small signed weights), radix 16
// thereafter. A digit of magnitude m at offset b looks up [m*2^b]G[col].
// The carry for any digit is just the bit immediately below its window.
constexpr uint kWideDigits = 2;
constexpr uint kSmallDigits = (256 - 8*kWideDigits)/4;
constexpr uint kFixedEntries = 128*kWideDigits + 8*kSmallDigits;
constexpr uint kInverseTile = 128;
static_assert(kWideDigits == 2 && kInverseTile == 128 && kIpaReduceBlock == 128,
              "basis tiles and LR digit split assume a 16-bit prefix and 128 lanes");
static_assert(std::size_t(kFixedEntries) * verilora_unit::kUnitMaxPhysCols <= 0x80000000ULL,
              "LR table offsets must leave the sign bit free");

struct FixedBasis {
    const G1Affine_t* points;
    uint pitch;
};

struct InversePair {
    Fp_t z;
    Fp_t before;
};

__global__ void compare_basis_kernel(const G1Jacobian_t* g, const G1Jacobian_t* prev,
                                     uint n, int* changed) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !(blstrs__fp__Fp_eq(g[i].x, prev[i].x) &&
                   blstrs__fp__Fp_eq(g[i].y, prev[i].y) &&
                   blstrs__fp__Fp_eq(g[i].z, prev[i].z))) atomicExch(changed, 1);
}

__device__ Fp_t dev_fp_inverse(Fp_t a) {
    Fp_t exponent = blstrs__fp__Fp_P;
    exponent.val[0] -= 2U;
    Fp_t r = blstrs__fp__Fp_ONE;
    for (int bit = blstrs__fp__Fp_BITS - 1; bit >= 0; --bit) {
        r = blstrs__fp__Fp_sqr(r);
        if ((exponent.val[bit / 32] >> (bit % 32)) & 1U) r = blstrs__fp__Fp_mul(r, a);
    }
    return r;
}

// Batch-normalize successive multiples with one inversion per tile. The two
// coordinates live in their final slots throughout. Only Z and prefix products
// require scratch space, which is released before the first MSM.
__global__ void build_basis_kernel(const G1Jacobian_t* g, G1Jacobian_t* snapshot,
                                   G1Affine_t* points, InversePair* scratch,
                                   uint n, int* invalid) {
    const uint col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;
    G1Jacobian_t base = g[col];
    snapshot[col] = base;
    for (uint first = 0; first < kFixedEntries; first += kInverseTile) {
        Fp_t prod = blstrs__fp__Fp_ONE;
        const uint count = min(kInverseTile, kFixedEntries - first);
        const uint magnitudes = first < 128*kWideDigits ? 128 : 8;
        G1Jacobian_t p = base;
        for (uint j = 0; j < count; ++j) {
            const uint m = j % magnitudes;
            p = m ? ipa_add(p, base) : base;
            if (m + 1 == magnitudes) base = blstrs__g1__G1Affine_double(p);
            points[(first+j)*n + col] = G1Affine_t{p.x, p.y};
            scratch[j*n + col] = InversePair{p.z, prod};
            prod = blstrs__fp__Fp_mul(prod, p.z);
        }
        if (blstrs__fp__Fp_eq(prod, blstrs__fp__Fp_ZERO)) {
            atomicExch(invalid, 1);
            return;
        }
        Fp_t inv = dev_fp_inverse(prod);
        for (uint t = count; t != 0; --t) {
            const uint j = t-1;
            const auto pair = scratch[j*n + col];
            const Fp_t zi = blstrs__fp__Fp_mul(inv, pair.before);
            inv = blstrs__fp__Fp_mul(inv, pair.z);
            const Fp_t z2 = blstrs__fp__Fp_sqr(zi);
            G1Affine_t& a = points[(first+j)*n + col];
            a.x = blstrs__fp__Fp_mul(a.x, z2);
            a.y = blstrs__fp__Fp_mul(a.y, blstrs__fp__Fp_mul(z2, zi));
        }
    }
}

// Called under ws.mu. Device addresses are reusable and G_col is mutable:
// key the cache on an exact device-side comparison of every requested point.
FixedBasis prepare_basis(IpaWorkspace& ws, const G1Jacobian_t* g, uint cols) {
    const FixedBasis empty{nullptr, 0};
    int flag = 0;
    int* status = ws.d_ctx_probe.get();
    check_ipa_cuda(cudaMemset(status, 0, sizeof(int)), "basis reset");
    if (ws.basis_cols >= cols) {
        compare_basis_kernel<<<ipa_grid(cols), 256>>>(g, ws.d_basis.get(), cols, status);
        check_ipa_cuda(cudaGetLastError(), "basis comparison");
        check_ipa_cuda(cudaMemcpy(&flag, status, sizeof(flag), cudaMemcpyDeviceToHost), "basis check");
        if (!flag) return FixedBasis{ws.d_multiples.get(), ws.basis_cols};
        check_ipa_cuda(cudaMemset(status, 0, sizeof(int)), "basis reset");
    }
    ws.basis_cols = 0;
    ws.d_multiples.release_noexcept();
    ReusableDeviceBuf<InversePair> scratch;
    const auto entries = std::size_t(cols) * kFixedEntries;
    if (!ws.d_basis.try_ensure(cols, "basis snapshot") ||
        !scratch.try_ensure(std::size_t(cols) * kInverseTile, "basis scratch") ||
        !ws.d_multiples.try_ensure(entries, "basis multiples")) return empty;
    build_basis_kernel<<<(cols + 63U)/64U, 64>>>(g, ws.d_basis.get(), ws.d_multiples.get(),
                                                 scratch.get(), cols, status);
    check_ipa_cuda(cudaGetLastError(), "basis precomputation");
    check_ipa_cuda(cudaMemcpy(&flag, status, sizeof(flag), cudaMemcpyDeviceToHost), "basis status");
    if (flag) {
        ws.d_multiples.release_noexcept();
        return empty;
    }
    ws.basis_cols = cols;
    return FixedBasis{ws.d_multiples.get(), cols};
}

__device__ __forceinline__ G1Jacobian_t add_fixed_digit(
    G1Jacobian_t acc, FixedBasis basis, uint col, uint offset, int digit) {
    if (digit) {
        const uint index = offset + uint(digit > 0 ? digit : -digit) - 1;
        G1Affine_t p = basis.points[index * basis.pitch + col];
        if (digit < 0) p.y = dev_fp_neg_canonical(p.y);
        acc = ipa_add_mixed(acc, p);
    }
    return acc;
}

__device__ G1Jacobian_t add_fixed_scalar(G1Jacobian_t acc, FixedBasis basis, uint col,
                                         Fr_t s, const G1Jacobian_t* g) {
    int msb = dev_fr_msb(s);
    if (msb < 0) return acc;
    if (msb >= 255) {
        return ipa_add(acc, dev_g1_mul_subgroup_fast(g[col], s));
    }
    bool negate = false;
    if (msb >= 254) {
        Fr_t neg;
        if (dev_fr_neg_canonical(s, neg) && dev_fr_msb(neg) < msb) {
            s = neg;
            msb = dev_fr_msb(s);
            negate = true;
        }
    }
    int carry = 0;
    uint offset = 0;
    for (int bit = 0; bit <= msb || carry; ) {
        const bool wide = bit < 8*int(kWideDigits);
        const int bits = wide ? 8 : 4;
        const int radix = 1 << bits;
        const int digit = (s.val[bit >> 5] >> (bit & 31)) & (radix - 1);
        const int high = digit >= radix/2;
        const int d = digit + carry - high*radix;
        acc = add_fixed_digit(acc, basis, col, offset, negate ? -d : d);
        carry = high;
        offset += radix/2;
        bit += bits;
    }
    return acc;
}

// Large openings: reuse the power-of-two entries of the same table. Sorting
// the signed terms by magnitude takes 16 contributions per Fr, independently
// of the IPA round. Slots contain a table index and a sign, never a point.
__global__ void collect_lr_kernel(const Fr_t* sc_l, const Fr_t* sc_r, uint half_w,
                                   uint nh_shift, uint pitch, LrBuckets* bins) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint side = blockIdx.y;
    if (i >= half_w) return;
    const uint mask = (1U << nh_shift) - 1;
    const uint col = (((i >> nh_shift)*2 + (side ^ 1U)) << nh_shift) | (i & mask);
    const Fr_t a = side ? sc_r[i] : sc_l[i];
    int carry = 0;
    #pragma unroll
    for (uint w = 0; w < 16; ++w) {
        const int x = (a.val[w/2] >> (16*(w%2))) & 65535;
        const int d = x + carry - (x >= 32768 ? 65536 : 0);
        carry = x >= 32768;
        if (d) {
            const uint id = side*kBucketCount + (uint(d > 0 ? d : -d) & (kBucketCount-1));
            const uint slot = atomicAdd(&bins->counts[id], 1U);
            if (slot < kBucketSlots) {
                const uint offset = w == 0 ? 0 : kWideDigits*128 + (4*w-2*kWideDigits)*8;
                bins->slots[slot][id] = (offset*pitch + col) | (d < 0 ? 0x80000000U : 0);
            } else {
                atomicExch(&bins->overflow, 1U);
            }
        }
    }
}

__global__ void sum_lr_buckets_kernel(LrBuckets* bins, const G1Affine_t* points) {
    const uint id = blockIdx.x * blockDim.x + threadIdx.x;
    G1Jacobian_t acc = blstrs__g1__G1Affine_ZERO;
    for (uint rank = 0; rank < bins->counts[id]; ++rank) {
        const uint token = bins->slots[rank][id];
        G1Affine_t p = points[token & 0x7fffffffU];
        if (token >> 31) p.y = dev_fp_neg_canonical(p.y);
        acc = ipa_add_mixed(acc, p);
    }
    bins->sums[id] = acc;
}

__device__ void reduce_lr_block(G1Jacobian_t acc, G1Jacobian_t* dst) {
    __shared__ G1Jacobian_t points[kIpaReduceBlock];
    const uint tid = threadIdx.x;
    points[tid] = acc;
    __syncthreads();
    for (uint n = kIpaReduceBlock/2; n; n >>= 1) {
        if (tid < n) points[tid] = ipa_add(points[tid], points[tid+n]);
        __syncthreads();
    }
    if (!tid) *dst = points[0];
}

// Split each magnitude into an 8-bit high and a 7-bit low digit. Each
// bucket contributes once to each digit, instead of up to 15 bit-by-bit adds.
__global__ void split_lr_buckets_kernel(LrBuckets* bins) {
    const uint id = blockIdx.x;
    const uint side = blockIdx.y;
    const auto* row = bins->sums + side*kBucketCount;
    const uint tid = threadIdx.x;
    G1Jacobian_t acc;
    if (id < 256) {
        acc = row[128*id + tid];
    } else {
        const uint i = 128*tid + (id-256);
        acc = ipa_add(row[i], row[i + 128*128]);
    }
    reduce_lr_block(acc, bins->digits + side*384 + id);
}

__global__ void bit_sums_lr_kernel(const LrBuckets* bins, G1Jacobian_t* dst) {
    const uint bit = blockIdx.x;
    const uint side = blockIdx.y;
    const uint tid = threadIdx.x;
    dst += 16*side + bit;
    if (bit == 15) {
        if (!tid) *dst = bins->sums[side*kBucketCount];
        return;
    }
    // Insert the requested set bit into the lane index. There are 64 or
    // 128 matching digits, respectively.
    const uint one = 1U << (bit < 7 ? bit : bit-7);
    const uint ix = ((tid & ~(one-1)) << 1) | one | (tid & (one-1));
    const auto* row = bins->digits + 384*side;
    const G1Jacobian_t acc = bit < 7
        ? (tid < 64 ? row[256 + ix] : blstrs__g1__G1Affine_ZERO)
        : row[ix];
    reduce_lr_block(acc, dst);
}

bool launch_bucket_lr(IpaWorkspace& ws, FixedBasis basis, uint half_w, uint nh_shift) {
    LrBuckets* bins = ws.d_buckets.get();
    check_ipa_cuda(cudaMemset(bins, 0, offsetof(LrBuckets, slots)), "clear LR buckets");
    collect_lr_kernel<<<dim3(ipa_grid(half_w), 2), 256>>>(
        ws.d_sc_l.get(), ws.d_sc_r.get(), half_w, nh_shift, basis.pitch, bins);
    check_ipa_cuda(cudaGetLastError(), "collect LR terms");
    uint overflow = 0;
    check_ipa_cuda(cudaMemcpy(&overflow, &bins->overflow, sizeof(overflow), cudaMemcpyDeviceToHost),
                   "check LR bucket capacity");
    // Highly repetitive scalars may not fit a bucket. In this case recompute
    // both sides with the direct fixed-basis path, without reading any slots.
    if (overflow) return false;
    sum_lr_buckets_kernel<<<2*kBucketCount/128, 128>>>(bins, basis.points);
    check_ipa_cuda(cudaGetLastError(), "sum LR buckets");
    split_lr_buckets_kernel<<<dim3(384, 2), kIpaReduceBlock>>>(bins);
    check_ipa_cuda(cudaGetLastError(), "split LR buckets");
    bit_sums_lr_kernel<<<dim3(16, 2), kIpaReduceBlock>>>(bins, ws.d_round_out.get()->win_out);
    check_ipa_cuda(cudaGetLastError(), "reduce LR digits");
    return true;
}

// For a shifted basis the sums are already weighted, so the host only needs
// a handful of partial points per side. Spread the independent window terms
// across warps instead of keeping a private array of buckets per thread.
__global__ void fixed_lr_kernel(FixedBasis basis, const Fr_t* sc_l, const Fr_t* sc_r,
                                G1Jacobian_t* dst, uint half_w, uint half_bits,
                                uint nh_shift, uint groups) {
    const uint side = blockIdx.x / groups;
    const uint group = blockIdx.x % groups;
    const uint tid = threadIdx.x;
    const Fr_t* sc = side ? sc_r : sc_l;
    const uint nh_mask = (1U << nh_shift) - 1U;
    G1Jacobian_t acc = blstrs__g1__G1Affine_ZERO;
    for (uint t = group * kIpaReduceBlock + tid; t < half_w*(kWideDigits + kSmallDigits);
         t += groups * kIpaReduceBlock) {
        const uint i = t & (half_w - 1);
        const uint col = (((i >> nh_shift)*2 + (side ^ 1U)) << nh_shift) | (i & nh_mask);
        const uint window = t >> half_bits;
        const bool wide = window < kWideDigits;
        const uint bit = wide ? 8*window : 8*kWideDigits + 4*(window-kWideDigits);
        const uint offset = wide ? 128*window : 128*kWideDigits + 8*(window-kWideDigits);
        const int radix = wide ? 256 : 16;
        const int nibble = (sc[i].val[bit >> 5] >> (bit & 31)) & (radix - 1);
        const int carry = bit ? (sc[i].val[(bit-1) >> 5] >> ((bit-1) & 31)) & 1 : 0;
        const int digit = nibble + carry - (nibble >= radix/2 ? radix : 0);
        acc = add_fixed_digit(acc, basis, col, offset, digit);
    }
    reduce_lr_block(acc, dst + blockIdx.x);
}

// Fused row-commitment kernel: 1D grid of (rows * col_blocks) blocks avoids
// CUDA's 65535 gridDim.y cap while supporting rows up to 65536 and cols up to
// 32768 without materializing an O(rows * cols) G1Jacobian tensor.
__global__ void unit_commit_rows_partial_kernel(const G1Jacobian_t* g_col,
                                                const Fr_t* mat,
                                                G1Jacobian_t* partial_out,
                                                uint rows,
                                                uint cols,
                                                uint col_blocks,
                                                FixedBasis basis) {
    const uint bid = blockIdx.x;
    const uint r = bid / col_blocks;
    const uint cb = bid - r * col_blocks;
    const uint tid = threadIdx.x;
    if (r >= rows) return;

    const Fr_t* row_ptr =
        mat + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
    G1Jacobian_t acc = blstrs__g1__G1Affine_ZERO;
    const uint stride = col_blocks * kCommitBlock;
    for (uint c = cb * kCommitBlock + tid; c < cols; c += stride) {
        if (basis.points) {
            acc = add_fixed_scalar(acc, basis, c, row_ptr[c], g_col);
        } else {
            const G1Jacobian_t term = dev_g1_mul_subgroup_fast(g_col[c], row_ptr[c]);
            acc = ipa_add(acc, term);
        }
    }

    __shared__ G1Jacobian_t smem[kCommitBlock];
    smem[tid] = acc;
    __syncthreads();

    for (uint s = kCommitBlock >> 1; s > 0U; s >>= 1) {
        if (tid < s) {
            smem[tid] = ipa_add(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        partial_out[static_cast<std::size_t>(r) * static_cast<std::size_t>(col_blocks) +
                    static_cast<std::size_t>(cb)] = smem[0];
    }
}

IpaEqFactors build_eq_factors(const std::vector<UnitFr>& point) {
    IpaEqFactors factors{};
    const UnitFr one = verilora_unit::fr_one();
    for (std::size_t b = 0; b < point.size(); ++b) {
        if (!verilora_unit::fr_is_canonical(point[b])) {
            throw UnitProofError("ERR_NONCANONICAL_FR",
                                 "unit_ipa_prove_gpu non-canonical evaluation point coordinate");
        }
        factors.f0[b] = unit_fr_to_fr(verilora_unit::fr_sub(one, point[b]));
        factors.f1[b] = unit_fr_to_fr(point[b]);
    }
    return factors;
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

    const uint max_cb = std::max<uint>(1U, (cols + kCommitBlock - 1U) / kCommitBlock);
    const uint col_blocks =
        (rows >= 512U) ? 1U : std::min<uint>(max_cb, (512U + rows - 1U) / rows);
    const std::size_t total_blocks =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(col_blocks);

    std::vector<G1Jacobian_t> host_jac(rows);
    {
        IpaWorkspace& ws = get_ipa_workspace();
        std::lock_guard<std::mutex> lock(ws.mu);
        ws.bind_current_device();

        ws.d_commit_rows.ensure(rows, "commit_rows d_commit_rows cudaMalloc");
        G1Jacobian_t* partial_dst = ws.d_commit_rows.get();
        if (col_blocks > 1U) {
            ws.d_commit_partial.ensure(total_blocks, "commit_rows d_commit_partial cudaMalloc");
            partial_dst = ws.d_commit_partial.get();
        }

        const FixedBasis basis = prepare_basis(ws, G_col.gpu_data, cols);
        unit_commit_rows_partial_kernel<<<static_cast<uint>(total_blocks), kCommitBlock>>>(
            G_col.gpu_data, tensor.gpu_data, partial_dst, rows, cols, col_blocks, basis);
        check_ipa_cuda(cudaGetLastError(), "commit_rows partial launch");

        if (col_blocks > 1U) {
            unit_ipa_reduce_w3_windows_kernel<<<rows, kIpaReduceBlock>>>(
                ws.d_commit_partial.get(), ws.d_commit_rows.get(), col_blocks);
            check_ipa_cuda(cudaGetLastError(), "commit_rows reduce launch");
        }

        check_ipa_cuda(
            cudaMemcpy(host_jac.data(), ws.d_commit_rows.get(),
                       static_cast<std::size_t>(rows) * sizeof(G1Jacobian_t),
                       cudaMemcpyDeviceToHost),
            "commit_rows readback");
    }

    std::vector<verilora_unit::UnitMontJacobian> packed(rows);
    for (uint r = 0; r < rows; ++r) {
        for (std::size_t limb = 0; limb < 12; ++limb) {
            packed[r].x[limb] = host_jac[r].x.val[limb];
            packed[r].y[limb] = host_jac[r].y.val[limb];
            packed[r].z[limb] = host_jac[r].z.val[limb];
        }
    }
    return verilora_unit::g1_batch_from_mont_jacobian_checked(packed);
}

std::vector<UnitG1Affine> unit_commit_rows_blinded_gpu(
    const G1TensorJacobian& G_col,
    const UnitG1Affine& H_blind,
    const FrTensor& tensor,
    const std::vector<UnitFr>& row_blinders,
    uint rows,
    uint cols) {
    if (row_blinders.size() != static_cast<std::size_t>(rows)) {
        throw UnitProofError("ERR_BOUNDS",
                             "unit_commit_rows_blinded_gpu row_blinders count mismatch");
    }
    verilora_unit::g1_validate_or_throw(H_blind);
    if (H_blind.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "H_blind cannot be infinity");
    }
    std::vector<UnitG1Affine> commits = unit_commit_rows_gpu(G_col, tensor, rows, cols);
    verilora_unit::g1_add_scaled_base_batch(commits, H_blind, row_blinders);
    return commits;
}

UnitG1Affine unit_commit_vec_blinded_gpu(
    const G1TensorJacobian& G_col,
    const UnitG1Affine& H_blind,
    const std::vector<UnitFr>& coeffs,
    const UnitFr& blinder) {
    verilora_unit::g1_validate_or_throw(H_blind);
    if (H_blind.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "H_blind cannot be infinity");
    }
    if (!verilora_unit::fr_is_canonical(blinder)) {
        throw UnitProofError("ERR_NONCANONICAL_FR",
                             "non-canonical blinder in unit_commit_vec_blinded_gpu");
    }
    if (coeffs.size() > static_cast<std::size_t>(G_col.size) ||
        coeffs.size() > verilora_unit::kUnitMaxPhysCols) {
        throw UnitProofError("ERR_BOUNDS",
                             "unit_commit_vec_blinded_gpu length exceeds G_col");
    }
    if (coeffs.empty()) {
        return verilora_unit::fr_is_zero(blinder)
                   ? verilora_unit::g1_infinity()
                   : verilora_unit::g1_mul(H_blind, blinder);
    }
    const uint n = static_cast<uint>(coeffs.size());
    std::vector<Fr_t> h_coeffs(n);
    for (uint i = 0U; i < n; ++i) {
        if (!verilora_unit::fr_is_canonical(coeffs[i])) {
            throw UnitProofError("ERR_NONCANONICAL_FR",
                                 "non-canonical coeff in unit_commit_vec_blinded_gpu");
        }
        h_coeffs[i] = unit_fr_to_fr(coeffs[i]);
    }

    G1Jacobian_t host_jac{};
    {
        IpaWorkspace& ws = get_ipa_workspace();
        std::lock_guard<std::mutex> lock(ws.mu);
        ws.bind_current_device();
        ws.d_a[0].ensure(n, "commit_vec d_a[0] cudaMalloc");
        ws.d_commit_rows.ensure(1U, "commit_vec d_commit_rows cudaMalloc");
        check_ipa_cuda(
            cudaMemcpy(ws.d_a[0].get(), h_coeffs.data(),
                       static_cast<std::size_t>(n) * sizeof(Fr_t),
                       cudaMemcpyHostToDevice),
            "commit_vec H2D");
        const uint col_blocks =
            std::min<uint>(64U, std::max<uint>(1U, (n + kCommitBlock - 1U) / kCommitBlock));
        G1Jacobian_t* partial_dst = ws.d_commit_rows.get();
        if (col_blocks > 1U) {
            ws.d_commit_partial.ensure(col_blocks, "commit_vec d_commit_partial cudaMalloc");
            partial_dst = ws.d_commit_partial.get();
        }
        const FixedBasis basis = prepare_basis(ws, G_col.gpu_data, n);
        unit_commit_rows_partial_kernel<<<col_blocks, kCommitBlock>>>(
            G_col.gpu_data, ws.d_a[0].get(), partial_dst, 1U, n, col_blocks, basis);
        check_ipa_cuda(cudaGetLastError(), "commit_vec partial launch");
        if (col_blocks > 1U) {
            unit_ipa_reduce_w3_windows_kernel<<<1U, kIpaReduceBlock>>>(
                ws.d_commit_partial.get(), ws.d_commit_rows.get(), col_blocks);
            check_ipa_cuda(cudaGetLastError(), "commit_vec reduce launch");
        }
        check_ipa_cuda(
            cudaMemcpy(&host_jac, ws.d_commit_rows.get(), sizeof(G1Jacobian_t),
                       cudaMemcpyDeviceToHost),
            "commit_vec readback");
    }

    std::vector<verilora_unit::UnitMontJacobian> packed(1U);
    for (std::size_t limb = 0; limb < 12; ++limb) {
        packed[0].x[limb] = host_jac.x.val[limb];
        packed[0].y[limb] = host_jac.y.val[limb];
        packed[0].z[limb] = host_jac.z.val[limb];
    }
    UnitG1Affine commit = verilora_unit::g1_batch_from_mont_jacobian_checked(packed)[0];
    if (!verilora_unit::fr_is_zero(blinder)) {
        commit = verilora_unit::g1_add(commit, verilora_unit::g1_mul(H_blind, blinder));
    }
    return commit;
}

namespace {

UnitIpaProof unit_ipa_prove_gpu_impl(UnitTranscript& fs,
                                     bool blinded,
                                     const std::string* sk_opt,
                                     const std::string& prefix,
                                     const std::uint8_t* target_bytes,
                                     std::size_t target_len,
                                     const FrTensor* tensor_opt,
                                     const std::vector<UnitFr>* a_vec_opt,
                                     const std::vector<UnitFr>* b_vec_opt,
                                     const std::vector<UnitFr>* row_blinders_opt,
                                     uint rows,
                                     uint cols,
                                     const std::vector<UnitFr>& p_col,
                                     const std::vector<UnitFr>& p_row,
                                     const G1TensorJacobian& G_col,
                                     const UnitG1Affine& U_ipa,
                                     const UnitG1Affine* H_blind_opt,
                                     const UnitG1Affine* C_claim_opt = nullptr,
                                     const UnitFr* claim_blinder_opt = nullptr) {
    const bool explicit_vec = (b_vec_opt != nullptr);
    std::size_t d = 0U;
    if (explicit_vec) {
        if (a_vec_opt == nullptr || tensor_opt != nullptr || !p_col.empty() ||
            !p_row.empty() || rows != 1U || cols < 2U || (cols & (cols - 1U)) != 0U ||
            a_vec_opt->size() != static_cast<std::size_t>(cols) ||
            b_vec_opt->size() != static_cast<std::size_t>(cols)) {
            throw UnitProofError("ERR_BOUNDS",
                                 "unit_ipa_prove_gpu explicit-vec shape mismatch");
        }
        uint tmp = cols;
        while (tmp > 1U) {
            tmp >>= 1U;
            ++d;
        }
    } else {
        if (tensor_opt == nullptr || a_vec_opt != nullptr) {
            throw UnitProofError("ERR_BOUNDS", "unit_ipa_prove_gpu missing tensor");
        }
        d = p_col.size();
    }
    const std::size_t r_bits = p_row.size();
    if (d == 0 || d > verilora_unit::kUnitMaxIpaRounds ||
        r_bits > verilora_unit::kUnitMaxRowBits ||
        d + r_bits > verilora_unit::kUnitMaxTotalBits) {
        throw UnitProofError("ERR_BOUNDS",
                             "unit_ipa_prove_gpu dimension exceeds VLUNIT bounds");
    }
    const std::uint64_t expected_cols = static_cast<std::uint64_t>(1) << d;
    const std::uint64_t expected_rows = static_cast<std::uint64_t>(1) << r_bits;
    const std::uint64_t total = expected_rows * expected_cols;
    if (static_cast<std::uint64_t>(cols) != expected_cols ||
        static_cast<std::uint64_t>(rows) != expected_rows ||
        (!explicit_vec && total != static_cast<std::uint64_t>(tensor_opt->size)) ||
        G_col.size < cols) {
        throw UnitProofError("ERR_BOUNDS", "unit_ipa_prove_gpu shape mismatch");
    }
    verilora_unit::g1_validate_or_throw(U_ipa);
    if (U_ipa.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "U_ipa cannot be infinity");
    }
    const bool hidden_claim = (C_claim_opt != nullptr);
    if (hidden_claim) {
        if (!blinded || claim_blinder_opt == nullptr) {
            throw UnitProofError("ERR_BOUNDS",
                                 "hidden-claim GPU IPA requires blinded mode & claim_blinder");
        }
        verilora_unit::g1_validate_or_throw(*C_claim_opt);
        if (!verilora_unit::fr_is_canonical(*claim_blinder_opt)) {
            throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical claim blinder");
        }
    }

    UnitFr r_cur = verilora_unit::fr_zero();
    if (blinded) {
        if (sk_opt == nullptr || sk_opt->empty() ||
            row_blinders_opt == nullptr || H_blind_opt == nullptr) {
            throw UnitProofError("ERR_BOUNDS",
                                 "unit_ipa_prove_blinded_gpu missing key, blinders, or H_blind");
        }
        if (row_blinders_opt->size() != static_cast<std::size_t>(rows)) {
            throw UnitProofError("ERR_BOUNDS",
                                 "unit_ipa_prove_blinded_gpu row_blinders count mismatch");
        }
        verilora_unit::g1_validate_or_throw(*H_blind_opt);
        if (H_blind_opt->infinity) {
            throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "H_blind cannot be infinity");
        }
        for (const UnitFr& r : *row_blinders_opt) {
            if (!verilora_unit::fr_is_canonical(r)) {
                throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical row blinder");
            }
        }
        if (rows == 1U) {
            r_cur = (*row_blinders_opt)[0];
        } else {
            const std::vector<UnitFr> w_row = verilora_unit::unit_mle_weights(p_row);
            for (std::size_t ri = 0; ri < rows; ++ri) {
                r_cur = verilora_unit::fr_add(
                    r_cur, verilora_unit::fr_mul(w_row[ri], (*row_blinders_opt)[ri]));
            }
        }
    }

    std::vector<Fr_t> h_a_vec;
    std::vector<Fr_t> h_b_vec;
    IpaEqFactors col_factors{};
    IpaEqFactors row_factors{};
    if (explicit_vec) {
        h_a_vec.resize(cols);
        h_b_vec.resize(cols);
        for (uint j = 0U; j < cols; ++j) {
            if (!verilora_unit::fr_is_canonical((*a_vec_opt)[j]) ||
                !verilora_unit::fr_is_canonical((*b_vec_opt)[j])) {
                throw UnitProofError("ERR_NONCANONICAL_FR",
                                     "non-canonical scalar in explicit-vec GPU IPA");
            }
            h_a_vec[j] = unit_fr_to_fr((*a_vec_opt)[j]);
            h_b_vec[j] = unit_fr_to_fr((*b_vec_opt)[j]);
        }
    } else {
        col_factors = build_eq_factors(p_col);
        row_factors = build_eq_factors(p_row);
    }

    const uint half_w = cols >> 1;
    const uint num_groups =
        std::min<uint>(256U, std::max<uint>(1U, (half_w + 63U) / 64U));
    const uint pipp_threads = 2U * num_groups * kIpaPippWindows;
    const uint pipp_grid = (pipp_threads + kIpaPippBlock - 1U) / kIpaPippBlock;

    IpaWorkspace& ws = get_ipa_workspace();
    std::lock_guard<std::mutex> lock(ws.mu);
    ws.bind_current_device();

    if (rows > 1U) {
        ws.d_w_row.ensure(rows, "ipa d_w_row cudaMalloc");
    }
    ws.d_a[0].ensure(cols, "ipa d_a[0] cudaMalloc");
    ws.d_a[1].ensure(half_w, "ipa d_a[1] cudaMalloc");
    ws.d_b[0].ensure(cols, "ipa d_b[0] cudaMalloc");
    ws.d_b[1].ensure(half_w, "ipa d_b[1] cudaMalloc");
    ws.d_s[0].ensure(half_w, "ipa d_s[0] cudaMalloc");
    ws.d_s[1].ensure(half_w, "ipa d_s[1] cudaMalloc");
    ws.d_sc_l.ensure(half_w, "ipa d_sc_l cudaMalloc");
    ws.d_sc_r.ensure(half_w, "ipa d_sc_r cudaMalloc");
    ws.d_grp_win.ensure(
        static_cast<std::size_t>(2U) * static_cast<std::size_t>(num_groups) *
            static_cast<std::size_t>(kIpaPippWindows),
        "ipa d_grp_win cudaMalloc");
    ws.d_round_out.ensure(1U, "ipa d_round_out cudaMalloc");
    ws.d_claim_out.ensure(1U, "ipa d_claim_out cudaMalloc");
    ws.d_partial_fr_l.ensure(kIpaMaxFrReduceBlocks, "ipa d_partial_fr_l cudaMalloc");
    ws.d_partial_fr_r.ensure(kIpaMaxFrReduceBlocks, "ipa d_partial_fr_r cudaMalloc");

    // Step 1: Build/upload a^(0) and b^(0) on GPU.
    const Fr_t* a_cur_ptr = nullptr;
    UnitFr claim = verilora_unit::fr_zero();
    if (explicit_vec) {
        check_ipa_cuda(
            cudaMemcpy(ws.d_a[0].get(), h_a_vec.data(),
                       static_cast<std::size_t>(cols) * sizeof(Fr_t),
                       cudaMemcpyHostToDevice),
            "ipa explicit a H2D");
        check_ipa_cuda(
            cudaMemcpy(ws.d_b[0].get(), h_b_vec.data(),
                       static_cast<std::size_t>(cols) * sizeof(Fr_t),
                       cudaMemcpyHostToDevice),
            "ipa explicit b H2D");
        a_cur_ptr = ws.d_a[0].get();
    } else {
        int* d_noncanon = &ws.d_claim_out.get()->noncanonical;
        unit_ipa_eq_expand_kernel<<<ipa_grid(cols), 256>>>(
            col_factors, ws.d_b[0].get(), static_cast<uint>(d), d_noncanon);
        check_ipa_cuda(cudaGetLastError(), "eq_expand p_col launch");

        a_cur_ptr = tensor_opt->gpu_data;
        if (rows > 1U) {
            unit_ipa_eq_expand_kernel<<<ipa_grid(rows), 256>>>(
                row_factors, ws.d_w_row.get(), static_cast<uint>(r_bits), nullptr);
            check_ipa_cuda(cudaGetLastError(), "eq_expand p_row launch");
            unit_ipa_fold_rows_kernel<<<ipa_grid(cols), 256>>>(
                tensor_opt->gpu_data, ws.d_w_row.get(), ws.d_a[0].get(), rows, cols, d_noncanon);
            check_ipa_cuda(cudaGetLastError(), "fold_rows launch");
            a_cur_ptr = ws.d_a[0].get();
        }

        // Step 2: Compute claim = <a^(0), b^(0)> on GPU while checking canonicality
        // of every element in a^(0), then read back claim + canonicality flag in one D2H.
        const uint claim_blocks = std::min<uint>(
            kIpaMaxFrReduceBlocks, (cols + kIpaFrReduceBlock - 1U) / kIpaFrReduceBlock);
        if (claim_blocks == 1U) {
            unit_ipa_claim_dot_kernel<<<1U, kIpaFrReduceBlock>>>(
                a_cur_ptr, ws.d_b[0].get(), &ws.d_claim_out.get()->claim, cols, d_noncanon);
            check_ipa_cuda(cudaGetLastError(), "claim_dot single launch");
        } else {
            unit_ipa_claim_dot_kernel<<<claim_blocks, kIpaFrReduceBlock>>>(
                a_cur_ptr, ws.d_b[0].get(), ws.d_partial_fr_l.get(), cols, d_noncanon);
            check_ipa_cuda(cudaGetLastError(), "claim_dot partial launch");
            unit_ipa_fr_reduce_final_kernel<<<1U, kIpaFrFinalBlock>>>(
                ws.d_partial_fr_l.get(), &ws.d_claim_out.get()->claim, claim_blocks);
            check_ipa_cuda(cudaGetLastError(), "claim_dot final launch");
        }
        IpaClaimGpuOut claim_host{};
        check_ipa_cuda(
            cudaMemcpy(&claim_host, ws.d_claim_out.get(), sizeof(IpaClaimGpuOut),
                       cudaMemcpyDeviceToHost),
            "claim D2H");
        if (claim_host.noncanonical != 0) {
            throw UnitProofError("ERR_NONCANONICAL_FR",
                                 "non-canonical Fr scalar in GPU IPA witness");
        }
        claim = fr_to_unit_fr_checked(claim_host.claim);
    }

    // Step 3: Exact transcript absorption & w challenge.
    fs.absorb(prefix + ".target", target_bytes, target_len);
    if (explicit_vec) {
        fs.absorb_fr_vec(prefix + ".b_vec", *b_vec_opt);
    } else {
        fs.absorb_fr_vec(prefix + ".u_col", p_col);
    }
    fs.absorb_fr_vec(prefix + ".u_row", p_row);
    if (hidden_claim) {
        fs.absorb_g1_aff96(prefix + ".claim_commit", *C_claim_opt);
    } else {
        fs.absorb_fr(prefix + ".claim", claim);
    }
    const UnitFr w = fs.challenge_one(prefix + ".ipa.w");
    if (verilora_unit::fr_is_zero(w)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "IPA challenge w is zero");
    }
    if (hidden_claim) {
        r_cur = verilora_unit::fr_add(r_cur, verilora_unit::fr_mul(w, *claim_blinder_opt));
    }
    const FixedBasis basis = prepare_basis(ws, G_col.gpu_data, cols);
    verilora_unit::UnitIpaUPrimeTable uprime_tbl{};
    const verilora_unit::UnitIpaUPrimeTable* hblind_tbl_ptr = nullptr;
    if (!basis.points) {
        uprime_tbl = verilora_unit::g1_build_ipa_uprime_table(verilora_unit::g1_mul(U_ipa, w));
        if (blinded) {
            if (!ws.has_cached_hblind || !(ws.cached_hblind == *H_blind_opt)) {
                ws.cached_hblind = *H_blind_opt;
                ws.cached_hblind_tbl = verilora_unit::g1_build_ipa_uprime_table(*H_blind_opt);
                ws.has_cached_hblind = true;
            }
            hblind_tbl_ptr = &ws.cached_hblind_tbl;
        }
    }

    // Step 4: unfolded IPA rounds. Keep the low-memory Pippenger path for
    // devices without room for the optional table and exceptional bases.
    // Spread short masks and narrow tensors over more blocks. For wide
    // tensors fewer partial sums avoid a costly second reduction.
    const bool narrow = cols <= 256U;
    const uint groups = std::max(1U, half_w / (narrow ? 4U : 16U));
    const bool bucketed = basis.points && cols >= 8192 &&
                          ws.d_buckets.try_ensure(1, "IPA buckets");
    const uint per_side = bucketed ? 16U : (basis.points
        ? std::min(narrow ? 16U : 8U, groups) : kIpaPippWindows);
    bool binary_windows = false;
    auto launch_lr = [&](uint nh_shift) {
        binary_windows = bucketed && launch_bucket_lr(ws, basis, half_w, nh_shift);
        if (binary_windows) return;
        auto* dst = ws.d_round_out.get()->win_out;
        if (basis.points) {
            fixed_lr_kernel<<<2*groups, kIpaReduceBlock>>>(
                basis, ws.d_sc_l.get(), ws.d_sc_r.get(),
                groups == per_side ? dst : ws.d_grp_win.get(),
                half_w, static_cast<uint>(d-1), nh_shift, groups);
            check_ipa_cuda(cudaGetLastError(), "fixed_lr launch");
            if (groups > per_side) {
                unit_ipa_reduce_w3_windows_kernel<<<2*per_side, kIpaReduceBlock>>>(
                    ws.d_grp_win.get(), dst, groups / per_side);
                check_ipa_cuda(cudaGetLastError(), "fixed_lr reduce launch");
            }
        } else {
            unit_ipa_pippenger_w4_smem_lr_kernel<<<pipp_grid, kIpaPippBlock>>>(
                G_col.gpu_data, ws.d_sc_l.get(), ws.d_sc_r.get(),
                num_groups == 1U ? dst : ws.d_grp_win.get(), half_w, nh_shift, num_groups);
            check_ipa_cuda(cudaGetLastError(), "pippenger_w4_smem_lr launch");
            if (num_groups > 1U) {
                unit_ipa_reduce_w3_windows_kernel<<<2U * kIpaPippWindows, kIpaReduceBlock>>>(
                    ws.d_grp_win.get(), dst, num_groups);
                check_ipa_cuda(cudaGetLastError(), "reduce_w4_windows launch");
            }
        }
    };
    IpaRoundGpuOut round_host{};
    std::vector<verilora_unit::UnitMontJacobian> sums(2*per_side);
    auto read_lr = [&]() {
        const std::size_t bytes = offsetof(IpaRoundGpuOut, win_out) + sums.size()*sizeof(G1Jacobian_t);
        check_ipa_cuda(cudaMemcpy(&round_host, ws.d_round_out.get(), bytes, cudaMemcpyDeviceToHost),
                       "ipa round output D2H");
        for (std::size_t i = 0; i < sums.size(); ++i) {
            for (std::size_t limb = 0; limb < 12; ++limb) {
                sums[i].x[limb] = round_host.win_out[i].x.val[limb];
                sums[i].y[limb] = round_host.win_out[i].y.val[limb];
                sums[i].z[limb] = round_host.win_out[i].z.val[limb];
            }
        }
    };
    auto finish_lr = [&](const UnitFr& cl, const UnitFr& cr, const UnitFr& bl, const UnitFr& br,
                         UnitG1Affine& l, UnitG1Affine& r) {
        if (basis.points) {
            verilora_unit::g1_finish_ipa_lr_checked(
                sums.data(), per_side, U_ipa, verilora_unit::fr_mul(w, cl),
                verilora_unit::fr_mul(w, cr), blinded ? H_blind_opt : nullptr, bl, br, l, r, binary_windows);
        } else {
            verilora_unit::g1_combine_ipa_lr_checked(
                sums.data(), sums.data()+per_side, per_side, kIpaPippWinBits, uprime_tbl,
                cl, cr, l, r, hblind_tbl_ptr, blinded ? &bl : nullptr, blinded ? &br : nullptr);
        }
    };
    UnitIpaProof proof{};
    proof.blinded = blinded;
    proof.hidden_claim = hidden_claim;
    if (!hidden_claim) proof.claim = claim;
    proof.L.resize(d);
    proof.R.resize(d);
    const char* eph_tag = hidden_claim ? "ipa-eph-v13" : "ipa-eph";

    int cur_ab = 0;
    int cur_s = 0;
    UnitFr last_xk{};
    UnitFr last_xinv{};

    for (std::size_t k = 0; k < d; ++k) {
        const uint nh_shift = static_cast<uint>(d - 1U - k);
        const uint nh = 1U << nh_shift;
        const uint m_len = 1U << static_cast<uint>(k);
        const Fr_t* b_cur_ptr = ws.d_b[cur_ab].get();
        const Fr_t* s_cur_ptr = (k == 0U) ? nullptr : ws.d_s[cur_s].get();

        unit_ipa_expand_scalars_kernel<<<ipa_grid(half_w), 256>>>(
            a_cur_ptr, s_cur_ptr, ws.d_sc_l.get(), ws.d_sc_r.get(), half_w, nh_shift);
        check_ipa_cuda(cudaGetLastError(), "expand_scalars launch");

        launch_lr(nh_shift);

        const uint lr_blocks = std::min<uint>(
            kIpaMaxFrReduceBlocks, (nh + kIpaFrReduceBlock - 1U) / kIpaFrReduceBlock);
        if (lr_blocks == 1U) {
            unit_ipa_lr_dots_kernel<<<1U, kIpaFrReduceBlock>>>(
                a_cur_ptr, b_cur_ptr,
                &ws.d_round_out.get()->c_lr[0],
                &ws.d_round_out.get()->c_lr[1],
                nh);
            check_ipa_cuda(cudaGetLastError(), "lr_dots single launch");
        } else {
            unit_ipa_lr_dots_kernel<<<lr_blocks, kIpaFrReduceBlock>>>(
                a_cur_ptr, b_cur_ptr,
                ws.d_partial_fr_l.get(), ws.d_partial_fr_r.get(), nh);
            check_ipa_cuda(cudaGetLastError(), "lr_dots partial launch");
            unit_ipa_fr2_reduce_final_kernel<<<1U, kIpaFrFinalBlock>>>(
                ws.d_partial_fr_l.get(), ws.d_partial_fr_r.get(),
                ws.d_round_out.get()->c_lr, lr_blocks);
            check_ipa_cuda(cudaGetLastError(), "lr_dots final launch");
        }

        read_lr();
        const UnitFr cL = fr_to_unit_fr_checked(round_host.c_lr[0]);
        const UnitFr cR = fr_to_unit_fr_checked(round_host.c_lr[1]);
        UnitFr l_k{}, r_k{};
        if (blinded) {
            l_k = verilora_unit::unit_prf_fr(
                *sk_opt, eph_tag,
                verilora_unit::unit_prf_ctx_ipa_eph(
                    fs.state(), "L", static_cast<std::uint32_t>(k)));
            r_k = verilora_unit::unit_prf_fr(
                *sk_opt, eph_tag,
                verilora_unit::unit_prf_ctx_ipa_eph(
                    fs.state(), "R", static_cast<std::uint32_t>(k)));
        }
        finish_lr(cL, cR, l_k, r_k, proof.L[k], proof.R[k]);

        fs.absorb_g1_pair_aff96(prefix + ".ipa.LR." + std::to_string(k),
                                proof.L[k], proof.R[k]);
        const UnitFr xk = fs.challenge_one(prefix + ".ipa.x." + std::to_string(k));
        if (verilora_unit::fr_is_zero(xk)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                                 "IPA challenge x[" + std::to_string(k) + "] is zero");
        }
        const UnitFr xinv = verilora_unit::fr_inv(xk);
        last_xk = xk;
        last_xinv = xinv;
        if (blinded) {
            r_cur = verilora_unit::fr_add(
                verilora_unit::fr_add(
                    verilora_unit::fr_mul(verilora_unit::fr_sqr(xk), l_k), r_cur),
                verilora_unit::fr_mul(verilora_unit::fr_sqr(xinv), r_k));
        }

        const bool update_s = (k + 1U < d);
        const uint fold_n = update_s ? std::max(nh, m_len) : nh;
        const int next_ab = cur_ab ^ 1;
        const int next_s = (k == 0U) ? 0 : (cur_s ^ 1);
        unit_ipa_fold_round_kernel<<<ipa_grid(fold_n), 256>>>(
            a_cur_ptr, b_cur_ptr, s_cur_ptr,
            ws.d_a[next_ab].get(), ws.d_b[next_ab].get(),
            update_s ? ws.d_s[next_s].get() : nullptr,
            nh, m_len, update_s,
            unit_fr_to_fr(xk), unit_fr_to_fr(xinv));
        check_ipa_cuda(cudaGetLastError(), "fold_round launch");

        cur_ab = next_ab;
        a_cur_ptr = ws.d_a[cur_ab].get();
        if (update_s) cur_s = next_s;
    }

    Fr_t a_final_fr{};
    check_ipa_cuda(
        cudaMemcpy(&a_final_fr, a_cur_ptr, sizeof(Fr_t), cudaMemcpyDeviceToHost),
        "ipa a_final D2H");
    const UnitFr a0 = fr_to_unit_fr_checked(a_final_fr);

    if (!blinded) {
        proof.a_final = a0;
        fs.absorb_fr(prefix + ".ipa.a", proof.a_final);
        return proof;
    }

    // Step 5 (VLUNIT v1.2): final Okamoto step reuses the same pair of MSMs.
    Fr_t b_final_fr{};
    check_ipa_cuda(
        cudaMemcpy(&b_final_fr, ws.d_b[cur_ab].get(), sizeof(Fr_t),
                   cudaMemcpyDeviceToHost),
        "ipa b_final D2H");
    const UnitFr b0 = fr_to_unit_fr_checked(b_final_fr);

    const UnitFr d_a = verilora_unit::unit_prf_fr(
        *sk_opt, eph_tag,
        verilora_unit::unit_prf_ctx_ipa_eph(fs.state(), "da", 0U));
    const UnitFr d_r = verilora_unit::unit_prf_fr(
        *sk_opt, eph_tag,
        verilora_unit::unit_prf_ctx_ipa_eph(fs.state(), "dr", 0U));

    // After round d-1: `s_last` holds s_cur[0..half_w-1] (or nullptr when d==1).
    // With nh_shift == 0:
    //   sc_l[m] = s_last[m] * (d_a * last_xk)   -> multiplied by G_col[2m + 1]
    //   sc_r[m] = s_last[m] * (d_a * last_xinv) -> multiplied by G_col[2m]
    // Hence P_L + P_R == [d_a] G_final + [d_a * b0] U'.
    // Note: ws.d_a[0] is guaranteed to have capacity >= cols >= 2 for all d >= 1.
    Fr_t da_pair[2];
    da_pair[0] = unit_fr_to_fr(verilora_unit::fr_mul(d_a, last_xk));
    da_pair[1] = unit_fr_to_fr(verilora_unit::fr_mul(d_a, last_xinv));
    check_ipa_cuda(
        cudaMemcpy(ws.d_a[0].get(), da_pair, 2U * sizeof(Fr_t),
                   cudaMemcpyHostToDevice),
        "ipa okamoto da_pair H2D");

    const Fr_t* s_last_ptr = (d == 1U) ? nullptr : ws.d_s[cur_s].get();
    unit_ipa_expand_scalars_kernel<<<ipa_grid(half_w), 256>>>(
        ws.d_a[0].get(), s_last_ptr, ws.d_sc_l.get(), ws.d_sc_r.get(), half_w, 0U);
    check_ipa_cuda(cudaGetLastError(), "ipa okamoto expand_scalars launch");

    launch_lr(0U);
    read_lr();
    UnitG1Affine part_l{}, part_r{};
    const UnitFr zero_fr = verilora_unit::fr_zero();
    finish_lr(verilora_unit::fr_mul(d_a, b0), zero_fr, d_r, zero_fr, part_l, part_r);
    proof.A_zk = verilora_unit::g1_add(part_l, part_r);

    fs.absorb_g1_aff96(prefix + ".ipa.A", proof.A_zk);
    const UnitFr c = fs.challenge_one(prefix + ".ipa.c");
    if (verilora_unit::fr_is_zero(c)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                             "blinded IPA challenge c is zero");
    }
    proof.z_a = verilora_unit::fr_add(d_a, verilora_unit::fr_mul(c, a0));
    proof.z_r = verilora_unit::fr_add(d_r, verilora_unit::fr_mul(c, r_cur));
    fs.absorb_fr_vec(prefix + ".ipa.z", {proof.z_a, proof.z_r});
    return proof;
}

}  // namespace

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
    return unit_ipa_prove_gpu_impl(
        fs, false, nullptr, prefix, target_bytes, target_len,
        &tensor, nullptr, nullptr, nullptr, rows, cols, p_col, p_row, G_col, U_ipa, nullptr);
}

UnitIpaProof unit_ipa_prove_blinded_gpu(UnitTranscript& fs,
                                        const std::string& sk,
                                        const std::string& prefix,
                                        const std::uint8_t* target_bytes,
                                        std::size_t target_len,
                                        const FrTensor& tensor,
                                        const std::vector<UnitFr>& row_blinders,
                                        uint rows,
                                        uint cols,
                                        const std::vector<UnitFr>& p_col,
                                        const std::vector<UnitFr>& p_row,
                                        const G1TensorJacobian& G_col,
                                        const UnitG1Affine& U_ipa,
                                        const UnitG1Affine& H_blind) {
    return unit_ipa_prove_gpu_impl(
        fs, true, &sk, prefix, target_bytes, target_len,
        &tensor, nullptr, nullptr, &row_blinders, rows, cols, p_col, p_row, G_col, U_ipa,
        &H_blind);
}

UnitFr unit_eval_tensor_mle_gpu(const FrTensor& tensor,
                                uint rows,
                                uint cols,
                                const std::vector<UnitFr>& p_col,
                                const std::vector<UnitFr>& p_row) {
    const std::size_t d = p_col.size();
    const std::size_t r_bits = p_row.size();
    if (d == 0U || d > verilora_unit::kUnitMaxIpaRounds ||
        r_bits > verilora_unit::kUnitMaxRowBits ||
        d + r_bits > verilora_unit::kUnitMaxTotalBits) {
        throw UnitProofError("ERR_BOUNDS", "unit_eval_tensor_mle_gpu invalid dimensions");
    }
    const std::uint64_t exp_cols = 1ULL << d;
    const std::uint64_t exp_rows = 1ULL << r_bits;
    if (static_cast<std::uint64_t>(cols) != exp_cols ||
        static_cast<std::uint64_t>(rows) != exp_rows ||
        static_cast<std::uint64_t>(tensor.size) != exp_rows * exp_cols) {
        throw UnitProofError("ERR_BOUNDS", "unit_eval_tensor_mle_gpu shape mismatch");
    }
    const IpaEqFactors col_factors = build_eq_factors(p_col);
    const IpaEqFactors row_factors = build_eq_factors(p_row);
    IpaWorkspace& ws = get_ipa_workspace();
    std::lock_guard<std::mutex> lock(ws.mu);
    ws.bind_current_device();

    if (rows > 1U) ws.d_w_row.ensure(rows, "mle d_w_row");
    ws.d_a[0].ensure(cols, "mle d_a");
    ws.d_b[0].ensure(cols, "mle d_b");
    ws.d_claim_out.ensure(1U, "mle d_claim_out");
    ws.d_partial_fr_l.ensure(kIpaMaxFrReduceBlocks, "mle d_partial");

    int* d_noncanon = &ws.d_claim_out.get()->noncanonical;
    unit_ipa_eq_expand_kernel<<<ipa_grid(cols), 256>>>(
        col_factors, ws.d_b[0].get(), static_cast<uint>(d), d_noncanon);
    check_ipa_cuda(cudaGetLastError(), "mle eq_expand col");

    const Fr_t* a_cur_ptr = tensor.gpu_data;
    if (rows > 1U) {
        unit_ipa_eq_expand_kernel<<<ipa_grid(rows), 256>>>(
            row_factors, ws.d_w_row.get(), static_cast<uint>(r_bits), nullptr);
        check_ipa_cuda(cudaGetLastError(), "mle eq_expand row");
        unit_ipa_fold_rows_kernel<<<ipa_grid(cols), 256>>>(
            tensor.gpu_data, ws.d_w_row.get(), ws.d_a[0].get(), rows, cols, d_noncanon);
        check_ipa_cuda(cudaGetLastError(), "mle fold_rows");
        a_cur_ptr = ws.d_a[0].get();
    }
    const uint claim_blocks = std::min<uint>(
        kIpaMaxFrReduceBlocks, (cols + kIpaFrReduceBlock - 1U) / kIpaFrReduceBlock);
    if (claim_blocks == 1U) {
        unit_ipa_claim_dot_kernel<<<1U, kIpaFrReduceBlock>>>(
            a_cur_ptr, ws.d_b[0].get(), &ws.d_claim_out.get()->claim, cols, d_noncanon);
        check_ipa_cuda(cudaGetLastError(), "mle claim_dot single");
    } else {
        unit_ipa_claim_dot_kernel<<<claim_blocks, kIpaFrReduceBlock>>>(
            a_cur_ptr, ws.d_b[0].get(), ws.d_partial_fr_l.get(), cols, d_noncanon);
        check_ipa_cuda(cudaGetLastError(), "mle claim_dot partial");
        unit_ipa_fr_reduce_final_kernel<<<1U, kIpaFrFinalBlock>>>(
            ws.d_partial_fr_l.get(), &ws.d_claim_out.get()->claim, claim_blocks);
        check_ipa_cuda(cudaGetLastError(), "mle claim_dot final");
    }
    IpaClaimGpuOut claim_host{};
    check_ipa_cuda(
        cudaMemcpy(&claim_host, ws.d_claim_out.get(), sizeof(IpaClaimGpuOut),
                   cudaMemcpyDeviceToHost),
        "mle claim D2H");
    if (claim_host.noncanonical != 0) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical Fr in GPU MLE eval");
    }
    return fr_to_unit_fr_checked(claim_host.claim);
}

UnitIpaProof unit_ipa_prove_blind_claim_gpu(UnitTranscript& fs,
                                            const std::string& sk,
                                            const std::string& prefix,
                                            const std::uint8_t* target_bytes,
                                            std::size_t target_len,
                                            const FrTensor& tensor,
                                            const std::vector<UnitFr>& row_blinders,
                                            uint rows,
                                            uint cols,
                                            const std::vector<UnitFr>& p_col,
                                            const std::vector<UnitFr>& p_row,
                                            const UnitG1Affine& C_claim,
                                            const UnitFr& claim_blinder,
                                            const G1TensorJacobian& G_col,
                                            const UnitG1Affine& U_ipa,
                                            const UnitG1Affine& H_blind) {
    return unit_ipa_prove_gpu_impl(
        fs, true, &sk, prefix, target_bytes, target_len,
        &tensor, nullptr, nullptr, &row_blinders, rows, cols, p_col, p_row, G_col, U_ipa,
        &H_blind, &C_claim, &claim_blinder);
}

UnitIpaProof unit_ipa_prove_blind_claim_vec_gpu(UnitTranscript& fs,
                                                const std::string& sk,
                                                const std::string& prefix,
                                                const std::uint8_t* target_bytes,
                                                std::size_t target_len,
                                                const std::vector<UnitFr>& a_vec,
                                                const UnitFr& row_blinder,
                                                const std::vector<UnitFr>& b_vec,
                                                const UnitG1Affine& C_claim,
                                                const UnitFr& claim_blinder,
                                                const G1TensorJacobian& G_col,
                                                const UnitG1Affine& U_ipa,
                                                const UnitG1Affine& H_blind) {
    const std::vector<UnitFr> row_blinders{row_blinder};
    const std::vector<UnitFr> empty_vec{};
    return unit_ipa_prove_gpu_impl(
        fs, true, &sk, prefix, target_bytes, target_len,
        nullptr, &a_vec, &b_vec, &row_blinders,
        1U, static_cast<uint>(a_vec.size()), empty_vec, empty_vec, G_col, U_ipa,
        &H_blind, &C_claim, &claim_blinder);
}

}  // namespace verilora_gpu
