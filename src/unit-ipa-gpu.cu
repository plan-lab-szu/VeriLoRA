#include "unit-ipa-gpu.cuh"

#include "safe-generators.cuh"

#include <algorithm>
#include <cstdint>
#include <mutex>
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

template <typename T>
class ReusableDeviceBuf {
 public:
    ReusableDeviceBuf() = default;
    ~ReusableDeviceBuf() noexcept { release_noexcept(); }
    ReusableDeviceBuf(const ReusableDeviceBuf&) = delete;
    ReusableDeviceBuf& operator=(const ReusableDeviceBuf&) = delete;

    void ensure(std::size_t count, const char* context) {
        if (count <= cap_) return;
        T* next_ptr = nullptr;
        check_ipa_cuda(
            cudaMalloc(reinterpret_cast<void**>(&next_ptr), count * sizeof(T)),
            context);
        if (ptr_) {
            (void)cudaFree(ptr_);
        }
        ptr_ = next_ptr;
        cap_ = count;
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
    G1Jacobian_t win_out[2U * kIpaPippWindows];
    Fr_t c_lr[2];
};

struct IpaClaimGpuOut {
    Fr_t claim;
    int noncanonical;
};

struct IpaWorkspace {
    ~IpaWorkspace() noexcept { release_pinned_noexcept(); }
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

    IpaRoundGpuOut* h_round_pinned = nullptr;
    IpaClaimGpuOut* h_claim_pinned = nullptr;

    void ensure_pinned_host() noexcept {
        if (!h_round_pinned) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_round_pinned),
                              sizeof(IpaRoundGpuOut), cudaHostAllocDefault) != cudaSuccess) {
                (void)cudaGetLastError();
                h_round_pinned = nullptr;
            }
        }
        if (!h_claim_pinned) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_claim_pinned),
                              sizeof(IpaClaimGpuOut), cudaHostAllocDefault) != cudaSuccess) {
                (void)cudaGetLastError();
                h_claim_pinned = nullptr;
            }
        }
    }

    void release_pinned_noexcept() noexcept {
        if (h_round_pinned) {
            (void)cudaFreeHost(h_round_pinned);
            h_round_pinned = nullptr;
        }
        if (h_claim_pinned) {
            (void)cudaFreeHost(h_claim_pinned);
            h_claim_pinned = nullptr;
        }
    }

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
        release_pinned_noexcept();
    }

    void detach_all_noexcept() noexcept {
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
        h_round_pinned = nullptr;
        h_claim_pinned = nullptr;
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
        const uint bi = static_cast<uint>((digit > 0) ? (digit - 1) : (-digit - 1));
        if (blstrs__fp__Fp_eq(g.z, fp_one)) {
            const G1Affine_t ga{g.x, (digit > 0) ? g.y : dev_fp_neg_canonical(g.y)};
            smem_bkt[tid][bi] = blstrs__g1__G1Affine_add_mixed(smem_bkt[tid][bi], ga);
        } else {
            const G1Jacobian_t gp =
                (digit > 0) ? g : G1Jacobian_t{g.x, dev_fp_neg_canonical(g.y), g.z};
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

__global__ void unit_ipa_reduce_w3_windows_kernel(const G1Jacobian_t* grp_win,
                                                  G1Jacobian_t* win_out,
                                                  uint num_groups) {
    const uint bid = blockIdx.x;
    const uint tid = threadIdx.x;
    const G1Jacobian_t* row =
        grp_win + static_cast<std::size_t>(bid) * static_cast<std::size_t>(num_groups);

    G1Jacobian_t acc = blstrs__g1__G1Affine_ZERO;
    for (uint g = tid; g < num_groups; g += kIpaReduceBlock) {
        acc = blstrs__g1__G1Affine_add(acc, row[g]);
    }

    __shared__ G1Jacobian_t smem[kIpaReduceBlock];
    smem[tid] = acc;
    __syncthreads();

    for (uint stride = kIpaReduceBlock >> 1; stride > 0U; stride >>= 1) {
        if (tid < stride) {
            smem[tid] = blstrs__g1__G1Affine_add(smem[tid], smem[tid + stride]);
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

__device__ inline G1Jacobian_t dev_g1_neg_canonical(const G1Jacobian_t& a) {
    if (blstrs__fp__Fp_eq(a.z, blstrs__fp__Fp_ZERO)) {
        return blstrs__g1__G1Affine_ZERO;
    }
    const uint kP[12] = {
        0xffffaaabU, 0xb9feffffU, 0xb153ffffU, 0x1eabfffeU,
        0xf6b0f624U, 0x6730d2a0U, 0xf38512bfU, 0x64774b84U,
        0x434bacd7U, 0x4b1ba7b6U, 0x397fe69aU, 0x1a0111eaU
    };
    bool y_zero = true;
    for (int i = 0; i < 12; ++i) {
        if (a.y.val[i] != 0U) {
            y_zero = false;
            break;
        }
    }
    if (y_zero) return a;
    G1Jacobian_t out = a;
    std::int64_t borrow = 0;
    for (int i = 0; i < 12; ++i) {
        const std::int64_t diff =
            static_cast<std::int64_t>(kP[i]) -
            static_cast<std::int64_t>(a.y.val[i]) - borrow;
        if (diff < 0) {
            out.y.val[i] = static_cast<uint>(diff + (1LL << 32));
            borrow = 1;
        } else {
            out.y.val[i] = static_cast<uint>(diff);
            borrow = 0;
        }
    }
    return out;
}

// Fast subgroup scalar multiplication for prime-order G1 points ([r]P == O):
// skips zero scalars, handles +/-1 in O(1), and scans from the top bit of
// min_bitlen(s, r - s) instead of all 256 bits. Exact affine equivalence!
__device__ inline G1Jacobian_t dev_g1_mul_subgroup_fast(const G1Jacobian_t& p,
                                                        Fr_t s) {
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
            acc = is_aff ? blstrs__g1__G1Affine_add_mixed(acc, p_aff)
                         : blstrs__g1__G1Affine_add(acc, p);
        }
    }
    return negate ? dev_g1_neg_canonical(acc) : acc;
}

// Fused row-commitment kernel: 1D grid of (rows * col_blocks) blocks avoids
// CUDA's 65535 gridDim.y cap while supporting rows up to 65536 and cols up to
// 32768 without materializing an O(rows * cols) G1Jacobian tensor.
__global__ void unit_commit_rows_partial_kernel(const G1Jacobian_t* g_col,
                                                const Fr_t* mat,
                                                G1Jacobian_t* partial_out,
                                                uint rows,
                                                uint cols,
                                                uint col_blocks) {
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
        const G1Jacobian_t term = dev_g1_mul_subgroup_fast(g_col[c], row_ptr[c]);
        acc = blstrs__g1__G1Affine_add(acc, term);
    }

    __shared__ G1Jacobian_t smem[kCommitBlock];
    smem[tid] = acc;
    __syncthreads();

    for (uint s = kCommitBlock >> 1; s > 0U; s >>= 1) {
        if (tid < s) {
            smem[tid] = blstrs__g1__G1Affine_add(smem[tid], smem[tid + s]);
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

        unit_commit_rows_partial_kernel<<<static_cast<uint>(total_blocks), kCommitBlock>>>(
            G_col.gpu_data, tensor.gpu_data, partial_dst, rows, cols, col_blocks);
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

    const IpaEqFactors col_factors = build_eq_factors(p_col);
    const IpaEqFactors row_factors = build_eq_factors(p_row);

    const uint half_w = cols >> 1;
    const uint num_groups =
        std::min<uint>(256U, std::max<uint>(1U, (half_w + 63U) / 64U));
    const uint pipp_threads = 2U * num_groups * kIpaPippWindows;
    const uint pipp_grid = (pipp_threads + kIpaPippBlock - 1U) / kIpaPippBlock;

    IpaWorkspace& ws = get_ipa_workspace();
    std::lock_guard<std::mutex> lock(ws.mu);
    ws.bind_current_device();
    ws.ensure_pinned_host();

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

    // Step 1: Build column weights b^(0) = eq(p_col, j) and row-folded a^(0) on GPU,
    // clearing the per-call canonicality flag inside the initial eq_expand launch.
    int* d_noncanon = &ws.d_claim_out.get()->noncanonical;
    unit_ipa_eq_expand_kernel<<<ipa_grid(cols), 256>>>(
        col_factors, ws.d_b[0].get(), static_cast<uint>(d), d_noncanon);
    check_ipa_cuda(cudaGetLastError(), "eq_expand p_col launch");

    const Fr_t* a_cur_ptr = tensor.gpu_data;
    if (rows > 1U) {
        unit_ipa_eq_expand_kernel<<<ipa_grid(rows), 256>>>(
            row_factors, ws.d_w_row.get(), static_cast<uint>(r_bits), nullptr);
        check_ipa_cuda(cudaGetLastError(), "eq_expand p_row launch");
        unit_ipa_fold_rows_kernel<<<ipa_grid(cols), 256>>>(
            tensor.gpu_data, ws.d_w_row.get(), ws.d_a[0].get(), rows, cols, d_noncanon);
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
    IpaClaimGpuOut claim_stack{};
    IpaClaimGpuOut* claim_dst = ws.h_claim_pinned ? ws.h_claim_pinned : &claim_stack;
    check_ipa_cuda(
        cudaMemcpy(claim_dst, ws.d_claim_out.get(), sizeof(IpaClaimGpuOut),
                   cudaMemcpyDeviceToHost),
        "claim D2H");
    const IpaClaimGpuOut claim_host = *claim_dst;
    if (claim_host.noncanonical != 0) {
        throw UnitProofError("ERR_NONCANONICAL_FR",
                             "non-canonical Fr scalar in GPU IPA witness");
    }
    const UnitFr claim = fr_to_unit_fr_checked(claim_host.claim);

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
    const verilora_unit::UnitIpaUPrimeTable uprime_tbl =
        verilora_unit::g1_build_ipa_uprime_table(u_prime);

    // Step 4: GPU-resident unfolded Bulletproofs IPA rounds using on-chip
    // window-3 GPU Pippenger + single-transfer CPU checked window combination
    // (avoids 1-thread serial GPU Horner latency while keeping all vectors on GPU).
    UnitIpaProof proof{};
    proof.claim = claim;
    proof.L.resize(d);
    proof.R.resize(d);

    int cur_ab = 0;
    int cur_s = 0;
    IpaRoundGpuOut round_stack{};
    IpaRoundGpuOut* round_dst = ws.h_round_pinned ? ws.h_round_pinned : &round_stack;
    std::vector<verilora_unit::UnitMontJacobian> win_l(kIpaPippWindows);
    std::vector<verilora_unit::UnitMontJacobian> win_r(kIpaPippWindows);

    for (std::size_t k = 0; k < d; ++k) {
        const uint nh_shift = static_cast<uint>(d - 1U - k);
        const uint nh = 1U << nh_shift;
        const uint m_len = 1U << static_cast<uint>(k);
        const Fr_t* b_cur_ptr = ws.d_b[cur_ab].get();
        const Fr_t* s_cur_ptr = (k == 0U) ? nullptr : ws.d_s[cur_s].get();

        unit_ipa_expand_scalars_kernel<<<ipa_grid(half_w), 256>>>(
            a_cur_ptr, s_cur_ptr, ws.d_sc_l.get(), ws.d_sc_r.get(), half_w, nh_shift);
        check_ipa_cuda(cudaGetLastError(), "expand_scalars launch");

        G1Jacobian_t* pipp_out =
            (num_groups == 1U) ? ws.d_round_out.get()->win_out : ws.d_grp_win.get();
        unit_ipa_pippenger_w4_smem_lr_kernel<<<pipp_grid, kIpaPippBlock>>>(
            G_col.gpu_data, ws.d_sc_l.get(), ws.d_sc_r.get(), pipp_out,
            half_w, nh_shift, num_groups);
        check_ipa_cuda(cudaGetLastError(), "pippenger_w4_smem_lr launch");

        if (num_groups > 1U) {
            unit_ipa_reduce_w3_windows_kernel<<<2U * kIpaPippWindows, kIpaReduceBlock>>>(
                ws.d_grp_win.get(), ws.d_round_out.get()->win_out, num_groups);
            check_ipa_cuda(cudaGetLastError(), "reduce_w4_windows launch");
        }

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

        check_ipa_cuda(
            cudaMemcpy(round_dst, ws.d_round_out.get(), sizeof(IpaRoundGpuOut),
                       cudaMemcpyDeviceToHost),
            "ipa round output D2H");
        const IpaRoundGpuOut& round_host = *round_dst;

        for (uint win = 0U; win < kIpaPippWindows; ++win) {
            const G1Jacobian_t& wl = round_host.win_out[win];
            const G1Jacobian_t& wr = round_host.win_out[kIpaPippWindows + win];
            for (std::size_t limb = 0; limb < 12; ++limb) {
                win_l[win].x[limb] = wl.x.val[limb];
                win_l[win].y[limb] = wl.y.val[limb];
                win_l[win].z[limb] = wl.z.val[limb];
                win_r[win].x[limb] = wr.x.val[limb];
                win_r[win].y[limb] = wr.y.val[limb];
                win_r[win].z[limb] = wr.z.val[limb];
            }
        }
        const UnitFr cL = fr_to_unit_fr_checked(round_host.c_lr[0]);
        const UnitFr cR = fr_to_unit_fr_checked(round_host.c_lr[1]);
        verilora_unit::g1_combine_ipa_lr_checked(
            win_l.data(), win_r.data(), kIpaPippWindows, kIpaPippWinBits,
            uprime_tbl, cL, cR, proof.L[k], proof.R[k]);

        fs.absorb_g1_pair_aff96(prefix + ".ipa.LR." + std::to_string(k),
                                proof.L[k], proof.R[k]);
        const UnitFr xk = fs.challenge_one(prefix + ".ipa.x." + std::to_string(k));
        if (verilora_unit::fr_is_zero(xk)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                                 "IPA challenge x[" + std::to_string(k) + "] is zero");
        }
        const UnitFr xinv = verilora_unit::fr_inv(xk);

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
    proof.a_final = fr_to_unit_fr_checked(a_final_fr);
    fs.absorb_fr(prefix + ".ipa.a", proof.a_final);
    return proof;
}

}  // namespace verilora_gpu
