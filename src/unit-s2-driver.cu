#include "unit-s2-driver.cuh"

#include "safe-generators.cuh"
#include "unit-ipa-gpu.cuh"
#include "unit-prf.hpp"
#include "unit-relation-prover.cuh"
#include "unit-schedule.hpp"
#include "unit-zk-primitives.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace verilora_gpu {
namespace {

using namespace verilora_unit;
using Clock = std::chrono::steady_clock;

void check_s2_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("unit_s2_driver: ") + context +
                                 ": " + cudaGetErrorString(status));
    }
}

uint s2_grid(std::uint64_t n, uint block = 256U) {
    return static_cast<uint>((n + block - 1ULL) / block);
}

struct S2DevMemGuard {
    void* ptr = nullptr;
    ~S2DevMemGuard() noexcept {
        if (ptr) cudaFree(ptr);
    }
};

std::size_t current_gpu_used_bytes() {
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || total_b < free_b) {
        return 0U;
    }
    return total_b - free_b;
}

void update_peak_gpu(std::size_t& peak_bytes) {
    const std::size_t cur = current_gpu_used_bytes();
    if (cur > peak_bytes) peak_bytes = cur;
}

// ---- Device Fr & Fixed-Point Helpers ----

__device__ inline Fr_t s2_fr_zero() { return Fr_t{0, 0, 0, 0, 0, 0, 0, 0}; }

__device__ inline bool s2_fr_is_zero(const Fr_t& x) {
    return (x.val[0] | x.val[1] | x.val[2] | x.val[3] |
            x.val[4] | x.val[5] | x.val[6] | x.val[7]) == 0U;
}

__device__ inline bool s2_fr_sub_from_r(const Fr_t& x, Fr_t& neg_out) {
    const uint kR[8] = {
        0x00000001U, 0xffffffffU, 0xfffe5bfeU, 0x53bda402U,
        0x09a1d805U, 0x3339d808U, 0x299d7d48U, 0x73eda753U
    };
    std::int64_t borrow = 0;
    for (int i = 0; i < 8; ++i) {
        const std::int64_t diff =
            static_cast<std::int64_t>(kR[i]) -
            static_cast<std::int64_t>(x.val[i]) - borrow;
        if (diff < 0) {
            neg_out.val[i] = static_cast<uint>(diff + (1LL << 32));
            borrow = 1;
        } else {
            neg_out.val[i] = static_cast<uint>(diff);
            borrow = 0;
        }
    }
    return borrow == 0;
}

__device__ inline Fr_t s2_fr_neg(const Fr_t& x) {
    if (s2_fr_is_zero(x)) return s2_fr_zero();
    Fr_t neg{};
    s2_fr_sub_from_r(x, neg);
    return neg;
}

__device__ inline Fr_t s2_fr_add(const Fr_t& a, const Fr_t& b) {
    return blstrs__scalar__Scalar_add(a, b);
}

__device__ inline Fr_t s2_fr_sub(const Fr_t& a, const Fr_t& b) {
    return blstrs__scalar__Scalar_add(a, s2_fr_neg(b));
}

__device__ inline Fr_t s2_fr_mul(const Fr_t& a, const Fr_t& b) {
    return blstrs__scalar__Scalar_mul(blstrs__scalar__Scalar_mont(a), b);
}

__device__ inline __int128 s2_fr_to_i128(const Fr_t& x, bool* ok) {
    const unsigned __int128 kMaxAbs = static_cast<unsigned __int128>(1ULL) << 126;
    if ((x.val[4] | x.val[5] | x.val[6] | x.val[7]) == 0U) {
        const unsigned __int128 u =
            static_cast<unsigned __int128>(x.val[0]) |
            (static_cast<unsigned __int128>(x.val[1]) << 32) |
            (static_cast<unsigned __int128>(x.val[2]) << 64) |
            (static_cast<unsigned __int128>(x.val[3]) << 96);
        if (u >= kMaxAbs) {
            *ok = false;
            return 0;
        }
        *ok = true;
        return static_cast<__int128>(u);
    }
    Fr_t neg{};
    if (s2_fr_sub_from_r(x, neg) &&
        (neg.val[4] | neg.val[5] | neg.val[6] | neg.val[7]) == 0U) {
        const unsigned __int128 u =
            static_cast<unsigned __int128>(neg.val[0]) |
            (static_cast<unsigned __int128>(neg.val[1]) << 32) |
            (static_cast<unsigned __int128>(neg.val[2]) << 64) |
            (static_cast<unsigned __int128>(neg.val[3]) << 96);
        if (u >= kMaxAbs) {
            *ok = false;
            return 0;
        }
        *ok = true;
        return -static_cast<__int128>(u);
    }
    *ok = false;
    return 0;
}

__device__ inline Fr_t s2_i128_to_fr(__int128 v) {
    if (v >= 0) {
        const unsigned __int128 u = static_cast<unsigned __int128>(v);
        return Fr_t{
            static_cast<uint>(u & 0xFFFFFFFFULL),
            static_cast<uint>((u >> 32) & 0xFFFFFFFFULL),
            static_cast<uint>((u >> 64) & 0xFFFFFFFFULL),
            static_cast<uint>((u >> 96) & 0xFFFFFFFFULL),
            0, 0, 0, 0};
    }
    const unsigned __int128 mag = static_cast<unsigned __int128>(-(v + 1)) + 1;
    const Fr_t pos{
        static_cast<uint>(mag & 0xFFFFFFFFULL),
        static_cast<uint>((mag >> 32) & 0xFFFFFFFFULL),
        static_cast<uint>((mag >> 64) & 0xFFFFFFFFULL),
        static_cast<uint>((mag >> 96) & 0xFFFFFFFFULL),
        0, 0, 0, 0};
    return s2_fr_neg(pos);
}

__device__ inline bool s2_centered_divmod(__int128 x,
                                          std::int64_t s,
                                          std::int64_t& q_out,
                                          std::int64_t& r_out) {
    const __int128 hs = static_cast<__int128>(s >> 1);
    const __int128 s128 = static_cast<__int128>(s);
    __int128 tmp = (x + hs) % s128;
    if (tmp < 0) tmp += s128;
    const __int128 rem = tmp - hs;
    const __int128 quot = (x - rem) / s128;
    const __int128 kI64Min = -static_cast<__int128>(1ULL << 63);
    const __int128 kI64Max = static_cast<__int128>((1ULL << 63) - 1ULL);
    if (quot < kI64Min || quot > kI64Max) return false;
    q_out = static_cast<std::int64_t>(quot);
    r_out = static_cast<std::int64_t>(rem);
    return true;
}

// Host exact Fr -> signed i64 helper (for RMSNorm, Softmax, LogDen, and oracle dump).
std::int64_t host_fr_to_i64(const Fr_t& x) {
    if ((x.val[2] | x.val[3] | x.val[4] | x.val[5] | x.val[6] | x.val[7]) == 0U) {
        const std::uint64_t u =
            static_cast<std::uint64_t>(x.val[0]) |
            (static_cast<std::uint64_t>(x.val[1]) << 32);
        if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            throw UnitProofError("ERR_BOUNDS", "host_fr_to_i64 positive overflow");
        }
        return static_cast<std::int64_t>(u);
    }
    UnitFr uf{};
    for (int i = 0; i < 8; ++i) uf.limbs[i] = x.val[i];
    const UnitFr neg = fr_neg(uf);
    if ((neg.limbs[2] | neg.limbs[3] | neg.limbs[4] | neg.limbs[5] |
         neg.limbs[6] | neg.limbs[7]) == 0U) {
        const std::uint64_t mag =
            static_cast<std::uint64_t>(neg.limbs[0]) |
            (static_cast<std::uint64_t>(neg.limbs[1]) << 32);
        const std::uint64_t kMaxNeg = 1ULL << 63;
        if (mag > kMaxNeg) {
            throw UnitProofError("ERR_BOUNDS", "host_fr_to_i64 negative overflow");
        }
        if (mag == kMaxNeg) return std::numeric_limits<std::int64_t>::min();
        return -static_cast<std::int64_t>(mag);
    }
    throw UnitProofError("ERR_BOUNDS", "host_fr_to_i64 value outside signed 64-bit range");
}

std::int64_t host_centered_div(std::int64_t x, std::int64_t s) {
    const __int128 hs = static_cast<__int128>(s >> 1);
    const __int128 s128 = static_cast<__int128>(s);
    __int128 tmp = (static_cast<__int128>(x) + hs) % s128;
    if (tmp < 0) tmp += s128;
    const __int128 rem = tmp - hs;
    return static_cast<std::int64_t>((static_cast<__int128>(x) - rem) / s128);
}

// Compare 256-bit product (a_u128 * b_u64) against target_u128 (overflow-proof).
int cmp_mul_u128_u64_vs_u128(unsigned __int128 a,
                             std::uint64_t b,
                             unsigned __int128 target) {
    const std::uint64_t a_lo = static_cast<std::uint64_t>(a);
    const std::uint64_t a_hi = static_cast<std::uint64_t>(a >> 64);
    const unsigned __int128 p0 = static_cast<unsigned __int128>(a_lo) * b;
    const unsigned __int128 p1 = static_cast<unsigned __int128>(a_hi) * b;
    const unsigned __int128 hi_carry = (p0 >> 64) + static_cast<std::uint64_t>(p1);
    const std::uint64_t overflow_top =
        static_cast<std::uint64_t>(p1 >> 64) + static_cast<std::uint64_t>(hi_carry >> 64);
    if (overflow_top > 0ULL) return 1;
    const unsigned __int128 prod =
        (static_cast<unsigned __int128>(static_cast<std::uint64_t>(hi_carry)) << 64) |
        static_cast<std::uint64_t>(p0);
    if (prod < target) return -1;
    if (prod > target) return 1;
    return 0;
}

// ---- GPU Witness Computation Kernels ----

__global__ void s2_embed_gather_kernel(const Fr_t* w_embed,
                                       const uint* token_ids,
                                       Fr_t* out,
                                       uint T,
                                       uint D) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(T) * D;
    if (gid >= total) return;
    const uint t = static_cast<uint>(gid / D);
    const uint c = static_cast<uint>(gid % D);
    const std::size_t row = static_cast<std::size_t>(token_ids[t]);
    out[gid] = w_embed[row * D + c];
}

__global__ void s2_embed_gather_sharded2_masked_kernel(const Fr_t* w_shard,
                                                       const uint* token_ids,
                                                       Fr_t* out,
                                                       uint T,
                                                       uint D,
                                                       uint row_start,
                                                       uint slice_rows) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(T) * D;
    if (gid >= total) return;
    const uint t = static_cast<uint>(gid / D);
    const uint c = static_cast<uint>(gid % D);
    const uint tok = token_ids[t];
    if (tok >= row_start && tok < row_start + slice_rows) {
        out[gid] = w_shard[static_cast<std::size_t>(tok - row_start) * D + c];
    } else {
        out[gid] = s2_fr_zero();
    }
}

__global__ void s2_embed_gather_sharded2_kernel(const Fr_t* w_s0,
                                                const Fr_t* w_s1,
                                                const uint* token_ids,
                                                Fr_t* out,
                                                uint T,
                                                uint D,
                                                uint V0) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(T) * D;
    if (gid >= total) return;
    const uint t = static_cast<uint>(gid / D);
    const uint c = static_cast<uint>(gid % D);
    const uint tok = token_ids[t];
    if (tok < V0) {
        out[gid] = w_s0[static_cast<std::size_t>(tok) * D + c];
    } else {
        out[gid] = w_s1[static_cast<std::size_t>(tok - V0) * D + c];
    }
}

__global__ void s2_build_onehot_kernel(const uint* ids,
                                       Fr_t* out,
                                       uint T,
                                       uint V,
                                       uint Vp) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(T) * Vp;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / Vp);
    const uint c = static_cast<uint>(gid % Vp);
    out[gid] = (c < V && c == ids[r]) ? Fr_t{1, 0, 0, 0, 0, 0, 0, 0} : s2_fr_zero();
}

__global__ void s2_merge_vocab_shards_cols_kernel(const Fr_t* s0,
                                                  const Fr_t* s1,
                                                  Fr_t* dst,
                                                  uint T,
                                                  uint V0,
                                                  uint V1,
                                                  uint V0p,
                                                  uint V1p,
                                                  uint Vp) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(T) * Vp;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / Vp);
    const uint c = static_cast<uint>(gid % Vp);
    if (c < V0) {
        dst[gid] = s0[static_cast<std::size_t>(r) * V0p + c];
    } else if (c < V0 + V1) {
        dst[gid] = s1[static_cast<std::size_t>(r) * V1p + (c - V0)];
    } else {
        dst[gid] = s2_fr_zero();
    }
}

__global__ void s2_extract_vocab_shard_cols_kernel(const Fr_t* src,
                                                   Fr_t* dst,
                                                   uint T,
                                                   uint Vp,
                                                   uint col_start,
                                                   uint slice_cols,
                                                   uint slice_phys_cols) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(T) * slice_phys_cols;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / slice_phys_cols);
    const uint c = static_cast<uint>(gid % slice_phys_cols);
    if (c < slice_cols) {
        dst[gid] = src[static_cast<std::size_t>(r) * Vp + (col_start + c)];
    } else {
        dst[gid] = s2_fr_zero();
    }
}

__global__ void s2_transpose_padded_kernel(const Fr_t* src,
                                           Fr_t* dst,
                                           uint src_log_r,
                                           uint src_log_c,
                                           uint src_phys_c,
                                           uint dst_phys_r,
                                           uint dst_phys_c) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(dst_phys_r) * dst_phys_c;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / dst_phys_c);
    const uint c = static_cast<uint>(gid % dst_phys_c);
    if (r < src_log_c && c < src_log_r) {
        dst[gid] = src[static_cast<std::size_t>(c) * src_phys_c + r];
    } else {
        dst[gid] = s2_fr_zero();
    }
}

__global__ void s2_row_sum_kernel(const Fr_t* mat,
                                  Fr_t* out,
                                  uint rows,
                                  uint cols,
                                  uint stride) {
    const uint r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    Fr_t acc = s2_fr_zero();
    const std::size_t base = static_cast<std::size_t>(r) * stride;
    for (uint c = 0; c < cols; ++c) {
        acc = s2_fr_add(acc, mat[base + c]);
    }
    out[r] = acc;
}

__global__ void s2_hadamard_kernel(const Fr_t* a,
                                   const Fr_t* b,
                                   Fr_t* out,
                                   uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out[gid] = s2_fr_mul(a[gid], b[gid]);
}

__global__ void s2_hadamard_row_bc_kernel(const Fr_t* a,
                                          const Fr_t* row_vec,
                                          Fr_t* out,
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
    if (r < M && c < N) {
        out[gid] = s2_fr_mul(a[gid], row_vec[r]);
    } else {
        out[gid] = s2_fr_zero();
    }
}

__global__ void s2_hadamard_col_bc_kernel(const Fr_t* a,
                                          const Fr_t* col_vec,
                                          Fr_t* out,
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
    if (r < M && c < N) {
        out[gid] = s2_fr_mul(a[gid], col_vec[c]);
    } else {
        out[gid] = s2_fr_zero();
    }
}

__global__ void s2_add2_kernel(const Fr_t* a, const Fr_t* b, Fr_t* out, uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out[gid] = s2_fr_add(a[gid], b[gid]);
}

__global__ void s2_add4_kernel(const Fr_t* a,
                               const Fr_t* b,
                               const Fr_t* c,
                               const Fr_t* d,
                               Fr_t* out,
                               uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out[gid] = s2_fr_add(s2_fr_add(a[gid], b[gid]), s2_fr_add(c[gid], d[gid]));
}

__global__ void s2_sub2_kernel(const Fr_t* a, const Fr_t* b, Fr_t* out, uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out[gid] = s2_fr_sub(a[gid], b[gid]);
}

__global__ void s2_scale_kernel(const Fr_t* in, Fr_t* out, Fr_t factor, uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out[gid] = s2_fr_mul(in[gid], factor);
}

__global__ void s2_rope_pair_perm_kernel(const Fr_t* in,
                                         Fr_t* paired,
                                         uint total,
                                         uint hd,
                                         uint half_hd) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    const uint within = gid & (hd - 1U);
    const uint partner = (within < half_hd) ? (gid + half_hd) : (gid - half_hd);
    paired[gid] = in[partner];
}

__global__ void s2_rope_mul_cos_sin_kernel(const Fr_t* in,
                                           const Fr_t* paired,
                                           const Fr_t* rope_cos,
                                           const Fr_t* rope_sin,
                                           Fr_t* left_out,
                                           Fr_t* right_out,
                                           Fr_t* raw_out,
                                           uint T,
                                           uint D,
                                           uint S,
                                           uint half_hd,
                                           bool forward) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(T) * D;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / D);
    const uint c = static_cast<uint>(gid % D);
    const uint pos = r & (S - 1U);
    const uint lane = c & (half_hd - 1U);
    const bool second_half = ((c / half_hd) & 1U) != 0U;
    const Fr_t cv = rope_cos[pos * half_hd + lane];
    const Fr_t sv = rope_sin[pos * half_hd + lane];
    const bool pos_sign = forward ? second_half : !second_half;
    const Fr_t signed_s = pos_sign ? sv : s2_fr_neg(sv);
    const Fr_t l = s2_fr_mul(in[gid], cv);
    const Fr_t ri = s2_fr_mul(paired[gid], signed_s);
    if (left_out) left_out[gid] = l;
    if (right_out) right_out[gid] = ri;
    raw_out[gid] = s2_fr_add(l, ri);
}

__global__ void s2_extract_head_slice_kernel(const Fr_t* parent,
                                             Fr_t* dst,
                                             uint b,
                                             uint h,
                                             uint S,
                                             uint HD,
                                             uint D,
                                             bool transpose) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint total = S * HD;
    if (gid >= total) return;
    const uint out_cols = transpose ? S : HD;
    const uint r = gid / out_cols;
    const uint c = gid % out_cols;
    const uint s = transpose ? c : r;
    const uint hd = transpose ? r : c;
    const std::size_t tok = static_cast<std::size_t>(b) * S + s;
    const std::size_t col = static_cast<std::size_t>(h) * HD + hd;
    dst[gid] = parent[tok * D + col];
}

__global__ void s2_write_head_slice_kernel(const Fr_t* slice,
                                           Fr_t* parent,
                                           uint b,
                                           uint h,
                                           uint S,
                                           uint HD,
                                           uint D) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint total = S * HD;
    if (gid >= total) return;
    const uint s = gid / HD;
    const uint hd = gid % HD;
    const std::size_t tok = static_cast<std::size_t>(b) * S + s;
    const std::size_t col = static_cast<std::size_t>(h) * HD + hd;
    parent[tok * D + col] = slice[gid];
}

__global__ void s2_extract_bhs_slice_kernel(const Fr_t* parent,
                                            Fr_t* dst,
                                            uint b,
                                            uint h,
                                            uint S,
                                            uint H,
                                            bool transpose) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint total = S * S;
    if (gid >= total) return;
    const uint r = gid / S;
    const uint c = gid % S;
    const uint sr = transpose ? c : r;
    const uint sc = transpose ? r : c;
    const std::size_t base_row = (static_cast<std::size_t>(b) * H + h) * S;
    dst[gid] = parent[(base_row + sr) * S + sc];
}

__global__ void s2_write_bhs_slice_kernel(const Fr_t* slice,
                                          Fr_t* parent,
                                          uint b,
                                          uint h,
                                          uint S,
                                          uint H) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint total = S * S;
    if (gid >= total) return;
    const uint r = gid / S;
    const uint c = gid % S;
    const std::size_t base_row = (static_cast<std::size_t>(b) * H + h) * S;
    parent[(base_row + r) * S + c] = slice[gid];
}

__global__ void s2_silu_decomp_kernel(const Fr_t* gate_phys,
                                      Fr_t* sq_phys,
                                      Fr_t* sr_phys,
                                      Fr_t* r_off_phys,
                                      uint M,
                                      uint N,
                                      uint Mp,
                                      uint Np,
                                      int* err_flag) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(Mp) * Np;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / Np);
    const uint c = static_cast<uint>(gid % Np);
    if (r >= M || c >= N) {
        sq_phys[gid] = s2_fr_zero();
        sr_phys[gid] = s2_fr_zero();
        r_off_phys[gid] = s2_fr_zero();
        return;
    }
    bool ok = false;
    const __int128 g = s2_fr_to_i128(gate_phys[gid], &ok);
    if (!ok || g < -8388608 || g >= 8388608) {
        atomicExch(err_flag, 1);
        return;
    }
    const std::int64_t u = static_cast<std::int64_t>(g) + 8388608LL;
    const std::int64_t sq = u >> 9;
    const std::int64_t sr = u & 511LL;
    const std::int64_t r_off = sr - 256LL;
    sq_phys[gid] = Fr_t{static_cast<uint>(sq), 0, 0, 0, 0, 0, 0, 0};
    sr_phys[gid] = Fr_t{static_cast<uint>(sr), 0, 0, 0, 0, 0, 0, 0};
    r_off_phys[gid] = s2_i128_to_fr(r_off);
}

__global__ void s2_rescale_centered_only_kernel(const Fr_t* in_phys,
                                                Fr_t* quot_phys,
                                                uint M,
                                                uint N,
                                                uint Mp,
                                                uint Np,
                                                std::int64_t scale_s,
                                                int* err_flag) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(Mp) * Np;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / Np);
    const uint c = static_cast<uint>(gid % Np);
    if (r >= M || c >= N) {
        quot_phys[gid] = s2_fr_zero();
        return;
    }
    bool ok = false;
    const __int128 x = s2_fr_to_i128(in_phys[gid], &ok);
    if (!ok) {
        atomicExch(err_flag, 1);
        return;
    }
    std::int64_t q = 0, rem = 0;
    if (!s2_centered_divmod(x, scale_s, q, rem)) {
        atomicExch(err_flag, 3);
        return;
    }
    quot_phys[gid] = s2_i128_to_fr(q);
}

__global__ void s2_rescale_1limb_decomp_kernel(const Fr_t* in_phys,
                                               Fr_t* quot_phys,
                                               Fr_t* rem_phys,
                                               Fr_t* qlimbs_phys,
                                               uint* rem_counts,
                                               uint* ql_counts,
                                               uint M,
                                               uint N,
                                               uint Mp,
                                               uint Np,
                                               std::int64_t scale_s,
                                               int* err_flag) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t plane = static_cast<std::size_t>(Mp) * Np;
    if (gid >= plane) return;
    const uint r = static_cast<uint>(gid / Np);
    const uint c = static_cast<uint>(gid % Np);
    if (r >= M || c >= N) {
        if (quot_phys) quot_phys[gid] = s2_fr_zero();
        rem_phys[gid] = s2_fr_zero();
        for (uint l = 0; l < 4U; ++l) {
            qlimbs_phys[static_cast<std::size_t>(l) * plane + gid] = s2_fr_zero();
        }
        atomicAdd(&ql_counts[0], 4U);
        return;
    }
    bool ok = false;
    const __int128 x = s2_fr_to_i128(in_phys[gid], &ok);
    if (!ok) {
        atomicExch(err_flag, 1);
        return;
    }
    std::int64_t q = 0, rem = 0;
    if (!s2_centered_divmod(x, scale_s, q, rem)) {
        atomicExch(err_flag, 3);
        return;
    }
    const std::int64_t rem_idx = rem + (scale_s >> 1);
    if (rem_idx < 0 || rem_idx >= scale_s) {
        atomicExch(err_flag, 2);
        return;
    }
    if (quot_phys) quot_phys[gid] = s2_i128_to_fr(q);
    rem_phys[gid] = s2_i128_to_fr(rem);
    atomicAdd(&rem_counts[rem_idx], 1U);

    const std::uint64_t shifted = static_cast<std::uint64_t>(q) ^ (1ULL << 63);
    for (uint l = 0; l < 4U; ++l) {
        const uint limb = static_cast<uint>((shifted >> (16U * l)) & 0xFFFFULL);
        qlimbs_phys[static_cast<std::size_t>(l) * plane + gid] =
            Fr_t{limb, 0, 0, 0, 0, 0, 0, 0};
        atomicAdd(&ql_counts[limb], 1U);
    }
}

__global__ void s2_rescale_2limb_decomp_kernel(const Fr_t* in_phys,
                                               Fr_t* quot_phys,
                                               Fr_t* rem_phys,
                                               Fr_t* rlo_phys,
                                               Fr_t* rhi_phys,
                                               Fr_t* qlimbs_phys,
                                               uint* rlo_counts,
                                               uint* rhi_counts,
                                               uint* ql_counts,
                                               uint M,
                                               uint N,
                                               uint Mp,
                                               uint Np,
                                               int* err_flag) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t plane = static_cast<std::size_t>(Mp) * Np;
    if (gid >= plane) return;
    const uint r = static_cast<uint>(gid / Np);
    const uint c = static_cast<uint>(gid % Np);
    if (r >= M || c >= N) {
        if (quot_phys) quot_phys[gid] = s2_fr_zero();
        rem_phys[gid] = s2_fr_zero();
        rlo_phys[gid] = s2_fr_zero();
        rhi_phys[gid] = s2_fr_zero();
        for (uint l = 0; l < 4U; ++l) {
            qlimbs_phys[static_cast<std::size_t>(l) * plane + gid] = s2_fr_zero();
        }
        atomicAdd(&ql_counts[0], 4U);
        return;
    }
    bool ok = false;
    const __int128 x = s2_fr_to_i128(in_phys[gid], &ok);
    if (!ok) {
        atomicExch(err_flag, 1);
        return;
    }
    std::int64_t q = 0, rem = 0;
    if (!s2_centered_divmod(x, 1048576LL, q, rem)) {
        atomicExch(err_flag, 3);
        return;
    }
    const std::int64_t u_rem = rem + 524288LL;
    if (u_rem < 0 || u_rem >= 1048576LL) {
        atomicExch(err_flag, 2);
        return;
    }
    const uint r_lo = static_cast<uint>(u_rem & 0xFFFFLL);
    const uint r_hi = static_cast<uint>(u_rem >> 16);
    if (quot_phys) quot_phys[gid] = s2_i128_to_fr(q);
    rem_phys[gid] = s2_i128_to_fr(rem);
    rlo_phys[gid] = Fr_t{r_lo, 0, 0, 0, 0, 0, 0, 0};
    rhi_phys[gid] = Fr_t{r_hi, 0, 0, 0, 0, 0, 0, 0};
    atomicAdd(&rlo_counts[r_lo], 1U);
    atomicAdd(&rhi_counts[r_hi], 1U);

    const std::uint64_t shifted = static_cast<std::uint64_t>(q) ^ (1ULL << 63);
    for (uint l = 0; l < 4U; ++l) {
        const uint limb = static_cast<uint>((shifted >> (16U * l)) & 0xFFFFULL);
        qlimbs_phys[static_cast<std::size_t>(l) * plane + gid] =
            Fr_t{limb, 0, 0, 0, 0, 0, 0, 0};
        atomicAdd(&ql_counts[limb], 1U);
    }
}

__global__ void s2_radix16_decomp_kernel(const Fr_t* val_phys,
                                         Fr_t* limbs_phys,
                                         uint* counts,
                                         uint M,
                                         uint N,
                                         uint Mp,
                                         uint Np,
                                         uint L,
                                         int* err_flag) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t plane = static_cast<std::size_t>(Mp) * Np;
    if (gid >= plane) return;
    const uint r = static_cast<uint>(gid / Np);
    const uint c = static_cast<uint>(gid % Np);
    if (r >= M || c >= N) {
        for (uint l = 0; l < L; ++l) {
            limbs_phys[static_cast<std::size_t>(l) * plane + gid] = s2_fr_zero();
        }
        atomicAdd(&counts[0], L);
        return;
    }
    const Fr_t v = val_phys[gid];
    if ((v.val[4] | v.val[5] | v.val[6] | v.val[7]) != 0U) {
        atomicExch(err_flag, 1);
        return;
    }
    for (uint l = 0; l < 8U; ++l) {
        const uint limb = (v.val[l >> 1] >> ((l & 1U) * 16U)) & 0xFFFFU;
        if (l < L) {
            limbs_phys[static_cast<std::size_t>(l) * plane + gid] =
                Fr_t{limb, 0, 0, 0, 0, 0, 0, 0};
            atomicAdd(&counts[limb], 1U);
        } else if (limb != 0U) {
            atomicExch(err_flag, 2);
            return;
        }
    }
}

__global__ void s2_lookup_range_count_kernel(const Fr_t* q_phys,
                                             uint* counts,
                                             uint M,
                                             uint N,
                                             uint Mp,
                                             uint Np,
                                             std::int32_t low,
                                             uint table_N,
                                             int* err_flag) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t plane = static_cast<std::size_t>(Mp) * Np;
    if (gid >= plane) return;
    const uint r = static_cast<uint>(gid / Np);
    const uint c = static_cast<uint>(gid % Np);
    if (r >= M || c >= N) return;
    bool ok = false;
    const __int128 x = s2_fr_to_i128(q_phys[gid], &ok);
    if (!ok) {
        atomicExch(err_flag, 1);
        return;
    }
    const __int128 idx = x - static_cast<__int128>(low);
    if (idx < 0 || idx >= static_cast<__int128>(table_N)) {
        atomicExch(err_flag, 2);
        return;
    }
    atomicAdd(&counts[static_cast<uint>(idx)], 1U);
}

__global__ void s2_lookup_mapping_kernel(const Fr_t* in_phys,
                                         const Fr_t* table_vals,
                                         Fr_t* out_phys,
                                         uint* counts,
                                         uint M,
                                         uint N,
                                         uint Mp,
                                         uint Np,
                                         std::int32_t low,
                                         uint table_N,
                                         int* err_flag) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t plane = static_cast<std::size_t>(Mp) * Np;
    if (gid >= plane) return;
    const uint r = static_cast<uint>(gid / Np);
    const uint c = static_cast<uint>(gid % Np);
    if (r >= M || c >= N) {
        if (out_phys) out_phys[gid] = s2_fr_zero();
        return;
    }
    bool ok = false;
    const __int128 x = s2_fr_to_i128(in_phys[gid], &ok);
    if (!ok) {
        atomicExch(err_flag, 1);
        return;
    }
    const __int128 idx = x - static_cast<__int128>(low);
    if (idx < 0 || idx >= static_cast<__int128>(table_N)) {
        atomicExch(err_flag, 2);
        return;
    }
    const uint uidx = static_cast<uint>(idx);
    if (out_phys) out_phys[gid] = table_vals[uidx];
    if (counts) atomicAdd(&counts[uidx], 1U);
}

__global__ void s2_add_u32_at_kernel(uint* arr, uint idx, uint delta) {
    if (blockIdx.x == 0 && threadIdx.x == 0) arr[idx] += delta;
}

__global__ void s2_counts_to_fr_kernel(const uint* counts, Fr_t* out, uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) out[gid] = Fr_t{counts[gid], 0, 0, 0, 0, 0, 0, 0};
}

__global__ void s2_vocab_exp_decomp_kernel(const Fr_t* neg_sh_phys,
                                           Fr_t* d0_phys,
                                           Fr_t* d1_phys,
                                           uint M,
                                           uint N,
                                           uint Mp,
                                           uint Np,
                                           uint max_d1,
                                           int* err_flag) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t plane = static_cast<std::size_t>(Mp) * Np;
    if (gid >= plane) return;
    const uint r = static_cast<uint>(gid / Np);
    const uint c = static_cast<uint>(gid % Np);
    if (r >= M || c >= N) {
        d0_phys[gid] = s2_fr_zero();
        d1_phys[gid] = s2_fr_zero();
        return;
    }
    bool ok = false;
    const __int128 x = s2_fr_to_i128(neg_sh_phys[gid], &ok);
    if (!ok || x < 0 || x >= static_cast<__int128>(4096ULL * max_d1)) {
        atomicExch(err_flag, 1);
        return;
    }
    const std::uint64_t u = static_cast<std::uint64_t>(x);
    d0_phys[gid] = Fr_t{static_cast<uint>(u & 4095ULL), 0, 0, 0, 0, 0, 0, 0};
    d1_phys[gid] = Fr_t{static_cast<uint>(u >> 12), 0, 0, 0, 0, 0, 0, 0};
}

__global__ void s2_causal_mask_mul_kernel(const Fr_t* in, Fr_t* out, uint S) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= S * S) return;
    const uint r = gid / S;
    const uint c = gid % S;
    out[gid] = (r >= c) ? in[gid] : s2_fr_zero();
}

__global__ void s2_softmax_div_kernel(const Fr_t* exp_phys,
                                      const Fr_t* den_vec,
                                      const Fr_t* half_vec,
                                      Fr_t* p_phys,
                                      Fr_t* qprod_phys,
                                      Fr_t* rem_phys,
                                      Fr_t* remsl_phys,
                                      uint M,
                                      uint N,
                                      uint Mp,
                                      uint Np,
                                      std::uint64_t scale_p,
                                      int* err_flag) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t plane = static_cast<std::size_t>(Mp) * Np;
    if (gid >= plane) return;
    const uint r = static_cast<uint>(gid / Np);
    const uint c = static_cast<uint>(gid % Np);
    if (r >= M || c >= N) {
        p_phys[gid] = s2_fr_zero();
        if (qprod_phys) qprod_phys[gid] = s2_fr_zero();
        if (rem_phys) rem_phys[gid] = s2_fr_zero();
        if (remsl_phys) remsl_phys[gid] = s2_fr_zero();
        return;
    }
    bool ok_e = false, ok_d = false, ok_h = false;
    const __int128 e = s2_fr_to_i128(exp_phys[gid], &ok_e);
    const __int128 d = s2_fr_to_i128(den_vec[r], &ok_d);
    const __int128 h = s2_fr_to_i128(half_vec[r], &ok_h);
    if (!ok_e || !ok_d || !ok_h || e < 0 || d <= 0 || h < 0) {
        atomicExch(err_flag, 1);
        return;
    }
    const unsigned __int128 num =
        static_cast<unsigned __int128>(e) * static_cast<unsigned __int128>(scale_p) +
        static_cast<unsigned __int128>(h);
    const unsigned __int128 den_u = static_cast<unsigned __int128>(d);
    const unsigned __int128 q = num / den_u;
    const unsigned __int128 rem = num % den_u;
    const unsigned __int128 qprod = q * den_u;
    const unsigned __int128 remsl = (den_u - 1U) - rem;
    p_phys[gid] = s2_i128_to_fr(static_cast<__int128>(q));
    if (qprod_phys) qprod_phys[gid] = s2_i128_to_fr(static_cast<__int128>(qprod));
    if (rem_phys) rem_phys[gid] = s2_i128_to_fr(static_cast<__int128>(rem));
    if (remsl_phys) remsl_phys[gid] = s2_i128_to_fr(static_cast<__int128>(remsl));
}

__global__ void s2_vocab_tgt_and_dlogits_kernel(const Fr_t* shifted_phys,
                                                const Fr_t* p_ce_phys,
                                                const uint* targets,
                                                Fr_t* tgt_prod_phys,
                                                Fr_t* d_logits_phys,
                                                uint T,
                                                uint V,
                                                uint Vp,
                                                std::uint64_t scale_p) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t plane = static_cast<std::size_t>(T) * Vp;
    if (gid >= plane) return;
    const uint r = static_cast<uint>(gid / Vp);
    const uint c = static_cast<uint>(gid % Vp);
    if (c >= V) {
        if (tgt_prod_phys) tgt_prod_phys[gid] = s2_fr_zero();
        if (d_logits_phys) d_logits_phys[gid] = s2_fr_zero();
        return;
    }
    const bool is_tgt = (c == targets[r]);
    if (tgt_prod_phys) {
        tgt_prod_phys[gid] = is_tgt ? shifted_phys[gid] : s2_fr_zero();
    }
    if (d_logits_phys) {
        Fr_t v = p_ce_phys[gid];
        if (is_tgt) {
            v = s2_fr_sub(v, s2_i128_to_fr(static_cast<__int128>(scale_p)));
        }
        d_logits_phys[gid] = v;
    }
}

// ---- GPU High-Level Math Helpers ----

std::vector<Fr_t> download_fr(const FrTensor& t) {
    std::vector<Fr_t> h(t.size);
    if (t.size > 0U) {
        check_s2_cuda(cudaMemcpy(h.data(), t.gpu_data, sizeof(Fr_t) * t.size,
                                 cudaMemcpyDeviceToHost),
                      "download_fr");
    }
    return h;
}

std::unique_ptr<FrTensor> upload_fr(const std::vector<Fr_t>& h) {
    return std::unique_ptr<FrTensor>(new FrTensor(static_cast<uint>(h.size()), h.data()));
}

std::unique_ptr<FrTensor> upload_i32_padded(const std::vector<std::int32_t>& logical_vals,
                                            uint M,
                                            uint N,
                                            uint Mp,
                                            uint Np) {
    if (logical_vals.size() != static_cast<std::size_t>(M) * N) {
        throw UnitProofError("ERR_BOUNDS", "upload_i32_padded logical size mismatch");
    }
    FrTensor logical(static_cast<uint>(logical_vals.size()), logical_vals.data());
    if (M == Mp && N == Np) {
        return unit_clone_fr_tensor_checked(logical);
    }
    return std::unique_ptr<FrTensor>(
        new FrTensor(unit_pad_2d_zero_gpu(logical, M, N, Mp, Np)));
}

std::unique_ptr<FrTensor> gpu_transpose_padded(const FrTensor& src,
                                               uint src_log_r,
                                               uint src_log_c,
                                               uint src_phys_c) {
    const uint dst_log_r = src_log_c;
    const uint dst_log_c = src_log_r;
    const uint dst_phys_r = (dst_log_r == 1U) ? 1U : unit_next_pow2_u32(dst_log_r);
    const uint dst_phys_c = std::max<uint>(2U, unit_next_pow2_u32(dst_log_c));
    const std::uint64_t total = static_cast<std::uint64_t>(dst_phys_r) * dst_phys_c;
    std::unique_ptr<FrTensor> dst(new FrTensor(static_cast<uint>(total)));
    s2_transpose_padded_kernel<<<s2_grid(total), 256>>>(
        src.gpu_data, dst->gpu_data, src_log_r, src_log_c, src_phys_c,
        dst_phys_r, dst_phys_c);
    check_s2_cuda(cudaGetLastError(), "transpose_padded launch");
    check_s2_cuda(cudaDeviceSynchronize(), "transpose_padded sync");
    return dst;
}

std::unique_ptr<FrTensor> gpu_matmul_phys(const FrTensor& a_phys,
                                          const FrTensor& b_phys,
                                          uint M,
                                          uint K,
                                          uint N) {
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Kp = std::max<uint>(2U, unit_next_pow2_u32(K));
    const uint Np = (N == 1U) ? 1U : std::max<uint>(2U, unit_next_pow2_u32(N));
    if (N == 1U) {
        std::unique_ptr<FrTensor> out(new FrTensor(Mp));
        s2_row_sum_kernel<<<s2_grid(Mp), 256>>>(a_phys.gpu_data, out->gpu_data, M, K, Kp);
        check_s2_cuda(cudaGetLastError(), "row_sum launch");
        check_s2_cuda(cudaDeviceSynchronize(), "row_sum sync");
        return out;
    }
    FrTensor c = FrTensor::matmul(a_phys, b_phys, Mp, Kp, Np);
    check_s2_cuda(cudaGetLastError(), "gpu_matmul_phys launch");
    check_s2_cuda(cudaDeviceSynchronize(), "gpu_matmul_phys sync");
    return unit_clone_fr_tensor_checked(c);
}

std::unique_ptr<FrTensor> gpu_rescale_centered_only(const FrTensor& in_phys,
                                                    uint M,
                                                    uint N,
                                                    std::int64_t scale_s) {
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t plane = static_cast<std::uint64_t>(Mp) * Np;
    std::unique_ptr<FrTensor> quot(new FrTensor(static_cast<uint>(plane)));
    S2DevMemGuard g_err;
    check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "rs_only err malloc");
    int* d_err = static_cast<int*>(g_err.ptr);
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "rs_only err memset");
    s2_rescale_centered_only_kernel<<<s2_grid(plane), 256>>>(
        in_phys.gpu_data, quot->gpu_data, M, N, Mp, Np, scale_s, d_err);
    check_s2_cuda(cudaGetLastError(), "rs_only launch");
    check_s2_cuda(cudaDeviceSynchronize(), "rs_only sync");
    int err = 0;
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "rs_only err");
    if (err != 0) {
        throw UnitProofError("ERR_BOUNDS", "centered_div overflow in witness pass");
    }
    return quot;
}

std::unique_ptr<FrTensor> gpu_hadamard(const FrTensor& a, const FrTensor& b) {
    if (a.size != b.size) throw UnitProofError("ERR_BOUNDS", "gpu_hadamard size mismatch");
    std::unique_ptr<FrTensor> out(new FrTensor(a.size));
    s2_hadamard_kernel<<<s2_grid(a.size), 256>>>(a.gpu_data, b.gpu_data, out->gpu_data, a.size);
    check_s2_cuda(cudaGetLastError(), "hadamard launch");
    check_s2_cuda(cudaDeviceSynchronize(), "hadamard sync");
    return out;
}

std::unique_ptr<FrTensor> gpu_hadamard_row_bc(const FrTensor& a,
                                              const FrTensor& row_vec,
                                              uint M,
                                              uint N) {
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t total = static_cast<std::uint64_t>(Mp) * Np;
    std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
    s2_hadamard_row_bc_kernel<<<s2_grid(total), 256>>>(
        a.gpu_data, row_vec.gpu_data, out->gpu_data, M, N, Mp, Np);
    check_s2_cuda(cudaGetLastError(), "hadamard_row_bc launch");
    check_s2_cuda(cudaDeviceSynchronize(), "hadamard_row_bc sync");
    return out;
}

std::unique_ptr<FrTensor> gpu_hadamard_col_bc(const FrTensor& a,
                                              const FrTensor& col_vec,
                                              uint M,
                                              uint N) {
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t total = static_cast<std::uint64_t>(Mp) * Np;
    std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
    s2_hadamard_col_bc_kernel<<<s2_grid(total), 256>>>(
        a.gpu_data, col_vec.gpu_data, out->gpu_data, M, N, Mp, Np);
    check_s2_cuda(cudaGetLastError(), "hadamard_col_bc launch");
    check_s2_cuda(cudaDeviceSynchronize(), "hadamard_col_bc sync");
    return out;
}

std::unique_ptr<FrTensor> gpu_add2(const FrTensor& a, const FrTensor& b) {
    std::unique_ptr<FrTensor> out(new FrTensor(a.size));
    s2_add2_kernel<<<s2_grid(a.size), 256>>>(a.gpu_data, b.gpu_data, out->gpu_data, a.size);
    check_s2_cuda(cudaGetLastError(), "add2 launch");
    check_s2_cuda(cudaDeviceSynchronize(), "add2 sync");
    return out;
}

std::unique_ptr<FrTensor> gpu_add4(const FrTensor& a,
                                   const FrTensor& b,
                                   const FrTensor& c,
                                   const FrTensor& d) {
    std::unique_ptr<FrTensor> out(new FrTensor(a.size));
    s2_add4_kernel<<<s2_grid(a.size), 256>>>(
        a.gpu_data, b.gpu_data, c.gpu_data, d.gpu_data, out->gpu_data, a.size);
    check_s2_cuda(cudaGetLastError(), "add4 launch");
    check_s2_cuda(cudaDeviceSynchronize(), "add4 sync");
    return out;
}

std::unique_ptr<FrTensor> gpu_sub2(const FrTensor& a, const FrTensor& b) {
    std::unique_ptr<FrTensor> out(new FrTensor(a.size));
    s2_sub2_kernel<<<s2_grid(a.size), 256>>>(a.gpu_data, b.gpu_data, out->gpu_data, a.size);
    check_s2_cuda(cudaGetLastError(), "sub2 launch");
    check_s2_cuda(cudaDeviceSynchronize(), "sub2 sync");
    return out;
}

std::unique_ptr<FrTensor> gpu_scale(const FrTensor& in, std::int64_t factor) {
    std::unique_ptr<FrTensor> out(new FrTensor(in.size));
    const Fr_t f_fr = unit_fr_to_fr(unit_fr_from_i64(factor));
    s2_scale_kernel<<<s2_grid(in.size), 256>>>(in.gpu_data, out->gpu_data, f_fr, in.size);
    check_s2_cuda(cudaGetLastError(), "scale launch");
    check_s2_cuda(cudaDeviceSynchronize(), "scale sync");
    return out;
}

// ---- Exact Weight Loader & Synthetic Generator ----

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::vector<std::int32_t> read_i32_bin_checked(const std::string& path,
                                               std::size_t expected_elems) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw UnitProofError("ERR_IO", "failed to open Q16 weight file: " + path);
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0 || static_cast<std::size_t>(sz) != expected_elems * sizeof(std::int32_t)) {
        throw UnitProofError("ERR_BOUNDS",
                             "Q16 weight file size mismatch: " + path +
                                 " expected_bytes=" +
                                 std::to_string(expected_elems * sizeof(std::int32_t)) +
                                 " got=" + std::to_string(sz));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<std::int32_t> data(expected_elems);
    if (!ifs.read(reinterpret_cast<char*>(data.data()),
                  static_cast<std::streamsize>(sz))) {
        throw UnitProofError("ERR_IO", "failed reading Q16 weight file: " + path);
    }
    return data;
}

std::vector<std::int64_t> read_i64_bin_checked(const std::string& path,
                                               std::size_t expected_elems) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw UnitProofError("ERR_IO", "failed to open i64 tensor file: " + path);
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0 || static_cast<std::size_t>(sz) != expected_elems * sizeof(std::int64_t)) {
        throw UnitProofError("ERR_BOUNDS",
                             "i64 tensor file size mismatch: " + path +
                                 " expected_bytes=" +
                                 std::to_string(expected_elems * sizeof(std::int64_t)) +
                                 " got=" + std::to_string(sz));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<std::int64_t> data(expected_elems);
    if (!ifs.read(reinterpret_cast<char*>(data.data()),
                  static_cast<std::streamsize>(sz))) {
        throw UnitProofError("ERR_IO", "failed reading i64 tensor file: " + path);
    }
    return data;
}

bool file_exists_regular(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::unique_ptr<FrTensor> load_lora_state_override(const std::string& dir,
                                                   const std::string& base_name,
                                                   uint rows,
                                                   uint cols) {
    const std::string prefix = (dir.back() == '/') ? dir : (dir + "/");
    const std::size_t elems = static_cast<std::size_t>(rows) * cols;
    const std::string i64_path = prefix + base_name + ".i64";
    if (file_exists_regular(i64_path)) {
        const std::vector<std::int64_t> raw = read_i64_bin_checked(i64_path, elems);
        std::vector<Fr_t> host_fr(elems);
        for (std::size_t i = 0; i < elems; ++i) {
            host_fr[i] = unit_fr_to_fr(unit_fr_from_i64(raw[i]));
        }
        return std::unique_ptr<FrTensor>(new FrTensor(static_cast<uint>(elems), host_fr.data()));
    }
    const std::string i32_path = prefix + base_name + "-int.bin";
    const std::vector<std::int32_t> raw = read_i32_bin_checked(i32_path, elems);
    return upload_i32_padded(raw, rows, cols, rows, cols);
}

bool is_base_weight_tid(const UnitS2Config& cfg,
                        std::uint32_t tid,
                        std::size_t* archive_idx_out = nullptr) {
    const std::uint32_t g_base = cfg.vocab_sharded2() ? 5U : 3U;
    if (tid < g_base) {
        if (archive_idx_out) *archive_idx_out = static_cast<std::size_t>(tid);
        return true;
    }
    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::uint32_t base = cfg.layer_base_tid(l);
        if (tid >= base && tid < base + 9U) {
            if (archive_idx_out) {
                *archive_idx_out = g_base + static_cast<std::size_t>(l) * 9U + (tid - base);
            }
            return true;
        }
    }
    return false;
}

// Each thread hashes one complete chunk of the canonical little-endian Fr
// array. This is the same SHA-256, including the final length block, as the
// CPU reader. Chunk digests are kept in input order and HMAC stays on CPU.
__device__ __forceinline__ uint s2_rotr(uint x, uint shift) {
    return __funnelshift_r(x, x, shift);
}

__global__ void s2_witness_chunks_kernel(const Fr_t* input, uint count,
                                          const verilora_sha256::Constants constants,
                                          uint* digests) {
    constexpr uint elems = verilora_unit::detail::kWitnessChunkElems;
    constexpr uint blocks = elems / 2;
    static_assert(elems % 2 == 0 && sizeof(Fr_t) == 32, "expected full SHA-256 blocks");
    const uint id = blockIdx.x*blockDim.x + threadIdx.x;
    if (id >= count) return;
    const Fr_t* chunk = input + std::size_t(id)*elems;
    uint state[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) state[i] = constants.iv[i];
    #pragma unroll 1
    for (uint i = 0; i <= blocks; ++i) {
        uint w[16];
        if (i == blocks) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) w[j] = 0;
            w[0] = 0x80000000U;
            w[15] = elems*32U*8U;
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                w[j] = __byte_perm(chunk[2*i+j/8].val[j%8], 0, 0x0123);
            }
        }
        uint a = state[0], b = state[1], c = state[2], d = state[3];
        uint e = state[4], f = state[5], g = state[6], h = state[7];
        #pragma unroll
        for (int t = 0; t < 64; ++t) {
            if (t >= 16) {
                const uint x = w[(t-15)%16], y = w[(t-2)%16];
                const uint s0 = s2_rotr(x, 7) ^ s2_rotr(x, 18) ^ (x >> 3);
                const uint s1 = s2_rotr(y, 17) ^ s2_rotr(y, 19) ^ (y >> 10);
                w[t%16] += s0 + w[(t-7)%16] + s1;
            }
            const uint s1 = s2_rotr(e, 6) ^ s2_rotr(e, 11) ^ s2_rotr(e, 25);
            const uint t1 = h + s1 + ((e & f) ^ (~e & g)) + constants.k[t] + w[t%16];
            const uint s0 = s2_rotr(a, 2) ^ s2_rotr(a, 13) ^ s2_rotr(a, 22);
            const uint t2 = s0 + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
    #pragma unroll
    for (uint k = 0; k < 8; ++k) digests[8*id+k] = __byte_perm(state[k], 0, 0x0123);
}

std::string tensor_row_key(const std::string& sk, const std::string& scope, const FrTensor& tensor,
                           std::uint32_t rows, std::uint32_t cols) {
    return unit_witness_row_key(sk, unit_witness_tag_gpu(sk, scope, tensor, rows, cols));
}

std::vector<UnitFr> derive_v12_boundary_blinders(
    const UnitS2Config& cfg,
    const std::vector<UnitTensorMeta>& bmetas,
    const std::string& blinding_key,
    const std::array<std::uint8_t, 32>& model_digest,
    std::uint64_t step_id,
    std::uint32_t unit_id,
    std::uint32_t tid, const FrTensor& phys, bool legacy_base) {
    const UnitTensorMeta& m = bmetas[tid];
    if (is_base_weight_tid(cfg, tid)) {
        const auto key = legacy_base ? blinding_key : tensor_row_key(blinding_key,
            "ext-base|" + unit_prf_ctx_ext_base(model_digest, m.layer_idx, m.role_id, 0), phys, m.phys_rows, m.phys_cols);
        return unit_derive_base_blinders(key, model_digest, m.layer_idx, m.role_id, m.phys_rows);
    }
    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::uint32_t base = cfg.layer_base_tid(l);
        if (tid == base + 9U || tid == base + 10U) {
            // Start LoRA state S_{step_id - 1} (step_id >= 1).
            const auto key = tensor_row_key(blinding_key, "ext-state|" +
                unit_prf_ctx_ext_state(step_id - 1, m.layer_idx, m.role_id, 0), phys, m.phys_rows, m.phys_cols);
            return unit_derive_state_blinders(key, step_id - 1, m.layer_idx, m.role_id, m.phys_rows);
        }
        if (tid == base + 11U || tid == base + 12U) {
            // Raw micro-batch LoRA gradient g_{step_id, unit_id}.
            const auto key = tensor_row_key(blinding_key, "ext-grad|" +
                unit_prf_ctx_ext_grad(step_id, unit_id, m.layer_idx, m.role_id, 0), phys, m.phys_rows, m.phys_cols);
            return unit_derive_grad_blinders(key, step_id, unit_id, m.layer_idx, m.role_id, m.phys_rows);
        }
    }
    const auto key = tensor_row_key(blinding_key, "row-inter|" + unit_prf_ctx_row_inter(step_id, unit_id, tid, 0),
                                    phys, m.phys_rows, m.phys_cols);
    return unit_derive_inter_blinders(key, step_id, unit_id, tid, m.phys_rows);
}

std::unique_ptr<FrTensor> load_or_synth_tensor(const UnitS2RunConfig& run_cfg,
                                               const std::string& filename,
                                               std::uint64_t synth_tag,
                                               uint file_rows,
                                               uint file_cols,
                                               bool transpose,
                                               bool is_gamma,
                                               std::int32_t synth_amp) {
    const uint log_r = transpose ? file_cols : file_rows;
    const uint log_c = transpose ? file_rows : file_cols;
    const uint phys_r = (log_r == 1U) ? 1U : unit_next_pow2_u32(log_r);
    const uint phys_c = std::max<uint>(2U, unit_next_pow2_u32(log_c));

    std::vector<std::int32_t> mat(static_cast<std::size_t>(log_r) * log_c);
    if (!run_cfg.weight_dir.empty()) {
        const std::string path =
            (run_cfg.weight_dir.back() == '/')
                ? (run_cfg.weight_dir + filename)
                : (run_cfg.weight_dir + "/" + filename);
        const std::vector<std::int32_t> raw =
            read_i32_bin_checked(path, static_cast<std::size_t>(file_rows) * file_cols);
        if (!transpose) {
            mat = raw;
        } else {
            for (uint r = 0; r < file_rows; ++r) {
                for (uint c = 0; c < file_cols; ++c) {
                    mat[static_cast<std::size_t>(c) * file_rows + r] =
                        raw[static_cast<std::size_t>(r) * file_cols + c];
                }
            }
        }
    } else {
        const std::int64_t span = 2LL * synth_amp + 1LL;
        for (std::size_t i = 0; i < mat.size(); ++i) {
            const std::uint64_t h = splitmix64((synth_tag << 32) ^ static_cast<std::uint64_t>(i));
            const std::int32_t delta =
                static_cast<std::int32_t>(static_cast<std::int64_t>(h % static_cast<std::uint64_t>(span)) - synth_amp);
            mat[i] = is_gamma ? (65536 + delta) : delta;
        }
    }
    return upload_i32_padded(mat, log_r, log_c, phys_r, phys_c);
}

std::unique_ptr<FrTensor> load_or_synth_tensor_row_slice(const UnitS2RunConfig& run_cfg,
                                                         const std::string& filename,
                                                         std::uint64_t synth_tag,
                                                         uint full_rows,
                                                         uint cols,
                                                         uint row_start,
                                                         uint slice_rows,
                                                         std::int32_t synth_amp) {
    if (slice_rows == 0U || row_start + slice_rows > full_rows) {
        throw UnitProofError("ERR_BOUNDS", "load_or_synth_tensor_row_slice out of bounds");
    }
    const uint phys_r = (slice_rows == 1U) ? 1U : unit_next_pow2_u32(slice_rows);
    const uint phys_c = std::max<uint>(2U, unit_next_pow2_u32(cols));
    std::vector<std::int32_t> mat(static_cast<std::size_t>(slice_rows) * cols);
    if (!run_cfg.weight_dir.empty()) {
        const std::string path =
            (run_cfg.weight_dir.back() == '/')
                ? (run_cfg.weight_dir + filename)
                : (run_cfg.weight_dir + "/" + filename);
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            throw UnitProofError("ERR_IO", "failed to open Q16 weight file: " + path);
        }
        const std::streamoff sz = ifs.tellg();
        const std::size_t expected_bytes =
            static_cast<std::size_t>(full_rows) * cols * sizeof(std::int32_t);
        if (sz < 0 || static_cast<std::size_t>(sz) != expected_bytes) {
            throw UnitProofError("ERR_BOUNDS", "Q16 weight file size mismatch: " + path);
        }
        const std::size_t byte_off =
            static_cast<std::size_t>(row_start) * cols * sizeof(std::int32_t);
        const std::size_t read_bytes = mat.size() * sizeof(std::int32_t);
        ifs.seekg(static_cast<std::streamoff>(byte_off), std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(mat.data()),
                      static_cast<std::streamsize>(read_bytes))) {
            throw UnitProofError("ERR_IO", "failed reading Q16 weight slice: " + path);
        }
    } else {
        const std::int64_t span = 2LL * synth_amp + 1LL;
        for (uint r = 0; r < slice_rows; ++r) {
            for (uint c = 0; c < cols; ++c) {
                const std::size_t global_i =
                    static_cast<std::size_t>(row_start + r) * cols + c;
                const std::uint64_t h =
                    splitmix64((synth_tag << 32) ^ static_cast<std::uint64_t>(global_i));
                const std::int32_t delta = static_cast<std::int32_t>(
                    static_cast<std::int64_t>(h % static_cast<std::uint64_t>(span)) - synth_amp);
                mat[static_cast<std::size_t>(r) * cols + c] = delta;
            }
        }
    }
    return upload_i32_padded(mat, slice_rows, cols, phys_r, phys_c);
}

std::unique_ptr<FrTensor> build_onehot_gpu(const uint* d_ids, uint T, uint V) {
    const uint Vp = unit_next_pow2_u32(V);
    const std::uint64_t total = static_cast<std::uint64_t>(T) * Vp;
    std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
    s2_build_onehot_kernel<<<s2_grid(total), 256>>>(d_ids, out->gpu_data, T, V, Vp);
    check_s2_cuda(cudaGetLastError(), "build_onehot launch");
    check_s2_cuda(cudaDeviceSynchronize(), "build_onehot sync");
    return out;
}

std::unique_ptr<FrTensor> extract_vocab_shard_cols_gpu(const FrTensor& full_mat,
                                                       uint T,
                                                       uint Vp,
                                                       uint col_start,
                                                       uint slice_cols) {
    const uint slice_phys = std::max<uint>(2U, unit_next_pow2_u32(slice_cols));
    const std::uint64_t total = static_cast<std::uint64_t>(T) * slice_phys;
    std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
    s2_extract_vocab_shard_cols_kernel<<<s2_grid(total), 256>>>(
        full_mat.gpu_data, out->gpu_data, T, Vp, col_start, slice_cols, slice_phys);
    check_s2_cuda(cudaGetLastError(), "extract_vocab_shard_cols launch");
    check_s2_cuda(cudaDeviceSynchronize(), "extract_vocab_shard_cols sync");
    return out;
}

std::unique_ptr<FrTensor> merge_vocab_shards_cols_gpu(const FrTensor& s0,
                                                      const FrTensor& s1,
                                                      uint T,
                                                      uint V0,
                                                      uint V1,
                                                      uint Vp) {
    const uint V0p = std::max<uint>(2U, unit_next_pow2_u32(V0));
    const uint V1p = std::max<uint>(2U, unit_next_pow2_u32(V1));
    const std::uint64_t total = static_cast<std::uint64_t>(T) * Vp;
    std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
    s2_merge_vocab_shards_cols_kernel<<<s2_grid(total), 256>>>(
        s0.gpu_data, s1.gpu_data, out->gpu_data, T, V0, V1, V0p, V1p, Vp);
    check_s2_cuda(cudaGetLastError(), "merge_vocab_shards_cols launch");
    check_s2_cuda(cudaDeviceSynchronize(), "merge_vocab_shards_cols sync");
    return out;
}

struct LayerWeightsGpu {
    std::unique_ptr<FrTensor> w_g1;
    std::unique_ptr<FrTensor> w_g2;
    std::unique_ptr<FrTensor> w_q;
    std::unique_ptr<FrTensor> w_k;
    std::unique_ptr<FrTensor> w_v;
    std::unique_ptr<FrTensor> w_o;
    std::unique_ptr<FrTensor> w_up;
    std::unique_ptr<FrTensor> w_gate;
    std::unique_ptr<FrTensor> w_down;
    std::unique_ptr<FrTensor> lora_a;  // boundary tensor (Q16 state, or Q(16+e) state S)
    std::unique_ptr<FrTensor> lora_b;
    // kUnitFlagStateRescale: centered_div(S, 2^e), used by all circuit computations.
    std::unique_ptr<FrTensor> lora_a_q;
    std::unique_ptr<FrTensor> lora_b_q;
    const FrTensor& eff_a() const { return lora_a_q ? *lora_a_q : *lora_a; }
    const FrTensor& eff_b() const { return lora_b_q ? *lora_b_q : *lora_b; }
};

LayerWeightsGpu load_layer_weights_gpu(const UnitS2RunConfig& run_cfg, std::uint32_t l) {
    const UnitS2Config& c = run_cfg.cfg;
    const std::uint32_t D = c.hidden_dim;
    const std::uint32_t FF = c.ffn_dim;
    const std::uint32_t R = c.lora_rank;
    const std::uint32_t file_layer = c.layer_start + l;
    const std::string p = "layer-" + std::to_string(file_layer) + "-";
    const std::uint64_t base_tag = 100ULL + static_cast<std::uint64_t>(file_layer) * 16ULL;

    LayerWeightsGpu lw{};
    lw.w_g1 = load_or_synth_tensor(run_cfg, p + "input_layernorm.weight-int.bin",
                                   base_tag + 0ULL, 1U, D, false, true, 1024);
    lw.w_g2 = load_or_synth_tensor(run_cfg, p + "post_attention_layernorm.weight-int.bin",
                                   base_tag + 1ULL, 1U, D, false, true, 1024);
    lw.w_q = load_or_synth_tensor(run_cfg, p + "self_attn.q_proj.weight-int.bin",
                                  base_tag + 2ULL, D, D, true, false, 1024);
    lw.w_k = load_or_synth_tensor(run_cfg, p + "self_attn.k_proj.weight-int.bin",
                                  base_tag + 3ULL, D, D, true, false, 1024);
    lw.w_v = load_or_synth_tensor(run_cfg, p + "self_attn.v_proj.weight-int.bin",
                                  base_tag + 4ULL, D, D, true, false, 1024);
    lw.w_o = load_or_synth_tensor(run_cfg, p + "self_attn.o_proj.weight-int.bin",
                                  base_tag + 5ULL, D, D, true, false, 1024);
    lw.w_up = load_or_synth_tensor(run_cfg, p + "mlp.up_proj.weight-int.bin",
                                   base_tag + 6ULL, FF, D, true, false, 1024);
    lw.w_gate = load_or_synth_tensor(run_cfg, p + "mlp.gate_proj.weight-int.bin",
                                     base_tag + 7ULL, FF, D, true, false, 1024);
    lw.w_down = load_or_synth_tensor(run_cfg, p + "mlp.down_proj.weight-int.bin",
                                     base_tag + 8ULL, D, FF, true, false, 1024);
    if (!run_cfg.lora_state_dir.empty()) {
        lw.lora_a = load_lora_state_override(run_cfg.lora_state_dir, p + "lora_a", R, D);
        lw.lora_b = load_lora_state_override(run_cfg.lora_state_dir, p + "lora_b", D, R);
    } else {
        lw.lora_a = load_or_synth_tensor(run_cfg, p + "lora_a-int.bin",
                                         base_tag + 9ULL, R, D, false, false, 512);
        lw.lora_b = load_or_synth_tensor(run_cfg, p + "lora_b-int.bin",
                                         base_tag + 10ULL, D, R, false, false, 512);
    }
    if (c.state_shift != 0U) {
        if (!unit_is_pow2(R) || !unit_is_pow2(D)) {
            throw UnitProofError("ERR_BOUNDS", "state rescale requires power-of-two rank and hidden_dim");
        }
        const std::int64_t s_e = static_cast<std::int64_t>(1) << c.state_shift;
        lw.lora_a_q = gpu_rescale_centered_only(*lw.lora_a, R, D, s_e);
        lw.lora_b_q = gpu_rescale_centered_only(*lw.lora_b, D, R, s_e);
    }
    return lw;
}

// ---- Exact Composite Operators (Shared Witness Semantics for Pass 1 & Pass 2) ----

struct RmsNormFwdWitness {
    std::unique_ptr<FrTensor> squares, sums, den, inv;
    std::unique_ptr<FrTensor> lo_f, hi_f, lo_sq, hi_sq, lo_p, hi_p, lo_sl, hi_sl;
    std::unique_ptr<FrTensor> raw1, norm, raw2, out;
};

RmsNormFwdWitness compute_rms_norm_fwd_witness(const FrTensor& x,
                                               const FrTensor& gamma,
                                               const UnitS2Config& cfg,
                                               bool full_aux) {
    const uint T = cfg.total_tokens();
    const uint D = cfg.hidden_dim;
    const unsigned __int128 target = static_cast<unsigned __int128>(D) << 66;

    RmsNormFwdWitness w{};
    w.squares = gpu_hadamard(x, x);
    w.sums = gpu_matmul_phys(*w.squares, *w.squares, T, D, 1U);

    // Exact host computation of den, inv (matching scripts/s2-real-weight-scan.py), and bracket slacks.
    const std::vector<Fr_t> h_x = download_fr(x);
    std::vector<Fr_t> h_den(T), h_inv(T);
    std::vector<Fr_t> h_lof(T), h_hif(T), h_losq(T), h_hisq(T);
    std::vector<Fr_t> h_lop(T), h_hip(T), h_losl(T), h_hisl(T);

    const double num_f = 65536.0 * 65536.0 * std::sqrt(static_cast<double>(D));
    for (uint t = 0; t < T; ++t) {
        unsigned __int128 sq_sum = 0;
        for (uint c = 0; c < D; ++c) {
            const std::int64_t v = host_fr_to_i64(h_x[static_cast<std::size_t>(t) * D + c]);
            const __int128 vi = static_cast<__int128>(v);
            sq_sum += static_cast<unsigned __int128>(vi * vi);
        }
        const unsigned __int128 den128 = sq_sum + static_cast<unsigned __int128>(cfg.rms_eps_den_raw);
        if (den128 == 0U || (den128 >> 64) != 0U) {
            throw UnitProofError("ERR_BOUNDS", "RMSNorm den exceeds u64 at row " + std::to_string(t));
        }
        const std::uint64_t den = static_cast<std::uint64_t>(den128);
        const long long init = std::llround(num_f / std::sqrt(static_cast<double>(den)));
        std::uint64_t rinv = (init < 1LL) ? 1ULL : static_cast<std::uint64_t>(init);

        auto lo_sq_fn = [](std::uint64_t r) -> unsigned __int128 {
            const unsigned __int128 f = static_cast<unsigned __int128>(2ULL * r - 1ULL);
            return f * f;
        };
        auto hi_sq_fn = [](std::uint64_t r) -> unsigned __int128 {
            const unsigned __int128 f = static_cast<unsigned __int128>(2ULL * r + 1ULL);
            return f * f;
        };
        while (rinv > 1ULL && cmp_mul_u128_u64_vs_u128(lo_sq_fn(rinv), den, target) > 0) {
            --rinv;
        }
        while (cmp_mul_u128_u64_vs_u128(hi_sq_fn(rinv), den, target) < 0) {
            ++rinv;
        }
        if (rinv >= (1ULL << 32)) {
            throw UnitProofError("ERR_BOUNDS", "RMSNorm inv exceeds u32");
        }
        const unsigned __int128 lof = 2ULL * rinv - 1ULL;
        const unsigned __int128 hif = 2ULL * rinv + 1ULL;
        const unsigned __int128 losq = lof * lof;
        const unsigned __int128 hisq = hif * hif;
        if (cmp_mul_u128_u64_vs_u128(losq, den, target) > 0 ||
            cmp_mul_u128_u64_vs_u128(hisq, den, target) < 0) {
            throw UnitProofError("ERR_BOUNDS", "RMSNorm quadratic bracket check failed");
        }
        h_inv[t] = unit_fr_to_fr(fr_from_u64(rinv));
        if (full_aux) {
            const unsigned __int128 lop = losq * den;
            const unsigned __int128 hip = hisq * den;
            const unsigned __int128 losl = target - lop;
            const unsigned __int128 hisl = hip - target;
            h_den[t] = unit_fr_to_fr(fr_from_u64(den));
            h_lof[t] = unit_fr_to_fr(unit_fr_from_u128(lof));
            h_hif[t] = unit_fr_to_fr(unit_fr_from_u128(hif));
            h_losq[t] = unit_fr_to_fr(unit_fr_from_u128(losq));
            h_hisq[t] = unit_fr_to_fr(unit_fr_from_u128(hisq));
            h_lop[t] = unit_fr_to_fr(unit_fr_from_u128(lop));
            h_hip[t] = unit_fr_to_fr(unit_fr_from_u128(hip));
            h_losl[t] = unit_fr_to_fr(unit_fr_from_u128(losl));
            h_hisl[t] = unit_fr_to_fr(unit_fr_from_u128(hisl));
        }
    }

    w.inv = upload_fr(h_inv);
    if (full_aux) {
        w.den = upload_fr(h_den);
        w.lo_f = upload_fr(h_lof);
        w.hi_f = upload_fr(h_hif);
        w.lo_sq = upload_fr(h_losq);
        w.hi_sq = upload_fr(h_hisq);
        w.lo_p = upload_fr(h_lop);
        w.hi_p = upload_fr(h_hip);
        w.lo_sl = upload_fr(h_losl);
        w.hi_sl = upload_fr(h_hisl);
    } else {
        w.squares.reset();
        w.sums.reset();
    }

    w.raw1 = gpu_hadamard_row_bc(x, *w.inv, T, D);
    w.norm = gpu_rescale_centered_only(*w.raw1, T, D, cfg.fixed_point_q);
    w.raw2 = gpu_hadamard_col_bc(*w.norm, gamma, T, D);
    w.out = gpu_rescale_centered_only(*w.raw2, T, D, cfg.fixed_point_q);
    if (!full_aux) {
        w.raw1.reset();
        w.norm.reset();
        w.raw2.reset();
    }
    return w;
}

std::unique_ptr<FrTensor> compute_rms_norm_bwd_only(const FrTensor& x,
                                                    const FrTensor& gamma,
                                                    const FrTensor& gy,
                                                    const FrTensor& inv,
                                                    const UnitS2Config& cfg) {
    const uint T = cfg.total_tokens();
    const uint D = cfg.hidden_dim;
    const uint Q = cfg.fixed_point_q;
    auto gw_raw = gpu_hadamard_col_bc(gy, gamma, T, D);
    auto gw = gpu_rescale_centered_only(*gw_raw, T, D, Q);
    auto dt_raw = gpu_hadamard(*gw, x);
    auto dt = gpu_rescale_centered_only(*dt_raw, T, D, Q);
    auto dot = gpu_matmul_phys(*dt, *dt, T, D, 1U);
    auto dot_mean = gpu_rescale_centered_only(*dot, 1U, T, D);
    auto f_raw = gpu_hadamard_row_bc(*gw, inv, T, D);
    auto first = gpu_rescale_centered_only(*f_raw, T, D, Q);
    auto inv2_raw = gpu_hadamard(inv, inv);
    auto inv2 = gpu_rescale_centered_only(*inv2_raw, 1U, T, Q);
    auto inv3_raw = gpu_hadamard(*inv2, inv);
    auto inv3 = gpu_rescale_centered_only(*inv3_raw, 1U, T, Q);
    auto xinv_raw = gpu_hadamard_row_bc(x, *inv3, T, D);
    auto xinv = gpu_rescale_centered_only(*xinv_raw, T, D, Q);
    auto s_raw = gpu_hadamard_row_bc(*xinv, *dot_mean, T, D);
    auto second = gpu_rescale_centered_only(*s_raw, T, D, Q);
    return gpu_sub2(*first, *second);
}

std::unique_ptr<FrTensor> compute_rope_only(const FrTensor& in,
                                            const FrTensor& rope_cos,
                                            const FrTensor& rope_sin,
                                            const UnitS2Config& cfg,
                                            bool forward) {
    const uint T = cfg.total_tokens();
    const uint D = cfg.hidden_dim;
    const uint total = T * D;
    FrTensor paired(total);
    s2_rope_pair_perm_kernel<<<s2_grid(total), 256>>>(
        in.gpu_data, paired.gpu_data, total, cfg.head_dim, cfg.head_dim / 2U);
    check_s2_cuda(cudaGetLastError(), "rope_pair launch");
    FrTensor raw(total);
    s2_rope_mul_cos_sin_kernel<<<s2_grid(total), 256>>>(
        in.gpu_data, paired.gpu_data, rope_cos.gpu_data, rope_sin.gpu_data,
        nullptr, nullptr, raw.gpu_data, T, D, cfg.seq_len, cfg.head_dim / 2U, forward);
    check_s2_cuda(cudaGetLastError(), "rope_mul launch");
    check_s2_cuda(cudaDeviceSynchronize(), "rope_mul sync");
    return gpu_rescale_centered_only(raw, T, D, cfg.fixed_point_q);
}

struct CausalSoftmaxWitness {
    std::unique_ptr<FrTensor> sel, diff, shifted, neg_sh, d0, d1, e0, e1;
    std::unique_ptr<FrTensor> mapped, exp_v, p, q_prod, rem, rem_sl;
    std::unique_ptr<FrTensor> max_v, den, half, parity;
};

CausalSoftmaxWitness compute_s2_causal_softmax_witness(const UnitProverContext& ctx,
                                                       const FrTensor& score_s,
                                                       uint S,
                                                       uint Q,
                                                       bool full_aux) {
    const std::vector<Fr_t> h_sc = download_fr(score_s);
    std::vector<Fr_t> h_sel(S * S, {0, 0, 0, 0, 0, 0, 0, 0});
    std::vector<Fr_t> h_diff(S * S), h_sh(S * S), h_negsh(S * S);
    std::vector<Fr_t> h_d0(S * S), h_d1(S * S);
    std::vector<Fr_t> h_max(S);

    for (uint r = 0; r < S; ++r) {
        std::int64_t best = host_fr_to_i64(h_sc[r * S + 0U]);
        uint best_c = 0U;
        for (uint c = 1U; c <= r; ++c) {
            const std::int64_t v = host_fr_to_i64(h_sc[r * S + c]);
            if (v > best) {
                best = v;
                best_c = c;
            }
        }
        h_max[r] = unit_fr_to_fr(unit_fr_from_i64(best));
        h_sel[r * S + best_c] = Fr_t{1, 0, 0, 0, 0, 0, 0, 0};
        for (uint c = 0; c < S; ++c) {
            const std::int64_t v = host_fr_to_i64(h_sc[r * S + c]);
            const std::int64_t d = v - best;
            const std::int64_t sh = (c <= r) ? d : 0LL;
            const std::int64_t nsh = -sh;
            if (nsh < 0 || nsh >= 4096LL * 4096LL) {
                throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                                     "S2 causal softmax neg_sh out of 2-seg 4096x4096 domain: " +
                                         std::to_string(nsh));
            }
            h_diff[r * S + c] = unit_fr_to_fr(unit_fr_from_i64(d));
            h_sh[r * S + c] = unit_fr_to_fr(unit_fr_from_i64(sh));
            h_negsh[r * S + c] = unit_fr_to_fr(unit_fr_from_i64(nsh));
            h_d0[r * S + c] = Fr_t{static_cast<uint>(nsh & 4095LL), 0, 0, 0, 0, 0, 0, 0};
            h_d1[r * S + c] = Fr_t{static_cast<uint>(nsh >> 12), 0, 0, 0, 0, 0, 0, 0};
        }
    }

    CausalSoftmaxWitness w{};
    w.d0 = upload_fr(h_d0);
    w.d1 = upload_fr(h_d1);
    w.e0.reset(new FrTensor(S * S));
    w.e1.reset(new FrTensor(S * S));

    S2DevMemGuard g_err;
    check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "csm err malloc");
    int* d_err = static_cast<int*>(g_err.ptr);
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "csm err memset");
    s2_lookup_mapping_kernel<<<s2_grid(S * S), 256>>>(
        w.d0->gpu_data, ctx.pub_exp_lo_4096.gpu_data, w.e0->gpu_data, nullptr,
        S, S, S, S, 0, 4096U, d_err);
    s2_lookup_mapping_kernel<<<s2_grid(S * S), 256>>>(
        w.d1->gpu_data, ctx.pub_exp_hi_4096.gpu_data, w.e1->gpu_data, nullptr,
        S, S, S, S, 0, 4096U, d_err);
    check_s2_cuda(cudaGetLastError(), "csm exp lookup launch");
    check_s2_cuda(cudaDeviceSynchronize(), "csm exp lookup sync");
    int err = 0;
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "csm err");
    if (err != 0) throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "csm exp lookup OOB");

    auto raw_e = gpu_hadamard(*w.e0, *w.e1);
    w.mapped = gpu_rescale_centered_only(*raw_e, S, S, Q);
    w.exp_v.reset(new FrTensor(S * S));
    s2_causal_mask_mul_kernel<<<s2_grid(S * S), 256>>>(w.mapped->gpu_data, w.exp_v->gpu_data, S);
    check_s2_cuda(cudaGetLastError(), "csm mask launch");
    check_s2_cuda(cudaDeviceSynchronize(), "csm mask sync");

    w.den = gpu_matmul_phys(*w.exp_v, *w.exp_v, S, S, 1U);
    const std::vector<Fr_t> h_den = download_fr(*w.den);
    std::vector<Fr_t> h_half(S), h_par(S);
    for (uint r = 0; r < S; ++r) {
        const std::int64_t dv = host_fr_to_i64(h_den[r]);
        if (dv <= 0) throw UnitProofError("ERR_BOUNDS", "csm non-positive den");
        h_half[r] = unit_fr_to_fr(unit_fr_from_i64(dv >> 1));
        h_par[r] = Fr_t{static_cast<uint>(dv & 1LL), 0, 0, 0, 0, 0, 0, 0};
    }
    w.half = upload_fr(h_half);

    w.p.reset(new FrTensor(S * S));
    if (full_aux) {
        w.q_prod.reset(new FrTensor(S * S));
        w.rem.reset(new FrTensor(S * S));
        w.rem_sl.reset(new FrTensor(S * S));
    }
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "csm div err memset");
    s2_softmax_div_kernel<<<s2_grid(S * S), 256>>>(
        w.exp_v->gpu_data, w.den->gpu_data, w.half->gpu_data,
        w.p->gpu_data,
        full_aux ? w.q_prod->gpu_data : nullptr,
        full_aux ? w.rem->gpu_data : nullptr,
        full_aux ? w.rem_sl->gpu_data : nullptr,
        S, S, S, S, Q, d_err);
    check_s2_cuda(cudaGetLastError(), "csm div launch");
    check_s2_cuda(cudaDeviceSynchronize(), "csm div sync");
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "csm div err");
    if (err != 0) throw UnitProofError("ERR_BOUNDS", "csm softmax_div failed");

    if (full_aux) {
        w.sel = upload_fr(h_sel);
        w.diff = upload_fr(h_diff);
        w.shifted = upload_fr(h_sh);
        w.neg_sh = upload_fr(h_negsh);
        w.max_v = upload_fr(h_max);
        w.parity = upload_fr(h_par);
    } else {
        w.d0.reset();
        w.d1.reset();
        w.e0.reset();
        w.e1.reset();
        w.mapped.reset();
        w.exp_v.reset();
        w.den.reset();
        w.half.reset();
    }
    return w;
}

std::unique_ptr<FrTensor> compute_softmax_bwd_only(const FrTensor& p,
                                                   const FrTensor& gp,
                                                   uint S,
                                                   uint Q) {
    auto prods = gpu_hadamard(p, gp);
    auto dot_raw = gpu_matmul_phys(*prods, *prods, S, S, 1U);
    auto dot = gpu_rescale_centered_only(*dot_raw, 1U, S, Q);
    // diff = gp - row_broadcast(dot)
    const std::vector<Fr_t> h_gp = download_fr(gp);
    const std::vector<Fr_t> h_dot = download_fr(*dot);
    std::vector<Fr_t> h_diff(S * S);
    for (uint r = 0; r < S; ++r) {
        const std::int64_t dv = host_fr_to_i64(h_dot[r]);
        for (uint c = 0; c < S; ++c) {
            const std::int64_t gv = host_fr_to_i64(h_gp[r * S + c]);
            h_diff[r * S + c] = unit_fr_to_fr(unit_fr_from_i64(gv - dv));
        }
    }
    auto diff = upload_fr(h_diff);
    auto raw = gpu_hadamard(p, *diff);
    return gpu_rescale_centered_only(*raw, S, S, Q);
}

// Compute layer forward intermediates (Pass 1 fast path & Pass 2 sub-stage helper).
struct LayerFwdPack {
    std::unique_ptr<FrTensor> inv1, n1, low, qr, kr, v, p_all, context, r1;
    std::unique_ptr<FrTensor> inv2, n2, up, gate, sq, sr, r_off, s0, g0, act, hidden, y;
};

LayerFwdPack compute_layer_fwd_only(const UnitProverContext& ctx,
                                    const LayerWeightsGpu& lw,
                                    const FrTensor& x,
                                    const FrTensor& rope_cos,
                                    const FrTensor& rope_sin,
                                    const UnitS2Config& cfg,
                                    bool keep_for_bwd) {
    const uint B = cfg.batch_size;
    const uint S = cfg.seq_len;
    const uint T = cfg.total_tokens();
    const uint D = cfg.hidden_dim;
    const uint FF = cfg.ffn_dim;
    const uint FFp = std::max<uint>(2U, unit_next_pow2_u32(FF));
    const uint H = cfg.num_heads;
    const uint HD = cfg.head_dim;
    const uint R = cfg.lora_rank;
    const uint Q = cfg.fixed_point_q;

    LayerFwdPack out{};
    auto rms1 = compute_rms_norm_fwd_witness(x, *lw.w_g1, cfg, false);
    out.inv1 = std::move(rms1.inv);
    out.n1 = std::move(rms1.out);

    auto q_raw = gpu_matmul_phys(*out.n1, *lw.w_q, T, D, D);
    auto q = gpu_rescale_centered_only(*q_raw, T, D, Q);
    q_raw.reset();

    auto k_raw = gpu_matmul_phys(*out.n1, *lw.w_k, T, D, D);
    auto k = gpu_rescale_centered_only(*k_raw, T, D, Q);
    k_raw.reset();

    auto vb_raw = gpu_matmul_phys(*out.n1, *lw.w_v, T, D, D);
    auto vbase = gpu_rescale_centered_only(*vb_raw, T, D, Q);
    vb_raw.reset();

    auto lora_a_t = gpu_transpose_padded(lw.eff_a(), R, D, D);
    auto low_raw = gpu_matmul_phys(*out.n1, *lora_a_t, T, D, R);
    out.low = gpu_rescale_centered_only(*low_raw, T, R, Q);
    lora_a_t.reset();
    low_raw.reset();

    auto lora_b_t = gpu_transpose_padded(lw.eff_b(), D, R, R);
    auto delta_raw = gpu_matmul_phys(*out.low, *lora_b_t, T, R, D);
    auto delta = gpu_rescale_centered_only(*delta_raw, T, D, Q);
    lora_b_t.reset();
    delta_raw.reset();

    out.v = gpu_add2(*vbase, *delta);
    vbase.reset();
    delta.reset();

    out.qr = compute_rope_only(*q, rope_cos, rope_sin, cfg, true);
    out.kr = compute_rope_only(*k, rope_cos, rope_sin, cfg, true);
    q.reset();
    k.reset();

    out.p_all.reset(new FrTensor(B * H * S * S));
    out.context.reset(new FrTensor(T * D));
    FrTensor q_sl(S * HD), k_slt(HD * S), v_sl(S * HD);
    for (uint b = 0; b < B; ++b) {
        for (uint h = 0; h < H; ++h) {
            s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                out.qr->gpu_data, q_sl.gpu_data, b, h, S, HD, D, false);
            s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                out.kr->gpu_data, k_slt.gpu_data, b, h, S, HD, D, true);
            s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                out.v->gpu_data, v_sl.gpu_data, b, h, S, HD, D, false);
            check_s2_cuda(cudaGetLastError(), "fwd head slice launch");
            check_s2_cuda(cudaDeviceSynchronize(), "fwd head slice sync");

            auto sc_raw = gpu_matmul_phys(q_sl, k_slt, S, HD, S);
            auto sc = gpu_rescale_centered_only(*sc_raw, S, S, Q);
            auto sc_sraw = gpu_scale(*sc, cfg.attn_scale_q);
            auto sc_s = gpu_rescale_centered_only(*sc_sraw, S, S, Q);
            auto sm = compute_s2_causal_softmax_witness(ctx, *sc_s, S, Q, false);

            s2_write_bhs_slice_kernel<<<s2_grid(S * S), 256>>>(
                sm.p->gpu_data, out.p_all->gpu_data, b, h, S, H);
            auto ctx_raw = gpu_matmul_phys(*sm.p, v_sl, S, S, HD);
            auto ctx_sl = gpu_rescale_centered_only(*ctx_raw, S, HD, Q);
            s2_write_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                ctx_sl->gpu_data, out.context->gpu_data, b, h, S, HD, D);
            check_s2_cuda(cudaGetLastError(), "fwd head write launch");
            check_s2_cuda(cudaDeviceSynchronize(), "fwd head write sync");
        }
    }

    auto ao_raw = gpu_matmul_phys(*out.context, *lw.w_o, T, D, D);
    auto attn_out = gpu_rescale_centered_only(*ao_raw, T, D, Q);
    ao_raw.reset();
    out.r1 = gpu_add2(x, *attn_out);
    attn_out.reset();

    auto rms2 = compute_rms_norm_fwd_witness(*out.r1, *lw.w_g2, cfg, false);
    out.inv2 = std::move(rms2.inv);
    out.n2 = std::move(rms2.out);

    auto up_raw = gpu_matmul_phys(*out.n2, *lw.w_up, T, D, FF);
    out.up = gpu_rescale_centered_only(*up_raw, T, FF, Q);
    up_raw.reset();

    auto gate_raw = gpu_matmul_phys(*out.n2, *lw.w_gate, T, D, FF);
    out.gate = gpu_rescale_centered_only(*gate_raw, T, FF, Q);
    gate_raw.reset();

    const uint plane_ff = T * FFp;
    out.sq.reset(new FrTensor(plane_ff));
    out.sr.reset(new FrTensor(plane_ff));
    out.r_off.reset(new FrTensor(plane_ff));
    S2DevMemGuard g_err;
    check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "silu err malloc");
    int* d_err = static_cast<int*>(g_err.ptr);
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "silu err memset");
    s2_silu_decomp_kernel<<<s2_grid(plane_ff), 256>>>(
        out.gate->gpu_data, out.sq->gpu_data, out.sr->gpu_data, out.r_off->gpu_data,
        T, FF, T, FFp, d_err);
    check_s2_cuda(cudaGetLastError(), "silu_decomp launch");
    check_s2_cuda(cudaDeviceSynchronize(), "silu_decomp sync");
    int err = 0;
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "silu err");
    if (err != 0) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "SiLU gate value outside [-128, +128) Q16 domain");
    }

    out.s0.reset(new FrTensor(plane_ff));
    out.g0.reset(new FrTensor(plane_ff));
    s2_lookup_mapping_kernel<<<s2_grid(plane_ff), 256>>>(
        out.sq->gpu_data, ctx.pub_silu_mid_128.gpu_data, out.s0->gpu_data, nullptr,
        T, FF, T, FFp, 0, 32768U, d_err);
    s2_lookup_mapping_kernel<<<s2_grid(plane_ff), 256>>>(
        out.sq->gpu_data, ctx.pub_silu_grad_mid_128.gpu_data, out.g0->gpu_data, nullptr,
        T, FF, T, FFp, 0, 32768U, d_err);
    check_s2_cuda(cudaGetLastError(), "silu lookup launch");
    check_s2_cuda(cudaDeviceSynchronize(), "silu lookup sync");
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "silu lu err");
    if (err != 0) throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "SiLU lookup OOB");

    auto da_raw = gpu_hadamard(*out.g0, *out.r_off);
    auto delta_act = gpu_rescale_centered_only(*da_raw, T, FF, Q);
    out.act = gpu_add2(*out.s0, *delta_act);
    da_raw.reset();
    delta_act.reset();

    auto hid_raw = gpu_hadamard(*out.act, *out.up);
    out.hidden = gpu_rescale_centered_only(*hid_raw, T, FF, Q);
    hid_raw.reset();

    auto mlp_raw = gpu_matmul_phys(*out.hidden, *lw.w_down, T, FF, D);
    auto mlp = gpu_rescale_centered_only(*mlp_raw, T, D, Q);
    mlp_raw.reset();
    out.y = gpu_add2(*out.r1, *mlp);

    if (!keep_for_bwd) {
        out.inv1.reset();
        out.n1.reset();
        out.low.reset();
        out.qr.reset();
        out.kr.reset();
        out.v.reset();
        out.p_all.reset();
        out.context.reset();
        out.r1.reset();
        out.inv2.reset();
        out.n2.reset();
        out.up.reset();
        out.gate.reset();
        out.sq.reset();
        out.sr.reset();
        out.r_off.reset();
        out.s0.reset();
        out.g0.reset();
        out.act.reset();
        out.hidden.reset();
    }
    return out;
}

struct LayerBwdOut {
    std::unique_ptr<FrTensor> lora_da;
    std::unique_ptr<FrTensor> lora_db;
    std::unique_ptr<FrTensor> gx;
};

LayerBwdOut compute_layer_bwd_only(const UnitProverContext& ctx,
                                   const LayerWeightsGpu& lw,
                                   const FrTensor& x,
                                   const LayerFwdPack& fwd,
                                   const FrTensor& dy,
                                   const FrTensor& rope_cos,
                                   const FrTensor& rope_sin,
                                   const UnitS2Config& cfg) {
    const uint B = cfg.batch_size;
    const uint S = cfg.seq_len;
    const uint T = cfg.total_tokens();
    const uint D = cfg.hidden_dim;
    const uint FF = cfg.ffn_dim;
    const uint FFp = std::max<uint>(2U, unit_next_pow2_u32(FF));
    const uint H = cfg.num_heads;
    const uint HD = cfg.head_dim;
    const uint R = cfg.lora_rank;
    const uint Q = cfg.fixed_point_q;
    const uint plane_ff = T * FFp;

    auto w_down_t = gpu_transpose_padded(*lw.w_down, FF, D, D);
    auto ghid_raw = gpu_matmul_phys(dy, *w_down_t, T, D, FF);
    auto ghidden = gpu_rescale_centered_only(*ghid_raw, T, FF, Q);
    w_down_t.reset();
    ghid_raw.reset();

    auto gact_raw = gpu_hadamard(*ghidden, *fwd.up);
    auto gact = gpu_rescale_centered_only(*gact_raw, T, FF, Q);
    auto gup_raw = gpu_hadamard(*ghidden, *fwd.act);
    auto gup = gpu_rescale_centered_only(*gup_raw, T, FF, Q);
    ghidden.reset();
    gact_raw.reset();
    gup_raw.reset();

    FrTensor h0(plane_ff);
    S2DevMemGuard g_err;
    check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "hess err malloc");
    int* d_err = static_cast<int*>(g_err.ptr);
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "hess err memset");
    s2_lookup_mapping_kernel<<<s2_grid(plane_ff), 256>>>(
        fwd.sq->gpu_data, ctx.pub_silu_hess_mid_128.gpu_data, h0.gpu_data, nullptr,
        T, FF, T, FFp, 0, 32768U, d_err);
    check_s2_cuda(cudaGetLastError(), "hess lookup launch");
    check_s2_cuda(cudaDeviceSynchronize(), "hess lookup sync");
    int err = 0;
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "hess err");
    if (err != 0) throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "SiLU hess lookup OOB");

    auto dd_raw = gpu_hadamard(h0, *fwd.r_off);
    auto delta_deriv = gpu_rescale_centered_only(*dd_raw, T, FF, 512LL);
    auto silu_deriv = gpu_add2(*fwd.g0, *delta_deriv);
    auto ggate_raw = gpu_hadamard(*gact, *silu_deriv);
    auto ggate = gpu_rescale_centered_only(*ggate_raw, T, FF, Q);
    gact.reset();
    dd_raw.reset();
    delta_deriv.reset();
    silu_deriv.reset();
    ggate_raw.reset();

    auto w_up_t = gpu_transpose_padded(*lw.w_up, D, FF, FFp);
    auto gn2_up_raw = gpu_matmul_phys(*gup, *w_up_t, T, FF, D);
    auto gn2_up = gpu_rescale_centered_only(*gn2_up_raw, T, D, Q);
    w_up_t.reset();
    gup.reset();
    gn2_up_raw.reset();

    auto w_gate_t = gpu_transpose_padded(*lw.w_gate, D, FF, FFp);
    auto gn2_gate_raw = gpu_matmul_phys(*ggate, *w_gate_t, T, FF, D);
    auto gn2_gate = gpu_rescale_centered_only(*gn2_gate_raw, T, D, Q);
    w_gate_t.reset();
    ggate.reset();
    gn2_gate_raw.reset();

    auto gn2 = gpu_add2(*gn2_up, *gn2_gate);
    gn2_up.reset();
    gn2_gate.reset();

    auto gr1_norm = compute_rms_norm_bwd_only(*fwd.r1, *lw.w_g2, *gn2, *fwd.inv2, cfg);
    auto gr1 = gpu_add2(dy, *gr1_norm);
    gn2.reset();
    gr1_norm.reset();

    auto w_o_t = gpu_transpose_padded(*lw.w_o, D, D, D);
    auto gctx_raw = gpu_matmul_phys(*gr1, *w_o_t, T, D, D);
    auto gcontext = gpu_rescale_centered_only(*gctx_raw, T, D, Q);
    w_o_t.reset();
    gctx_raw.reset();

    FrTensor gv(T * D), gqr(T * D), gkr(T * D);
    FrTensor p_sl(S * S), pt_sl(S * S), gc_sl(S * HD), vt_sl(HD * S), qr_sl(S * HD), kr_sl(S * HD);
    for (uint b = 0; b < B; ++b) {
        for (uint h = 0; h < H; ++h) {
            s2_extract_bhs_slice_kernel<<<s2_grid(S * S), 256>>>(
                fwd.p_all->gpu_data, p_sl.gpu_data, b, h, S, H, false);
            s2_extract_bhs_slice_kernel<<<s2_grid(S * S), 256>>>(
                fwd.p_all->gpu_data, pt_sl.gpu_data, b, h, S, H, true);
            s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                gcontext->gpu_data, gc_sl.gpu_data, b, h, S, HD, D, false);
            s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                fwd.v->gpu_data, vt_sl.gpu_data, b, h, S, HD, D, true);
            s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                fwd.qr->gpu_data, qr_sl.gpu_data, b, h, S, HD, D, false);
            s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                fwd.kr->gpu_data, kr_sl.gpu_data, b, h, S, HD, D, false);
            check_s2_cuda(cudaGetLastError(), "bwd head slice launch");
            check_s2_cuda(cudaDeviceSynchronize(), "bwd head slice sync");

            auto gv_raw = gpu_matmul_phys(pt_sl, gc_sl, S, S, HD);
            auto gv_sl = gpu_rescale_centered_only(*gv_raw, S, HD, Q);
            s2_write_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                gv_sl->gpu_data, gv.gpu_data, b, h, S, HD, D);

            auto gp_raw = gpu_matmul_phys(gc_sl, vt_sl, S, HD, S);
            auto gp = gpu_rescale_centered_only(*gp_raw, S, S, Q);
            auto gs = compute_softmax_bwd_only(p_sl, *gp, S, Q);
            auto gs_sraw = gpu_scale(*gs, cfg.attn_scale_q);
            auto gs_pre = gpu_rescale_centered_only(*gs_sraw, S, S, Q);

            auto gqr_raw = gpu_matmul_phys(*gs_pre, kr_sl, S, S, HD);
            auto gqr_sl = gpu_rescale_centered_only(*gqr_raw, S, HD, Q);
            s2_write_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                gqr_sl->gpu_data, gqr.gpu_data, b, h, S, HD, D);

            auto gs_pre_t = gpu_transpose_padded(*gs_pre, S, S, S);
            auto gkr_raw = gpu_matmul_phys(*gs_pre_t, qr_sl, S, S, HD);
            auto gkr_sl = gpu_rescale_centered_only(*gkr_raw, S, HD, Q);
            s2_write_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                gkr_sl->gpu_data, gkr.gpu_data, b, h, S, HD, D);
            check_s2_cuda(cudaGetLastError(), "bwd head write launch");
            check_s2_cuda(cudaDeviceSynchronize(), "bwd head write sync");
        }
    }
    gcontext.reset();

    auto gq = compute_rope_only(gqr, rope_cos, rope_sin, cfg, false);
    auto gk = compute_rope_only(gkr, rope_cos, rope_sin, cfg, false);

    LayerBwdOut out{};
    auto gv_t = gpu_transpose_padded(gv, T, D, D);
    auto db_raw = gpu_matmul_phys(*gv_t, *fwd.low, D, T, R);
    auto db_unsc = gpu_rescale_centered_only(*db_raw, D, R, Q);
    out.lora_db = gpu_rescale_centered_only(*db_unsc, D, R, T);
    gv_t.reset();
    db_raw.reset();
    db_unsc.reset();

    auto dl_raw = gpu_matmul_phys(gv, lw.eff_b(), T, D, R);
    auto dl = gpu_rescale_centered_only(*dl_raw, T, R, Q);
    auto dl_t = gpu_transpose_padded(*dl, T, R, R);
    auto da_raw = gpu_matmul_phys(*dl_t, *fwd.n1, R, T, D);
    auto da_unsc = gpu_rescale_centered_only(*da_raw, R, D, Q);
    out.lora_da = gpu_rescale_centered_only(*da_unsc, R, D, T);
    dl_raw.reset();
    dl_t.reset();
    da_raw.reset();
    da_unsc.reset();

    auto w_q_t = gpu_transpose_padded(*lw.w_q, D, D, D);
    auto gn1_q_raw = gpu_matmul_phys(*gq, *w_q_t, T, D, D);
    auto gn1_q = gpu_rescale_centered_only(*gn1_q_raw, T, D, Q);
    w_q_t.reset();
    gn1_q_raw.reset();

    auto w_k_t = gpu_transpose_padded(*lw.w_k, D, D, D);
    auto gn1_k_raw = gpu_matmul_phys(*gk, *w_k_t, T, D, D);
    auto gn1_k = gpu_rescale_centered_only(*gn1_k_raw, T, D, Q);
    w_k_t.reset();
    gn1_k_raw.reset();

    auto w_v_t = gpu_transpose_padded(*lw.w_v, D, D, D);
    auto gn1_v_raw = gpu_matmul_phys(gv, *w_v_t, T, D, D);
    auto gn1_v = gpu_rescale_centered_only(*gn1_v_raw, T, D, Q);
    w_v_t.reset();
    gn1_v_raw.reset();

    auto gn1_l_raw = gpu_matmul_phys(*dl, lw.eff_a(), T, R, D);
    auto gn1_l = gpu_rescale_centered_only(*gn1_l_raw, T, D, Q);
    dl.reset();
    gn1_l_raw.reset();

    auto gn1 = gpu_add4(*gn1_q, *gn1_k, *gn1_v, *gn1_l);
    gn1_q.reset();
    gn1_k.reset();
    gn1_v.reset();
    gn1_l.reset();

    auto gx_norm = compute_rms_norm_bwd_only(x, *lw.w_g1, *gn1, *fwd.inv1, cfg);
    out.gx = gpu_add2(*gr1, *gx_norm);
    return out;
}

struct HeadCeWitness {
    std::unique_ptr<FrTensor> sel, shifted, neg_sh, d0, d1, e0, e1, exp_v;
    std::unique_ptr<FrTensor> q_prod, rem, rem_sl, p_ce;
    std::unique_ptr<FrTensor> max_v, den_ce, half_ce, parity_ce;
    std::unique_ptr<FrTensor> e_ce, pow2_ce, log_e_ce, m_idx_ce, m_ce, log_m_ce;
    std::unique_ptr<FrTensor> prod_ce, r_ce, r_sl_ce, log_den;
    std::unique_ptr<FrTensor> tgt_prod, tgt_shifted, loss_rows, loss_sum, loss_mean;
    std::unique_ptr<FrTensor> d_logits, d_hf, gh_final;
    std::int64_t loss_mean_q = 0;
};

HeadCeWitness compute_head_ce_from_logits(const UnitProverContext& ctx,
                                          const FrTensor& logits,
                                          const FrTensor& w_lm_head,
                                          const FrTensor& h_final,
                                          const FrTensor& w_gamma_final,
                                          const FrTensor& inv_f,
                                          const std::vector<std::uint32_t>& targets,
                                          const uint* d_targets,
                                          const UnitS2Config& cfg,
                                          bool full_aux,
                                          const FrTensor* w_lm_head_s1 = nullptr) {
    const uint T = cfg.total_tokens();
    const uint V = cfg.vocab_size;
    const uint Vp = unit_next_pow2_u32(V);
    const uint Q = cfg.fixed_point_q;
    const uint QP = cfg.prob_scale_p;
    const std::uint64_t plane_v = static_cast<std::uint64_t>(T) * Vp;

    const std::vector<Fr_t> h_logits = download_fr(logits);
    std::vector<Fr_t> h_sel(plane_v, {0, 0, 0, 0, 0, 0, 0, 0});
    std::vector<Fr_t> h_sh(plane_v, {0, 0, 0, 0, 0, 0, 0, 0});
    std::vector<Fr_t> h_nsh(plane_v, {0, 0, 0, 0, 0, 0, 0, 0});
    std::vector<Fr_t> h_max(T);

    for (uint t = 0; t < T; ++t) {
        const std::size_t row = static_cast<std::size_t>(t) * Vp;
        std::int64_t best = host_fr_to_i64(h_logits[row]);
        uint best_v = 0U;
        for (uint v = 1U; v < V; ++v) {
            const std::int64_t lv = host_fr_to_i64(h_logits[row + v]);
            if (lv > best) {
                best = lv;
                best_v = v;
            }
        }
        h_max[t] = unit_fr_to_fr(unit_fr_from_i64(best));
        h_sel[row + best_v] = Fr_t{1, 0, 0, 0, 0, 0, 0, 0};
        for (uint v = 0; v < V; ++v) {
            const std::int64_t lv = host_fr_to_i64(h_logits[row + v]);
            const std::int64_t sh = lv - best;
            const std::int64_t nsh = -sh;
            if (nsh < 0 || nsh >= 4096LL * 16384LL) {
                throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                                     "HEAD_CE neg_sh out of 4096x16384 domain: " +
                                         std::to_string(nsh));
            }
            h_sh[row + v] = unit_fr_to_fr(unit_fr_from_i64(sh));
            h_nsh[row + v] = unit_fr_to_fr(unit_fr_from_i64(nsh));
        }
    }

    HeadCeWitness w{};
    w.shifted = upload_fr(h_sh);
    w.neg_sh = upload_fr(h_nsh);
    w.d0.reset(new FrTensor(static_cast<uint>(plane_v)));
    w.d1.reset(new FrTensor(static_cast<uint>(plane_v)));

    S2DevMemGuard g_err;
    check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "ce err malloc");
    int* d_err = static_cast<int*>(g_err.ptr);
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "ce err memset");
    s2_vocab_exp_decomp_kernel<<<s2_grid(plane_v), 256>>>(
        w.neg_sh->gpu_data, w.d0->gpu_data, w.d1->gpu_data, T, V, T, Vp, 16384U, d_err);
    check_s2_cuda(cudaGetLastError(), "ce exp_decomp launch");
    check_s2_cuda(cudaDeviceSynchronize(), "ce exp_decomp sync");
    int err = 0;
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "ce exp_decomp err");
    if (err != 0) throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "HEAD_CE exp decomp OOB");

    w.e0.reset(new FrTensor(static_cast<uint>(plane_v)));
    w.e1.reset(new FrTensor(static_cast<uint>(plane_v)));
    s2_lookup_mapping_kernel<<<s2_grid(plane_v), 256>>>(
        w.d0->gpu_data, ctx.pub_exp_lo_4096.gpu_data, w.e0->gpu_data, nullptr,
        T, V, T, Vp, 0, 4096U, d_err);
    s2_lookup_mapping_kernel<<<s2_grid(plane_v), 256>>>(
        w.d1->gpu_data, ctx.pub_exp_hi_16384.gpu_data, w.e1->gpu_data, nullptr,
        T, V, T, Vp, 0, 16384U, d_err);
    check_s2_cuda(cudaGetLastError(), "ce exp lookup launch");
    check_s2_cuda(cudaDeviceSynchronize(), "ce exp lookup sync");
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "ce exp lu err");
    if (err != 0) throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "HEAD_CE exp lookup OOB");

    auto raw_e = gpu_hadamard(*w.e0, *w.e1);
    w.exp_v = gpu_rescale_centered_only(*raw_e, T, V, Q);
    raw_e.reset();

    w.den_ce = gpu_matmul_phys(*w.exp_v, *w.exp_v, T, V, 1U);
    const std::vector<Fr_t> h_den = download_fr(*w.den_ce);
    const UnitPublicTables& tables = UnitPublicTables::get();

    std::vector<Fr_t> h_half(T), h_par(T);
    std::vector<Fr_t> h_ece(T), h_pow2(T), h_loge(T), h_midx(T), h_mce(T), h_logm(T);
    std::vector<Fr_t> h_prod(T), h_rce(T), h_rsl(T), h_logden(T);
    std::vector<Fr_t> h_tgtsh(T), h_lossrow(T);
    std::int64_t loss_sum_i = 0;

    for (uint t = 0; t < T; ++t) {
        const std::int64_t dv = host_fr_to_i64(h_den[t]);
        if (dv < 65536LL || dv >= (1LL << 32)) {
            throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                                 "HEAD_CE den_ce out of [65536, 2^32): " + std::to_string(dv));
        }
        const std::uint64_t du = static_cast<std::uint64_t>(dv);
        h_half[t] = unit_fr_to_fr(fr_from_u64(du >> 1));
        h_par[t] = Fr_t{static_cast<uint>(du & 1ULL), 0, 0, 0, 0, 0, 0, 0};

        // Exact LogDenUniqueMid (matching scripts/s2-real-weight-scan.py)
        uint bit_len = 0U;
        for (std::uint64_t tmp = du; tmp > 0ULL; tmp >>= 1) ++bit_len;
        const uint e = bit_len - 17U;
        if (e > 15U) {
            throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "HEAD_CE log_den e > 15");
        }
        const std::uint64_t pow2 = 1ULL << e;
        const std::uint64_t shift = e + 1U;
        const std::uint64_t m = du >> shift;
        const std::uint64_t r = du - (m << shift);
        if (m < 32768ULL || m > 65535ULL || r >= (2ULL * pow2)) {
            throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "HEAD_CE log_den decomp invariant failed");
        }
        const std::uint64_t m_idx = m - 32768ULL;
        const std::int64_t log_e = tables.log_exp_16[e];
        const std::int64_t log_m = tables.log_mant_mid_32768[m_idx];
        const std::int64_t log_d = log_e + log_m;
        const std::uint64_t prod = pow2 * m;
        const std::uint64_t r_sl = (2ULL * pow2 - 1ULL) - r;

        const std::int64_t tgt_sh =
            host_fr_to_i64(h_sh[static_cast<std::size_t>(t) * Vp + targets[t]]);
        const std::int64_t lrow = log_d - tgt_sh;
        loss_sum_i += lrow;

        h_ece[t] = Fr_t{e, 0, 0, 0, 0, 0, 0, 0};
        h_pow2[t] = unit_fr_to_fr(fr_from_u64(pow2));
        h_loge[t] = unit_fr_to_fr(unit_fr_from_i64(log_e));
        h_midx[t] = unit_fr_to_fr(fr_from_u64(m_idx));
        h_mce[t] = unit_fr_to_fr(fr_from_u64(m));
        h_logm[t] = unit_fr_to_fr(unit_fr_from_i64(log_m));
        h_prod[t] = unit_fr_to_fr(fr_from_u64(prod));
        h_rce[t] = unit_fr_to_fr(fr_from_u64(r));
        h_rsl[t] = unit_fr_to_fr(fr_from_u64(r_sl));
        h_logden[t] = unit_fr_to_fr(unit_fr_from_i64(log_d));
        h_tgtsh[t] = unit_fr_to_fr(unit_fr_from_i64(tgt_sh));
        h_lossrow[t] = unit_fr_to_fr(unit_fr_from_i64(lrow));
    }

    w.loss_mean_q = host_centered_div(loss_sum_i, static_cast<std::int64_t>(T));
    const Fr_t zero_fr{0, 0, 0, 0, 0, 0, 0, 0};
    const std::vector<Fr_t> h_lsum = {
        unit_fr_to_fr(unit_fr_from_i64(loss_sum_i)), zero_fr};
    const std::vector<Fr_t> h_lmean = {
        unit_fr_to_fr(unit_fr_from_i64(w.loss_mean_q)), zero_fr};

    w.half_ce = upload_fr(h_half);
    w.p_ce.reset(new FrTensor(static_cast<uint>(plane_v)));
    if (full_aux) {
        w.q_prod.reset(new FrTensor(static_cast<uint>(plane_v)));
        w.rem.reset(new FrTensor(static_cast<uint>(plane_v)));
        w.rem_sl.reset(new FrTensor(static_cast<uint>(plane_v)));
    }
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "ce div err memset");
    s2_softmax_div_kernel<<<s2_grid(plane_v), 256>>>(
        w.exp_v->gpu_data, w.den_ce->gpu_data, w.half_ce->gpu_data,
        w.p_ce->gpu_data,
        full_aux ? w.q_prod->gpu_data : nullptr,
        full_aux ? w.rem->gpu_data : nullptr,
        full_aux ? w.rem_sl->gpu_data : nullptr,
        T, V, T, Vp, QP, d_err);
    check_s2_cuda(cudaGetLastError(), "ce div launch");
    check_s2_cuda(cudaDeviceSynchronize(), "ce div sync");
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "ce div err");
    if (err != 0) throw UnitProofError("ERR_BOUNDS", "HEAD_CE softmax_div failed");

    w.d_logits.reset(new FrTensor(static_cast<uint>(plane_v)));
    if (full_aux) w.tgt_prod.reset(new FrTensor(static_cast<uint>(plane_v)));
    s2_vocab_tgt_and_dlogits_kernel<<<s2_grid(plane_v), 256>>>(
        w.shifted->gpu_data, w.p_ce->gpu_data, d_targets,
        full_aux ? w.tgt_prod->gpu_data : nullptr,
        w.d_logits->gpu_data, T, V, Vp, QP);
    check_s2_cuda(cudaGetLastError(), "ce dlogits launch");
    check_s2_cuda(cudaDeviceSynchronize(), "ce dlogits sync");

    w.loss_mean = upload_fr(h_lmean);
    if (full_aux) {
        w.sel = upload_fr(h_sel);
        w.max_v = upload_fr(h_max);
        w.parity_ce = upload_fr(h_par);
        w.e_ce = upload_fr(h_ece);
        w.pow2_ce = upload_fr(h_pow2);
        w.log_e_ce = upload_fr(h_loge);
        w.m_idx_ce = upload_fr(h_midx);
        w.m_ce = upload_fr(h_mce);
        w.log_m_ce = upload_fr(h_logm);
        w.prod_ce = upload_fr(h_prod);
        w.r_ce = upload_fr(h_rce);
        w.r_sl_ce = upload_fr(h_rsl);
        w.log_den = upload_fr(h_logden);
        w.tgt_shifted = upload_fr(h_tgtsh);
        w.loss_rows = upload_fr(h_lossrow);
        w.loss_sum = upload_fr(h_lsum);
    } else {
        // Free big vocab tensors immediately before d_logits @ W_LM_HEAD in Pass 1.
        w.shifted.reset();
        w.neg_sh.reset();
        w.d0.reset();
        w.d1.reset();
        w.e0.reset();
        w.e1.reset();
        w.exp_v.reset();
        w.p_ce.reset();
        w.den_ce.reset();
        w.half_ce.reset();

        std::unique_ptr<FrTensor> d_hf_raw;
        if (w_lm_head_s1 != nullptr && cfg.vocab_sharded2()) {
            const uint V0 = cfg.vocab_shard0_rows();
            const uint V1 = cfg.vocab_shard1_rows();
            auto dl_s0 = extract_vocab_shard_cols_gpu(*w.d_logits, T, Vp, 0U, V0);
            auto dl_s1 = extract_vocab_shard_cols_gpu(*w.d_logits, T, Vp, V0, V1);
            w.d_logits.reset();
            auto p0 = gpu_matmul_phys(*dl_s0, w_lm_head, T, V0, cfg.hidden_dim);
            dl_s0.reset();
            auto p1 = gpu_matmul_phys(*dl_s1, *w_lm_head_s1, T, V1, cfg.hidden_dim);
            dl_s1.reset();
            d_hf_raw = gpu_add2(*p0, *p1);
        } else {
            d_hf_raw = gpu_matmul_phys(*w.d_logits, w_lm_head, T, V, cfg.hidden_dim);
            w.d_logits.reset();
        }
        w.d_hf = gpu_rescale_centered_only(*d_hf_raw, T, cfg.hidden_dim, QP);
        d_hf_raw.reset();
        w.gh_final = compute_rms_norm_bwd_only(h_final, w_gamma_final, *w.d_hf, inv_f, cfg);
        w.d_hf.reset();
    }
    return w;
}

// ---- Rescale, Radix16, & Lookup Auxiliary Witness Builders ----

struct RescaleAux1Limb {
    std::unique_ptr<FrTensor> quot, rem, rem_mult, q_limbs, ql_mult;
};

RescaleAux1Limb compute_rescale_1limb_aux(const FrTensor& in_phys,
                                          uint M,
                                          uint N,
                                          uint scale_s,
                                          bool compute_quot) {
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t plane = static_cast<std::uint64_t>(Mp) * Np;
    const std::uint64_t rem_qd = std::max<std::uint64_t>(plane, scale_s);
    const std::uint64_t ql_qd = std::max<std::uint64_t>(4ULL * plane, 65536ULL);

    RescaleAux1Limb out{};
    if (compute_quot) out.quot.reset(new FrTensor(static_cast<uint>(plane)));
    out.rem.reset(new FrTensor(static_cast<uint>(plane)));
    out.q_limbs.reset(new FrTensor(static_cast<uint>(4ULL * plane)));

    S2DevMemGuard g_rem, g_ql, g_err;
    check_s2_cuda(cudaMalloc(&g_rem.ptr, sizeof(uint) * scale_s), "rs1 rem_cnt malloc");
    check_s2_cuda(cudaMalloc(&g_ql.ptr, sizeof(uint) * 65536U), "rs1 ql_cnt malloc");
    check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "rs1 err malloc");
    uint* d_rem = static_cast<uint*>(g_rem.ptr);
    uint* d_ql = static_cast<uint*>(g_ql.ptr);
    int* d_err = static_cast<int*>(g_err.ptr);
    check_s2_cuda(cudaMemset(d_rem, 0, sizeof(uint) * scale_s), "rs1 rem memset");
    check_s2_cuda(cudaMemset(d_ql, 0, sizeof(uint) * 65536U), "rs1 ql memset");
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "rs1 err memset");

    s2_rescale_1limb_decomp_kernel<<<s2_grid(plane), 256>>>(
        in_phys.gpu_data, compute_quot ? out.quot->gpu_data : nullptr,
        out.rem->gpu_data, out.q_limbs->gpu_data, d_rem, d_ql,
        M, N, Mp, Np, static_cast<std::int64_t>(scale_s), d_err);
    check_s2_cuda(cudaGetLastError(), "rs1 decomp launch");
    check_s2_cuda(cudaDeviceSynchronize(), "rs1 decomp sync");
    int err = 0;
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "rs1 err");
    if (err != 0) throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "rs1 decomp failed");

    const std::uint64_t rem_pad = rem_qd - static_cast<std::uint64_t>(M) * N;
    if (rem_pad > 0ULL) {
        s2_add_u32_at_kernel<<<1, 1>>>(d_rem, scale_s >> 1, static_cast<uint>(rem_pad));
    }
    const std::uint64_t ql_pad = ql_qd - 4ULL * plane;
    if (ql_pad > 0ULL) {
        s2_add_u32_at_kernel<<<1, 1>>>(d_ql, 0U, static_cast<uint>(ql_pad));
    }
    out.rem_mult.reset(new FrTensor(scale_s));
    out.ql_mult.reset(new FrTensor(65536U));
    s2_counts_to_fr_kernel<<<s2_grid(scale_s), 256>>>(d_rem, out.rem_mult->gpu_data, scale_s);
    s2_counts_to_fr_kernel<<<s2_grid(65536U), 256>>>(d_ql, out.ql_mult->gpu_data, 65536U);
    check_s2_cuda(cudaGetLastError(), "rs1 counts launch");
    check_s2_cuda(cudaDeviceSynchronize(), "rs1 counts sync");
    return out;
}

struct RescaleAux2Limb {
    std::unique_ptr<FrTensor> quot, rem, r_lo, r_hi, r_lo_mult, r_hi_mult, q_limbs, ql_mult;
};

RescaleAux2Limb compute_rescale_2limb_aux(const FrTensor& in_phys,
                                          uint M,
                                          uint N,
                                          bool compute_quot) {
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t plane = static_cast<std::uint64_t>(Mp) * Np;
    const std::uint64_t rlo_qd = std::max<std::uint64_t>(plane, 65536ULL);
    const std::uint64_t rhi_qd = std::max<std::uint64_t>(plane, 16ULL);
    const std::uint64_t ql_qd = std::max<std::uint64_t>(4ULL * plane, 65536ULL);

    RescaleAux2Limb out{};
    if (compute_quot) out.quot.reset(new FrTensor(static_cast<uint>(plane)));
    out.rem.reset(new FrTensor(static_cast<uint>(plane)));
    out.r_lo.reset(new FrTensor(static_cast<uint>(plane)));
    out.r_hi.reset(new FrTensor(static_cast<uint>(plane)));
    out.q_limbs.reset(new FrTensor(static_cast<uint>(4ULL * plane)));

    S2DevMemGuard g_rlo, g_rhi, g_ql, g_err;
    check_s2_cuda(cudaMalloc(&g_rlo.ptr, sizeof(uint) * 65536U), "rs2 rlo malloc");
    check_s2_cuda(cudaMalloc(&g_rhi.ptr, sizeof(uint) * 16U), "rs2 rhi malloc");
    check_s2_cuda(cudaMalloc(&g_ql.ptr, sizeof(uint) * 65536U), "rs2 ql malloc");
    check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "rs2 err malloc");
    uint* d_rlo = static_cast<uint*>(g_rlo.ptr);
    uint* d_rhi = static_cast<uint*>(g_rhi.ptr);
    uint* d_ql = static_cast<uint*>(g_ql.ptr);
    int* d_err = static_cast<int*>(g_err.ptr);
    check_s2_cuda(cudaMemset(d_rlo, 0, sizeof(uint) * 65536U), "rs2 rlo memset");
    check_s2_cuda(cudaMemset(d_rhi, 0, sizeof(uint) * 16U), "rs2 rhi memset");
    check_s2_cuda(cudaMemset(d_ql, 0, sizeof(uint) * 65536U), "rs2 ql memset");
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "rs2 err memset");

    s2_rescale_2limb_decomp_kernel<<<s2_grid(plane), 256>>>(
        in_phys.gpu_data, compute_quot ? out.quot->gpu_data : nullptr,
        out.rem->gpu_data, out.r_lo->gpu_data, out.r_hi->gpu_data,
        out.q_limbs->gpu_data, d_rlo, d_rhi, d_ql, M, N, Mp, Np, d_err);
    check_s2_cuda(cudaGetLastError(), "rs2 decomp launch");
    check_s2_cuda(cudaDeviceSynchronize(), "rs2 decomp sync");
    int err = 0;
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "rs2 err");
    if (err != 0) throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "rs2 decomp failed");

    const std::uint64_t rlo_pad = rlo_qd - static_cast<std::uint64_t>(M) * N;
    if (rlo_pad > 0ULL) s2_add_u32_at_kernel<<<1, 1>>>(d_rlo, 0U, static_cast<uint>(rlo_pad));
    const std::uint64_t rhi_pad = rhi_qd - static_cast<std::uint64_t>(M) * N;
    if (rhi_pad > 0ULL) s2_add_u32_at_kernel<<<1, 1>>>(d_rhi, 0U, static_cast<uint>(rhi_pad));
    const std::uint64_t ql_pad = ql_qd - 4ULL * plane;
    if (ql_pad > 0ULL) s2_add_u32_at_kernel<<<1, 1>>>(d_ql, 0U, static_cast<uint>(ql_pad));

    out.r_lo_mult.reset(new FrTensor(65536U));
    out.r_hi_mult.reset(new FrTensor(16U));
    out.ql_mult.reset(new FrTensor(65536U));
    s2_counts_to_fr_kernel<<<s2_grid(65536U), 256>>>(d_rlo, out.r_lo_mult->gpu_data, 65536U);
    s2_counts_to_fr_kernel<<<s2_grid(16U), 256>>>(d_rhi, out.r_hi_mult->gpu_data, 16U);
    s2_counts_to_fr_kernel<<<s2_grid(65536U), 256>>>(d_ql, out.ql_mult->gpu_data, 65536U);
    check_s2_cuda(cudaGetLastError(), "rs2 counts launch");
    check_s2_cuda(cudaDeviceSynchronize(), "rs2 counts sync");
    return out;
}

std::pair<std::unique_ptr<FrTensor>, std::unique_ptr<FrTensor>> compute_radix16_aux(
    const FrTensor& val_phys,
    uint M,
    uint N,
    uint L) {
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t plane = static_cast<std::uint64_t>(Mp) * Np;
    const std::uint64_t total_limbs = static_cast<std::uint64_t>(L) * plane;
    const std::uint64_t qd = std::max<std::uint64_t>(total_limbs, 65536ULL);

    std::unique_ptr<FrTensor> limbs(new FrTensor(static_cast<uint>(total_limbs)));
    S2DevMemGuard g_cnt, g_err;
    check_s2_cuda(cudaMalloc(&g_cnt.ptr, sizeof(uint) * 65536U), "r16 cnt malloc");
    check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "r16 err malloc");
    uint* d_cnt = static_cast<uint*>(g_cnt.ptr);
    int* d_err = static_cast<int*>(g_err.ptr);
    check_s2_cuda(cudaMemset(d_cnt, 0, sizeof(uint) * 65536U), "r16 cnt memset");
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "r16 err memset");

    s2_radix16_decomp_kernel<<<s2_grid(plane), 256>>>(
        val_phys.gpu_data, limbs->gpu_data, d_cnt, M, N, Mp, Np, L, d_err);
    check_s2_cuda(cudaGetLastError(), "r16 decomp launch");
    check_s2_cuda(cudaDeviceSynchronize(), "r16 decomp sync");
    int err = 0;
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "r16 err");
    if (err != 0) throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "radix16 out of range");

    const std::uint64_t pad = qd - total_limbs;
    if (pad > 0ULL) s2_add_u32_at_kernel<<<1, 1>>>(d_cnt, 0U, static_cast<uint>(pad));
    std::unique_ptr<FrTensor> mult(new FrTensor(65536U));
    s2_counts_to_fr_kernel<<<s2_grid(65536U), 256>>>(d_cnt, mult->gpu_data, 65536U);
    check_s2_cuda(cudaGetLastError(), "r16 counts launch");
    check_s2_cuda(cudaDeviceSynchronize(), "r16 counts sync");
    return {std::move(limbs), std::move(mult)};
}

std::unique_ptr<FrTensor> compute_lookup_range_mult(const FrTensor& q_phys,
                                                    uint M,
                                                    uint N,
                                                    std::int32_t low,
                                                    uint table_N) {
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t plane = static_cast<std::uint64_t>(Mp) * Np;
    const std::uint64_t qd = std::max<std::uint64_t>(plane, table_N);

    S2DevMemGuard g_cnt, g_err;
    check_s2_cuda(cudaMalloc(&g_cnt.ptr, sizeof(uint) * table_N), "lr cnt malloc");
    check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "lr err malloc");
    uint* d_cnt = static_cast<uint*>(g_cnt.ptr);
    int* d_err = static_cast<int*>(g_err.ptr);
    check_s2_cuda(cudaMemset(d_cnt, 0, sizeof(uint) * table_N), "lr cnt memset");
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "lr err memset");

    s2_lookup_range_count_kernel<<<s2_grid(plane), 256>>>(
        q_phys.gpu_data, d_cnt, M, N, Mp, Np, low, table_N, d_err);
    check_s2_cuda(cudaGetLastError(), "lr count launch");
    check_s2_cuda(cudaDeviceSynchronize(), "lr count sync");
    int err = 0;
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "lr err");
    if (err != 0) throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "lookup_range OOB");

    const std::uint64_t pad = qd - static_cast<std::uint64_t>(M) * N;
    if (pad > 0ULL) {
        s2_add_u32_at_kernel<<<1, 1>>>(d_cnt, static_cast<uint>(-low), static_cast<uint>(pad));
    }
    std::unique_ptr<FrTensor> mult(new FrTensor(table_N));
    s2_counts_to_fr_kernel<<<s2_grid(table_N), 256>>>(d_cnt, mult->gpu_data, table_N);
    check_s2_cuda(cudaGetLastError(), "lr counts launch");
    check_s2_cuda(cudaDeviceSynchronize(), "lr counts sync");
    return mult;
}

std::unique_ptr<FrTensor> compute_lookup_mapping_mult(const UnitProverContext& ctx,
                                                      const FrTensor& in_phys,
                                                      uint M,
                                                      uint N,
                                                      std::uint16_t table_id,
                                                      FrTensor* optional_out_phys) {
    const UnitPublicTables& tables = UnitPublicTables::get();
    const uint table_N = tables.table_size(table_id);
    const std::int32_t low = tables.table_low(table_id);
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t plane = static_cast<std::uint64_t>(Mp) * Np;
    const std::uint64_t qd = std::max<std::uint64_t>(plane, table_N);

    S2DevMemGuard g_cnt, g_err;
    check_s2_cuda(cudaMalloc(&g_cnt.ptr, sizeof(uint) * table_N), "lm cnt malloc");
    check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "lm err malloc");
    uint* d_cnt = static_cast<uint*>(g_cnt.ptr);
    int* d_err = static_cast<int*>(g_err.ptr);
    check_s2_cuda(cudaMemset(d_cnt, 0, sizeof(uint) * table_N), "lm cnt memset");
    check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "lm err memset");

    const FrTensor& dev_M = ctx.pub_table_gpu(table_id);
    s2_lookup_mapping_kernel<<<s2_grid(plane), 256>>>(
        in_phys.gpu_data, dev_M.gpu_data,
        optional_out_phys ? optional_out_phys->gpu_data : nullptr,
        d_cnt, M, N, Mp, Np, low, table_N, d_err);
    check_s2_cuda(cudaGetLastError(), "lm count launch");
    check_s2_cuda(cudaDeviceSynchronize(), "lm count sync");
    int err = 0;
    check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "lm err");
    if (err != 0) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "lookup_mapping OOB for table_id=" + std::to_string(table_id));
    }

    // Padding cells (both Padded2D padding outside (M,N) and flat tail [Mp*Np, qd))
    // map via VIEW_CONST_PAD to (table_low, M[0]), which is table index 0.
    const std::uint64_t pad = qd - static_cast<std::uint64_t>(M) * N;
    if (pad > 0ULL) {
        s2_add_u32_at_kernel<<<1, 1>>>(d_cnt, 0U, static_cast<uint>(pad));
    }
    std::unique_ptr<FrTensor> mult(new FrTensor(table_N));
    s2_counts_to_fr_kernel<<<s2_grid(table_N), 256>>>(d_cnt, mult->gpu_data, table_N);
    check_s2_cuda(cudaGetLastError(), "lm counts launch");
    check_s2_cuda(cudaDeviceSynchronize(), "lm counts sync");
    return mult;
}

// ---- Streaming Stage-Isolated v1.1 Prover Backend ----

class S2StreamingProverBackend : public UnitProverBackend {
   public:
    S2StreamingProverBackend(const UnitProverContext& ctx,
                             const UnitS2Config& cfg,
                             const UnitRopeTables& rope_cpu,
                             const FrTensor& rope_cos_gpu,
                             const FrTensor& rope_sin_gpu,
                             const std::vector<std::uint32_t>& token_ids,
                             const std::vector<std::uint32_t>& targets,
                             const uint* d_targets,
                             const std::vector<UnitTensorMeta>& boundary_metas,
                             const std::vector<std::vector<UnitFr>>& boundary_blinders,
                             const std::array<std::uint8_t, 32>& statement_sha256,
                             bool blinded = false,
                             const std::string& blinding_key = std::string(),
                             std::uint64_t step_id = 1ULL,
                             std::uint32_t unit_id = 0U,
                             bool is_v13 = false,
                             UnitTimingBreakdown* timing = nullptr)
        : ctx_(ctx),
          cfg_(cfg),
          eval_ctx_(UnitEvalContext::for_v11(cfg, &rope_cpu, is_v13 ? nullptr : &targets)),
          rope_cos_gpu_(rope_cos_gpu),
          rope_sin_gpu_(rope_sin_gpu),
          token_ids_(token_ids),
          targets_(targets),
          d_targets_(d_targets),
          boundary_metas_(boundary_metas),
          blinded_(blinded),
          is_v13_(is_v13),
          blinding_key_(blinding_key),
          boundary_blinders_(boundary_blinders),
          step_id_(step_id),
          unit_id_(unit_id),
          timing_(timing) {
        if (blinded_ && (blinding_key_.empty() || step_id_ == 0ULL)) {
            throw UnitProofError("ERR_BOUNDS",
                                 "S2StreamingProverBackend blinded mode requires key and step_id >= 1");
        }
        if (is_v13_ && !blinded_) {
            throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                                 "S2StreamingProverBackend v1.3 requires blinded mode");
        }
        if (is_v13_) {
            fs_.absorb("VeriLoRA-Unit-v1.3|statement",
                       statement_sha256.data(), statement_sha256.size());
        } else {
            fs_.absorb("statement.sha256", statement_sha256.data(), statement_sha256.size());
        }
    }

    // Mount a global boundary witness onto GPU for the current stage.
    void mount_boundary(std::uint32_t tid, std::unique_ptr<FrTensor> phys) {
        if (tid >= boundary_metas_.size()) {
            throw UnitProofError("ERR_UNKNOWN_TENSOR_ID", "mount_boundary invalid tid");
        }
        const UnitTensorMeta& m = boundary_metas_[tid];
        const std::uint64_t expected =
            static_cast<std::uint64_t>(m.phys_rows) * static_cast<std::uint64_t>(m.phys_cols);
        if (!phys || static_cast<std::uint64_t>(phys->size) != expected) {
            throw UnitProofError("ERR_BOUNDS", "mount_boundary size mismatch tid=" + std::to_string(tid));
        }
        boundary_witnesses_[tid] = std::move(phys);
    }

    // Emit VLUNIT v1.2 REC_DATASET_ROW_SELECT (0x0E) binding (token_ids, targets) to C_D.
    void emit_dataset_row_select(std::uint32_t seq_idx,
                                 const UnitDatasetCommit& ds,
                                 const std::array<std::uint8_t, 32>& ds_sha,
                                 const std::vector<std::uint32_t>& sample_indices,
                                 const std::string& ds_blinding_key,
                                 std::vector<std::uint8_t>& stream_out) {
        if (!blinded_) {
            throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                                 "REC_DATASET_ROW_SELECT requires VLUNIT v1.2 blinded mode");
        }
        const std::uint32_t B = cfg_.batch_size;
        const std::uint32_t S = cfg_.seq_len;
        if (sample_indices.size() != B || ds.seq_len != S || ds.vocab_size != cfg_.vocab_size) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "dataset row select shape or sample_indices mismatch");
        }
        const bool ds_blinded = (ds.flags & kUnitFlagBlindedCommitments) != 0U;
        if (ds_blinded && ds_blinding_key.empty()) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "blinded VLUDATA requires --dataset-key-file");
        }
        for (std::uint32_t idx : sample_indices) {
            if (idx >= ds.num_samples) {
                throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                     "sample_index out of VLUDATA bounds");
            }
        }

        UnitByteWriter rh;
        rh.write_u16(kRecDatasetRowSelect);
        rh.write_u32(seq_idx);
        fs_.absorb("rec.hdr", rh.buf.data(), rh.buf.size());

        UnitByteWriter mw;
        mw.write_u32(ds.num_samples);
        mw.write_u32(ds.phys_rows);
        mw.write_u32(B);
        mw.write_u32(S);
        mw.write_bytes(ds_sha.data(), ds_sha.size());
        for (std::uint32_t idx : sample_indices) mw.write_u32(idx);
        fs_.absorb("dataset.meta", mw.buf.data(), mw.buf.size());

        const std::uint32_t d_b = unit_log2_pow2(B);
        const std::uint32_t d_c = unit_log2_pow2(2U * S);
        const std::vector<UnitFr> r_b =
            (d_b > 0U) ? fs_.challenge("dataset.r_b", d_b) : std::vector<UnitFr>{};
        const std::vector<UnitFr> r_c = fs_.challenge("dataset.r_c", d_c);
        const std::vector<UnitFr> w_b =
            (B == 1U) ? std::vector<UnitFr>{fr_one()} : unit_mle_weights(r_b);

        const std::uint32_t width = 2U * S;
        std::vector<UnitFr> agg_row(width, fr_zero());
        UnitFr agg_rho = fr_zero();
        for (std::uint32_t b = 0; b < B; ++b) {
            if (ds_blinded) {
                const UnitFr rho_u = unit_prf_fr(
                    ds_blinding_key, "ext-data",
                    unit_prf_ctx_ext_data(ds.dataset_digest, sample_indices[b]));
                agg_rho = fr_add(agg_rho, fr_mul(w_b[b], rho_u));
            }
            for (std::uint32_t t = 0; t < S; ++t) {
                const std::size_t off = static_cast<std::size_t>(b) * S + t;
                agg_row[t] = fr_add(agg_row[t], fr_mul(w_b[b], fr_from_u64(token_ids_[off])));
                agg_row[S + t] =
                    fr_add(agg_row[S + t], fr_mul(w_b[b], fr_from_u64(targets_[off])));
            }
        }

        std::vector<Fr_t> h_agg(width);
        for (std::uint32_t c = 0; c < width; ++c) h_agg[c] = unit_fr_to_fr(agg_row[c]);
        FrTensor d_agg(width, h_agg.data());

        UnitByteWriter target_w;
        static const char kDsTag[] = "dataset.row";
        target_w.write_bytes(kDsTag, sizeof(kDsTag) - 1U);
        target_w.write_bytes(ds_sha.data(), ds_sha.size());

        const UnitIpaProof open_data = unit_ipa_prove_blinded_gpu(
            fs_, blinding_key_, "dataset.open",
            target_w.buf.data(), target_w.buf.size(),
            d_agg, std::vector<UnitFr>{agg_rho}, 1U, width, r_c, {},
            ctx_.G_col, ctx_.U_ipa, ctx_.H_blind);

        UnitByteWriter pw;
        pw.write_bytes(mw.buf.data(), mw.buf.size());
        const std::vector<std::uint8_t> open_wire = unit_ipa_serialize(open_data);
        pw.write_bytes(open_wire.data(), open_wire.size());

        UnitByteWriter fw;
        UnitRecordFrameHeader hdr{};
        hdr.record_type = kRecDatasetRowSelect;
        hdr.record_flags = 0U;
        hdr.seq_idx = seq_idx;
        hdr.payload_len = static_cast<std::uint32_t>(pw.buf.size());
        hdr.serialize(fw);
        fw.write_bytes(pw.buf.data(), pw.buf.size());
        stream_out.insert(stream_out.end(), fw.buf.begin(), fw.buf.end());
    }

    // Emit VLUNIT v1.3 REC_DATASET_ROW_SELECT (0x0E) binding private (tok_idx, tgt_idx) to VLUDATA v2.
    void emit_dataset_row_select_v13(std::uint32_t seq_idx,
                                     const UnitDatasetCommit& ds,
                                     const std::array<std::uint8_t, 32>& ds_sha,
                                     const std::vector<std::uint32_t>& sample_indices,
                                     const std::string& ds_blinding_key,
                                     std::uint32_t tok_idx_tid,
                                     std::uint32_t tgt_idx_tid,
                                     std::vector<std::uint8_t>& stream_out) {
        if (!is_v13_ || !ds.is_v2) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "VLUNIT v1.3 REC_DATASET_ROW_SELECT requires VLUDATA v2");
        }
        const std::uint32_t B = cfg_.batch_size;
        const std::uint32_t S = cfg_.seq_len;
        const std::uint32_t T = B * S;
        if (sample_indices.size() != B || ds.seq_len != S || ds.vocab_size != cfg_.vocab_size ||
            ds_blinding_key.empty()) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "v1.3 dataset row select shape/key/sample_indices mismatch");
        }
        for (std::uint32_t idx : sample_indices) {
            if (idx >= ds.num_samples) {
                throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                     "sample_index out of VLUDATA v2 bounds");
            }
        }

        UnitByteWriter rh;
        rh.write_u16(kRecDatasetRowSelect);
        rh.write_u32(seq_idx);
        fs_.absorb("rec.hdr", rh.buf.data(), rh.buf.size());

        UnitByteWriter mw;
        mw.write_u32(ds.num_samples);
        mw.write_u32(ds.phys_rows);
        mw.write_u32(B);
        mw.write_u32(S);
        mw.write_bytes(ds_sha.data(), ds_sha.size());
        for (std::uint32_t idx : sample_indices) mw.write_u32(idx);
        mw.write_u32(tok_idx_tid);
        mw.write_u32(tgt_idx_tid);
        fs_.absorb("dataset.v13.meta", mw.buf.data(), mw.buf.size());

        const std::uint32_t d_b = unit_log2_pow2(B);
        const std::uint32_t d_s = unit_log2_pow2(S);
        const std::uint32_t d_c = d_s + 1U;
        const std::vector<UnitFr> r_b =
            (d_b > 0U) ? fs_.challenge("dataset.r_b", d_b) : std::vector<UnitFr>{};
        const std::vector<UnitFr> r_c = fs_.challenge("dataset.r_c", d_c);
        const std::vector<UnitFr> w_b =
            (B == 1U) ? std::vector<UnitFr>{fr_one()} : unit_mle_weights(r_b);

        const std::uint32_t width = 2U * S;
        std::vector<UnitFr> agg_row(width, fr_zero());
        UnitFr agg_rho = fr_zero();
        for (std::uint32_t b = 0; b < B; ++b) {
            const UnitFr rho_u = unit_prf_fr(
                ds_blinding_key, "ext-data",
                unit_prf_ctx_ext_data(ds.dataset_digest, sample_indices[b]));
            agg_rho = fr_add(agg_rho, fr_mul(w_b[b], rho_u));
            for (std::uint32_t t = 0; t < S; ++t) {
                const std::size_t off = static_cast<std::size_t>(b) * S + t;
                agg_row[t] = fr_add(agg_row[t], fr_mul(w_b[b], fr_from_u64(token_ids_[off])));
                agg_row[S + t] =
                    fr_add(agg_row[S + t], fr_mul(w_b[b], fr_from_u64(targets_[off])));
            }
        }
        const std::vector<UnitFr> w_c = unit_mle_weights(r_c);
        UnitFr y_D = fr_zero();
        for (std::uint32_t c = 0; c < width; ++c) {
            y_D = fr_add(y_D, fr_mul(agg_row[c], w_c[c]));
        }

        std::vector<UnitFr> p_idx_col;
        p_idx_col.reserve(d_s + d_b);
        p_idx_col.insert(p_idx_col.end(), r_c.begin(),
                         r_c.begin() + static_cast<std::ptrdiff_t>(d_s));
        p_idx_col.insert(p_idx_col.end(), r_b.begin(), r_b.end());

        const UnitFr y_tok = unit_eval_tensor_mle_gpu(witness(tok_idx_tid), 1U, T, p_idx_col, {});
        const UnitFr y_tgt = unit_eval_tensor_mle_gpu(witness(tgt_idx_tid), 1U, T, p_idx_col, {});
        const UnitFr r_hi = r_c[d_s];
        const UnitFr one_minus_rhi = fr_sub(fr_one(), r_hi);
        if (y_D != fr_add(fr_mul(one_minus_rhi, y_tok), fr_mul(r_hi, y_tgt))) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "v1.3 dataset row select prover self-check failed");
        }

        auto mk_sc = [&](const std::string& tag, const UnitFr& val) {
            UnitScalarOpening op{};
            op.value = val;
            op.blinder = unit_zk_nonce_fr(blinding_key_, tag, fs_, 0U);
            op.commit = unit_scalar_commit(val, op.blinder, ctx_.U_ipa, ctx_.H_blind);
            return op;
        };
        const UnitScalarOpening o_yD = mk_sc("dataset.yD", y_D);
        const UnitScalarOpening o_ytok = mk_sc("dataset.ytok", y_tok);
        const UnitScalarOpening o_ytgt = mk_sc("dataset.ytgt", y_tgt);
        const UnitBatchPoK2BaseProof pok = unit_zk_prove_batch_pok2(
            fs_, blinding_key_, "dataset.pok", {o_yD, o_ytok, o_ytgt}, ctx_.U_ipa, ctx_.H_blind);

        std::vector<Fr_t> h_agg(width);
        for (std::uint32_t c = 0; c < width; ++c) h_agg[c] = unit_fr_to_fr(agg_row[c]);
        FrTensor d_agg(width, h_agg.data());

        UnitByteWriter target_w;
        static const char kDsTag[] = "dataset.v13.row";
        target_w.write_bytes(kDsTag, sizeof(kDsTag) - 1U);
        target_w.write_bytes(ds_sha.data(), ds_sha.size());

        UnitIpaProof open_d{}, open_tok{}, open_tgt{};
        {
            UnitScopedTimer t_op(timing_, kCatOpening);
            open_d = unit_ipa_prove_blind_claim_gpu(
                fs_, blinding_key_, "dataset.open.d",
                target_w.buf.data(), target_w.buf.size(),
                d_agg, std::vector<UnitFr>{agg_rho}, 1U, width, r_c, {},
                o_yD.commit, o_yD.blinder, ctx_.G_col, ctx_.U_ipa, ctx_.H_blind);
            const auto vtok48 = view_direct(tok_idx_tid).encode48();
            const auto vtgt48 = view_direct(tgt_idx_tid).encode48();
            open_tok = prove_ipa_blind_claim_registered_bytes(
                "dataset.open.tok", vtok48.data(), vtok48.size(), tok_idx_tid,
                p_idx_col, {}, o_ytok.commit, o_ytok.blinder);
            open_tgt = prove_ipa_blind_claim_registered_bytes(
                "dataset.open.tgt", vtgt48.data(), vtgt48.size(), tgt_idx_tid,
                p_idx_col, {}, o_ytgt.commit, o_ytgt.blinder);
        }

        const UnitFr delta = fr_sub(
            o_yD.blinder,
            fr_add(fr_mul(one_minus_rhi, o_ytok.blinder), fr_mul(r_hi, o_ytgt.blinder)));
        const UnitG1Affine D = g1_msm(
            {o_yD.commit, o_ytok.commit, o_ytgt.commit},
            {fr_one(), fr_neg(one_minus_rhi), fr_neg(r_hi)});
        const UnitSchnorrHProof lin = unit_zk_prove_schnorr_h(
            fs_, blinding_key_, "dataset.lin", D, delta, ctx_.H_blind);

        UnitByteWriter pw;
        pw.write_bytes(mw.buf.data(), mw.buf.size());
        pw.write_g1(o_yD.commit);
        pw.write_g1(o_ytok.commit);
        pw.write_g1(o_ytgt.commit);
        const auto pok_b = pok.serialize();
        pw.write_bytes(pok_b.data(), pok_b.size());
        const auto od_b = unit_ipa_serialize(open_d);
        const auto otok_b = unit_ipa_serialize(open_tok);
        const auto otgt_b = unit_ipa_serialize(open_tgt);
        pw.write_bytes(od_b.data(), od_b.size());
        pw.write_bytes(otok_b.data(), otok_b.size());
        pw.write_bytes(otgt_b.data(), otgt_b.size());
        const auto lin_b = lin.serialize();
        pw.write_bytes(lin_b.data(), lin_b.size());

        UnitByteWriter fw;
        UnitRecordFrameHeader hdr{};
        hdr.record_type = kRecDatasetRowSelect;
        hdr.record_flags = 0U;
        hdr.seq_idx = seq_idx;
        hdr.payload_len = static_cast<std::uint32_t>(pw.buf.size());
        hdr.serialize(fw);
        fw.write_bytes(pw.buf.data(), pw.buf.size());
        stream_out.insert(stream_out.end(), fw.buf.begin(), fw.buf.end());
    }

    // Commit and register a stage-local intermediate tensor (emits REC_COMMIT_TENSOR frame).
    void emit_commit_intermediate(std::uint32_t seq_idx,
                                  const UnitTensorMeta& m,
                                  std::unique_ptr<FrTensor> phys,
                                  std::vector<std::uint8_t>& stream_out) {
        if (m.tensor_id < boundary_metas_.size()) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA", "intermediate tid overlaps boundaries");
        }
        const std::uint64_t expected =
            static_cast<std::uint64_t>(m.phys_rows) * static_cast<std::uint64_t>(m.phys_cols);
        if (!phys || static_cast<std::uint64_t>(phys->size) != expected) {
            throw UnitProofError("ERR_BOUNDS",
                                 "intermediate tensor size mismatch tid=" + std::to_string(m.tensor_id));
        }
        UnitTensorDecl decl{};
        decl.meta = m;
        std::vector<UnitFr> row_blinders;
        {
            UnitScopedTimer t_cm(timing_, kCatCommit);
            if (blinded_) {
                const auto key = tensor_row_key(blinding_key_,
                    "row-inter|" + unit_prf_ctx_row_inter(step_id_, unit_id_, m.tensor_id, 0),
                    *phys, m.phys_rows, m.phys_cols);
                row_blinders = unit_derive_inter_blinders(key, step_id_, unit_id_, m.tensor_id, m.phys_rows);
                decl.row_commitments = unit_commit_rows_blinded_gpu(
                    ctx_.G_col, ctx_.H_blind, *phys, row_blinders, m.phys_rows, m.phys_cols);
            } else {
                decl.row_commitments = unit_commit_rows_gpu(
                    ctx_.G_col, *phys, m.phys_rows, m.phys_cols);
            }
        }
        decl.validate(m.layer_idx, false);

        UnitByteWriter pw;
        decl.serialize(pw);

        UnitByteWriter fw;
        UnitRecordFrameHeader hdr{};
        hdr.record_type = kRecCommitTensor;
        hdr.record_flags = 0U;
        hdr.seq_idx = seq_idx;
        hdr.payload_len = static_cast<std::uint32_t>(pw.buf.size());
        hdr.serialize(fw);
        fw.write_bytes(pw.buf.data(), pw.buf.size());

        {
            UnitScopedTimer t_h(timing_, kCatHash);
            UnitByteWriter rh;
            rh.write_u16(kRecCommitTensor);
            rh.write_u32(seq_idx);
            fs_.absorb("rec.hdr", rh.buf.data(), rh.buf.size());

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
        }

        stream_out.insert(stream_out.end(), fw.buf.begin(), fw.buf.end());
        LocalSlot slot{};
        slot.meta = m;
        slot.witness = std::move(phys);
        slot.row_blinders = std::move(row_blinders);
        local_slots_[m.tensor_id] = std::move(slot);
    }

    void release_local_witness(std::uint32_t tid) {
        auto it = local_slots_.find(tid);
        if (it != local_slots_.end()) {
            it->second.witness.reset();
            it->second.row_blinders.clear();
        }
    }

    // Clear ALL stage-local metadata/witnesses and mounted boundary GPU tensors!
    void clear_stage() {
        local_slots_.clear();
        boundary_witnesses_.clear();
    }

    void absorb_summary_record_count(std::uint32_t total_records) {
        UnitByteWriter w;
        w.write_u32(total_records);
        fs_.absorb("summary.record_count", w.buf.data(), w.buf.size());
    }

    const UnitTranscript& transcript() const noexcept { return fs_; }

    // UnitProverBackend overrides
    const UnitProverContext& ctx() const override { return ctx_; }
    std::uint32_t batch_size() const override { return cfg_.batch_size; }
    const UnitEvalContext& eval_ctx() const override { return eval_ctx_; }
    const FrTensor& rope_cos_gpu() const override { return rope_cos_gpu_; }
    const FrTensor& rope_sin_gpu() const override { return rope_sin_gpu_; }
    const std::uint32_t* targets_gpu() const override { return d_targets_; }
    const std::vector<std::uint32_t>* token_ids_host() const override { return &token_ids_; }
    bool is_zk_masked() const override { return is_v13_; }
    const std::string& blinding_key() const override { return blinding_key_; }
    UnitTranscript& transcript_mut() override { return fs_; }
    UnitTimingBreakdown* timing() const override { return timing_; }

    const UnitTensorMeta& meta(std::uint32_t tid) const override {
        if (tid < boundary_metas_.size()) return boundary_metas_[tid];
        auto it = local_slots_.find(tid);
        if (it == local_slots_.end()) {
            throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                                 "S2 prover missing meta for tid=" + std::to_string(tid));
        }
        return it->second.meta;
    }

    const FrTensor& witness(std::uint32_t tid) const override {
        if (tid < boundary_metas_.size()) {
            auto it = boundary_witnesses_.find(tid);
            if (it == boundary_witnesses_.end() || !it->second) {
                throw UnitProofError("ERR_BOUNDS",
                                     "S2 prover unmounted boundary tid=" + std::to_string(tid));
            }
            return *it->second;
        }
        auto it = local_slots_.find(tid);
        if (it == local_slots_.end() || !it->second.witness) {
            throw UnitProofError("ERR_BOUNDS",
                                 "S2 prover missing/released local witness tid=" +
                                     std::to_string(tid));
        }
        return *it->second.witness;
    }

    void absorb(const std::string& tag, const std::uint8_t* data, std::size_t len) override {
        fs_.absorb(tag, data, len);
    }
    void absorb_fr(const std::string& tag, const UnitFr& value) override {
        fs_.absorb_fr(tag, value);
    }
    void absorb_fr_vec(const std::string& tag, const std::vector<UnitFr>& values) override {
        fs_.absorb_fr_vec(tag, values);
    }
    void absorb_g1_aff96(const std::string& tag, const UnitG1Affine& pt) override {
        fs_.absorb_g1_aff96(tag, pt);
    }
    std::vector<UnitFr> challenge(const std::string& tag, std::size_t count) override {
        return fs_.challenge(tag, count);
    }
    UnitFr challenge_one(const std::string& tag) override {
        return fs_.challenge_one(tag);
    }
    const std::vector<UnitFr>* tensor_blinders(std::uint32_t tid) const override {
        if (!blinded_) return nullptr;
        if (tid < boundary_metas_.size()) {
            if (boundary_blinders_.at(tid).size() != boundary_metas_[tid].phys_rows) {
                throw UnitProofError("ERR_BOUNDS",
                                     "S2 prover missing boundary blinders tid=" +
                                         std::to_string(tid));
            }
            return &boundary_blinders_[tid];
        }
        auto it = local_slots_.find(tid);
        if (it == local_slots_.end() || it->second.row_blinders.empty()) {
            throw UnitProofError("ERR_BOUNDS",
                                 "S2 prover missing local blinders tid=" +
                                     std::to_string(tid));
        }
        return &it->second.row_blinders;
    }

    std::vector<UnitG1Affine> commit_inline_rows(
        std::uint32_t seq_idx,
        std::uint32_t sub_id,
        const FrTensor& phys_tensor,
        uint phys_rows,
        uint phys_cols,
        std::vector<UnitFr>* blinders_out) const override {
        if (!blinded_) {
            if (blinders_out) blinders_out->clear();
            return unit_commit_rows_gpu(ctx_.G_col, phys_tensor, phys_rows, phys_cols);
        }
        const auto key = tensor_row_key(blinding_key_, "row-inline-inv|" +
            unit_prf_ctx_row_inline_inv(step_id_, unit_id_, seq_idx, sub_id, 0), phys_tensor, phys_rows, phys_cols);
        std::vector<UnitFr> rb = unit_derive_inline_inv_blinders(
            key, step_id_, unit_id_, seq_idx, sub_id, phys_rows);
        std::vector<UnitG1Affine> rows = unit_commit_rows_blinded_gpu(
            ctx_.G_col, ctx_.H_blind, phys_tensor, rb, phys_rows, phys_cols);
        if (blinders_out) *blinders_out = std::move(rb);
        return rows;
    }

    UnitIpaProof prove_ipa_registered(const std::string& prefix,
                                      const UnitTensorView& view,
                                      const std::vector<UnitFr>& p_col,
                                      const std::vector<UnitFr>& p_row) override {
        const UnitTensorMeta& m = meta(view.tensor_id);
        const FrTensor& w = witness(view.tensor_id);
        const auto v48 = view.encode48();
        if (blinded_) {
            const std::vector<UnitFr>* rb = tensor_blinders(view.tensor_id);
            return unit_ipa_prove_blinded_gpu(fs_, blinding_key_, prefix,
                                              v48.data(), v48.size(), w, *rb,
                                              m.phys_rows, m.phys_cols, p_col, p_row,
                                              ctx_.G_col, ctx_.U_ipa, ctx_.H_blind);
        }
        return unit_ipa_prove_gpu(fs_, prefix, v48.data(), v48.size(), w,
                                  m.phys_rows, m.phys_cols, p_col, p_row,
                                  ctx_.G_col, ctx_.U_ipa);
    }
    UnitIpaProof prove_ipa_inline(const std::string& prefix,
                                  const std::uint8_t* target_bytes,
                                  std::size_t target_len,
                                  const FrTensor& phys_tensor,
                                  uint phys_rows,
                                  uint phys_cols,
                                  const std::vector<UnitFr>& p_col,
                                  const std::vector<UnitFr>& p_row) override {
        if (blinded_) {
            throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                                 "unblinded prove_ipa_inline called in VLUNIT v1.2 blinded mode");
        }
        return unit_ipa_prove_gpu(fs_, prefix, target_bytes, target_len, phys_tensor,
                                  phys_rows, phys_cols, p_col, p_row,
                                  ctx_.G_col, ctx_.U_ipa);
    }
    UnitIpaProof prove_ipa_inline_blinded(const std::string& prefix,
                                          const std::uint8_t* target_bytes,
                                          std::size_t target_len,
                                          const FrTensor& phys_tensor,
                                          const std::vector<UnitFr>& row_blinders,
                                          uint phys_rows,
                                          uint phys_cols,
                                          const std::vector<UnitFr>& p_col,
                                          const std::vector<UnitFr>& p_row) override {
        if (!blinded_) {
            return prove_ipa_inline(prefix, target_bytes, target_len, phys_tensor,
                                    phys_rows, phys_cols, p_col, p_row);
        }
        return unit_ipa_prove_blinded_gpu(fs_, blinding_key_, prefix,
                                          target_bytes, target_len, phys_tensor, row_blinders,
                                          phys_rows, phys_cols, p_col, p_row,
                                          ctx_.G_col, ctx_.U_ipa, ctx_.H_blind);
    }

   private:
    struct LocalSlot {
        UnitTensorMeta meta{};
        std::unique_ptr<FrTensor> witness;
        std::vector<UnitFr> row_blinders;
    };

    const UnitProverContext& ctx_;
    UnitS2Config cfg_;
    UnitEvalContext eval_ctx_;
    const FrTensor& rope_cos_gpu_;
    const FrTensor& rope_sin_gpu_;
    const std::vector<std::uint32_t>& token_ids_;
    const std::vector<std::uint32_t>& targets_;
    const uint* d_targets_ = nullptr;
    std::vector<UnitTensorMeta> boundary_metas_;
    bool blinded_ = false;
    bool is_v13_ = false;
    std::string blinding_key_;
    const std::vector<std::vector<UnitFr>>& boundary_blinders_;
    std::uint64_t step_id_ = 1ULL;
    std::uint32_t unit_id_ = 0U;
    UnitTimingBreakdown* timing_ = nullptr;
    UnitTranscript fs_;
    std::unordered_map<std::uint32_t, std::unique_ptr<FrTensor>> boundary_witnesses_;
    std::unordered_map<std::uint32_t, LocalSlot> local_slots_;
};

// Schedule-locked stage executor: guarantees 1-to-1 lockstep alignment with `UnitS2StageSchedule`.
class S2StageExecutor {
   public:
    S2StageExecutor(S2StreamingProverBackend& backend,
                    const UnitS2StageSchedule& stg,
                    std::vector<std::uint8_t>& out_stream)
        : backend_(backend), stg_(stg), out_(out_stream) {}

    void prove_dataset_row_select(const UnitDatasetCommit& ds,
                                  const std::array<std::uint8_t, 32>& ds_sha,
                                  const std::vector<std::uint32_t>& sample_indices,
                                  const std::string& ds_blinding_key) {
        const UnitScheduledRecord& srec = next_expect(kRecDatasetRowSelect);
        if (backend_.is_zk_masked()) {
            backend_.emit_dataset_row_select_v13(
                srec.seq_idx, ds, ds_sha, sample_indices, ds_blinding_key,
                srec.ds_tok_idx_tid, srec.ds_tgt_idx_tid, out_);
        } else {
            backend_.emit_dataset_row_select(
                srec.seq_idx, ds, ds_sha, sample_indices, ds_blinding_key, out_);
        }
    }

    std::uint32_t commit_next(std::unique_ptr<FrTensor> phys) {
        const UnitScheduledRecord& srec = next_expect(kRecCommitTensor);
        backend_.emit_commit_intermediate(srec.seq_idx, srec.commit_meta, std::move(phys), out_);
        return srec.commit_meta.tensor_id;
    }

    std::uint32_t commit_zp_next(std::unique_ptr<FrTensor> phys) {
        const UnitScheduledRecord& srec = next_expect(kRecCommitTensor);
        const UnitTensorMeta m = srec.commit_meta;
        backend_.emit_commit_intermediate(srec.seq_idx, m, std::move(phys), out_);
        if (m.logical_rows < m.phys_rows || m.logical_cols < m.phys_cols) {
            prove_next(kRecMaskZero);
        }
        return m.tensor_id;
    }

    void prove_next(std::uint16_t expected_type) {
        const UnitScheduledRecord& srec = next_expect(expected_type);
        unit_prove_scheduled_relation_gpu(backend_, srec, out_);
    }

    void prove_lookup_range(std::uint32_t q_tid, std::int32_t low, uint table_N) {
        const UnitTensorMeta& qm = backend_.meta(q_tid);
        auto mult = compute_lookup_range_mult(
            backend_.witness(q_tid), qm.logical_rows, qm.logical_cols, low, table_N);
        const std::uint32_t mult_tid = commit_next(std::move(mult));
        prove_next(kRecLookupRange);
        backend_.release_local_witness(mult_tid);
    }

    void prove_lookup_mapping(std::uint32_t in_tid,
                              std::uint32_t out_tid,
                              std::uint16_t table_id) {
        const UnitTensorMeta& im = backend_.meta(in_tid);
        auto mult = compute_lookup_mapping_mult(
            backend_.ctx(), backend_.witness(in_tid),
            im.logical_rows, im.logical_cols, table_id, nullptr);
        const std::uint32_t mult_tid = commit_next(std::move(mult));
        prove_next(kRecLookupMapping);
        backend_.release_local_witness(mult_tid);
    }

    void prove_radix16(std::uint32_t val_tid,
                       const FrTensor& val_phys,
                       uint M,
                       uint N,
                       uint L) {
        (void)val_tid;
        auto pair = compute_radix16_aux(val_phys, M, N, L);
        const std::uint32_t limbs_tid = commit_next(std::move(pair.first));
        prove_next(kRecAffineEqual);
        const std::uint32_t mult_tid = commit_next(std::move(pair.second));
        prove_next(kRecLookupRange);
        backend_.release_local_witness(limbs_tid);
        backend_.release_local_witness(mult_tid);
    }

    void prove_rescale(const FrTensor& in_phys, uint M, uint N, uint scale_s) {
        if (scale_s == kUnitS2ProbScaleP) {
            auto aux = compute_rescale_2limb_aux(in_phys, M, N, false);
            const std::uint32_t t_rem = commit_next(std::move(aux.rem));
            const std::uint32_t t_rlo = commit_next(std::move(aux.r_lo));
            const std::uint32_t t_rhi = commit_next(std::move(aux.r_hi));
            const std::uint32_t t_rlom = commit_next(std::move(aux.r_lo_mult));
            const std::uint32_t t_rhim = commit_next(std::move(aux.r_hi_mult));
            const std::uint32_t t_ql = commit_next(std::move(aux.q_limbs));
            const std::uint32_t t_qlm = commit_next(std::move(aux.ql_mult));
            prove_next(kRecRescale);
            backend_.release_local_witness(t_rem);
            backend_.release_local_witness(t_rlo);
            backend_.release_local_witness(t_rhi);
            backend_.release_local_witness(t_rlom);
            backend_.release_local_witness(t_rhim);
            backend_.release_local_witness(t_ql);
            backend_.release_local_witness(t_qlm);
            return;
        }
        auto aux = compute_rescale_1limb_aux(in_phys, M, N, scale_s, false);
        const std::uint32_t t_rem = commit_next(std::move(aux.rem));
        const std::uint32_t t_rm = commit_next(std::move(aux.rem_mult));
        const std::uint32_t t_ql = commit_next(std::move(aux.q_limbs));
        const std::uint32_t t_qlm = commit_next(std::move(aux.ql_mult));
        prove_next(kRecRescale);
        backend_.release_local_witness(t_rem);
        backend_.release_local_witness(t_rm);
        backend_.release_local_witness(t_ql);
        backend_.release_local_witness(t_qlm);
    }

    std::uint32_t prove_matmul_rescaled_new(const FrTensor& a_phys,
                                            const FrTensor& b_phys,
                                            uint M,
                                            uint K,
                                            uint N,
                                            uint scale_s) {
        auto raw = gpu_matmul_phys(a_phys, b_phys, M, K, N);
        auto out = gpu_rescale_centered_only(*raw, M, N, scale_s);
        const std::uint32_t raw_tid = commit_zp_next(std::move(raw));
        const std::uint32_t out_tid = commit_zp_next(std::move(out));
        prove_next(kRecMatmul);
        prove_rescale(backend_.witness(raw_tid), M, N, scale_s);
        backend_.release_local_witness(raw_tid);
        return out_tid;
    }

    void prove_matmul_rescaled_into(const FrTensor& a_phys,
                                    const FrTensor& b_phys,
                                    uint M,
                                    uint K,
                                    uint N,
                                    uint scale_s) {
        auto raw = gpu_matmul_phys(a_phys, b_phys, M, K, N);
        const std::uint32_t raw_tid = commit_zp_next(std::move(raw));
        prove_next(kRecMatmul);
        prove_rescale(backend_.witness(raw_tid), M, N, scale_s);
        backend_.release_local_witness(raw_tid);
    }

    std::uint32_t prove_hadamard_rescaled_new(const FrTensor& a_phys,
                                              const FrTensor& b_phys,
                                              uint M,
                                              uint N,
                                              uint scale_s) {
        auto raw = gpu_hadamard(a_phys, b_phys);
        auto out = gpu_rescale_centered_only(*raw, M, N, scale_s);
        const std::uint32_t raw_tid = commit_zp_next(std::move(raw));
        const std::uint32_t out_tid = commit_zp_next(std::move(out));
        prove_next(kRecHadamard);
        prove_rescale(backend_.witness(raw_tid), M, N, scale_s);
        backend_.release_local_witness(raw_tid);
        return out_tid;
    }

    std::pair<std::uint32_t, std::uint32_t> prove_rms_norm_fwd(std::uint32_t x_tid,
                                                               std::uint32_t gamma_tid,
                                                               const UnitS2Config& cfg) {
        const uint T = cfg.total_tokens();
        const uint D = cfg.hidden_dim;
        const uint Q = cfg.fixed_point_q;
        auto w = compute_rms_norm_fwd_witness(
            backend_.witness(x_tid), backend_.witness(gamma_tid), cfg, true);

        const std::uint32_t squares = commit_next(std::move(w.squares));
        const std::uint32_t sums = commit_next(std::move(w.sums));
        const std::uint32_t den = commit_next(std::move(w.den));
        const std::uint32_t inv = commit_next(std::move(w.inv));
        const std::uint32_t lo_f = commit_next(std::move(w.lo_f));
        const std::uint32_t hi_f = commit_next(std::move(w.hi_f));
        const std::uint32_t lo_sq = commit_next(std::move(w.lo_sq));
        const std::uint32_t hi_sq = commit_next(std::move(w.hi_sq));
        const std::uint32_t lo_p = commit_next(std::move(w.lo_p));
        const std::uint32_t hi_p = commit_next(std::move(w.hi_p));
        const std::uint32_t lo_sl = commit_next(std::move(w.lo_sl));
        const std::uint32_t hi_sl = commit_next(std::move(w.hi_sl));
        const std::uint32_t raw1 = commit_next(std::move(w.raw1));
        const std::uint32_t norm = commit_next(std::move(w.norm));
        const std::uint32_t raw2 = commit_next(std::move(w.raw2));
        const std::uint32_t out = commit_next(std::move(w.out));

        prove_next(kRecHadamard);   // squares = x * x
        prove_next(kRecMatmul);     // sums = squares @ 1
        backend_.release_local_witness(squares);
        prove_next(kRecAffineEqual); // den = sums + eps
        backend_.release_local_witness(sums);
        prove_radix16(inv, backend_.witness(inv), 1U, T, 2U);
        prove_radix16(den, backend_.witness(den), 1U, T, 4U);
        prove_next(kRecAffineEqual); // lo_f = 2*inv - 1
        prove_next(kRecAffineEqual); // hi_f = 2*inv + 1
        prove_next(kRecHadamard);    // lo_sq
        prove_next(kRecHadamard);    // hi_sq
        backend_.release_local_witness(lo_f);
        backend_.release_local_witness(hi_f);
        prove_next(kRecHadamard);    // lo_p
        prove_next(kRecHadamard);    // hi_p
        backend_.release_local_witness(lo_sq);
        backend_.release_local_witness(hi_sq);
        backend_.release_local_witness(den);
        prove_next(kRecAffineEqual); // lo_p + lo_sl = target
        prove_next(kRecAffineEqual); // hi_p - hi_sl = target
        backend_.release_local_witness(lo_p);
        backend_.release_local_witness(hi_p);
        prove_radix16(lo_sl, backend_.witness(lo_sl), 1U, T, 8U);
        prove_radix16(hi_sl, backend_.witness(hi_sl), 1U, T, 8U);
        backend_.release_local_witness(lo_sl);
        backend_.release_local_witness(hi_sl);
        prove_next(kRecHadamard);    // raw1 = x * inv
        prove_rescale(backend_.witness(raw1), T, D, Q);
        backend_.release_local_witness(raw1);
        prove_next(kRecHadamard);    // raw2 = norm * gamma
        backend_.release_local_witness(norm);
        prove_rescale(backend_.witness(raw2), T, D, Q);
        backend_.release_local_witness(raw2);
        return {inv, out};
    }

    std::uint32_t prove_rms_norm_bwd(std::uint32_t x_tid,
                                     std::uint32_t gamma_tid,
                                     std::uint32_t gy_tid,
                                     std::uint32_t inv_tid,
                                     const UnitS2Config& cfg) {
        const uint T = cfg.total_tokens();
        const uint D = cfg.hidden_dim;
        const uint Q = cfg.fixed_point_q;
        const FrTensor& x = backend_.witness(x_tid);
        const FrTensor& gamma = backend_.witness(gamma_tid);
        const FrTensor& gy = backend_.witness(gy_tid);
        const FrTensor& inv = backend_.witness(inv_tid);

        auto gw_raw_t = gpu_hadamard_col_bc(gy, gamma, T, D);
        auto gw_t = gpu_rescale_centered_only(*gw_raw_t, T, D, Q);
        auto dt_raw_t = gpu_hadamard(*gw_t, x);
        auto dt_t = gpu_rescale_centered_only(*dt_raw_t, T, D, Q);
        auto dot_t = gpu_matmul_phys(*dt_t, *dt_t, T, D, 1U);
        auto dot_mean_t = gpu_rescale_centered_only(*dot_t, 1U, T, D);
        auto f_raw_t = gpu_hadamard_row_bc(*gw_t, inv, T, D);
        auto first_t = gpu_rescale_centered_only(*f_raw_t, T, D, Q);
        auto inv2_raw_t = gpu_hadamard(inv, inv);
        auto inv2_t = gpu_rescale_centered_only(*inv2_raw_t, 1U, T, Q);
        auto inv3_raw_t = gpu_hadamard(*inv2_t, inv);
        auto inv3_t = gpu_rescale_centered_only(*inv3_raw_t, 1U, T, Q);
        auto xinv_raw_t = gpu_hadamard_row_bc(x, *inv3_t, T, D);
        auto xinv_t = gpu_rescale_centered_only(*xinv_raw_t, T, D, Q);
        auto s_raw_t = gpu_hadamard_row_bc(*xinv_t, *dot_mean_t, T, D);
        auto second_t = gpu_rescale_centered_only(*s_raw_t, T, D, Q);
        auto gx_t = gpu_sub2(*first_t, *second_t);

        const std::uint32_t gw_raw = commit_next(std::move(gw_raw_t));
        const std::uint32_t gw = commit_next(std::move(gw_t));
        const std::uint32_t dt_raw = commit_next(std::move(dt_raw_t));
        const std::uint32_t dt = commit_next(std::move(dt_t));
        const std::uint32_t f_raw = commit_next(std::move(f_raw_t));
        const std::uint32_t first = commit_next(std::move(first_t));
        const std::uint32_t xinv_raw = commit_next(std::move(xinv_raw_t));
        const std::uint32_t xinv = commit_next(std::move(xinv_t));
        const std::uint32_t s_raw = commit_next(std::move(s_raw_t));
        const std::uint32_t second = commit_next(std::move(second_t));
        const std::uint32_t gx_out = commit_next(std::move(gx_t));

        const std::uint32_t dot = commit_next(std::move(dot_t));
        const std::uint32_t dot_mean = commit_next(std::move(dot_mean_t));
        const std::uint32_t inv2_raw = commit_next(std::move(inv2_raw_t));
        const std::uint32_t inv2 = commit_next(std::move(inv2_t));
        const std::uint32_t inv3_raw = commit_next(std::move(inv3_raw_t));
        const std::uint32_t inv3 = commit_next(std::move(inv3_t));

        prove_next(kRecHadamard);
        prove_rescale(backend_.witness(gw_raw), T, D, Q);
        backend_.release_local_witness(gw_raw);
        prove_next(kRecHadamard);
        prove_rescale(backend_.witness(dt_raw), T, D, Q);
        backend_.release_local_witness(dt_raw);
        prove_next(kRecMatmul);
        backend_.release_local_witness(dt);
        prove_rescale(backend_.witness(dot), 1U, T, D);
        backend_.release_local_witness(dot);
        prove_next(kRecHadamard);
        backend_.release_local_witness(gw);
        prove_rescale(backend_.witness(f_raw), T, D, Q);
        backend_.release_local_witness(f_raw);
        prove_next(kRecHadamard);
        prove_rescale(backend_.witness(inv2_raw), 1U, T, Q);
        backend_.release_local_witness(inv2_raw);
        prove_next(kRecHadamard);
        backend_.release_local_witness(inv2);
        prove_rescale(backend_.witness(inv3_raw), 1U, T, Q);
        backend_.release_local_witness(inv3_raw);
        prove_next(kRecHadamard);
        backend_.release_local_witness(inv3);
        prove_rescale(backend_.witness(xinv_raw), T, D, Q);
        backend_.release_local_witness(xinv_raw);
        prove_next(kRecHadamard);
        backend_.release_local_witness(xinv);
        backend_.release_local_witness(dot_mean);
        prove_rescale(backend_.witness(s_raw), T, D, Q);
        backend_.release_local_witness(s_raw);
        prove_next(kRecAffineEqual);
        backend_.release_local_witness(first);
        backend_.release_local_witness(second);
        return gx_out;
    }

    std::uint32_t prove_rope(std::uint32_t in_tid, const UnitS2Config& cfg, bool forward) {
        const uint T = cfg.total_tokens();
        const uint D = cfg.hidden_dim;
        const uint total = T * D;
        const FrTensor& in = backend_.witness(in_tid);

        std::unique_ptr<FrTensor> paired_t(new FrTensor(total));
        std::unique_ptr<FrTensor> left_t(new FrTensor(total));
        std::unique_ptr<FrTensor> right_t(new FrTensor(total));
        std::unique_ptr<FrTensor> raw_t(new FrTensor(total));
        s2_rope_pair_perm_kernel<<<s2_grid(total), 256>>>(
            in.gpu_data, paired_t->gpu_data, total, cfg.head_dim, cfg.head_dim / 2U);
        check_s2_cuda(cudaGetLastError(), "prove_rope pair launch");
        s2_rope_mul_cos_sin_kernel<<<s2_grid(total), 256>>>(
            in.gpu_data, paired_t->gpu_data,
            backend_.rope_cos_gpu().gpu_data, backend_.rope_sin_gpu().gpu_data,
            left_t->gpu_data, right_t->gpu_data, raw_t->gpu_data,
            T, D, cfg.seq_len, cfg.head_dim / 2U, forward);
        check_s2_cuda(cudaGetLastError(), "prove_rope mul launch");
        check_s2_cuda(cudaDeviceSynchronize(), "prove_rope mul sync");
        auto out_t = gpu_rescale_centered_only(*raw_t, T, D, cfg.fixed_point_q);

        const std::uint32_t paired = commit_next(std::move(paired_t));
        const std::uint32_t left = commit_next(std::move(left_t));
        const std::uint32_t right = commit_next(std::move(right_t));
        const std::uint32_t raw = commit_next(std::move(raw_t));
        const std::uint32_t out = commit_next(std::move(out_t));

        prove_next(kRecRopePairPerm);
        prove_next(kRecHadamard);
        prove_next(kRecHadamard);
        backend_.release_local_witness(paired);
        prove_next(kRecAffineEqual);
        backend_.release_local_witness(left);
        backend_.release_local_witness(right);
        prove_rescale(backend_.witness(raw), T, D, cfg.fixed_point_q);
        backend_.release_local_witness(raw);
        return out;
    }

    void prove_s2_causal_softmax(std::uint32_t score_tid,
                                 const FrTensor& p_slice,
                                 const UnitS2Config& cfg) {
        const uint S = cfg.seq_len;
        const uint Q = cfg.fixed_point_q;
        auto w = compute_s2_causal_softmax_witness(
            backend_.ctx(), backend_.witness(score_tid), S, Q, true);

        const std::uint32_t sel = commit_next(std::move(w.sel));
        const std::uint32_t diff = commit_next(std::move(w.diff));
        const std::uint32_t shifted = commit_next(std::move(w.shifted));
        const std::uint32_t neg_sh = commit_next(std::move(w.neg_sh));
        const std::uint32_t d0 = commit_next(std::move(w.d0));
        const std::uint32_t d1 = commit_next(std::move(w.d1));
        const std::uint32_t e0 = commit_next(std::move(w.e0));
        const std::uint32_t e1 = commit_next(std::move(w.e1));
        const std::uint32_t exp_v = commit_next(std::move(w.exp_v));
        const std::uint32_t q_prod = commit_next(std::move(w.q_prod));
        const std::uint32_t rem = commit_next(std::move(w.rem));
        const std::uint32_t rem_sl = commit_next(std::move(w.rem_sl));
        const std::uint32_t max_v = commit_next(std::move(w.max_v));
        const std::uint32_t den = commit_next(std::move(w.den));
        const std::uint32_t half = commit_next(std::move(w.half));
        const std::uint32_t parity = commit_next(std::move(w.parity));

        prove_next(kRecHadamard);
        prove_next(kRecHadamard);
        prove_next(kRecAffineEqual);
        backend_.release_local_witness(max_v);
        prove_next(kRecHadamard);
        backend_.release_local_witness(diff);
        prove_next(kRecAffineEqual);
        backend_.release_local_witness(shifted);
        prove_next(kRecHadamard);
        prove_next(kRecMatmul);
        backend_.release_local_witness(sel);
        prove_next(kRecAffineEqual);
        backend_.release_local_witness(neg_sh);
        prove_lookup_mapping(d0, e0, kTableExpLo4096);
        prove_lookup_mapping(d1, e1, kTableExpHi4096);
        backend_.release_local_witness(d0);
        backend_.release_local_witness(d1);
        const std::uint32_t mapped = prove_hadamard_rescaled_new(
            backend_.witness(e0), backend_.witness(e1), S, S, Q);
        backend_.release_local_witness(e0);
        backend_.release_local_witness(e1);
        prove_next(kRecHadamard);  // exp_v = mapped * causal_mask
        backend_.release_local_witness(mapped);
        prove_next(kRecMatmul);    // den = sum(exp_v)
        prove_next(kRecHadamard);  // parity * parity = parity
        prove_next(kRecAffineEqual);
        backend_.release_local_witness(parity);
        prove_radix16(half, backend_.witness(half), 1U, S, 2U);
        prove_radix16(0U, p_slice, S, S, 2U);
        prove_next(kRecHadamard);    // q_prod = p * den
        prove_next(kRecAffineEqual); // Q*exp_v + half = q_prod + rem
        backend_.release_local_witness(exp_v);
        backend_.release_local_witness(half);
        backend_.release_local_witness(q_prod);
        prove_radix16(rem, backend_.witness(rem), S, S, 2U);
        prove_radix16(rem_sl, backend_.witness(rem_sl), S, S, 2U);
        prove_next(kRecAffineEqual); // rem + rem_sl + 1 = den
        backend_.release_local_witness(rem);
        backend_.release_local_witness(rem_sl);
        backend_.release_local_witness(den);
    }

    std::uint32_t prove_softmax_bwd(const FrTensor& p_slice,
                                    std::uint32_t gp_tid,
                                    const UnitS2Config& cfg) {
        const uint S = cfg.seq_len;
        const uint Q = cfg.fixed_point_q;
        const FrTensor& gp = backend_.witness(gp_tid);
        auto prods_t = gpu_hadamard(p_slice, gp);
        auto dot_raw_t = gpu_matmul_phys(*prods_t, *prods_t, S, S, 1U);
        auto dot_t = gpu_rescale_centered_only(*dot_raw_t, 1U, S, Q);

        const std::vector<Fr_t> h_gp = download_fr(gp);
        const std::vector<Fr_t> h_dot = download_fr(*dot_t);
        std::vector<Fr_t> h_diff(S * S);
        for (uint r = 0; r < S; ++r) {
            const std::int64_t dv = host_fr_to_i64(h_dot[r]);
            for (uint c = 0; c < S; ++c) {
                h_diff[r * S + c] = unit_fr_to_fr(unit_fr_from_i64(
                    host_fr_to_i64(h_gp[r * S + c]) - dv));
            }
        }
        auto diff_t = upload_fr(h_diff);
        auto raw_t = gpu_hadamard(p_slice, *diff_t);
        auto gs_t = gpu_rescale_centered_only(*raw_t, S, S, Q);

        const std::uint32_t prods = commit_next(std::move(prods_t));
        const std::uint32_t diff = commit_next(std::move(diff_t));
        const std::uint32_t raw = commit_next(std::move(raw_t));
        const std::uint32_t gs = commit_next(std::move(gs_t));
        const std::uint32_t dot_raw = commit_next(std::move(dot_raw_t));
        const std::uint32_t dot = commit_next(std::move(dot_t));

        prove_next(kRecHadamard);
        prove_next(kRecMatmul);
        backend_.release_local_witness(prods);
        prove_rescale(backend_.witness(dot_raw), 1U, S, Q);
        backend_.release_local_witness(dot_raw);
        prove_next(kRecAffineEqual);
        backend_.release_local_witness(dot);
        prove_next(kRecHadamard);
        backend_.release_local_witness(diff);
        prove_rescale(backend_.witness(raw), S, S, Q);
        backend_.release_local_witness(raw);
        return gs;
    }

    void finish() const {
        if (cursor_ != stg_.records.size()) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "S2StageExecutor cursor did not exhaust stage schedule: " +
                                     std::to_string(cursor_) + " / " +
                                     std::to_string(stg_.records.size()));
        }
    }

   private:
    const UnitScheduledRecord& next_expect(std::uint16_t type) {
        if (cursor_ >= stg_.records.size()) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "S2StageExecutor exceeded stage schedule length");
        }
        const UnitScheduledRecord& srec = stg_.records[cursor_++];
        if (srec.record_type != type) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "S2StageExecutor record_type mismatch at seq=" +
                                     std::to_string(srec.seq_idx) + " expected=" +
                                     std::to_string(type) + " got=" +
                                     std::to_string(srec.record_type));
        }
        return srec;
    }

    S2StreamingProverBackend& backend_;
    const UnitS2StageSchedule& stg_;
    std::vector<std::uint8_t>& out_;
    std::size_t cursor_ = 0;
};

// ---- Stage 1..L Modular Single-Layer Prover ----

void prove_s2_layer_stage(S2StreamingProverBackend& backend,
                          const UnitS2StageSchedule& stg,
                          std::uint32_t l,
                          const UnitS2Config& cfg,
                          std::vector<std::uint8_t>& stage_buf) {
    S2StageExecutor ex(backend, stg, stage_buf);

    const uint B = cfg.batch_size;
    const uint S = cfg.seq_len;
    const uint T = cfg.total_tokens();
    const uint D = cfg.hidden_dim;
    const uint FF = cfg.ffn_dim;
    const uint FFp = std::max<uint>(2U, unit_next_pow2_u32(FF));
    const uint H = cfg.num_heads;
    const uint HD = cfg.head_dim;
    const uint R = cfg.lora_rank;
    const uint Q = cfg.fixed_point_q;

    const std::uint32_t x_tid = cfg.tid_h(l);
    const std::uint32_t dy_tid = cfg.tid_gh(l + 1U);
    const std::uint32_t base = cfg.layer_base_tid(l);
    const std::uint32_t w_g1 = base + 0U;
    const std::uint32_t w_g2 = base + 1U;
    const std::uint32_t w_q = base + 2U;
    const std::uint32_t w_k = base + 3U;
    const std::uint32_t w_v = base + 4U;
    const std::uint32_t w_o = base + 5U;
    const std::uint32_t w_up = base + 6U;
    const std::uint32_t w_gate = base + 7U;
    const std::uint32_t w_down = base + 8U;
    std::uint32_t lora_a = base + 9U;
    std::uint32_t lora_b = base + 10U;
    if (cfg.state_shift != 0U) {
        // State rescale bridge: A_q = centered_div(S_A, 2^e), B_q likewise (schedule order:
        // commit A_q, rescale, commit B_q, rescale).
        const uint s_e = 1U << cfg.state_shift;
        auto aq = gpu_rescale_centered_only(backend.witness(base + 9U), R, D, s_e);
        const std::uint32_t aq_tid = ex.commit_next(std::move(aq));
        ex.prove_rescale(backend.witness(base + 9U), R, D, s_e);
        auto bq = gpu_rescale_centered_only(backend.witness(base + 10U), D, R, s_e);
        const std::uint32_t bq_tid = ex.commit_next(std::move(bq));
        ex.prove_rescale(backend.witness(base + 10U), D, R, s_e);
        lora_a = aq_tid;
        lora_b = bq_tid;
    }

    // ---- Sub-stage 1: Forward Backbone ----
    if (backend.timing()) backend.timing()->set_phase(kPhaseForward);
    auto rms1 = ex.prove_rms_norm_fwd(x_tid, w_g1, cfg);
    const std::uint32_t inv1 = rms1.first;
    const std::uint32_t n1 = rms1.second;

    const std::uint32_t q = ex.prove_matmul_rescaled_new(
        backend.witness(n1), backend.witness(w_q), T, D, D, Q);
    const std::uint32_t k = ex.prove_matmul_rescaled_new(
        backend.witness(n1), backend.witness(w_k), T, D, D, Q);
    const std::uint32_t vbase = ex.prove_matmul_rescaled_new(
        backend.witness(n1), backend.witness(w_v), T, D, D, Q);
    auto lora_a_t = gpu_transpose_padded(backend.witness(lora_a), R, D, D);
    const std::uint32_t low = ex.prove_matmul_rescaled_new(
        backend.witness(n1), *lora_a_t, T, D, R, Q);
    lora_a_t.reset();
    auto lora_b_t = gpu_transpose_padded(backend.witness(lora_b), D, R, R);
    const std::uint32_t delta = ex.prove_matmul_rescaled_new(
        backend.witness(low), *lora_b_t, T, R, D, Q);
    lora_b_t.reset();

    auto v_t = gpu_add2(backend.witness(vbase), backend.witness(delta));
    const std::uint32_t v = ex.commit_next(std::move(v_t));
    ex.prove_next(kRecAffineEqual);
    backend.release_local_witness(vbase);
    backend.release_local_witness(delta);

    const std::uint32_t qr = ex.prove_rope(q, cfg, true);
    backend.release_local_witness(q);
    const std::uint32_t kr = ex.prove_rope(k, cfg, true);
    backend.release_local_witness(k);

    // ---- Sub-stage 2: Forward Multi-Head Attention ----
    // Precompute P_ALL and CONTEXT across all (b, h) before committing them.
    std::unique_ptr<FrTensor> p_all_t(new FrTensor(B * H * S * S));
    std::unique_ptr<FrTensor> ctx_all_t(new FrTensor(T * D));
    {
        FrTensor q_sl(S * HD), k_slt(HD * S), v_sl(S * HD);
        for (uint b = 0; b < B; ++b) {
            for (uint h = 0; h < H; ++h) {
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(qr).gpu_data, q_sl.gpu_data, b, h, S, HD, D, false);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(kr).gpu_data, k_slt.gpu_data, b, h, S, HD, D, true);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(v).gpu_data, v_sl.gpu_data, b, h, S, HD, D, false);
                check_s2_cuda(cudaGetLastError(), "p2 fwd head slice launch");
                check_s2_cuda(cudaDeviceSynchronize(), "p2 fwd head slice sync");

                auto sc_raw = gpu_matmul_phys(q_sl, k_slt, S, HD, S);
                auto sc = gpu_rescale_centered_only(*sc_raw, S, S, Q);
                auto sc_sraw = gpu_scale(*sc, cfg.attn_scale_q);
                auto sc_s = gpu_rescale_centered_only(*sc_sraw, S, S, Q);
                auto sm = compute_s2_causal_softmax_witness(backend.ctx(), *sc_s, S, Q, false);

                s2_write_bhs_slice_kernel<<<s2_grid(S * S), 256>>>(
                    sm.p->gpu_data, p_all_t->gpu_data, b, h, S, H);
                auto c_raw = gpu_matmul_phys(*sm.p, v_sl, S, S, HD);
                auto c_sl = gpu_rescale_centered_only(*c_raw, S, HD, Q);
                s2_write_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    c_sl->gpu_data, ctx_all_t->gpu_data, b, h, S, HD, D);
                check_s2_cuda(cudaGetLastError(), "p2 fwd head write launch");
                check_s2_cuda(cudaDeviceSynchronize(), "p2 fwd head write sync");
            }
        }
    }
    const std::uint32_t P_ALL = ex.commit_next(std::move(p_all_t));
    const std::uint32_t CONTEXT = ex.commit_next(std::move(ctx_all_t));

    {
        FrTensor q_sl(S * HD), k_slt(HD * S), v_sl(S * HD), p_sl(S * S);
        for (uint b = 0; b < B; ++b) {
            for (uint h = 0; h < H; ++h) {
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(qr).gpu_data, q_sl.gpu_data, b, h, S, HD, D, false);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(kr).gpu_data, k_slt.gpu_data, b, h, S, HD, D, true);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(v).gpu_data, v_sl.gpu_data, b, h, S, HD, D, false);
                s2_extract_bhs_slice_kernel<<<s2_grid(S * S), 256>>>(
                    backend.witness(P_ALL).gpu_data, p_sl.gpu_data, b, h, S, H, false);
                check_s2_cuda(cudaGetLastError(), "p2 prove head slice launch");
                check_s2_cuda(cudaDeviceSynchronize(), "p2 prove head slice sync");

                const std::uint32_t score =
                    ex.prove_matmul_rescaled_new(q_sl, k_slt, S, HD, S, Q);
                auto sc_sraw_t = gpu_scale(backend.witness(score), cfg.attn_scale_q);
                auto sc_s_t = gpu_rescale_centered_only(*sc_sraw_t, S, S, Q);
                const std::uint32_t score_sraw = ex.commit_next(std::move(sc_sraw_t));
                const std::uint32_t score_s = ex.commit_next(std::move(sc_s_t));
                ex.prove_next(kRecAffineEqual);
                backend.release_local_witness(score);
                ex.prove_rescale(backend.witness(score_sraw), S, S, Q);
                backend.release_local_witness(score_sraw);
                ex.prove_s2_causal_softmax(score_s, p_sl, cfg);
                backend.release_local_witness(score_s);
                ex.prove_matmul_rescaled_into(p_sl, v_sl, S, S, HD, Q);
            }
        }
    }

    // ---- Sub-stage 3: Forward O-proj, Residual, RMSNorm2, S2 1st-Order SwiGLU ----
    const std::uint32_t attn_out = ex.prove_matmul_rescaled_new(
        backend.witness(CONTEXT), backend.witness(w_o), T, D, D, Q);
    backend.release_local_witness(CONTEXT);

    auto r1_t = gpu_add2(backend.witness(x_tid), backend.witness(attn_out));
    const std::uint32_t r1 = ex.commit_next(std::move(r1_t));
    ex.prove_next(kRecAffineEqual);
    backend.release_local_witness(attn_out);

    auto rms2 = ex.prove_rms_norm_fwd(r1, w_g2, cfg);
    const std::uint32_t inv2 = rms2.first;
    const std::uint32_t n2 = rms2.second;

    const std::uint32_t up = ex.prove_matmul_rescaled_new(
        backend.witness(n2), backend.witness(w_up), T, D, FF, Q);
    const std::uint32_t gate = ex.prove_matmul_rescaled_new(
        backend.witness(n2), backend.witness(w_gate), T, D, FF, Q);
    backend.release_local_witness(n2);

    const uint plane_ff = T * FFp;
    std::unique_ptr<FrTensor> sq_t(new FrTensor(plane_ff));
    std::unique_ptr<FrTensor> sr_t(new FrTensor(plane_ff));
    std::unique_ptr<FrTensor> roff_t(new FrTensor(plane_ff));
    {
        S2DevMemGuard g_err;
        check_s2_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "p2 silu err malloc");
        int* d_err = static_cast<int*>(g_err.ptr);
        check_s2_cuda(cudaMemset(d_err, 0, sizeof(int)), "p2 silu err memset");
        s2_silu_decomp_kernel<<<s2_grid(plane_ff), 256>>>(
            backend.witness(gate).gpu_data, sq_t->gpu_data, sr_t->gpu_data, roff_t->gpu_data,
            T, FF, T, FFp, d_err);
        check_s2_cuda(cudaGetLastError(), "p2 silu_decomp launch");
        check_s2_cuda(cudaDeviceSynchronize(), "p2 silu_decomp sync");
        int err = 0;
        check_s2_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost), "p2 silu err");
        if (err != 0) throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH", "p2 SiLU OOB");
    }
    const std::uint32_t sq = ex.commit_zp_next(std::move(sq_t));
    const std::uint32_t sr = ex.commit_zp_next(std::move(sr_t));
    const std::uint32_t r_off = ex.commit_zp_next(std::move(roff_t));
    ex.prove_next(kRecAffineEqual);  // gate + 8388608 = 512*sq + sr
    backend.release_local_witness(gate);
    ex.prove_lookup_range(sr, 0, 512U);
    ex.prove_next(kRecAffineEqual);  // sr - 256 = r_off
    backend.release_local_witness(sr);

    std::unique_ptr<FrTensor> s0_t(new FrTensor(plane_ff));
    auto s0_mult = compute_lookup_mapping_mult(
        backend.ctx(), backend.witness(sq), T, FF, kTableSiluMid128, s0_t.get());
    const std::uint32_t s0 = ex.commit_zp_next(std::move(s0_t));
    const std::uint32_t s0_m = ex.commit_next(std::move(s0_mult));
    ex.prove_next(kRecLookupMapping);
    backend.release_local_witness(s0_m);

    std::unique_ptr<FrTensor> g0_t(new FrTensor(plane_ff));
    auto g0_mult = compute_lookup_mapping_mult(
        backend.ctx(), backend.witness(sq), T, FF, kTableSiluGradMid128, g0_t.get());
    const std::uint32_t g0 = ex.commit_zp_next(std::move(g0_t));
    const std::uint32_t g0_m = ex.commit_next(std::move(g0_mult));
    ex.prove_next(kRecLookupMapping);
    backend.release_local_witness(g0_m);

    const std::uint32_t delta_act = ex.prove_hadamard_rescaled_new(
        backend.witness(g0), backend.witness(r_off), T, FF, Q);
    auto act_t = gpu_add2(backend.witness(s0), backend.witness(delta_act));
    const std::uint32_t act = ex.commit_zp_next(std::move(act_t));
    ex.prove_next(kRecAffineEqual);
    backend.release_local_witness(s0);
    backend.release_local_witness(delta_act);

    const std::uint32_t hidden = ex.prove_hadamard_rescaled_new(
        backend.witness(act), backend.witness(up), T, FF, Q);
    const std::uint32_t mlp = ex.prove_matmul_rescaled_new(
        backend.witness(hidden), backend.witness(w_down), T, FF, D, Q);
    backend.release_local_witness(hidden);
    ex.prove_next(kRecAffineEqual);  // y = r1 + mlp
    backend.release_local_witness(mlp);

    // ---- Sub-stage 4: Backward MLP & RMSNorm2 ----
    if (backend.timing()) backend.timing()->set_phase(kPhaseBackward);
    auto w_down_t = gpu_transpose_padded(backend.witness(w_down), FF, D, D);
    const std::uint32_t ghidden = ex.prove_matmul_rescaled_new(
        backend.witness(dy_tid), *w_down_t, T, D, FF, Q);
    w_down_t.reset();
    const std::uint32_t gact = ex.prove_hadamard_rescaled_new(
        backend.witness(ghidden), backend.witness(up), T, FF, Q);
    backend.release_local_witness(up);
    const std::uint32_t gup = ex.prove_hadamard_rescaled_new(
        backend.witness(ghidden), backend.witness(act), T, FF, Q);
    backend.release_local_witness(ghidden);
    backend.release_local_witness(act);

    std::unique_ptr<FrTensor> h0_t(new FrTensor(plane_ff));
    auto h0_mult = compute_lookup_mapping_mult(
        backend.ctx(), backend.witness(sq), T, FF, kTableSiluHessMid128, h0_t.get());
    const std::uint32_t h0 = ex.commit_zp_next(std::move(h0_t));
    const std::uint32_t h0_m = ex.commit_next(std::move(h0_mult));
    ex.prove_next(kRecLookupMapping);
    backend.release_local_witness(h0_m);
    backend.release_local_witness(sq);

    const std::uint32_t delta_deriv = ex.prove_hadamard_rescaled_new(
        backend.witness(h0), backend.witness(r_off), T, FF, 512U);
    backend.release_local_witness(h0);
    backend.release_local_witness(r_off);
    auto sd_t = gpu_add2(backend.witness(g0), backend.witness(delta_deriv));
    const std::uint32_t silu_deriv = ex.commit_zp_next(std::move(sd_t));
    ex.prove_next(kRecAffineEqual);
    backend.release_local_witness(g0);
    backend.release_local_witness(delta_deriv);

    const std::uint32_t ggate = ex.prove_hadamard_rescaled_new(
        backend.witness(gact), backend.witness(silu_deriv), T, FF, Q);
    backend.release_local_witness(gact);
    backend.release_local_witness(silu_deriv);

    auto w_up_t = gpu_transpose_padded(backend.witness(w_up), D, FF, FFp);
    const std::uint32_t gn2_up = ex.prove_matmul_rescaled_new(
        backend.witness(gup), *w_up_t, T, FF, D, Q);
    w_up_t.reset();
    backend.release_local_witness(gup);

    auto w_gate_t = gpu_transpose_padded(backend.witness(w_gate), D, FF, FFp);
    const std::uint32_t gn2_gate = ex.prove_matmul_rescaled_new(
        backend.witness(ggate), *w_gate_t, T, FF, D, Q);
    w_gate_t.reset();
    backend.release_local_witness(ggate);

    auto gn2_t = gpu_add2(backend.witness(gn2_up), backend.witness(gn2_gate));
    const std::uint32_t gn2 = ex.commit_next(std::move(gn2_t));
    ex.prove_next(kRecAffineEqual);
    backend.release_local_witness(gn2_up);
    backend.release_local_witness(gn2_gate);

    const std::uint32_t gr1_norm = ex.prove_rms_norm_bwd(r1, w_g2, gn2, inv2, cfg);
    backend.release_local_witness(r1);
    backend.release_local_witness(gn2);
    backend.release_local_witness(inv2);

    auto gr1_t = gpu_add2(backend.witness(dy_tid), backend.witness(gr1_norm));
    const std::uint32_t gr1 = ex.commit_next(std::move(gr1_t));
    ex.prove_next(kRecAffineEqual);
    backend.release_local_witness(gr1_norm);

    auto w_o_t = gpu_transpose_padded(backend.witness(w_o), D, D, D);
    const std::uint32_t gcontext = ex.prove_matmul_rescaled_new(
        backend.witness(gr1), *w_o_t, T, D, D, Q);
    w_o_t.reset();

    // ---- Sub-stage 5: Backward Multi-Head Attention ----
    std::unique_ptr<FrTensor> gv_t(new FrTensor(T * D));
    std::unique_ptr<FrTensor> gqr_t(new FrTensor(T * D));
    std::unique_ptr<FrTensor> gkr_t(new FrTensor(T * D));
    {
        FrTensor p_sl(S * S), pt_sl(S * S), gc_sl(S * HD), vt_sl(HD * S), qr_sl(S * HD), kr_sl(S * HD);
        for (uint b = 0; b < B; ++b) {
            for (uint h = 0; h < H; ++h) {
                s2_extract_bhs_slice_kernel<<<s2_grid(S * S), 256>>>(
                    backend.witness(P_ALL).gpu_data, p_sl.gpu_data, b, h, S, H, false);
                s2_extract_bhs_slice_kernel<<<s2_grid(S * S), 256>>>(
                    backend.witness(P_ALL).gpu_data, pt_sl.gpu_data, b, h, S, H, true);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(gcontext).gpu_data, gc_sl.gpu_data, b, h, S, HD, D, false);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(v).gpu_data, vt_sl.gpu_data, b, h, S, HD, D, true);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(qr).gpu_data, qr_sl.gpu_data, b, h, S, HD, D, false);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(kr).gpu_data, kr_sl.gpu_data, b, h, S, HD, D, false);
                check_s2_cuda(cudaGetLastError(), "p2 bwd head slice launch");
                check_s2_cuda(cudaDeviceSynchronize(), "p2 bwd head slice sync");

                auto gvs_raw = gpu_matmul_phys(pt_sl, gc_sl, S, S, HD);
                auto gvs = gpu_rescale_centered_only(*gvs_raw, S, HD, Q);
                s2_write_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    gvs->gpu_data, gv_t->gpu_data, b, h, S, HD, D);

                auto gp_raw = gpu_matmul_phys(gc_sl, vt_sl, S, HD, S);
                auto gp = gpu_rescale_centered_only(*gp_raw, S, S, Q);
                auto gs = compute_softmax_bwd_only(p_sl, *gp, S, Q);
                auto gs_sraw = gpu_scale(*gs, cfg.attn_scale_q);
                auto gs_pre = gpu_rescale_centered_only(*gs_sraw, S, S, Q);

                auto gqr_raw = gpu_matmul_phys(*gs_pre, kr_sl, S, S, HD);
                auto gqrs = gpu_rescale_centered_only(*gqr_raw, S, HD, Q);
                s2_write_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    gqrs->gpu_data, gqr_t->gpu_data, b, h, S, HD, D);

                auto gs_pre_t = gpu_transpose_padded(*gs_pre, S, S, S);
                auto gkr_raw = gpu_matmul_phys(*gs_pre_t, qr_sl, S, S, HD);
                auto gkrs = gpu_rescale_centered_only(*gkr_raw, S, HD, Q);
                s2_write_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    gkrs->gpu_data, gkr_t->gpu_data, b, h, S, HD, D);
                check_s2_cuda(cudaGetLastError(), "p2 bwd head write launch");
                check_s2_cuda(cudaDeviceSynchronize(), "p2 bwd head write sync");
            }
        }
    }
    const std::uint32_t GV = ex.commit_next(std::move(gv_t));
    const std::uint32_t GQR = ex.commit_next(std::move(gqr_t));
    const std::uint32_t GKR = ex.commit_next(std::move(gkr_t));

    {
        FrTensor p_sl(S * S), pt_sl(S * S), gc_sl(S * HD), vt_sl(HD * S), qr_sl(S * HD), kr_sl(S * HD);
        for (uint b = 0; b < B; ++b) {
            for (uint h = 0; h < H; ++h) {
                s2_extract_bhs_slice_kernel<<<s2_grid(S * S), 256>>>(
                    backend.witness(P_ALL).gpu_data, p_sl.gpu_data, b, h, S, H, false);
                s2_extract_bhs_slice_kernel<<<s2_grid(S * S), 256>>>(
                    backend.witness(P_ALL).gpu_data, pt_sl.gpu_data, b, h, S, H, true);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(gcontext).gpu_data, gc_sl.gpu_data, b, h, S, HD, D, false);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(v).gpu_data, vt_sl.gpu_data, b, h, S, HD, D, true);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(qr).gpu_data, qr_sl.gpu_data, b, h, S, HD, D, false);
                s2_extract_head_slice_kernel<<<s2_grid(S * HD), 256>>>(
                    backend.witness(kr).gpu_data, kr_sl.gpu_data, b, h, S, HD, D, false);
                check_s2_cuda(cudaGetLastError(), "p2 prove bwd head slice launch");
                check_s2_cuda(cudaDeviceSynchronize(), "p2 prove bwd head slice sync");

                ex.prove_matmul_rescaled_into(pt_sl, gc_sl, S, S, HD, Q);
                const std::uint32_t gp = ex.prove_matmul_rescaled_new(gc_sl, vt_sl, S, HD, S, Q);
                const std::uint32_t gs = ex.prove_softmax_bwd(p_sl, gp, cfg);
                backend.release_local_witness(gp);

                auto gs_sraw_t = gpu_scale(backend.witness(gs), cfg.attn_scale_q);
                auto gs_pre_t = gpu_rescale_centered_only(*gs_sraw_t, S, S, Q);
                const std::uint32_t gs_sraw = ex.commit_next(std::move(gs_sraw_t));
                const std::uint32_t gs_pre = ex.commit_next(std::move(gs_pre_t));
                ex.prove_next(kRecAffineEqual);
                backend.release_local_witness(gs);
                ex.prove_rescale(backend.witness(gs_sraw), S, S, Q);
                backend.release_local_witness(gs_sraw);

                ex.prove_matmul_rescaled_into(backend.witness(gs_pre), kr_sl, S, S, HD, Q);
                auto gs_pre_tr = gpu_transpose_padded(backend.witness(gs_pre), S, S, S);
                ex.prove_matmul_rescaled_into(*gs_pre_tr, qr_sl, S, S, HD, Q);
                backend.release_local_witness(gs_pre);
            }
        }
    }
    backend.release_local_witness(P_ALL);
    backend.release_local_witness(gcontext);
    backend.release_local_witness(v);
    backend.release_local_witness(qr);
    backend.release_local_witness(kr);

    // ---- Sub-stage 6: Backward RoPE, Deferred 1/T LoRA dB/dA & Downstream GH[l] ----
    const std::uint32_t gq = ex.prove_rope(GQR, cfg, false);
    backend.release_local_witness(GQR);
    const std::uint32_t gk = ex.prove_rope(GKR, cfg, false);
    backend.release_local_witness(GKR);

    auto gv_tr = gpu_transpose_padded(backend.witness(GV), T, D, D);
    const std::uint32_t dB_unsc = ex.prove_matmul_rescaled_new(
        *gv_tr, backend.witness(low), D, T, R, Q);
    gv_tr.reset();
    backend.release_local_witness(low);
    ex.prove_rescale(backend.witness(dB_unsc), D, R, T);
    backend.release_local_witness(dB_unsc);

    const std::uint32_t dl = ex.prove_matmul_rescaled_new(
        backend.witness(GV), backend.witness(lora_b), T, D, R, Q);
    auto dl_tr = gpu_transpose_padded(backend.witness(dl), T, R, R);
    const std::uint32_t dA_unsc = ex.prove_matmul_rescaled_new(
        *dl_tr, backend.witness(n1), R, T, D, Q);
    dl_tr.reset();
    backend.release_local_witness(n1);
    ex.prove_rescale(backend.witness(dA_unsc), R, D, T);
    backend.release_local_witness(dA_unsc);

    auto w_q_t = gpu_transpose_padded(backend.witness(w_q), D, D, D);
    const std::uint32_t gn1_q = ex.prove_matmul_rescaled_new(
        backend.witness(gq), *w_q_t, T, D, D, Q);
    w_q_t.reset();
    backend.release_local_witness(gq);

    auto w_k_t = gpu_transpose_padded(backend.witness(w_k), D, D, D);
    const std::uint32_t gn1_k = ex.prove_matmul_rescaled_new(
        backend.witness(gk), *w_k_t, T, D, D, Q);
    w_k_t.reset();
    backend.release_local_witness(gk);

    auto w_v_t = gpu_transpose_padded(backend.witness(w_v), D, D, D);
    const std::uint32_t gn1_v = ex.prove_matmul_rescaled_new(
        backend.witness(GV), *w_v_t, T, D, D, Q);
    w_v_t.reset();
    backend.release_local_witness(GV);

    const std::uint32_t gn1_lora = ex.prove_matmul_rescaled_new(
        backend.witness(dl), backend.witness(lora_a), T, R, D, Q);
    backend.release_local_witness(dl);

    auto gn1_t = gpu_add4(backend.witness(gn1_q), backend.witness(gn1_k),
                          backend.witness(gn1_v), backend.witness(gn1_lora));
    const std::uint32_t gn1 = ex.commit_next(std::move(gn1_t));
    ex.prove_next(kRecAffineEqual);
    backend.release_local_witness(gn1_q);
    backend.release_local_witness(gn1_k);
    backend.release_local_witness(gn1_v);
    backend.release_local_witness(gn1_lora);

    const std::uint32_t gx_norm = ex.prove_rms_norm_bwd(x_tid, w_g1, gn1, inv1, cfg);
    backend.release_local_witness(gn1);
    backend.release_local_witness(inv1);

    ex.prove_next(kRecAffineEqual);  // dx = gr1 + gx_norm
    backend.release_local_witness(gr1);
    backend.release_local_witness(gx_norm);

    if (l + 1U < cfg.num_layers) {
        ex.prove_next(kRecLayerBoundary);
    }
    ex.finish();
}

// ---- Stage L+1 HEAD_CE Prover ----

void prove_s2_head_ce_stage(S2StreamingProverBackend& backend,
                            const UnitS2StageSchedule& stg,
                            const std::vector<std::uint32_t>& targets,
                            const uint* d_targets,
                            const UnitS2Config& cfg,
                            std::vector<std::uint8_t>& stage_buf,
                            std::size_t& peak_gpu_alloc_bytes) {
    S2StageExecutor ex(backend, stg, stage_buf);

    const uint T = cfg.total_tokens();
    const uint D = cfg.hidden_dim;
    const uint V = cfg.vocab_size;
    const uint Q = cfg.fixed_point_q;
    const uint QP = cfg.prob_scale_p;
    const uint L = cfg.num_layers;

    const std::uint32_t h_final = cfg.tid_h(L);
    const std::uint32_t w_gf = cfg.tid_w_gamma_final();
    const std::uint32_t w_lm = cfg.tid_w_lm_head();
    if (backend.timing()) backend.timing()->set_phase(kPhaseLoss);

    // 1. Final RMSNorm
    auto rms_f = ex.prove_rms_norm_fwd(h_final, w_gf, cfg);
    const std::uint32_t inv_f = rms_f.first;
    const std::uint32_t hf = rms_f.second;

    // 2. Output head: logits = hf @ W_LM_HEAD^T / Q
    std::uint32_t logits = 0U;
    if (!cfg.vocab_sharded2()) {
        auto w_lm_t = gpu_transpose_padded(backend.witness(w_lm), V, D, D);
        update_peak_gpu(peak_gpu_alloc_bytes);
        logits = ex.prove_matmul_rescaled_new(
            backend.witness(hf), *w_lm_t, T, D, V, Q);
        update_peak_gpu(peak_gpu_alloc_bytes);
        w_lm_t.reset();
    } else {
        const uint V0 = cfg.vocab_shard0_rows();
        const uint V1 = cfg.vocab_shard1_rows();
        const uint Vp = unit_next_pow2_u32(V);
        const std::uint32_t w_lm_s1 = cfg.tid_w_lm_head_s1();
        std::unique_ptr<FrTensor> lr_s0;
        {
            auto w0_t = gpu_transpose_padded(backend.witness(w_lm), V0, D, D);
            lr_s0 = gpu_matmul_phys(backend.witness(hf), *w0_t, T, D, V0);
            update_peak_gpu(peak_gpu_alloc_bytes);
        }
        std::unique_ptr<FrTensor> lr_s1;
        {
            auto w1_t = gpu_transpose_padded(backend.witness(w_lm_s1), V1, D, D);
            lr_s1 = gpu_matmul_phys(backend.witness(hf), *w1_t, T, D, V1);
            update_peak_gpu(peak_gpu_alloc_bytes);
        }
        auto logits_raw_t = merge_vocab_shards_cols_gpu(*lr_s0, *lr_s1, T, V0, V1, Vp);
        lr_s0.reset();
        lr_s1.reset();
        auto logits_t = gpu_rescale_centered_only(*logits_raw_t, T, V, Q);
        const std::uint32_t logits_raw = ex.commit_zp_next(std::move(logits_raw_t));
        logits = ex.commit_zp_next(std::move(logits_t));
        ex.prove_next(kRecMatmul);  // shard 0
        ex.prove_next(kRecMatmul);  // shard 1
        ex.prove_rescale(backend.witness(logits_raw), T, V, Q);
        backend.release_local_witness(logits_raw);
    }
    backend.release_local_witness(hf);

    // 3. VocabSoftmaxCE witnesses
    const FrTensor* w_lm_s1_ptr =
        cfg.vocab_sharded2() ? &backend.witness(cfg.tid_w_lm_head_s1()) : nullptr;
    auto ce = compute_head_ce_from_logits(
        backend.ctx(), backend.witness(logits), backend.witness(w_lm),
        backend.witness(h_final), backend.witness(w_gf), backend.witness(inv_f),
        targets, d_targets, cfg, true, w_lm_s1_ptr);

    const std::uint32_t sel = ex.commit_zp_next(std::move(ce.sel));
    const std::uint32_t shifted = ex.commit_zp_next(std::move(ce.shifted));
    const std::uint32_t neg_sh = ex.commit_zp_next(std::move(ce.neg_sh));
    const std::uint32_t d0 = ex.commit_zp_next(std::move(ce.d0));
    const std::uint32_t d1 = ex.commit_zp_next(std::move(ce.d1));
    const std::uint32_t e0 = ex.commit_zp_next(std::move(ce.e0));
    const std::uint32_t e1 = ex.commit_zp_next(std::move(ce.e1));
    const std::uint32_t q_prod = ex.commit_zp_next(std::move(ce.q_prod));
    const std::uint32_t rem = ex.commit_zp_next(std::move(ce.rem));
    const std::uint32_t rem_sl = ex.commit_zp_next(std::move(ce.rem_sl));
    const std::uint32_t p_ce = ex.commit_zp_next(std::move(ce.p_ce));

    const std::uint32_t max_v = ex.commit_next(std::move(ce.max_v));
    const std::uint32_t den_ce = ex.commit_next(std::move(ce.den_ce));
    const std::uint32_t half_ce = ex.commit_next(std::move(ce.half_ce));
    const std::uint32_t parity_ce = ex.commit_next(std::move(ce.parity_ce));
    ce.exp_v.reset();  // Recomputed cleanly by prove_hadamard_rescaled_new(e0, e1)

    ex.prove_next(kRecHadamard);     // sel * sel = sel
    ex.prove_next(kRecMatmul);       // sel @ 1_V = 1_T
    ex.prove_next(kRecAffineEqual);  // shifted = logits - max_v
    backend.release_local_witness(logits);
    backend.release_local_witness(max_v);
    ex.prove_next(kRecAffineEqual);  // neg_sh = -shifted
    ex.prove_next(kRecHadamard);     // sel * neg_sh = 0
    backend.release_local_witness(sel);
    ex.prove_next(kRecAffineEqual);  // neg_sh = d0 + 4096*d1
    backend.release_local_witness(neg_sh);
    ex.prove_lookup_mapping(d0, e0, kTableExpLo4096);
    ex.prove_lookup_mapping(d1, e1, kTableExpHi16384);
    backend.release_local_witness(d0);
    backend.release_local_witness(d1);
    const std::uint32_t exp_v = ex.prove_hadamard_rescaled_new(
        backend.witness(e0), backend.witness(e1), T, V, Q);
    backend.release_local_witness(e0);
    backend.release_local_witness(e1);

    ex.prove_next(kRecMatmul);       // den_ce = exp_v @ 1_V
    ex.prove_next(kRecHadamard);     // parity_ce^2 = parity_ce
    ex.prove_next(kRecAffineEqual);  // den_ce = 2*half_ce + parity_ce
    backend.release_local_witness(parity_ce);
    ex.prove_radix16(half_ce, backend.witness(half_ce), 1U, T, 2U);
    ex.prove_radix16(p_ce, backend.witness(p_ce), T, V, 2U);
    ex.prove_next(kRecHadamard);     // q_prod = p_ce * den_ce
    ex.prove_next(kRecAffineEqual);  // QP*exp_v + half_ce = q_prod + rem
    backend.release_local_witness(exp_v);
    backend.release_local_witness(half_ce);
    backend.release_local_witness(q_prod);
    ex.prove_radix16(rem, backend.witness(rem), T, V, 2U);
    ex.prove_radix16(rem_sl, backend.witness(rem_sl), T, V, 2U);
    ex.prove_next(kRecAffineEqual);  // rem + rem_sl + 1 = den_ce
    backend.release_local_witness(rem);
    backend.release_local_witness(rem_sl);

    // 4. LogDenUniqueMid(den_ce -> log_den)
    const std::uint32_t e_ce = ex.commit_next(std::move(ce.e_ce));
    const std::uint32_t pow2_ce = ex.commit_next(std::move(ce.pow2_ce));
    const std::uint32_t log_e_ce = ex.commit_next(std::move(ce.log_e_ce));
    const std::uint32_t m_idx_ce = ex.commit_next(std::move(ce.m_idx_ce));
    const std::uint32_t m_ce = ex.commit_next(std::move(ce.m_ce));
    const std::uint32_t log_m_ce = ex.commit_next(std::move(ce.log_m_ce));
    const std::uint32_t prod_ce = ex.commit_next(std::move(ce.prod_ce));
    const std::uint32_t r_ce = ex.commit_next(std::move(ce.r_ce));
    const std::uint32_t r_sl_ce = ex.commit_next(std::move(ce.r_sl_ce));
    const std::uint32_t log_den = ex.commit_next(std::move(ce.log_den));

    ex.prove_lookup_mapping(e_ce, pow2_ce, kTablePow2_16);
    ex.prove_lookup_mapping(e_ce, log_e_ce, kTableLogExp16);
    backend.release_local_witness(e_ce);
    ex.prove_lookup_mapping(m_idx_ce, log_m_ce, kTableLogMantMid32768);
    ex.prove_next(kRecAffineEqual);  // m_ce - m_idx_ce - 32768 = 0
    backend.release_local_witness(m_idx_ce);
    ex.prove_next(kRecHadamard);     // prod_ce = pow2_ce * m_ce
    backend.release_local_witness(m_ce);
    ex.prove_next(kRecAffineEqual);  // den_ce = 2*prod_ce + r_ce
    backend.release_local_witness(den_ce);
    backend.release_local_witness(prod_ce);
    ex.prove_next(kRecAffineEqual);  // r_sl_ce + r_ce + 1 = 2*pow2_ce
    backend.release_local_witness(pow2_ce);
    ex.prove_lookup_range(r_ce, 0, 65536U);
    ex.prove_lookup_range(r_sl_ce, 0, 65536U);
    backend.release_local_witness(r_ce);
    backend.release_local_witness(r_sl_ce);
    ex.prove_next(kRecAffineEqual);  // log_den = log_e_ce + log_m_ce
    backend.release_local_witness(log_e_ce);
    backend.release_local_witness(log_m_ce);

    // 5. Target loss & scalar LOSS_MEAN (1, 2) binding
    const std::uint32_t tgt_prod = ex.commit_zp_next(std::move(ce.tgt_prod));
    const std::uint32_t tgt_shifted = ex.commit_next(std::move(ce.tgt_shifted));
    const std::uint32_t loss_rows = ex.commit_next(std::move(ce.loss_rows));
    const std::uint32_t loss_sum = ex.commit_next(std::move(ce.loss_sum));

    ex.prove_next(kRecHadamard);     // tgt_prod = shifted * one_hot_targets
    backend.release_local_witness(shifted);
    ex.prove_next(kRecMatmul);       // tgt_shifted = tgt_prod @ 1_V
    backend.release_local_witness(tgt_prod);
    ex.prove_next(kRecAffineEqual);  // loss_rows = log_den - tgt_shifted
    backend.release_local_witness(log_den);
    backend.release_local_witness(tgt_shifted);
    ex.prove_next(kRecMatmul);       // loss_sum = loss_rows @ PUB_ONES_T_COL0
    backend.release_local_witness(loss_rows);
    ex.prove_rescale(backend.witness(loss_sum), 1U, 2U, T);
    backend.release_local_witness(loss_sum);
    if (cfg.is_v13) {
        ex.prove_next(kRecHadamard);  // LOSS_MEAN == LOSS_MEAN * PUB_ONE_COL0 (hides loss_mean_q)
    } else {
        ex.prove_next(kRecAffineEqual);  // LOSS_MEAN == loss_mean_q * PUB_ONE_COL0
    }

    // 6. Output head & final RMSNorm backward -> GH[L]
    if (backend.timing()) backend.timing()->set_phase(kPhaseBackward);
    const std::uint32_t d_logits = ex.commit_zp_next(std::move(ce.d_logits));
    ex.prove_next(kRecAffineEqual);  // d_logits = p_ce - QP * one_hot_targets
    backend.release_local_witness(p_ce);

    std::uint32_t d_hf = 0U;
    if (!cfg.vocab_sharded2()) {
        d_hf = ex.prove_matmul_rescaled_new(
            backend.witness(d_logits), backend.witness(w_lm), T, V, D, QP);
    } else {
        const uint V0 = cfg.vocab_shard0_rows();
        const uint V1 = cfg.vocab_shard1_rows();
        const uint Vp = unit_next_pow2_u32(V);
        const std::uint32_t w_lm_s1 = cfg.tid_w_lm_head_s1();
        auto dl_s0 = extract_vocab_shard_cols_gpu(backend.witness(d_logits), T, Vp, 0U, V0);
        auto d_hf_s0_t = gpu_matmul_phys(*dl_s0, backend.witness(w_lm), T, V0, D);
        dl_s0.reset();
        auto dl_s1 = extract_vocab_shard_cols_gpu(backend.witness(d_logits), T, Vp, V0, V1);
        auto d_hf_s1_t = gpu_matmul_phys(*dl_s1, backend.witness(w_lm_s1), T, V1, D);
        dl_s1.reset();
        auto d_hf_raw_t = gpu_add2(*d_hf_s0_t, *d_hf_s1_t);
        auto d_hf_t = gpu_rescale_centered_only(*d_hf_raw_t, T, D, QP);

        const std::uint32_t d_hf_s0 = ex.commit_next(std::move(d_hf_s0_t));
        const std::uint32_t d_hf_s1 = ex.commit_next(std::move(d_hf_s1_t));
        const std::uint32_t d_hf_raw = ex.commit_next(std::move(d_hf_raw_t));
        d_hf = ex.commit_next(std::move(d_hf_t));
        ex.prove_next(kRecMatmul);       // d_hf_s0 = d_logits_s0 @ w_lm
        ex.prove_next(kRecMatmul);       // d_hf_s1 = d_logits_s1 @ w_lm_s1
        ex.prove_next(kRecAffineEqual);  // d_hf_raw = d_hf_s0 + d_hf_s1
        backend.release_local_witness(d_hf_s0);
        backend.release_local_witness(d_hf_s1);
        ex.prove_rescale(backend.witness(d_hf_raw), T, D, QP);
        backend.release_local_witness(d_hf_raw);
    }
    backend.release_local_witness(d_logits);

    const std::uint32_t gh_f = ex.prove_rms_norm_bwd(h_final, w_gf, d_hf, inv_f, cfg);
    backend.release_local_witness(d_hf);
    backend.release_local_witness(inv_f);
    ex.prove_next(kRecAffineEqual);  // GH[L] == gh_f
    backend.release_local_witness(gh_f);

    ex.finish();
}

// ---- Optional Oracle Dump & Timing JSON Writers ----

void write_i64_dump_file(const std::string& path, const std::vector<Fr_t>& frs) {
    std::vector<std::int64_t> out(frs.size());
    for (std::size_t i = 0; i < frs.size(); ++i) out[i] = host_fr_to_i64(frs[i]);
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw UnitProofError("ERR_IO", "failed writing oracle dump: " + path);
    if (!out.empty()) {
        ofs.write(reinterpret_cast<const char*>(out.data()),
                  static_cast<std::streamsize>(out.size() * sizeof(std::int64_t)));
    }
    ofs.flush();
    ofs.close();
    if (!ofs) throw UnitProofError("ERR_IO", "failed flushing/closing oracle dump: " + path);
}

void write_timing_json(const std::string& path,
                       const UnitS2RunConfig& run_cfg,
                       const UnitS2RunResult& res) {
    // Belt-and-suspenders inode check: never truncate completed statement/proof files.
    auto same_existing_file = [](const std::string& a, const std::string& b) -> bool {
        if (a.empty() || b.empty()) return false;
        struct stat sa{};
        struct stat sb{};
        return ::stat(a.c_str(), &sa) == 0 && ::stat(b.c_str(), &sb) == 0 &&
               sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
    };
    if (same_existing_file(path, run_cfg.statement_path) ||
        same_existing_file(path, run_cfg.proof_path)) {
        throw UnitProofError(
            "ERR_IO",
            "refusing to overwrite statement or proof with --timing-json: " + path);
    }
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs) throw UnitProofError("ERR_IO", "failed writing timing JSON: " + path);
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n"
        << "  \"num_layers\": " << run_cfg.cfg.num_layers << ",\n"
        << "  \"batch_size\": " << run_cfg.cfg.batch_size << ",\n"
        << "  \"seq_len\": " << run_cfg.cfg.seq_len << ",\n"
        << "  \"hidden_dim\": " << run_cfg.cfg.hidden_dim << ",\n"
        << "  \"ffn_dim\": " << run_cfg.cfg.ffn_dim << ",\n"
        << "  \"num_heads\": " << run_cfg.cfg.num_heads << ",\n"
        << "  \"head_dim\": " << run_cfg.cfg.head_dim << ",\n"
        << "  \"lora_rank\": " << run_cfg.cfg.lora_rank << ",\n"
        << "  \"vocab_size\": " << run_cfg.cfg.vocab_size << ",\n"
        << "  \"format_version\": \""
        << (run_cfg.is_v13 ? "1.3" : (run_cfg.is_v12 ? "1.2" : "1.1")) << "\",\n"
        << "  \"vocab_sharded2\": " << (run_cfg.cfg.vocab_sharded2() ? "true" : "false") << ",\n"
        << "  \"total_records\": " << res.total_records << ",\n"
        << "  \"total_tensors\": " << res.total_tensors << ",\n";
    if (!run_cfg.is_v13) {
        ofs << "  \"loss_mean_q\": " << res.loss_mean_q << ",\n";
    }
    ofs << "  \"stmt_bytes\": " << res.stmt_bytes << ",\n"
        << "  \"proof_bytes\": " << res.proof_bytes << ",\n"
        << "  \"peak_gpu_alloc_bytes\": " << res.peak_gpu_alloc_bytes << ",\n"
        << "  \"statement_sha256\": \""
        << unit_bytes_to_hex(res.statement_sha256.data(), res.statement_sha256.size()) << "\",\n"
        << "  \"transcript_digest\": \""
        << unit_bytes_to_hex(res.final_transcript_digest.data(),
                             res.final_transcript_digest.size())
        << "\",\n"
        << "  \"pass1_embed_s\": " << res.pass1_embed_s << ",\n"
        << "  \"pass1_fwd_s\": " << res.pass1_fwd_s << ",\n"
        << "  \"pass1_head_ce_s\": " << res.pass1_head_ce_s << ",\n"
        << "  \"pass1_bwd_s\": " << res.pass1_bwd_s << ",\n"
        << "  \"pass2_embed_s\": " << res.pass2_embed_s << ",\n"
        << "  \"pass2_layers_s\": " << res.pass2_layers_s << ",\n"
        << "  \"pass2_head_ce_s\": " << res.pass2_head_ce_s << ",\n"
        << "  \"total_s\": " << res.total_s << ",\n";
    res.timing.write_json_fields(ofs, "  ");
    ofs << ",\n"
        << "  \"layer_prove_s\": [";
    for (std::size_t i = 0; i < res.layer_prove_s.size(); ++i) {
        if (i > 0U) ofs << ", ";
        ofs << res.layer_prove_s[i];
    }
    ofs << "]\n}\n";
    ofs.flush();
    ofs.close();
    if (!ofs) throw UnitProofError("ERR_IO", "failed flushing/closing timing JSON: " + path);
}

}  // namespace

verilora_unit::UnitWitnessTag unit_witness_tag_gpu(
    const std::string& sk, const std::string& scope, const FrTensor& tensor,
    std::uint32_t rows, std::uint32_t cols) {
    static_assert(sizeof(Fr_t) == 32, "unexpected device Fr layout");
    if (static_cast<std::uint64_t>(rows)*cols != tensor.size || sk.empty() || !tensor.size) {
        throw UnitProofError("ERR_BOUNDS", "invalid witness blinding input");
    }
    constexpr auto step = verilora_unit::detail::kWitnessChunkElems;
    const auto count = tensor.size / step;
    if (count >= 128 && tensor.size % step == 0) {
        static_assert(sizeof(verilora_sha256::Digest) == 32, "unexpected SHA-256 digest size");
        std::vector<verilora_sha256::Digest> digests(count);
        const auto bytes = digests.size()*sizeof(digests.front());
        S2DevMemGuard output;
        check_s2_cuda(cudaMalloc(&output.ptr, bytes), "witness digest allocation");
        s2_witness_chunks_kernel<<<s2_grid(count, 32), 32>>>(
            tensor.gpu_data, static_cast<uint>(count), verilora_sha256::Constants{},
            static_cast<uint*>(output.ptr));
        check_s2_cuda(cudaGetLastError(), "witness digest launch");
        check_s2_cuda(cudaMemcpy(digests.data(), output.ptr, bytes, cudaMemcpyDeviceToHost),
                      "witness digest readback");
        return verilora_unit::detail::finish_witness_tag(sk, scope, rows, cols, digests);
    }
    return unit_witness_tag(sk, scope, rows, cols,
        [&](std::size_t first, std::size_t n, std::uint8_t* dst) {
            check_s2_cuda(cudaMemcpy(dst, tensor.gpu_data + first, 32*n, cudaMemcpyDeviceToHost),
                          "read tensor for blinding");
        });
}

UnitS2RunResult unit_run_s2_multilayer_proof(const UnitProverContext& ctx,
                                             const UnitS2RunConfig& run_cfg) {
    const auto t_total0 = Clock::now();
    UnitS2Config cfg = run_cfg.cfg;
    const bool is_v13 = run_cfg.is_v13;
    const bool blinded = run_cfg.is_v12 || is_v13;
    cfg.is_v13 = is_v13;
    cfg.validate_bounds();
    if (cfg.state_shift != 0U && !is_v13) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "--state-shift requires VLUNIT v1.3");
    }
    const bool sharded = cfg.vocab_sharded2();

    if (run_cfg.oracle_only && run_cfg.dump_oracle_dir.empty()) {
        throw UnitProofError("ERR_IO", "--oracle-only requires --dump-oracle-dir");
    }
    if (blinded && !run_cfg.oracle_only) {
        if (run_cfg.blinding_key.empty() || run_cfg.step_id == 0ULL) {
            throw UnitProofError("ERR_BOUNDS",
                                 "VLUNIT v1.2/v1.3 requires --blinding-key-file and --step-id >= 1");
        }
    }
    if (run_cfg.has_external_bindings && !blinded) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "external bindings require VLUNIT v1.2/v1.3 (--v12 or --v13)");
    }

    bool has_base_archive = false;
    UnitBaseCommitArchive base_archive{};
    std::array<std::uint8_t, 32> base_archive_sha256{};
    if (!run_cfg.oracle_only && !run_cfg.base_commit_path.empty()) {
        base_archive = UnitBaseCommitArchive::deserialize_file(
            run_cfg.base_commit_path, &base_archive_sha256);
        const bool want_blinded = blinded;
        const bool got_blinded = (base_archive.flags & kUnitFlagBlindedCommitments) != 0U;
        if (want_blinded != got_blinded) {
            throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                                 "VLUBASE blinding mode disagrees with prover mode");
        }
        const bool got_sharded = (base_archive.flags & kUnitFlagVocabSharded2) != 0U;
        if (got_sharded != sharded) {
            throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                                 "VLUBASE vocab_sharded2 flag disagrees with prover config");
        }
        if (base_archive.num_layers != cfg.num_layers ||
            base_archive.hidden_dim != cfg.hidden_dim ||
            base_archive.ffn_dim != cfg.ffn_dim ||
            base_archive.num_heads != cfg.num_heads ||
            base_archive.head_dim != cfg.head_dim ||
            base_archive.vocab_size != cfg.vocab_size ||
            base_archive.model_digest != run_cfg.model_digest ||
            base_archive.model_revision != run_cfg.model_revision) {
            throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                                 "VLUBASE header metadata does not match prover config");
        }
        has_base_archive = true;
    }

    UnitDatasetCommit dataset_commit{};
    std::array<std::uint8_t, 32> dataset_commit_sha256{};
    if (!run_cfg.oracle_only && run_cfg.has_external_bindings) {
        if (!has_base_archive || run_cfg.dataset_commit_path.empty()) {
            throw UnitProofError(
                "ERR_UNSUPPORTED_FLAGS",
                "VLUNIT v1.2/v1.3 external bindings require --base-commit and --dataset-commit");
        }
        if (run_cfg.kappa == 0ULL) {
            throw UnitProofError("ERR_EXT_GRAD_MISMATCH", "VLUNIT v1.2/v1.3 requires --kappa >= 1");
        }
        if (run_cfg.sample_indices.size() != cfg.batch_size) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "--sample-indices count != batch_size");
        }
        dataset_commit = UnitDatasetCommit::deserialize_file(
            run_cfg.dataset_commit_path, &dataset_commit_sha256);
        if (is_v13 && !dataset_commit.is_v2) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "VLUNIT v1.3 requires VLUDATA v2 (--v2)");
        }
        if (dataset_commit.seq_len != cfg.seq_len ||
            dataset_commit.vocab_size != cfg.vocab_size) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "VLUDATA seq_len/vocab_size disagrees with prover config");
        }
        for (std::uint32_t idx : run_cfg.sample_indices) {
            if (idx >= dataset_commit.num_samples) {
                throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                     "sample_index >= VLUDATA.num_samples");
            }
        }
        if ((dataset_commit.flags & kUnitFlagBlindedCommitments) != 0U &&
            run_cfg.dataset_blinding_key.empty()) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "blinded VLUDATA requires --dataset-key-file");
        }
    }

    const uint L = cfg.num_layers;
    const uint T = cfg.total_tokens();
    const uint D = cfg.hidden_dim;
    const uint V = cfg.vocab_size;

    if (run_cfg.token_ids.size() != T || run_cfg.targets.size() != T) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "token_ids/targets length != batch_size * seq_len");
    }
    for (uint t = 0; t < T; ++t) {
        if (run_cfg.token_ids[t] >= V || run_cfg.targets[t] >= V) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA", "token_id/target >= vocab_size");
        }
    }

    UnitS2RunResult res{};
    res.layer_prove_s.resize(L, 0.0);

    // Build dynamic RoPE tables on CPU + GPU once for (S, HD, rope_theta_num).
    const UnitRopeTables rope_cpu =
        UnitRopeTables::build(cfg.seq_len, cfg.head_dim, cfg.rope_theta_num);
    FrTensor rope_cos_gpu(static_cast<uint>(rope_cpu.cos_i32.size()), rope_cpu.cos_i32.data());
    FrTensor rope_sin_gpu(static_cast<uint>(rope_cpu.sin_i32.size()), rope_cpu.sin_i32.data());

    S2DevMemGuard g_toks, g_tgts;
    check_s2_cuda(cudaMalloc(&g_toks.ptr, sizeof(uint) * T), "toks malloc");
    check_s2_cuda(cudaMalloc(&g_tgts.ptr, sizeof(uint) * T), "tgts malloc");
    check_s2_cuda(cudaMemcpy(g_toks.ptr, run_cfg.token_ids.data(), sizeof(uint) * T,
                             cudaMemcpyHostToDevice),
                  "toks upload");
    check_s2_cuda(cudaMemcpy(g_tgts.ptr, run_cfg.targets.data(), sizeof(uint) * T,
                             cudaMemcpyHostToDevice),
                  "tgts upload");
    const uint* d_tokens = static_cast<const uint*>(g_toks.ptr);
    const uint* d_targets = static_cast<const uint*>(g_tgts.ptr);

    const std::vector<UnitTensorMeta> bmetas = unit_expected_v11_boundaries(cfg);
    std::vector<UnitTensorDecl> boundaries(bmetas.size());
    std::vector<std::vector<UnitFr>> boundary_blinders(bmetas.size());
    std::vector<bool> boundary_done(bmetas.size(), false);

    auto commit_boundary = [&](std::uint32_t tid, const FrTensor& phys) {
        if (tid >= bmetas.size() || boundary_done[tid]) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "invalid or duplicate boundary commit tid=" + std::to_string(tid));
        }
        if (run_cfg.oracle_only) {
            boundary_done[tid] = true;
            return;
        }
        const UnitTensorMeta& m = bmetas[tid];
        const std::uint64_t expected =
            static_cast<std::uint64_t>(m.phys_rows) * static_cast<std::uint64_t>(m.phys_cols);
        if (static_cast<std::uint64_t>(phys.size) != expected) {
            throw UnitProofError("ERR_BOUNDS",
                                 "boundary tensor size mismatch tid=" + std::to_string(tid));
        }
        if (m.layout_kind == static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) &&
            (m.logical_rows < m.phys_rows || m.logical_cols < m.phys_cols)) {
            if (!unit_check_2d_zero_padded_gpu(phys, m.logical_rows, m.logical_cols,
                                               m.phys_rows, m.phys_cols)) {
                throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                     "Premise P1 violation in v1.1 boundary tid=" +
                                         std::to_string(tid));
            }
        }
        std::size_t arch_idx = 0U;
        UnitScopedTimer t_cm(&res.timing, kCatCommit);
        if (blinded) {
            boundary_blinders[tid] = derive_v12_boundary_blinders(cfg, bmetas, run_cfg.blinding_key,
                run_cfg.model_digest, run_cfg.step_id, run_cfg.unit_id, tid, phys,
                has_base_archive && !base_archive.witness_bound_blinders);
        }
        if (has_base_archive && is_base_weight_tid(cfg, tid, &arch_idx)) {
            boundaries[tid] = base_archive.tensors[arch_idx];
            boundary_done[tid] = true;
            return;
        }
        UnitTensorDecl d{};
        d.meta = m;
        if (blinded) {
            d.row_commitments = unit_commit_rows_blinded_gpu(
                ctx.G_col, ctx.H_blind, phys, boundary_blinders[tid], m.phys_rows, m.phys_cols);
        } else {
            d.row_commitments = unit_commit_rows_gpu(ctx.G_col, phys, m.phys_rows, m.phys_cols);
        }
        d.validate(m.layer_idx, false);
        boundaries[tid] = std::move(d);
        boundary_done[tid] = true;
    };

    // Host RAM boundary activation/gradient buffers (NO disk exchange!).
    std::vector<std::vector<Fr_t>> H_host(L + 1U);
    std::vector<std::vector<Fr_t>> GH_host(L + 1U);
    std::vector<std::vector<Fr_t>> dA_host(L);
    std::vector<std::vector<Fr_t>> dB_host(L);
    std::vector<Fr_t> loss_mean_host;
    std::int64_t loss_mean_q = 0;

    // =========================================================================
    // PASS 1: Exact Q16 Forward + Loss + Backward & Boundary Commitments
    //         (At most ONE layer resident on GPU at any time)
    // =========================================================================

    // 1a. Embedding: W_EMBED -> H[0] (and private one-hot token/target boundaries in v1.3)
    {
        const auto t0 = Clock::now();
        res.timing.set_phase(kPhaseEmbed);
        FrTensor h0(T * D);
        if (!sharded) {
            auto w_emb = load_or_synth_tensor(
                run_cfg, "embed_tokens.weight-int.bin", 1ULL, V, D, false, false, 4096);
            commit_boundary(cfg.tid_w_embed(), *w_emb);
            {
                UnitScopedTimer t_w(&res.timing, kCatWitness);
                s2_embed_gather_kernel<<<s2_grid(static_cast<std::uint64_t>(T) * D), 256>>>(
                    w_emb->gpu_data, d_tokens, h0.gpu_data, T, D);
                check_s2_cuda(cudaGetLastError(), "pass1 embed gather launch");
                check_s2_cuda(cudaDeviceSynchronize(), "pass1 embed gather sync");
            }
        } else {
            const uint V0 = cfg.vocab_shard0_rows();
            const uint V1 = cfg.vocab_shard1_rows();
            auto w_s0 = load_or_synth_tensor_row_slice(
                run_cfg, "embed_tokens.weight-int.bin", 1ULL, V, D, 0U, V0, 4096);
            commit_boundary(cfg.tid_w_embed(), *w_s0);
            auto w_s1 = load_or_synth_tensor_row_slice(
                run_cfg, "embed_tokens.weight-int.bin", 1ULL, V, D, V0, V1, 4096);
            commit_boundary(cfg.tid_w_embed_s1(), *w_s1);
            {
                UnitScopedTimer t_w(&res.timing, kCatWitness);
                s2_embed_gather_sharded2_kernel<<<s2_grid(static_cast<std::uint64_t>(T) * D), 256>>>(
                    w_s0->gpu_data, w_s1->gpu_data, d_tokens, h0.gpu_data, T, D, V0);
                check_s2_cuda(cudaGetLastError(), "pass1 embed sharded gather launch");
                check_s2_cuda(cudaDeviceSynchronize(), "pass1 embed sharded gather sync");
            }
        }
        commit_boundary(cfg.tid_h(0U), h0);
        if (is_v13) {
            auto oh_tok = build_onehot_gpu(d_tokens, T, V);
            commit_boundary(cfg.tid_onehot_tokens(), *oh_tok);
            oh_tok.reset();
            auto oh_tgt = build_onehot_gpu(d_targets, T, V);
            commit_boundary(cfg.tid_onehot_targets(), *oh_tgt);
            oh_tgt.reset();
        }
        {
            UnitScopedTimer t_tr(&res.timing, kCatTransfer);
            H_host[0] = download_fr(h0);
        }
        update_peak_gpu(res.peak_gpu_alloc_bytes);
        res.pass1_embed_s = std::chrono::duration<double>(Clock::now() - t0).count();
    }

    // 1b. Forward through layers 0 .. L-1 (1 layer resident on GPU at a time)
    {
        const auto t0 = Clock::now();
        res.timing.set_phase(kPhaseForward);
        for (uint l = 0; l < L; ++l) {
            LayerWeightsGpu lw = load_layer_weights_gpu(run_cfg, l);
            const uint base = cfg.layer_base_tid(l);
            commit_boundary(base + 0U, *lw.w_g1);
            commit_boundary(base + 1U, *lw.w_g2);
            commit_boundary(base + 2U, *lw.w_q);
            commit_boundary(base + 3U, *lw.w_k);
            commit_boundary(base + 4U, *lw.w_v);
            commit_boundary(base + 5U, *lw.w_o);
            commit_boundary(base + 6U, *lw.w_up);
            commit_boundary(base + 7U, *lw.w_gate);
            commit_boundary(base + 8U, *lw.w_down);
            commit_boundary(base + 9U, *lw.lora_a);
            commit_boundary(base + 10U, *lw.lora_b);

            std::unique_ptr<FrTensor> h_in;
            {
                UnitScopedTimer t_tr(&res.timing, kCatTransfer);
                h_in = upload_fr(H_host[l]);
            }
            LayerFwdPack fwd{};
            {
                UnitScopedTimer t_w(&res.timing, kCatWitness);
                fwd = compute_layer_fwd_only(
                    ctx, lw, *h_in, rope_cos_gpu, rope_sin_gpu, cfg, false);
            }
            commit_boundary(cfg.tid_h(l + 1U), *fwd.y);
            {
                UnitScopedTimer t_tr(&res.timing, kCatTransfer);
                H_host[l + 1U] = download_fr(*fwd.y);
            }
            update_peak_gpu(res.peak_gpu_alloc_bytes);
        }
        res.pass1_fwd_s = std::chrono::duration<double>(Clock::now() - t0).count();
    }

    // 1c. Final RMSNorm + 32k LM head + Cross-Entropy forward & backward -> LOSS_MEAN, GH[L]
    {
        const auto t0 = Clock::now();
        res.timing.set_phase(kPhaseLoss);
        auto w_gf = load_or_synth_tensor(
            run_cfg, "model.norm.weight-int.bin", 2ULL, 1U, D, false, true, 1024);
        commit_boundary(cfg.tid_w_gamma_final(), *w_gf);
        std::unique_ptr<FrTensor> h_L;
        {
            UnitScopedTimer t_tr(&res.timing, kCatTransfer);
            h_L = upload_fr(H_host[L]);
        }

        std::unique_ptr<FrTensor> w_lm;
        std::unique_ptr<FrTensor> w_lm_s1;
        std::unique_ptr<FrTensor> logits;
        RmsNormFwdWitness rms_f{};
        if (!sharded) {
            w_lm = load_or_synth_tensor(
                run_cfg, "lm_head.weight-int.bin", 3ULL, V, D, false, false, 1024);
            commit_boundary(cfg.tid_w_lm_head(), *w_lm);
            UnitScopedTimer t_w(&res.timing, kCatWitness);
            rms_f = compute_rms_norm_fwd_witness(*h_L, *w_gf, cfg, false);
            auto w_lm_t = gpu_transpose_padded(*w_lm, V, D, D);
            auto logits_raw = gpu_matmul_phys(*rms_f.out, *w_lm_t, T, D, V);
            update_peak_gpu(res.peak_gpu_alloc_bytes);
            w_lm_t.reset();
            logits = gpu_rescale_centered_only(*logits_raw, T, V, cfg.fixed_point_q);
        } else {
            const uint V0 = cfg.vocab_shard0_rows();
            const uint V1 = cfg.vocab_shard1_rows();
            const uint Vp = unit_next_pow2_u32(V);
            w_lm = load_or_synth_tensor_row_slice(
                run_cfg, "lm_head.weight-int.bin", 3ULL, V, D, 0U, V0, 1024);
            commit_boundary(cfg.tid_w_lm_head(), *w_lm);
            w_lm_s1 = load_or_synth_tensor_row_slice(
                run_cfg, "lm_head.weight-int.bin", 3ULL, V, D, V0, V1, 1024);
            commit_boundary(cfg.tid_w_lm_head_s1(), *w_lm_s1);
            UnitScopedTimer t_w(&res.timing, kCatWitness);
            rms_f = compute_rms_norm_fwd_witness(*h_L, *w_gf, cfg, false);
            std::unique_ptr<FrTensor> lr_s0;
            {
                auto w0_t = gpu_transpose_padded(*w_lm, V0, D, D);
                lr_s0 = gpu_matmul_phys(*rms_f.out, *w0_t, T, D, V0);
                update_peak_gpu(res.peak_gpu_alloc_bytes);
            }
            std::unique_ptr<FrTensor> lr_s1;
            {
                auto w1_t = gpu_transpose_padded(*w_lm_s1, V1, D, D);
                lr_s1 = gpu_matmul_phys(*rms_f.out, *w1_t, T, D, V1);
                update_peak_gpu(res.peak_gpu_alloc_bytes);
            }
            auto logits_raw = merge_vocab_shards_cols_gpu(*lr_s0, *lr_s1, T, V0, V1, Vp);
            lr_s0.reset();
            lr_s1.reset();
            logits = gpu_rescale_centered_only(*logits_raw, T, V, cfg.fixed_point_q);
        }

        HeadCeWitness ce{};
        {
            UnitScopedTimer t_w(&res.timing, kCatWitness);
            ce = compute_head_ce_from_logits(
                ctx, *logits, *w_lm, *h_L, *w_gf, *rms_f.inv,
                run_cfg.targets, d_targets, cfg, false, w_lm_s1.get());
        }
        loss_mean_q = ce.loss_mean_q;
        commit_boundary(cfg.tid_gh(L), *ce.gh_final);
        commit_boundary(cfg.tid_loss_mean(), *ce.loss_mean);
        {
            UnitScopedTimer t_tr(&res.timing, kCatTransfer);
            GH_host[L] = download_fr(*ce.gh_final);
            loss_mean_host = download_fr(*ce.loss_mean);
        }
        update_peak_gpu(res.peak_gpu_alloc_bytes);
        res.pass1_head_ce_s = std::chrono::duration<double>(Clock::now() - t0).count();
    }

    // 1d. Backward through layers L-1 down to 0 (1 layer resident on GPU at a time)
    {
        const auto t0 = Clock::now();
        res.timing.set_phase(kPhaseBackward);
        for (uint rev = 0; rev < L; ++rev) {
            const uint l = L - 1U - rev;
            LayerWeightsGpu lw = load_layer_weights_gpu(run_cfg, l);
            std::unique_ptr<FrTensor> h_in, dy;
            {
                UnitScopedTimer t_tr(&res.timing, kCatTransfer);
                h_in = upload_fr(H_host[l]);
                dy = upload_fr(GH_host[l + 1U]);
            }

            LayerBwdOut bwd{};
            {
                UnitScopedTimer t_w(&res.timing, kCatWitness);
                auto fwd = compute_layer_fwd_only(
                    ctx, lw, *h_in, rope_cos_gpu, rope_sin_gpu, cfg, true);
                bwd = compute_layer_bwd_only(
                    ctx, lw, *h_in, fwd, *dy, rope_cos_gpu, rope_sin_gpu, cfg);
            }

            const uint base = cfg.layer_base_tid(l);
            commit_boundary(base + 11U, *bwd.lora_da);
            commit_boundary(base + 12U, *bwd.lora_db);
            commit_boundary(cfg.tid_gh(l), *bwd.gx);

            {
                UnitScopedTimer t_tr(&res.timing, kCatTransfer);
                dA_host[l] = download_fr(*bwd.lora_da);
                dB_host[l] = download_fr(*bwd.lora_db);
                GH_host[l] = download_fr(*bwd.gx);
            }
            update_peak_gpu(res.peak_gpu_alloc_bytes);
        }
        res.pass1_bwd_s = std::chrono::duration<double>(Clock::now() - t0).count();
    }

    for (std::size_t i = 0; i < boundary_done.size(); ++i) {
        if (!boundary_done[i]) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "uncommitted boundary slot tid=" + std::to_string(i));
        }
    }

    // Optional Tier-1 exact integer oracle dump (signed int64 LE).
    if (!run_cfg.dump_oracle_dir.empty()) {
        ::mkdir(run_cfg.dump_oracle_dir.c_str(), 0755);
        const std::string p = (run_cfg.dump_oracle_dir.back() == '/')
                                  ? run_cfg.dump_oracle_dir
                                  : (run_cfg.dump_oracle_dir + "/");
        for (uint l = 0; l <= L; ++l) {
            write_i64_dump_file(p + "H_" + std::to_string(l) + ".i64", H_host[l]);
            write_i64_dump_file(p + "GH_" + std::to_string(l) + ".i64", GH_host[l]);
        }
        for (uint l = 0; l < L; ++l) {
            write_i64_dump_file(p + "dA_" + std::to_string(l) + ".i64", dA_host[l]);
            write_i64_dump_file(p + "dB_" + std::to_string(l) + ".i64", dB_host[l]);
        }
        std::ofstream mf(p + "oracle_meta.json", std::ios::trunc);
        if (!mf) throw UnitProofError("ERR_IO", "failed writing oracle_meta.json");
        mf << "{\n"
           << "  \"num_layers\": " << L << ",\n"
           << "  \"batch_size\": " << cfg.batch_size << ",\n"
           << "  \"seq_len\": " << cfg.seq_len << ",\n"
           << "  \"hidden_dim\": " << D << ",\n"
           << "  \"ffn_dim\": " << cfg.ffn_dim << ",\n"
           << "  \"num_heads\": " << cfg.num_heads << ",\n"
           << "  \"head_dim\": " << cfg.head_dim << ",\n"
           << "  \"lora_rank\": " << cfg.lora_rank << ",\n"
           << "  \"vocab_size\": " << V << ",\n"
           << "  \"loss_mean_q\": " << loss_mean_q << ",\n"
           << "  \"token_ids\": [";
        for (std::size_t i = 0; i < run_cfg.token_ids.size(); ++i) {
            if (i > 0U) mf << ", ";
            mf << run_cfg.token_ids[i];
        }
        mf << "],\n  \"targets\": [";
        for (std::size_t i = 0; i < run_cfg.targets.size(); ++i) {
            if (i > 0U) mf << ", ";
            mf << run_cfg.targets[i];
        }
        mf << "]\n}\n";
        mf.flush();
        mf.close();
        if (!mf) throw UnitProofError("ERR_IO", "failed flushing/closing oracle_meta.json");
    }

    if (run_cfg.oracle_only) {
        res.loss_mean_q = loss_mean_q;
        res.total_s = std::chrono::duration<double>(Clock::now() - t_total0).count();
        return res;
    }

    // Serialize VLUSTM\x01\x01 / \x01\x02 / \x01\x03 statement & compute statement_sha256.
    UnitStatementV11 stmt{};
    stmt.is_v13 = is_v13;
    stmt.is_v12 = !is_v13 && run_cfg.is_v12;
    if (is_v13) {
        stmt.flags = kUnitFlagBlindedCommitments | kUnitFlagZkMasked |
                     (run_cfg.has_external_bindings ? kUnitFlagExternalBindings : 0U) |
                     (sharded ? kUnitFlagVocabSharded2 : 0U) |
                     (cfg.state_shift != 0U ? kUnitFlagStateRescale : 0U);
    } else if (run_cfg.is_v12) {
        stmt.flags = kUnitFlagBlindedCommitments |
                     (run_cfg.has_external_bindings ? kUnitFlagExternalBindings : 0U);
    } else {
        stmt.flags = kUnitFlagsV1;
    }
    stmt.scope_flags = run_cfg.weight_dir.empty() ? kUnitScopeFlagSynthWeights : 0U;
    stmt.cfg = cfg;
    stmt.model_digest = run_cfg.model_digest;
    stmt.model_revision = run_cfg.model_revision;
    if (!is_v13) {
        stmt.token_ids = run_cfg.token_ids;
        stmt.targets = run_cfg.targets;
        stmt.loss_mean_q = loss_mean_q;
    }
    if (run_cfg.has_external_bindings) {
        stmt.has_external_ext = true;
        stmt.external_ext.step_id = run_cfg.step_id;
        stmt.external_ext.unit_id = run_cfg.unit_id;
        stmt.external_ext.kappa = run_cfg.kappa;
        stmt.external_ext.sigma_id = run_cfg.sigma_id;
        stmt.external_ext.seal_chain_root = run_cfg.seal_chain_root;
        stmt.external_ext.base_archive_sha256 = base_archive_sha256;
        stmt.external_ext.dataset_commit_sha256 = dataset_commit_sha256;
        stmt.external_ext.sample_indices = run_cfg.sample_indices;
    }
    stmt.boundaries = std::move(boundaries);

    const std::vector<std::uint8_t> stmt_bytes = stmt.serialize();
    const std::array<std::uint8_t, 32> stmt_sha =
        unit_sha256_bytes(stmt_bytes.data(), stmt_bytes.size());
    unit_write_file_bytes(run_cfg.statement_path, stmt_bytes.data(), stmt_bytes.size());

    res.loss_mean_q = loss_mean_q;
    res.stmt_bytes = stmt_bytes.size();
    res.statement_sha256 = stmt_sha;

    // =========================================================================
    // PASS 2: Streaming Stage-by-Stage Proof Emission (VLUPRF\x01\x01)
    // =========================================================================
    {
        struct stat sa{};
        struct stat sb{};
        if (::stat(run_cfg.statement_path.c_str(), &sa) == 0 &&
            ::stat(run_cfg.proof_path.c_str(), &sb) == 0 &&
            sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino) {
            throw UnitProofError(
                "ERR_IO",
                "refusing to overwrite statement file with --proof: " + run_cfg.proof_path);
        }
    }
    std::ofstream pf(run_cfg.proof_path, std::ios::binary | std::ios::trunc);
    if (!pf) {
        throw UnitProofError("ERR_IO", "failed to open v1.1 proof output: " + run_cfg.proof_path);
    }
    std::array<std::uint8_t, 56> placeholder_hdr{};
    pf.write(reinterpret_cast<const char*>(placeholder_hdr.data()), 56);
    if (!pf) throw UnitProofError("ERR_IO", "failed writing v1.1 proof placeholder header");

    S2StreamingProverBackend backend(
        ctx, cfg, rope_cpu, rope_cos_gpu, rope_sin_gpu,
        run_cfg.token_ids, run_cfg.targets, d_targets, bmetas, boundary_blinders, stmt_sha,
        blinded, run_cfg.blinding_key,
        run_cfg.step_id, run_cfg.unit_id, is_v13, &res.timing);

    std::uint32_t next_tid = cfg.boundary_count();
    std::uint32_t next_seq = 0U;
    std::uint64_t body_bytes = 0ULL;

    auto flush_stage_bytes = [&](std::vector<std::uint8_t>& buf) {
        if (!buf.empty()) {
            pf.write(reinterpret_cast<const char*>(buf.data()),
                     static_cast<std::streamsize>(buf.size()));
            if (!pf) throw UnitProofError("ERR_IO", "failed writing v1.1/v1.2/v1.3 proof stage bytes");
            body_bytes += static_cast<std::uint64_t>(buf.size());
            buf.clear();
        }
    };

    // Stage 0: EMBED
    {
        const auto t0 = Clock::now();
        res.timing.set_phase(kPhaseEmbed);
        const UnitS2StageSchedule emb =
            build_s2_embed_schedule(cfg, next_tid, next_seq, run_cfg.has_external_bindings);
        if (!is_v13) {
            backend.mount_boundary(
                cfg.tid_w_embed(),
                load_or_synth_tensor(run_cfg, "embed_tokens.weight-int.bin", 1ULL, V, D, false, false, 4096));
            backend.mount_boundary(cfg.tid_h(0U), upload_fr(H_host[0]));
            std::vector<std::uint8_t> stage_buf;
            S2StageExecutor ex(backend, emb, stage_buf);
            if (run_cfg.has_external_bindings) {
                ex.prove_dataset_row_select(dataset_commit, dataset_commit_sha256,
                                            run_cfg.sample_indices, run_cfg.dataset_blinding_key);
            }
            ex.prove_next(kRecEmbedRowSelect);
            ex.finish();
            flush_stage_bytes(stage_buf);
        } else {
            const uint Vp = unit_next_pow2_u32(V);
            backend.mount_boundary(cfg.tid_onehot_tokens(), build_onehot_gpu(d_tokens, T, V));
            backend.mount_boundary(cfg.tid_onehot_targets(), build_onehot_gpu(d_targets, T, V));
            backend.mount_boundary(cfg.tid_h(0U), upload_fr(H_host[0]));
            if (!sharded) {
                backend.mount_boundary(
                    cfg.tid_w_embed(),
                    load_or_synth_tensor(run_cfg, "embed_tokens.weight-int.bin", 1ULL, V, D, false, false, 4096));
            } else {
                const uint V0 = cfg.vocab_shard0_rows();
                const uint V1 = cfg.vocab_shard1_rows();
                backend.mount_boundary(
                    cfg.tid_w_embed(),
                    load_or_synth_tensor_row_slice(run_cfg, "embed_tokens.weight-int.bin", 1ULL, V, D, 0U, V0, 4096));
                backend.mount_boundary(
                    cfg.tid_w_embed_s1(),
                    load_or_synth_tensor_row_slice(run_cfg, "embed_tokens.weight-int.bin", 1ULL, V, D, V0, V1, 4096));
            }
            std::vector<std::uint8_t> stage_buf;
            S2StageExecutor ex(backend, emb, stage_buf);
            auto prove_onehot = [&]() {
                if (V < Vp) ex.prove_next(kRecMaskZero);
                ex.prove_next(kRecHadamard);
                ex.prove_next(kRecMatmul);
            };
            prove_onehot();  // ONEHOT_TOKENS
            prove_onehot();  // ONEHOT_TARGETS
            if (run_cfg.has_external_bindings) {
                std::vector<Fr_t> h_tok_idx(T), h_tgt_idx(T);
                for (uint t = 0; t < T; ++t) {
                    h_tok_idx[t] = unit_fr_to_fr(fr_from_u64(run_cfg.token_ids[t]));
                    h_tgt_idx[t] = unit_fr_to_fr(fr_from_u64(run_cfg.targets[t]));
                }
                const std::uint32_t tok_idx_tid = ex.commit_next(upload_fr(h_tok_idx));
                const std::uint32_t tgt_idx_tid = ex.commit_next(upload_fr(h_tgt_idx));
                ex.prove_next(kRecMatmul);  // oh_tok @ kPubColIndexV = tok_idx
                ex.prove_next(kRecMatmul);  // oh_tgt @ kPubColIndexV = tgt_idx
                ex.prove_dataset_row_select(dataset_commit, dataset_commit_sha256,
                                            run_cfg.sample_indices, run_cfg.dataset_blinding_key);
                backend.release_local_witness(tok_idx_tid);
                backend.release_local_witness(tgt_idx_tid);
            }
            if (!sharded) {
                ex.prove_next(kRecMatmul);  // oh_tok @ W_EMBED = H[0]
            } else {
                const uint V0 = cfg.vocab_shard0_rows();
                const uint V1 = cfg.vocab_shard1_rows();
                std::unique_ptr<FrTensor> h0_s0_t(new FrTensor(T * D));
                std::unique_ptr<FrTensor> h0_s1_t(new FrTensor(T * D));
                s2_embed_gather_sharded2_masked_kernel<<<s2_grid(static_cast<std::uint64_t>(T) * D), 256>>>(
                    backend.witness(cfg.tid_w_embed()).gpu_data, d_tokens,
                    h0_s0_t->gpu_data, T, D, 0U, V0);
                s2_embed_gather_sharded2_masked_kernel<<<s2_grid(static_cast<std::uint64_t>(T) * D), 256>>>(
                    backend.witness(cfg.tid_w_embed_s1()).gpu_data, d_tokens,
                    h0_s1_t->gpu_data, T, D, V0, V1);
                check_s2_cuda(cudaGetLastError(), "pass2 embed sharded masked launch");
                check_s2_cuda(cudaDeviceSynchronize(), "pass2 embed sharded masked sync");
                const std::uint32_t h0_s0 = ex.commit_next(std::move(h0_s0_t));
                const std::uint32_t h0_s1 = ex.commit_next(std::move(h0_s1_t));
                ex.prove_next(kRecMatmul);
                ex.prove_next(kRecMatmul);
                ex.prove_next(kRecAffineEqual);
                backend.release_local_witness(h0_s0);
                backend.release_local_witness(h0_s1);
            }
            ex.finish();
            flush_stage_bytes(stage_buf);
        }
        update_peak_gpu(res.peak_gpu_alloc_bytes);
        backend.clear_stage();
        res.pass2_embed_s = std::chrono::duration<double>(Clock::now() - t0).count();
    }

    // Stages 1 .. L: LAYER[0 .. L-1] (1 layer resident on GPU at a time!)
    {
        const auto t_all0 = Clock::now();
        for (uint l = 0; l < L; ++l) {
            const auto tl0 = Clock::now();
            const UnitS2StageSchedule stg = build_s2_layer_schedule(cfg, l, next_tid, next_seq);

            LayerWeightsGpu lw = load_layer_weights_gpu(run_cfg, l);
            const uint base = cfg.layer_base_tid(l);
            backend.mount_boundary(base + 0U, std::move(lw.w_g1));
            backend.mount_boundary(base + 1U, std::move(lw.w_g2));
            backend.mount_boundary(base + 2U, std::move(lw.w_q));
            backend.mount_boundary(base + 3U, std::move(lw.w_k));
            backend.mount_boundary(base + 4U, std::move(lw.w_v));
            backend.mount_boundary(base + 5U, std::move(lw.w_o));
            backend.mount_boundary(base + 6U, std::move(lw.w_up));
            backend.mount_boundary(base + 7U, std::move(lw.w_gate));
            backend.mount_boundary(base + 8U, std::move(lw.w_down));
            backend.mount_boundary(base + 9U, std::move(lw.lora_a));
            backend.mount_boundary(base + 10U, std::move(lw.lora_b));
            backend.mount_boundary(base + 11U, upload_fr(dA_host[l]));
            backend.mount_boundary(base + 12U, upload_fr(dB_host[l]));
            backend.mount_boundary(cfg.tid_h(l), upload_fr(H_host[l]));
            backend.mount_boundary(cfg.tid_h(l + 1U), upload_fr(H_host[l + 1U]));
            backend.mount_boundary(cfg.tid_gh(l), upload_fr(GH_host[l]));
            backend.mount_boundary(cfg.tid_gh(l + 1U), upload_fr(GH_host[l + 1U]));

            std::vector<std::uint8_t> stage_buf;
            stage_buf.reserve(4U * 1024U * 1024U);
            prove_s2_layer_stage(backend, stg, l, cfg, stage_buf);
            flush_stage_bytes(stage_buf);
            update_peak_gpu(res.peak_gpu_alloc_bytes);
            backend.clear_stage();

            res.layer_prove_s[l] = std::chrono::duration<double>(Clock::now() - tl0).count();
        }
        res.pass2_layers_s = std::chrono::duration<double>(Clock::now() - t_all0).count();
    }

    // Stage L + 1: HEAD_CE
    {
        const auto t0 = Clock::now();
        res.timing.set_phase(kPhaseLoss);
        const UnitS2StageSchedule head =
            build_s2_head_ce_schedule(cfg, loss_mean_q, next_tid, next_seq);
        backend.mount_boundary(
            cfg.tid_w_gamma_final(),
            load_or_synth_tensor(run_cfg, "model.norm.weight-int.bin", 2ULL, 1U, D, false, true, 1024));
        if (!sharded) {
            backend.mount_boundary(
                cfg.tid_w_lm_head(),
                load_or_synth_tensor(run_cfg, "lm_head.weight-int.bin", 3ULL, V, D, false, false, 1024));
        } else {
            const uint V0 = cfg.vocab_shard0_rows();
            const uint V1 = cfg.vocab_shard1_rows();
            backend.mount_boundary(
                cfg.tid_w_lm_head(),
                load_or_synth_tensor_row_slice(run_cfg, "lm_head.weight-int.bin", 3ULL, V, D, 0U, V0, 1024));
            backend.mount_boundary(
                cfg.tid_w_lm_head_s1(),
                load_or_synth_tensor_row_slice(run_cfg, "lm_head.weight-int.bin", 3ULL, V, D, V0, V1, 1024));
        }
        if (is_v13) {
            backend.mount_boundary(cfg.tid_onehot_targets(), build_onehot_gpu(d_targets, T, V));
        }
        backend.mount_boundary(cfg.tid_h(L), upload_fr(H_host[L]));
        backend.mount_boundary(cfg.tid_gh(L), upload_fr(GH_host[L]));
        backend.mount_boundary(cfg.tid_loss_mean(), upload_fr(loss_mean_host));

        std::vector<std::uint8_t> stage_buf;
        stage_buf.reserve(8U * 1024U * 1024U);
        prove_s2_head_ce_stage(backend, head, run_cfg.targets, d_targets, cfg, stage_buf,
                               res.peak_gpu_alloc_bytes);
        flush_stage_bytes(stage_buf);
        update_peak_gpu(res.peak_gpu_alloc_bytes);
        backend.clear_stage();
        res.pass2_head_ce_s = std::chrono::duration<double>(Clock::now() - t0).count();
    }

    const std::uint32_t expected_total =
        count_s2_unit_records(cfg, run_cfg.has_external_bindings);
    if (next_seq != expected_total) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "v1.1/v1.2 total record count mismatch: emitted=" +
                                 std::to_string(next_seq) + " expected=" +
                                 std::to_string(expected_total));
    }

    backend.absorb_summary_record_count(next_seq);
    const std::array<std::uint8_t, 32> final_digest = backend.transcript().state();

    // Write 40-byte VLUEOF footer, then seek to 0 and write 56-byte VLUPRF header.
    UnitProofFooter ftr{};
    ftr.transcript_digest = final_digest;
    UnitByteWriter fw;
    if (is_v13) {
        ftr.serialize_v13(fw);
    } else if (run_cfg.is_v12) {
        ftr.serialize_v12(fw);
    } else {
        ftr.serialize_v11(fw);
    }
    pf.write(reinterpret_cast<const char*>(fw.buf.data()),
             static_cast<std::streamsize>(fw.buf.size()));

    UnitProofHeader hdr{};
    hdr.flags = stmt.flags;
    hdr.statement_sha256 = stmt_sha;
    hdr.record_count = next_seq;
    hdr.body_byte_length = body_bytes;
    UnitByteWriter hw;
    if (is_v13) {
        hdr.serialize_v13(hw);
    } else if (run_cfg.is_v12) {
        hdr.serialize_v12(hw);
    } else {
        hdr.serialize_v11(hw);
    }
    pf.seekp(0, std::ios::beg);
    pf.write(reinterpret_cast<const char*>(hw.buf.data()),
             static_cast<std::streamsize>(hw.buf.size()));
    pf.flush();
    pf.close();
    if (!pf) throw UnitProofError("ERR_IO", "failed finalizing v1.1/v1.2 proof file");

    res.total_records = next_seq;
    res.total_tensors = next_tid;
    res.proof_bytes = 56ULL + body_bytes + 40ULL;
    res.final_transcript_digest = final_digest;
    res.total_s = std::chrono::duration<double>(Clock::now() - t_total0).count();

    if (!run_cfg.timing_json_path.empty()) {
        write_timing_json(run_cfg.timing_json_path, run_cfg, res);
    }
    return res;
}

UnitBaseCommitArchive unit_commit_base_archive_gpu(
    const UnitProverContext& ctx,
    const UnitS2Config& cfg,
    const std::string& weight_dir,
    const std::array<std::uint8_t, 32>& model_digest,
    const std::string& model_revision,
    const std::string& blinding_key,
    UnitBaseCommitTiming* timing_out) {
    const auto t_total0 = Clock::now();
    cfg.validate_bounds();
    const uint L = cfg.num_layers;
    const uint D = cfg.hidden_dim;
    const uint FF = cfg.ffn_dim;
    const uint V = cfg.vocab_size;
    const bool blinded = !blinding_key.empty();

    UnitS2RunConfig tmp_cfg{};
    tmp_cfg.cfg = cfg;
    tmp_cfg.weight_dir = weight_dir;
    tmp_cfg.model_digest = model_digest;
    tmp_cfg.model_revision = model_revision;

    const bool sharded = cfg.vocab_sharded2();
    const std::size_t g_base = sharded ? 5U : 3U;
    const std::vector<UnitTensorMeta> metas = unit_expected_base_archive_metas(cfg);
    UnitBaseCommitArchive archive{};
    archive.flags = (blinded ? kUnitFlagBlindedCommitments : 0U) |
                    (sharded ? kUnitFlagVocabSharded2 : 0U);
    archive.witness_bound_blinders = blinded;
    archive.generator_suite_id = kGeneratorSuiteSha256TaiCofactorV1;
    archive.num_layers = L;
    archive.hidden_dim = D;
    archive.ffn_dim = FF;
    archive.num_heads = cfg.num_heads;
    archive.head_dim = cfg.head_dim;
    archive.vocab_size = V;
    archive.model_digest = model_digest;
    archive.model_revision = model_revision;
    archive.tensors.resize(metas.size());

    auto commit_slot = [&](std::size_t idx, const FrTensor& phys) {
        const UnitTensorMeta& m = metas[idx];
        const std::uint64_t expected =
            static_cast<std::uint64_t>(m.phys_rows) * static_cast<std::uint64_t>(m.phys_cols);
        if (static_cast<std::uint64_t>(phys.size) != expected) {
            throw UnitProofError("ERR_BOUNDS",
                                 "base archive tensor size mismatch idx=" + std::to_string(idx));
        }
        UnitTensorDecl d{};
        d.meta = m;
        if (blinded) {
            const auto key = tensor_row_key(blinding_key, "ext-base|" +
                unit_prf_ctx_ext_base(model_digest, m.layer_idx, m.role_id, 0), phys, m.phys_rows, m.phys_cols);
            const std::vector<UnitFr> rb = unit_derive_base_blinders(
                key, model_digest, m.layer_idx, m.role_id, m.phys_rows);
            d.row_commitments = unit_commit_rows_blinded_gpu(
                ctx.G_col, ctx.H_blind, phys, rb, m.phys_rows, m.phys_cols);
        } else {
            d.row_commitments = unit_commit_rows_gpu(ctx.G_col, phys, m.phys_rows, m.phys_cols);
        }
        d.validate(m.layer_idx, false);
        archive.tensors[idx] = std::move(d);
    };

    UnitBaseCommitTiming timing{};
    timing.layer_s.resize(L, 0.0);

    // Global embed: W_EMBED (+ W_EMBED_S1 if 2-shard)
    {
        const auto t0 = Clock::now();
        if (!sharded) {
            auto w_emb = load_or_synth_tensor(
                tmp_cfg, "embed_tokens.weight-int.bin", 1ULL, V, D, false, false, 4096);
            commit_slot(0U, *w_emb);
        } else {
            const uint V0 = cfg.vocab_shard0_rows();
            const uint V1 = cfg.vocab_shard1_rows();
            auto w_s0 = load_or_synth_tensor_row_slice(
                tmp_cfg, "embed_tokens.weight-int.bin", 1ULL, V, D, 0U, V0, 4096);
            commit_slot(0U, *w_s0);
            w_s0.reset();
            auto w_s1 = load_or_synth_tensor_row_slice(
                tmp_cfg, "embed_tokens.weight-int.bin", 1ULL, V, D, V0, V1, 4096);
            commit_slot(1U, *w_s1);
        }
        timing.embed_s = std::chrono::duration<double>(Clock::now() - t0).count();
    }

    // Global head: W_GAMMA_FINAL, W_LM_HEAD (+ W_LM_HEAD_S1 if 2-shard)
    {
        const auto t0 = Clock::now();
        auto w_gf = load_or_synth_tensor(
            tmp_cfg, "model.norm.weight-int.bin", 2ULL, 1U, D, false, true, 1024);
        if (!sharded) {
            commit_slot(1U, *w_gf);
            w_gf.reset();
            auto w_lm = load_or_synth_tensor(
                tmp_cfg, "lm_head.weight-int.bin", 3ULL, V, D, false, false, 1024);
            commit_slot(2U, *w_lm);
        } else {
            const uint V0 = cfg.vocab_shard0_rows();
            const uint V1 = cfg.vocab_shard1_rows();
            commit_slot(2U, *w_gf);
            w_gf.reset();
            auto w_lm0 = load_or_synth_tensor_row_slice(
                tmp_cfg, "lm_head.weight-int.bin", 3ULL, V, D, 0U, V0, 1024);
            commit_slot(3U, *w_lm0);
            w_lm0.reset();
            auto w_lm1 = load_or_synth_tensor_row_slice(
                tmp_cfg, "lm_head.weight-int.bin", 3ULL, V, D, V0, V1, 1024);
            commit_slot(4U, *w_lm1);
        }
        timing.head_s = std::chrono::duration<double>(Clock::now() - t0).count();
    }

    // Per-layer 0 .. L-1 (9 base matrices per layer, 1 layer resident on GPU at a time)
    {
        const auto t_all0 = Clock::now();
        for (uint l = 0; l < L; ++l) {
            const auto tl0 = Clock::now();
            const uint file_layer = cfg.layer_start + l;
            const std::string p = "layer-" + std::to_string(file_layer) + "-";
            const std::uint64_t base_tag =
                100ULL + static_cast<std::uint64_t>(file_layer) * 16ULL;
            const std::size_t off = g_base + static_cast<std::size_t>(l) * 9U;

            auto wg1 = load_or_synth_tensor(
                tmp_cfg, p + "input_layernorm.weight-int.bin", base_tag + 0ULL, 1U, D, false, true, 1024);
            commit_slot(off + 0U, *wg1);
            wg1.reset();

            auto wg2 = load_or_synth_tensor(
                tmp_cfg, p + "post_attention_layernorm.weight-int.bin", base_tag + 1ULL, 1U, D, false, true, 1024);
            commit_slot(off + 1U, *wg2);
            wg2.reset();

            auto wq = load_or_synth_tensor(
                tmp_cfg, p + "self_attn.q_proj.weight-int.bin", base_tag + 2ULL, D, D, true, false, 1024);
            commit_slot(off + 2U, *wq);
            wq.reset();

            auto wk = load_or_synth_tensor(
                tmp_cfg, p + "self_attn.k_proj.weight-int.bin", base_tag + 3ULL, D, D, true, false, 1024);
            commit_slot(off + 3U, *wk);
            wk.reset();

            auto wv = load_or_synth_tensor(
                tmp_cfg, p + "self_attn.v_proj.weight-int.bin", base_tag + 4ULL, D, D, true, false, 1024);
            commit_slot(off + 4U, *wv);
            wv.reset();

            auto wo = load_or_synth_tensor(
                tmp_cfg, p + "self_attn.o_proj.weight-int.bin", base_tag + 5ULL, D, D, true, false, 1024);
            commit_slot(off + 5U, *wo);
            wo.reset();

            auto wup = load_or_synth_tensor(
                tmp_cfg, p + "mlp.up_proj.weight-int.bin", base_tag + 6ULL, FF, D, true, false, 1024);
            commit_slot(off + 6U, *wup);
            wup.reset();

            auto wgate = load_or_synth_tensor(
                tmp_cfg, p + "mlp.gate_proj.weight-int.bin", base_tag + 7ULL, FF, D, true, false, 1024);
            commit_slot(off + 7U, *wgate);
            wgate.reset();

            auto wdown = load_or_synth_tensor(
                tmp_cfg, p + "mlp.down_proj.weight-int.bin", base_tag + 8ULL, D, FF, true, false, 1024);
            commit_slot(off + 8U, *wdown);
            wdown.reset();

            timing.layer_s[l] = std::chrono::duration<double>(Clock::now() - tl0).count();
        }
        timing.layers_s = std::chrono::duration<double>(Clock::now() - t_all0).count();
    }
    timing.total_s = std::chrono::duration<double>(Clock::now() - t_total0).count();
    if (timing_out) *timing_out = timing;
    archive.validate(false);
    return archive;
}

}  // namespace verilora_gpu
