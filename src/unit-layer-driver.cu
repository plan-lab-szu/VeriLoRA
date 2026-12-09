#include "unit-layer-driver.cuh"

#include "safe-generators.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace verilora_gpu {
namespace {

using namespace verilora_unit;
using Clock = std::chrono::steady_clock;

void check_drv_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("unit_layer_driver: ") + context +
                                 ": " + cudaGetErrorString(status));
    }
}

uint drv_grid(std::uint64_t n) {
    return static_cast<uint>((n + 255ULL) / 256ULL);
}

struct DevMemGuard {
    void* ptr = nullptr;
    ~DevMemGuard() noexcept {
        if (ptr) cudaFree(ptr);
    }
};

__device__ inline Fr_t dev_fr_zero() { return Fr_t{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ inline Fr_t dev_fr_one() { return Fr_t{1, 0, 0, 0, 0, 0, 0, 0}; }

__device__ inline Fr_t dev_fr_mul_std(Fr_t a, Fr_t b) {
    return blstrs__scalar__Scalar_mul(blstrs__scalar__Scalar_mont(a), b);
}

__device__ inline bool dev_fr_is_zero(Fr_t x) {
    return (x.val[0] | x.val[1] | x.val[2] | x.val[3] |
            x.val[4] | x.val[5] | x.val[6] | x.val[7]) == 0U;
}

__device__ inline bool dev_fr_eq(Fr_t a, Fr_t b) {
    for (int i = 0; i < 8; ++i) {
        if (a.val[i] != b.val[i]) return false;
    }
    return true;
}

__device__ inline bool dev_fr_sub_from_r(const Fr_t& x, Fr_t& neg_out) {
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

// Convert canonical Fr in (-2^126, 2^126) to signed __int128 without overflow
// (leaves headroom for centered_divmod `x + s/2` without __int128 wrap).
__device__ inline __int128 dev_fr_to_i128(Fr_t x, bool* ok) {
    const unsigned __int128 kMaxAbs = static_cast<unsigned __int128>(1ULL) << 126;
    if ((x.val[4] | x.val[5] | x.val[6] | x.val[7]) == 0U) {
        unsigned __int128 u =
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
    if (dev_fr_sub_from_r(x, neg) &&
        (neg.val[4] | neg.val[5] | neg.val[6] | neg.val[7]) == 0U) {
        unsigned __int128 u =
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

__device__ inline Fr_t dev_i128_to_fr(__int128 v) {
    if (v >= 0) {
        unsigned __int128 u = static_cast<unsigned __int128>(v);
        return Fr_t{
            static_cast<uint>(u & 0xFFFFFFFFULL),
            static_cast<uint>((u >> 32) & 0xFFFFFFFFULL),
            static_cast<uint>((u >> 64) & 0xFFFFFFFFULL),
            static_cast<uint>((u >> 96) & 0xFFFFFFFFULL),
            0, 0, 0, 0};
    }
    // Safe unsigned negation without UB even for INT128_MIN.
    unsigned __int128 mag = static_cast<unsigned __int128>(-(v + 1)) + 1;
    Fr_t pos{
        static_cast<uint>(mag & 0xFFFFFFFFULL),
        static_cast<uint>((mag >> 32) & 0xFFFFFFFFULL),
        static_cast<uint>((mag >> 64) & 0xFFFFFFFFULL),
        static_cast<uint>((mag >> 96) & 0xFFFFFFFFULL),
        0, 0, 0, 0};
    Fr_t neg{};
    dev_fr_sub_from_r(pos, neg);
    return neg;
}

// Unified centered division per VLUNIT v1.0 Section 2.3:
// unique (q, r) with x = s * q + r, r in [-s/2, s/2 - 1], AND strictly checks
// q in [-2^63, 2^63 - 1] before narrowing to int64_t (returns false on overflow).
__device__ inline bool dev_centered_divmod(__int128 x,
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
    if (quot < kI64Min || quot > kI64Max) {
        return false;
    }
    q_out = static_cast<std::int64_t>(quot);
    r_out = static_cast<std::int64_t>(rem);
    return true;
}

// View helpers reading frozen public tables directly from UnitProverContext
// (deterministic RAII lifetime; zero function-local CUDA statics).

// Materialize any UnitTensorView into a contiguous physical (dst_phys_rows x dst_phys_cols)
// GPU tensor matching logical shape (dst_logical_rows x dst_logical_cols), explicitly
// zero-filling every physical padding cell outside [0, dst_logical_rows) x [0, dst_logical_cols).
__global__ void materialize_direct_transpose_kernel(const Fr_t* src,
                                                    Fr_t* dst,
                                                    uint src_logical_rows,
                                                    uint src_logical_cols,
                                                    uint src_stride,
                                                    uint dst_logical_rows,
                                                    uint dst_logical_cols,
                                                    uint dst_phys_rows,
                                                    uint dst_phys_cols,
                                                    bool transpose) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(dst_phys_rows) * dst_phys_cols;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / dst_phys_cols);
    const uint c = static_cast<uint>(gid % dst_phys_cols);
    if (r >= dst_logical_rows || c >= dst_logical_cols) {
        dst[gid] = dev_fr_zero();
        return;
    }
    const uint sr = transpose ? c : r;
    const uint sc = transpose ? r : c;
    if (sr < src_logical_rows && sc < src_logical_cols) {
        dst[gid] = src[static_cast<std::size_t>(sr) * src_stride + sc];
    } else {
        dst[gid] = dev_fr_zero();
    }
}

__global__ void materialize_broadcast_kernel(const Fr_t* src_1d,
                                             Fr_t* dst,
                                             uint logical_rows,
                                             uint logical_cols,
                                             uint phys_rows,
                                             uint phys_cols,
                                             bool by_row) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(phys_rows) * phys_cols;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / phys_cols);
    const uint c = static_cast<uint>(gid % phys_cols);
    if (r < logical_rows && c < logical_cols) {
        dst[gid] = by_row ? src_1d[r] : src_1d[c];
    } else {
        dst[gid] = dev_fr_zero();
    }
}

__global__ void materialize_head_slice_kernel(const Fr_t* parent,
                                              Fr_t* dst,
                                              uint b,
                                              uint h,
                                              bool transpose) {
    // Parent is (T, 4096) with T = B*64, D = 32*128.
    // Untransposed slice is (64, 128); transposed slice is (128, 64).
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= 64U * 128U) return;
    const uint out_cols = transpose ? 64U : 128U;
    const uint r = gid / out_cols;
    const uint c = gid % out_cols;
    const uint s = transpose ? c : r;
    const uint hd = transpose ? r : c;
    const std::size_t tok = static_cast<std::size_t>(b) * 64U + s;
    const std::size_t col = static_cast<std::size_t>(h) * 128U + hd;
    dst[gid] = parent[tok * 4096U + col];
}

__global__ void write_head_slice_kernel(const Fr_t* slice_64x128,
                                        Fr_t* parent,
                                        uint b,
                                        uint h) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= 64U * 128U) return;
    const uint s = gid / 128U;
    const uint hd = gid % 128U;
    const std::size_t tok = static_cast<std::size_t>(b) * 64U + s;
    const std::size_t col = static_cast<std::size_t>(h) * 128U + hd;
    parent[tok * 4096U + col] = slice_64x128[gid];
}

__global__ void materialize_bhs_slice_kernel(const Fr_t* parent,
                                             Fr_t* dst,
                                             uint b,
                                             uint h,
                                             bool transpose) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= 64U * 64U) return;
    const uint r = gid / 64U;
    const uint c = gid % 64U;
    const uint sr = transpose ? c : r;
    const uint sc = transpose ? r : c;
    const std::size_t base_row = (static_cast<std::size_t>(b) * 32U + h) * 64U;
    dst[gid] = parent[(base_row + sr) * 64U + sc];
}

__global__ void write_bhs_slice_kernel(const Fr_t* slice_64x64,
                                       Fr_t* parent,
                                       uint b,
                                       uint h) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= 64U * 64U) return;
    const uint r = gid / 64U;
    const uint c = gid % 64U;
    const std::size_t base_row = (static_cast<std::size_t>(b) * 32U + h) * 64U;
    parent[(base_row + r) * 64U + c] = slice_64x64[gid];
}

__global__ void materialize_row_select_kernel(const Fr_t* src,
                                              Fr_t* dst,
                                              uint block_idx,
                                              uint block_rows,
                                              uint phys_cols) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(block_rows) * phys_cols;
    if (gid >= total) return;
    const std::size_t base =
        static_cast<std::size_t>(block_idx) * block_rows * phys_cols;
    dst[gid] = src[base + gid];
}

__global__ void materialize_public_sentinel_kernel(Fr_t* dst,
                                                   uint sentinel_tid,
                                                   uint req_rows,
                                                   uint req_cols,
                                                   uint phys_rows,
                                                   uint phys_cols,
                                                   const Fr_t* rope_cos,
                                                   const Fr_t* rope_sin) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(phys_rows) * phys_cols;
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / phys_cols);
    const uint c = static_cast<uint>(gid % phys_cols);
    if (r >= req_rows || c >= req_cols) {
        dst[gid] = dev_fr_zero();
        return;
    }
    if (sentinel_tid == kPubZero) {
        dst[gid] = dev_fr_zero();
    } else if (sentinel_tid == kPubOnes || sentinel_tid == kPubOnesS) {
        dst[gid] = dev_fr_one();
    } else if (sentinel_tid == kPubCausalMask) {
        dst[gid] = (r >= c) ? dev_fr_one() : dev_fr_zero();
    } else if (sentinel_tid == kPubRopeCos) {
        const uint pos = r & 63U;
        const uint lane = c & 63U;
        dst[gid] = rope_cos[pos * 64U + lane];
    } else if (sentinel_tid == kPubRopeSinFwd || sentinel_tid == kPubRopeSinInv) {
        const uint pos = r & 63U;
        const uint lane = c & 63U;
        const bool second_half = ((c >> 6) & 1U) != 0U;
        const Fr_t s = rope_sin[pos * 64U + lane];
        Fr_t neg_s{};
        dev_fr_sub_from_r(s, neg_s);
        if (dev_fr_is_zero(s)) neg_s = dev_fr_zero();
        const bool pos_sign =
            (sentinel_tid == kPubRopeSinFwd) ? second_half : !second_half;
        dst[gid] = pos_sign ? s : neg_s;
    } else if (sentinel_tid == kPubRmsTarget) {
        // 2^78 = 0x40000000000000000000 => limb[2] = 1 << 14 = 16384
        dst[gid] = Fr_t{0, 0, 16384U, 0, 0, 0, 0, 0};
    } else {
        dst[gid] = dev_fr_zero();
    }
}

std::unique_ptr<FrTensor> materialize_view_phys(const UnitTensorRegistry& reg,
                                                const UnitTensorView& view,
                                                uint req_rows,
                                                uint req_cols) {
    const UnitProverContext& ctx = reg.ctx();
    const uint Mp = (req_rows == 1U) ? 1U : unit_next_pow2_u32(req_rows);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(req_cols));
    const std::uint64_t total = static_cast<std::uint64_t>(Mp) * Np;

    if (view.is_public_sentinel()) {
        std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
        materialize_public_sentinel_kernel<<<drv_grid(total), 256>>>(
            out->gpu_data, view.tensor_id, req_rows, req_cols, Mp, Np,
            ctx.pub_rope_cos.gpu_data, ctx.pub_rope_sin.gpu_data);
        check_drv_cuda(cudaGetLastError(), "materialize_public launch");
        check_drv_cuda(cudaDeviceSynchronize(), "materialize_public sync");
        return out;
    }

    const UnitCommittedTensor& entry = reg.require_committed(view.tensor_id);
    const UnitTensorMeta& meta = entry.decl.meta;
    const FrTensor& src = reg.require_witness(view.tensor_id);

    if (view.view_mode == kViewDirect) {
        if (!view.is_transposed() &&
            meta.layout_kind == static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) &&
            meta.phys_rows == Mp && meta.phys_cols == Np) {
            return unit_clone_fr_tensor_checked(src);
        }
        // Source stride is logical_cols for FlatFolded (power-of-two logical shape),
        // or phys_cols for Padded2D.
        const uint src_stride =
            (meta.layout_kind == static_cast<std::uint8_t>(UnitLayoutKind::FlatFolded))
                ? meta.logical_cols
                : meta.phys_cols;
        std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
        materialize_direct_transpose_kernel<<<drv_grid(total), 256>>>(
            src.gpu_data, out->gpu_data, meta.logical_rows, meta.logical_cols,
            src_stride, req_rows, req_cols, Mp, Np, view.is_transposed());
        check_drv_cuda(cudaGetLastError(), "materialize_direct launch");
        check_drv_cuda(cudaDeviceSynchronize(), "materialize_direct sync");
        return out;
    }
    if (view.view_mode == kViewRowBroadcast || view.view_mode == kViewColBroadcast) {
        std::unique_ptr<FrTensor> out(new FrTensor(static_cast<uint>(total)));
        materialize_broadcast_kernel<<<drv_grid(total), 256>>>(
            src.gpu_data, out->gpu_data, req_rows, req_cols, Mp, Np,
            view.view_mode == kViewRowBroadcast);
        check_drv_cuda(cudaGetLastError(), "materialize_broadcast launch");
        check_drv_cuda(cudaDeviceSynchronize(), "materialize_broadcast sync");
        return out;
    }
    if (view.view_mode == kViewHeadSlice) {
        std::unique_ptr<FrTensor> out(new FrTensor(64U * 128U));
        materialize_head_slice_kernel<<<drv_grid(64U * 128U), 256>>>(
            src.gpu_data, out->gpu_data, view.param0, view.param1,
            view.is_transposed());
        check_drv_cuda(cudaGetLastError(), "materialize_head_slice launch");
        check_drv_cuda(cudaDeviceSynchronize(), "materialize_head_slice sync");
        return out;
    }
    if (view.view_mode == kViewBhsSlice) {
        std::unique_ptr<FrTensor> out(new FrTensor(64U * 64U));
        materialize_bhs_slice_kernel<<<drv_grid(64U * 64U), 256>>>(
            src.gpu_data, out->gpu_data, view.param0, view.param1,
            view.is_transposed());
        check_drv_cuda(cudaGetLastError(), "materialize_bhs_slice launch");
        check_drv_cuda(cudaDeviceSynchronize(), "materialize_bhs_slice sync");
        return out;
    }
    if (view.view_mode == kViewRowSelect) {
        std::unique_ptr<FrTensor> out(new FrTensor(view.param1 * meta.phys_cols));
        const std::uint64_t sz = static_cast<std::uint64_t>(view.param1) * meta.phys_cols;
        materialize_row_select_kernel<<<drv_grid(sz), 256>>>(
            src.gpu_data, out->gpu_data, view.param0, view.param1, meta.phys_cols);
        check_drv_cuda(cudaGetLastError(), "materialize_row_select launch");
        check_drv_cuda(cudaDeviceSynchronize(), "materialize_row_select sync");
        return out;
    }
    throw UnitProofError("ERR_VIEW_MISMATCH", "unsupported view_mode in materialize_view_phys");
}

// ---- Core Arithmetic Witness Kernels ----

__global__ void row_sum_kernel(const Fr_t* mat,
                               Fr_t* out,
                               uint rows,
                               uint cols,
                               uint stride) {
    const uint r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    Fr_t acc = dev_fr_zero();
    const std::size_t base = static_cast<std::size_t>(r) * stride;
    for (uint c = 0; c < cols; ++c) {
        acc = blstrs__scalar__Scalar_add(acc, mat[base + c]);
    }
    out[r] = acc;
}

__global__ void scale_scalar_kernel(const Fr_t* in,
                                    Fr_t* out,
                                    Fr_t factor,
                                    uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out[gid] = dev_fr_mul_std(in[gid], factor);
}

__global__ void hadamard_mul_kernel(const Fr_t* a,
                                    const Fr_t* b,
                                    Fr_t* out,
                                    uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out[gid] = dev_fr_mul_std(a[gid], b[gid]);
}

__global__ void add2_kernel(const Fr_t* a, const Fr_t* b, Fr_t* out, uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out[gid] = blstrs__scalar__Scalar_add(a[gid], b[gid]);
}

__global__ void sub2_kernel(const Fr_t* a, const Fr_t* b, Fr_t* out, uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    out[gid] = blstrs__scalar__Scalar_sub(a[gid], b[gid]);
}

__global__ void rope_pair_perm_kernel(const Fr_t* in, Fr_t* paired, uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    const uint within = gid & 127U;
    const uint partner = (within < 64U) ? (gid + 64U) : (gid - 64U);
    paired[gid] = in[partner];
}

// Compute rescale quotient, remainder, and 4x u16 signed-offset limbs on GPU.
__global__ void rescale_decompose_kernel(const Fr_t* in_phys,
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
        if (quot_phys) quot_phys[gid] = dev_fr_zero();
        rem_phys[gid] = dev_fr_zero();
        for (uint l = 0; l < 4U; ++l) {
            qlimbs_phys[static_cast<std::size_t>(l) * plane + gid] = dev_fr_zero();
        }
        atomicAdd(&ql_counts[0], 4U);
        return;
    }
    bool ok = false;
    const __int128 x = dev_fr_to_i128(in_phys[gid], &ok);
    if (!ok) {
        atomicExch(err_flag, 1);
        return;
    }
    std::int64_t q = 0;
    std::int64_t rem = 0;
    if (!dev_centered_divmod(x, scale_s, q, rem)) {
        atomicExch(err_flag, 3);
        return;
    }
    const std::int64_t rem_idx = rem + (scale_s >> 1);
    if (rem_idx < 0 || rem_idx >= scale_s) {
        atomicExch(err_flag, 2);
        return;
    }
    if (quot_phys) quot_phys[gid] = dev_i128_to_fr(q);
    rem_phys[gid] = dev_i128_to_fr(rem);
    atomicAdd(&rem_counts[rem_idx], 1U);

    // Bijection q in [-2^63, 2^63-1] -> u64 = q + 2^63 = static_cast<u64>(q) ^ (1ULL << 63)
    const std::uint64_t shifted =
        static_cast<std::uint64_t>(q) ^ (1ULL << 63);
    for (uint l = 0; l < 4U; ++l) {
        const uint limb = static_cast<uint>((shifted >> (16U * l)) & 0xFFFFULL);
        qlimbs_phys[static_cast<std::size_t>(l) * plane + gid] =
            Fr_t{limb, 0, 0, 0, 0, 0, 0, 0};
        atomicAdd(&ql_counts[limb], 1U);
    }
}

__global__ void radix16_decompose_kernel(const Fr_t* val_phys,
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
            limbs_phys[static_cast<std::size_t>(l) * plane + gid] = dev_fr_zero();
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

__global__ void counts_to_fr_kernel(const uint* counts, Fr_t* out, uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) out[gid] = Fr_t{counts[gid], 0, 0, 0, 0, 0, 0, 0};
}

__global__ void lookup_range_count_kernel(const Fr_t* q_phys,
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
    const __int128 x = dev_fr_to_i128(q_phys[gid], &ok);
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

__global__ void lookup_mapping_kernel(const Fr_t* in_phys,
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
        if (out_phys) out_phys[gid] = dev_fr_zero();
        return;
    }
    bool ok = false;
    const __int128 x = dev_fr_to_i128(in_phys[gid], &ok);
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
    atomicAdd(&counts[uidx], 1U);
}

__global__ void add_u32_at_index_kernel(uint* arr, uint idx, uint delta) {
    if (blockIdx.x == 0 && threadIdx.x == 0) arr[idx] += delta;
}

__global__ void affine_accum_kernel(Fr_t* acc,
                                    const Fr_t* term,
                                    Fr_t coeff,
                                    uint n) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    acc[gid] = blstrs__scalar__Scalar_add(acc[gid], dev_fr_mul_std(coeff, term[gid]));
}

__global__ void affine_add_const_live_kernel(Fr_t* acc,
                                             Fr_t const_term,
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
        acc[gid] = blstrs__scalar__Scalar_add(acc[gid], const_term);
    }
}

__global__ void check_all_zero_kernel(const Fr_t* arr, uint n, int* bad) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    if (!dev_fr_is_zero(arr[gid])) atomicExch(bad, 1);
}

__global__ void check_equal_kernel(const Fr_t* a, const Fr_t* b, uint n, int* bad) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    if (!dev_fr_eq(a[gid], b[gid])) atomicExch(bad, 1);
}

__global__ void check_rope_pair_kernel(const Fr_t* in,
                                       const Fr_t* paired,
                                       uint n,
                                       int* bad) {
    const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    const uint within = gid & 127U;
    const uint partner = (within < 64U) ? (gid + 64U) : (gid - 64U);
    if (!dev_fr_eq(paired[gid], in[partner])) atomicExch(bad, 1);
}

void require_gpu_all_zero(const FrTensor& t, const std::string& label) {
    DevMemGuard g;
    check_drv_cuda(cudaMalloc(&g.ptr, sizeof(int)), "all_zero malloc");
    int* d_bad = static_cast<int*>(g.ptr);
    check_drv_cuda(cudaMemset(d_bad, 0, sizeof(int)), "all_zero memset");
    check_all_zero_kernel<<<drv_grid(t.size), 256>>>(t.gpu_data, t.size, d_bad);
    check_drv_cuda(cudaGetLastError(), "all_zero launch");
    check_drv_cuda(cudaDeviceSynchronize(), "all_zero sync");
    int bad = 0;
    check_drv_cuda(cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost),
                   "all_zero copy");
    if (bad != 0) {
        throw UnitProofError("ERR_AFFINE_MISMATCH",
                             "witness check failed (non-zero residual): " + label);
    }
}

void require_gpu_equal(const FrTensor& a, const FrTensor& b, const std::string& label) {
    if (a.size != b.size) {
        throw UnitProofError("ERR_BOUNDS", "witness size mismatch: " + label);
    }
    DevMemGuard g;
    check_drv_cuda(cudaMalloc(&g.ptr, sizeof(int)), "eq malloc");
    int* d_bad = static_cast<int*>(g.ptr);
    check_drv_cuda(cudaMemset(d_bad, 0, sizeof(int)), "eq memset");
    check_equal_kernel<<<drv_grid(a.size), 256>>>(a.gpu_data, b.gpu_data, a.size, d_bad);
    check_drv_cuda(cudaGetLastError(), "eq launch");
    check_drv_cuda(cudaDeviceSynchronize(), "eq sync");
    int bad = 0;
    check_drv_cuda(cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost),
                   "eq copy");
    if (bad != 0) {
        throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                             "witness equality check failed: " + label);
    }
}

std::unique_ptr<FrTensor> make_const_tensor(uint n, int val) {
    std::vector<int> h(n, val);
    return std::unique_ptr<FrTensor>(new FrTensor(n, h.data()));
}

std::unique_ptr<FrTensor> load_q16_weight(const std::string& dir,
                                          const std::string& filename,
                                          uint file_rows,
                                          uint file_cols,
                                          bool transpose) {
    const std::string path =
        (!dir.empty() && dir.back() == '/') ? (dir + filename) : (dir + "/" + filename);
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.good()) {
        throw UnitProofError("ERR_IO", "missing Q16 weight: " + path);
    }
    FrTensor raw = FrTensor::from_int_bin(path);
    if (raw.size != file_rows * file_cols) {
        throw UnitProofError("ERR_BOUNDS", "Q16 weight shape mismatch: " + path);
    }
    if (!transpose) return unit_clone_fr_tensor_checked(raw);
    FrTensor tr = raw.transpose(file_rows, file_cols);
    return unit_clone_fr_tensor_checked(tr);
}

// Compute matmul A (M x K, padded Mp x Kp) @ B (K x N, padded Kp x Np) -> C (Mp x Np).
// For N == 1, computes row-sums of A into (1 x Mp).
std::unique_ptr<FrTensor> compute_matmul_phys(const FrTensor& a_phys,
                                              const FrTensor& b_phys,
                                              uint M,
                                              uint K,
                                              uint N) {
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Kp = std::max<uint>(2U, unit_next_pow2_u32(K));
    const uint Np = (N == 1U) ? 1U : std::max<uint>(2U, unit_next_pow2_u32(N));
    if (N == 1U) {
        std::unique_ptr<FrTensor> out(new FrTensor(Mp));
        row_sum_kernel<<<drv_grid(Mp), 256>>>(a_phys.gpu_data, out->gpu_data, M, K, Kp);
        check_drv_cuda(cudaGetLastError(), "row_sum launch");
        check_drv_cuda(cudaDeviceSynchronize(), "row_sum sync");
        return out;
    }
    // Both a_phys (Mp x Kp) and b_phys (Kp x Np) are zero-padded outside [0,M)x[0,K)
    // and [0,K)x[0,N), so physical matmul (Mp x Kp) @ (Kp x Np) equals exact zero-padded
    // (Mp x Np) result!
    FrTensor c = FrTensor::matmul(a_phys, b_phys, Mp, Kp, Np);
    check_drv_cuda(cudaGetLastError(), "compute_matmul_phys matmul launch");
    check_drv_cuda(cudaDeviceSynchronize(), "compute_matmul_phys matmul sync");
    return unit_clone_fr_tensor_checked(c);
}

struct RescaleDecomp {
    std::unique_ptr<FrTensor> quot;
    std::unique_ptr<FrTensor> rem;
    std::unique_ptr<FrTensor> rem_mult;
    std::unique_ptr<FrTensor> q_limbs;
    std::unique_ptr<FrTensor> ql_mult;
};

RescaleDecomp compute_rescale_decomp(const FrTensor& in_phys,
                                     uint M,
                                     uint N,
                                     uint scale_s,
                                     bool compute_quot) {
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t plane = static_cast<std::uint64_t>(Mp) * Np;
    const std::uint64_t rem_qd = std::max<std::uint64_t>(plane, scale_s);
    const std::uint64_t ql_qd = std::max<std::uint64_t>(4ULL * plane, 65536ULL);

    RescaleDecomp out;
    if (compute_quot) out.quot.reset(new FrTensor(static_cast<uint>(plane)));
    out.rem.reset(new FrTensor(static_cast<uint>(plane)));
    out.q_limbs.reset(new FrTensor(static_cast<uint>(4ULL * plane)));

    DevMemGuard g_rem_cnt, g_ql_cnt, g_err;
    check_drv_cuda(cudaMalloc(&g_rem_cnt.ptr, sizeof(uint) * scale_s), "rem_cnt malloc");
    check_drv_cuda(cudaMalloc(&g_ql_cnt.ptr, sizeof(uint) * 65536U), "ql_cnt malloc");
    check_drv_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "rs_err malloc");
    uint* d_rem_cnt = static_cast<uint*>(g_rem_cnt.ptr);
    uint* d_ql_cnt = static_cast<uint*>(g_ql_cnt.ptr);
    int* d_err = static_cast<int*>(g_err.ptr);
    check_drv_cuda(cudaMemset(d_rem_cnt, 0, sizeof(uint) * scale_s), "rem_cnt memset");
    check_drv_cuda(cudaMemset(d_ql_cnt, 0, sizeof(uint) * 65536U), "ql_cnt memset");
    check_drv_cuda(cudaMemset(d_err, 0, sizeof(int)), "rs_err memset");

    rescale_decompose_kernel<<<drv_grid(plane), 256>>>(
        in_phys.gpu_data,
        compute_quot ? out.quot->gpu_data : nullptr,
        out.rem->gpu_data,
        out.q_limbs->gpu_data,
        d_rem_cnt,
        d_ql_cnt,
        M, N, Mp, Np,
        static_cast<std::int64_t>(scale_s),
        d_err);
    check_drv_cuda(cudaGetLastError(), "rescale_decomp launch");
    check_drv_cuda(cudaDeviceSynchronize(), "rescale_decomp sync");
    int err = 0;
    check_drv_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost),
                   "rescale_decomp err copy");
    if (err == 3 || err == 1) {
        throw UnitProofError("ERR_BOUNDS",
                             "rescale witness quotient exceeds signed 64-bit range [-2^63, 2^63-1] err=" +
                                 std::to_string(err));
    }
    if (err != 0) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "rescale witness out of range err=" + std::to_string(err));
    }

    // Add padded-zero multiplicity counts for VIEW_CONST_PAD (rem: D - M*N at index s/2;
    // q_limbs: D - 4*Mp*Np at index 0).
    const std::uint64_t rem_pad = rem_qd - static_cast<std::uint64_t>(M) * N;
    if (rem_pad > 0ULL) {
        add_u32_at_index_kernel<<<1, 1>>>(d_rem_cnt, scale_s >> 1,
                                          static_cast<uint>(rem_pad));
    }
    const std::uint64_t ql_pad = ql_qd - 4ULL * plane;
    if (ql_pad > 0ULL) {
        add_u32_at_index_kernel<<<1, 1>>>(d_ql_cnt, 0U, static_cast<uint>(ql_pad));
    }
    check_drv_cuda(cudaGetLastError(), "rescale pad mult launch");
    check_drv_cuda(cudaDeviceSynchronize(), "rescale pad mult sync");

    out.rem_mult.reset(new FrTensor(scale_s));
    out.ql_mult.reset(new FrTensor(65536U));
    counts_to_fr_kernel<<<drv_grid(scale_s), 256>>>(d_rem_cnt, out.rem_mult->gpu_data, scale_s);
    counts_to_fr_kernel<<<drv_grid(65536U), 256>>>(d_ql_cnt, out.ql_mult->gpu_data, 65536U);
    check_drv_cuda(cudaGetLastError(), "rescale counts_to_fr launch");
    check_drv_cuda(cudaDeviceSynchronize(), "rescale counts_to_fr sync");
    return out;
}

std::pair<std::unique_ptr<FrTensor>, std::unique_ptr<FrTensor>> compute_radix16_decomp(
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
    DevMemGuard g_cnt, g_err;
    check_drv_cuda(cudaMalloc(&g_cnt.ptr, sizeof(uint) * 65536U), "r16_cnt malloc");
    check_drv_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "r16_err malloc");
    uint* d_cnt = static_cast<uint*>(g_cnt.ptr);
    int* d_err = static_cast<int*>(g_err.ptr);
    check_drv_cuda(cudaMemset(d_cnt, 0, sizeof(uint) * 65536U), "r16_cnt memset");
    check_drv_cuda(cudaMemset(d_err, 0, sizeof(int)), "r16_err memset");

    radix16_decompose_kernel<<<drv_grid(plane), 256>>>(
        val_phys.gpu_data, limbs->gpu_data, d_cnt, M, N, Mp, Np, L, d_err);
    check_drv_cuda(cudaGetLastError(), "r16_decomp launch");
    check_drv_cuda(cudaDeviceSynchronize(), "r16_decomp sync");
    int err = 0;
    check_drv_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost),
                   "r16 err copy");
    if (err != 0) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "radix16 witness out of range err=" + std::to_string(err));
    }
    const std::uint64_t pad = qd - total_limbs;
    if (pad > 0ULL) {
        add_u32_at_index_kernel<<<1, 1>>>(d_cnt, 0U, static_cast<uint>(pad));
        check_drv_cuda(cudaGetLastError(), "r16 pad launch");
        check_drv_cuda(cudaDeviceSynchronize(), "r16 pad sync");
    }
    std::unique_ptr<FrTensor> mult(new FrTensor(65536U));
    counts_to_fr_kernel<<<drv_grid(65536U), 256>>>(d_cnt, mult->gpu_data, 65536U);
    check_drv_cuda(cudaGetLastError(), "r16 counts_to_fr launch");
    check_drv_cuda(cudaDeviceSynchronize(), "r16 counts_to_fr sync");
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
    DevMemGuard g_cnt, g_err;
    check_drv_cuda(cudaMalloc(&g_cnt.ptr, sizeof(uint) * table_N), "lu_cnt malloc");
    check_drv_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "lu_err malloc");
    uint* d_cnt = static_cast<uint*>(g_cnt.ptr);
    int* d_err = static_cast<int*>(g_err.ptr);
    check_drv_cuda(cudaMemset(d_cnt, 0, sizeof(uint) * table_N), "lu_cnt memset");
    check_drv_cuda(cudaMemset(d_err, 0, sizeof(int)), "lu_err memset");

    lookup_range_count_kernel<<<drv_grid(plane), 256>>>(
        q_phys.gpu_data, d_cnt, M, N, Mp, Np, low, table_N, d_err);
    check_drv_cuda(cudaGetLastError(), "lu_count launch");
    check_drv_cuda(cudaDeviceSynchronize(), "lu_count sync");
    int err = 0;
    check_drv_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost),
                   "lu_err copy");
    if (err != 0) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "lookup range query out of bounds");
    }
    const std::uint64_t pad = qd - static_cast<std::uint64_t>(M) * N;
    if (pad > 0ULL) {
        if (low > 0 || -low >= static_cast<std::int64_t>(table_N)) {
            throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                                 "range table does not contain 0 for padding");
        }
        add_u32_at_index_kernel<<<1, 1>>>(d_cnt, static_cast<uint>(-low),
                                          static_cast<uint>(pad));
        check_drv_cuda(cudaGetLastError(), "lu pad launch");
        check_drv_cuda(cudaDeviceSynchronize(), "lu pad sync");
    }
    std::unique_ptr<FrTensor> mult(new FrTensor(table_N));
    counts_to_fr_kernel<<<drv_grid(table_N), 256>>>(d_cnt, mult->gpu_data, table_N);
    check_drv_cuda(cudaGetLastError(), "lu counts_to_fr launch");
    check_drv_cuda(cudaDeviceSynchronize(), "lu counts_to_fr sync");
    return mult;
}

std::pair<std::unique_ptr<FrTensor>, std::unique_ptr<FrTensor>> compute_lookup_mapping(
    const FrTensor& in_phys,
    const UnitProverContext& ctx,
    uint M,
    uint N,
    std::uint16_t table_id) {
    const UnitPublicTables& host_tables = UnitPublicTables::get();
    const std::int32_t low = host_tables.table_low(table_id);
    const uint table_N = host_tables.table_size(table_id);
    const FrTensor& dev_tbl =
        (table_id == kTableExp)
            ? ctx.pub_exp_vals
            : ((table_id == kTableSilu) ? ctx.pub_silu_vals
                                        : ctx.pub_silu_grad_vals);

    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t plane = static_cast<std::uint64_t>(Mp) * Np;
    const std::uint64_t qd = std::max<std::uint64_t>(plane, table_N);

    std::unique_ptr<FrTensor> out_phys(new FrTensor(static_cast<uint>(plane)));
    DevMemGuard g_cnt, g_err;
    check_drv_cuda(cudaMalloc(&g_cnt.ptr, sizeof(uint) * table_N), "lum_cnt malloc");
    check_drv_cuda(cudaMalloc(&g_err.ptr, sizeof(int)), "lum_err malloc");
    uint* d_cnt = static_cast<uint*>(g_cnt.ptr);
    int* d_err = static_cast<int*>(g_err.ptr);
    check_drv_cuda(cudaMemset(d_cnt, 0, sizeof(uint) * table_N), "lum_cnt memset");
    check_drv_cuda(cudaMemset(d_err, 0, sizeof(int)), "lum_err memset");

    lookup_mapping_kernel<<<drv_grid(plane), 256>>>(
        in_phys.gpu_data, dev_tbl.gpu_data, out_phys->gpu_data, d_cnt,
        M, N, Mp, Np, low, table_N, d_err);
    check_drv_cuda(cudaGetLastError(), "lum launch");
    check_drv_cuda(cudaDeviceSynchronize(), "lum sync");
    int err = 0;
    check_drv_cuda(cudaMemcpy(&err, d_err, sizeof(int), cudaMemcpyDeviceToHost),
                   "lum err copy");
    if (err != 0) {
        throw UnitProofError("ERR_LOOKUP_TABLE_EVAL",
                             "lookup mapping query out of table domain table_id=" +
                                 std::to_string(table_id));
    }
    const std::uint64_t pad = qd - static_cast<std::uint64_t>(M) * N;
    if (pad > 0ULL) {
        add_u32_at_index_kernel<<<1, 1>>>(d_cnt, 0U, static_cast<uint>(pad));
        check_drv_cuda(cudaGetLastError(), "lum pad launch");
        check_drv_cuda(cudaDeviceSynchronize(), "lum pad sync");
    }
    std::unique_ptr<FrTensor> mult(new FrTensor(table_N));
    counts_to_fr_kernel<<<drv_grid(table_N), 256>>>(d_cnt, mult->gpu_data, table_N);
    check_drv_cuda(cudaGetLastError(), "lum counts_to_fr launch");
    check_drv_cuda(cudaDeviceSynchronize(), "lum counts_to_fr sync");
    return {std::move(out_phys), std::move(mult)};
}

// Compute RMSNormFwd witness scalars on host (1D vectors of length T = 64 or 128).
struct RmsFwdAux1D {
    std::unique_ptr<FrTensor> den;
    std::unique_ptr<FrTensor> inv;
    std::unique_ptr<FrTensor> lo_f;
    std::unique_ptr<FrTensor> hi_f;
    std::unique_ptr<FrTensor> lo_sq;
    std::unique_ptr<FrTensor> hi_sq;
    std::unique_ptr<FrTensor> lo_p;
    std::unique_ptr<FrTensor> hi_p;
    std::unique_ptr<FrTensor> lo_sl;
    std::unique_ptr<FrTensor> hi_sl;
};

RmsFwdAux1D compute_rms_aux_1d(const FrTensor& sums, uint T) {
    std::vector<Fr_t> sums_h(T);
    check_drv_cuda(
        cudaMemcpy(sums_h.data(), sums.gpu_data, sizeof(Fr_t) * T,
                   cudaMemcpyDeviceToHost),
        "rms sums readback");

    const unsigned __int128 target = static_cast<unsigned __int128>(1ULL) << 78;
    std::vector<Fr_t> den_h(T), inv_h(T), lof_h(T), hif_h(T), losq_h(T),
        hisq_h(T), lop_h(T), hip_h(T), losl_h(T), hisl_h(T);

    for (uint i = 0; i < T; ++i) {
        if ((sums_h[i].val[2] | sums_h[i].val[3] | sums_h[i].val[4] |
             sums_h[i].val[5] | sums_h[i].val[6] | sums_h[i].val[7]) != 0U) {
            throw UnitProofError("ERR_BOUNDS", "RMSNorm sum-of-squares exceeded uint64");
        }
        const std::uint64_t sq =
            static_cast<std::uint64_t>(sums_h[i].val[0]) |
            (static_cast<std::uint64_t>(sums_h[i].val[1]) << 32);
        if (sq > std::numeric_limits<std::uint64_t>::max() - kUnitS1RmsEpsDenRaw) {
            throw UnitProofError("ERR_BOUNDS", "RMSNorm denominator exceeded uint64");
        }
        const std::uint64_t den = sq + kUnitS1RmsEpsDenRaw;
        const double inv_f =
            (static_cast<double>(kUnitS1FixedPointQ) * kUnitS1FixedPointQ *
             std::sqrt(static_cast<double>(kUnitS1HiddenDim))) /
            std::sqrt(static_cast<double>(den));
        std::int64_t rinv = std::llround(inv_f);
        if (rinv < 1) rinv = 1;
        if (rinv > 0xFFFFFFFFLL) {
            throw UnitProofError("ERR_BOUNDS", "RMSNorm inverse-sqrt exceeded uint32");
        }
        // Adjust by +/-1 if floating-point sqrt crossed an integer midpoint boundary.
        auto lower_of = [&](std::uint64_t v) -> unsigned __int128 {
            const unsigned __int128 f = 2ULL * v - 1ULL;
            return f * f * static_cast<unsigned __int128>(den);
        };
        auto upper_of = [&](std::uint64_t v) -> unsigned __int128 {
            const unsigned __int128 f = 2ULL * v + 1ULL;
            return f * f * static_cast<unsigned __int128>(den);
        };
        while (rinv > 1 && lower_of(static_cast<std::uint64_t>(rinv)) > target) --rinv;
        while (upper_of(static_cast<std::uint64_t>(rinv)) < target) {
            if (rinv >= 0xFFFFFFFFLL) {
                throw UnitProofError("ERR_BOUNDS", "RMSNorm inverse-sqrt exceeded uint32");
            }
            ++rinv;
        }

        const std::uint64_t uinv = static_cast<std::uint64_t>(rinv);
        const unsigned __int128 lo_f = 2ULL * uinv - 1ULL;
        const unsigned __int128 hi_f = 2ULL * uinv + 1ULL;
        const unsigned __int128 lo_sq = lo_f * lo_f;
        const unsigned __int128 hi_sq = hi_f * hi_f;
        const unsigned __int128 lo_p = lo_sq * static_cast<unsigned __int128>(den);
        const unsigned __int128 hi_p = hi_sq * static_cast<unsigned __int128>(den);
        if (lo_p > target || hi_p < target) {
            throw UnitProofError("ERR_AFFINE_MISMATCH",
                                 "RMSNorm inverse-square interval unsatisfiable");
        }
        const unsigned __int128 lo_sl = target - lo_p;
        const unsigned __int128 hi_sl = hi_p - target;

        den_h[i] = unit_fr_to_fr(fr_from_u64(den));
        inv_h[i] = unit_fr_to_fr(fr_from_u64(uinv));
        lof_h[i] = unit_fr_to_fr(unit_fr_from_u128(lo_f));
        hif_h[i] = unit_fr_to_fr(unit_fr_from_u128(hi_f));
        losq_h[i] = unit_fr_to_fr(unit_fr_from_u128(lo_sq));
        hisq_h[i] = unit_fr_to_fr(unit_fr_from_u128(hi_sq));
        lop_h[i] = unit_fr_to_fr(unit_fr_from_u128(lo_p));
        hip_h[i] = unit_fr_to_fr(unit_fr_from_u128(hi_p));
        losl_h[i] = unit_fr_to_fr(unit_fr_from_u128(lo_sl));
        hisl_h[i] = unit_fr_to_fr(unit_fr_from_u128(hi_sl));
    }

    RmsFwdAux1D out;
    out.den.reset(new FrTensor(T, den_h.data()));
    out.inv.reset(new FrTensor(T, inv_h.data()));
    out.lo_f.reset(new FrTensor(T, lof_h.data()));
    out.hi_f.reset(new FrTensor(T, hif_h.data()));
    out.lo_sq.reset(new FrTensor(T, losq_h.data()));
    out.hi_sq.reset(new FrTensor(T, hisq_h.data()));
    out.lo_p.reset(new FrTensor(T, lop_h.data()));
    out.hi_p.reset(new FrTensor(T, hip_h.data()));
    out.lo_sl.reset(new FrTensor(T, losl_h.data()));
    out.hi_sl.reset(new FrTensor(T, hisl_h.data()));
    return out;
}

// Compute CausalSoftmax witness tensors (64x64 head slice) with deterministic
// lowest-col argmax tie-break per VLUNIT v1.0 Section 8.2.
struct CausalSoftmaxAux {
    std::unique_ptr<FrTensor> sel;
    std::unique_ptr<FrTensor> diff;
    std::unique_ptr<FrTensor> shifted;
    std::unique_ptr<FrTensor> neg_sh;
    std::unique_ptr<FrTensor> mapped;
    std::unique_ptr<FrTensor> exp_v;
    std::unique_ptr<FrTensor> q_prod;
    std::unique_ptr<FrTensor> rem;
    std::unique_ptr<FrTensor> rem_sl;
    std::unique_ptr<FrTensor> max_v;
    std::unique_ptr<FrTensor> den;
    std::unique_ptr<FrTensor> half;
    std::unique_ptr<FrTensor> parity;
    std::unique_ptr<FrTensor> p;
};

CausalSoftmaxAux compute_causal_softmax_aux(const FrTensor& score_64x64) {
    constexpr uint S = kUnitS1SeqLen;
    const UnitPublicTables& tables = UnitPublicTables::get();
    std::vector<Fr_t> score_fr(S * S);
    check_drv_cuda(
        cudaMemcpy(score_fr.data(), score_64x64.gpu_data, sizeof(Fr_t) * S * S,
                   cudaMemcpyDeviceToHost),
        "softmax score readback");

    auto fr_to_i64 = [](const Fr_t& x) -> std::int64_t {
        if ((x.val[2] | x.val[3] | x.val[4] | x.val[5] | x.val[6] | x.val[7]) == 0U) {
            return static_cast<std::int64_t>(
                static_cast<std::uint64_t>(x.val[0]) |
                (static_cast<std::uint64_t>(x.val[1]) << 32));
        }
        const UnitFr u = fr_to_unit_fr_checked(x);
        const UnitFr neg = fr_neg(u);
        return -static_cast<std::int64_t>(
            static_cast<std::uint64_t>(neg.limbs[0]) |
            (static_cast<std::uint64_t>(neg.limbs[1]) << 32));
    };

    std::vector<Fr_t> sel_h(S * S), diff_h(S * S), sh_h(S * S), negsh_h(S * S),
        map_h(S * S), exp_h(S * S), qprod_h(S * S), rem_h(S * S), remsl_h(S * S),
        p_h(S * S);
    std::vector<Fr_t> max_h(S), den_h(S), half_h(S), par_h(S);

    for (uint r = 0; r < S; ++r) {
        std::int64_t max_val = fr_to_i64(score_fr[r * S]);
        uint argmax = 0U;
        for (uint c = 1U; c <= r; ++c) {
            const std::int64_t v = fr_to_i64(score_fr[r * S + c]);
            if (v > max_val) {  // strict > enforces lowest-column tie-break!
                max_val = v;
                argmax = c;
            }
        }
        max_h[r] = unit_fr_to_fr(unit_fr_from_i64(max_val));
        std::int64_t den = 0;
        std::vector<std::int64_t> row_exp(S, 0);
        for (uint c = 0U; c < S; ++c) {
            const std::size_t idx = r * S + c;
            const std::int64_t sc = fr_to_i64(score_fr[idx]);
            const std::int64_t df = sc - max_val;
            const bool active = (c <= r);
            const std::int64_t sh = active ? df : 0;
            const std::int64_t nsh = -sh;
            if (sh < -8191 || sh > 0) {
                throw UnitProofError("ERR_LOOKUP_TABLE_EVAL",
                                     "CausalSoftmax shifted score out of [-8191, 0]");
            }
            const std::int64_t mv = tables.exp_table[static_cast<std::size_t>(sh + 8191)];
            const std::int64_t ev = active ? mv : 0;
            row_exp[c] = ev;
            den += ev;

            sel_h[idx] = unit_fr_to_fr(fr_from_u64(c == argmax ? 1ULL : 0ULL));
            diff_h[idx] = unit_fr_to_fr(unit_fr_from_i64(df));
            sh_h[idx] = unit_fr_to_fr(unit_fr_from_i64(sh));
            negsh_h[idx] = unit_fr_to_fr(unit_fr_from_i64(nsh));
            map_h[idx] = unit_fr_to_fr(unit_fr_from_i64(mv));
            exp_h[idx] = unit_fr_to_fr(unit_fr_from_i64(ev));
        }
        if (den <= 0) {
            throw UnitProofError("ERR_AFFINE_MISMATCH", "CausalSoftmax non-positive den");
        }
        const std::int64_t half = den / 2;
        const std::int64_t par = den - 2 * half;
        den_h[r] = unit_fr_to_fr(fr_from_u64(static_cast<std::uint64_t>(den)));
        half_h[r] = unit_fr_to_fr(fr_from_u64(static_cast<std::uint64_t>(half)));
        par_h[r] = unit_fr_to_fr(fr_from_u64(static_cast<std::uint64_t>(par)));

        for (uint c = 0U; c < S; ++c) {
            const std::size_t idx = r * S + c;
            const std::int64_t num =
                static_cast<std::int64_t>(kUnitS1FixedPointQ) * row_exp[c] + half;
            const std::int64_t pv = num / den;
            const std::int64_t rem = num - pv * den;
            const std::int64_t remsl = den - 1 - rem;
            p_h[idx] = unit_fr_to_fr(fr_from_u64(static_cast<std::uint64_t>(pv)));
            qprod_h[idx] = unit_fr_to_fr(fr_from_u64(static_cast<std::uint64_t>(pv * den)));
            rem_h[idx] = unit_fr_to_fr(fr_from_u64(static_cast<std::uint64_t>(rem)));
            remsl_h[idx] = unit_fr_to_fr(fr_from_u64(static_cast<std::uint64_t>(remsl)));
        }
    }

    CausalSoftmaxAux out;
    out.sel.reset(new FrTensor(S * S, sel_h.data()));
    out.diff.reset(new FrTensor(S * S, diff_h.data()));
    out.shifted.reset(new FrTensor(S * S, sh_h.data()));
    out.neg_sh.reset(new FrTensor(S * S, negsh_h.data()));
    out.mapped.reset(new FrTensor(S * S, map_h.data()));
    out.exp_v.reset(new FrTensor(S * S, exp_h.data()));
    out.q_prod.reset(new FrTensor(S * S, qprod_h.data()));
    out.rem.reset(new FrTensor(S * S, rem_h.data()));
    out.rem_sl.reset(new FrTensor(S * S, remsl_h.data()));
    out.max_v.reset(new FrTensor(S, max_h.data()));
    out.den.reset(new FrTensor(S, den_h.data()));
    out.half.reset(new FrTensor(S, half_h.data()));
    out.parity.reset(new FrTensor(S, par_h.data()));
    out.p.reset(new FrTensor(S * S, p_h.data()));
    return out;
}

// ---- Forward+Backward Schedule Replay Engine ----

class SingleLayerReplay {
   public:
    SingleLayerReplay(UnitTensorRegistry& reg,
                      std::vector<std::uint8_t>& record_stream,
                      UnitRelationSink& sink,
                      std::int32_t fault_omit_commit_tid)
        : reg_(reg),
          stream_(record_stream),
          sink_(sink),
          fault_omit_tid_(fault_omit_commit_tid),
          B_(reg.batch_size()),
          T_(reg.batch_size() * kUnitS1SeqLen) {}

    void run_all_6_stages(std::unique_ptr<FrTensor> p_all_pre,
                          std::unique_ptr<FrTensor> context_pre,
                          std::unique_ptr<FrTensor> gv_pre,
                          std::unique_ptr<FrTensor> gqr_pre,
                          std::unique_ptr<FrTensor> gkr_pre) {
        const uint D = kUnitS1HiddenDim;
        const uint FF = kUnitS1FfnDim;
        const uint S = kUnitS1SeqLen;
        const uint R = kUnitS1LoraRank;
        const Fr_t attn_scale_fr{kUnitS1AttnScale, 0, 0, 0, 0, 0, 0, 0};

        // ---- Stage 1: Forward Backbone ----
        auto rms1 = do_rms_norm_fwd(kTidLayerInputX, kTidWGamma1);
        const std::uint32_t inv1 = rms1.first;
        const std::uint32_t n1 = rms1.second;

        const std::uint32_t q = do_matmul_rescaled_new(
            view_direct(n1), view_direct(kTidWQ), T_, D, D);
        const std::uint32_t k = do_matmul_rescaled_new(
            view_direct(n1), view_direct(kTidWK), T_, D, D);
        const std::uint32_t vbase = do_matmul_rescaled_new(
            view_direct(n1), view_direct(kTidWV), T_, D, D);
        const std::uint32_t l = do_matmul_rescaled_new(
            view_direct(n1), view_direct(kTidLoraA, true), T_, D, R);
        const std::uint32_t delta = do_matmul_rescaled_new(
            view_direct(l), view_direct(kTidLoraB, true), T_, R, D);

        std::unique_ptr<FrTensor> v_t(new FrTensor(T_ * D));
        add2_kernel<<<drv_grid(T_ * D), 256>>>(
            reg_.require_witness(vbase).gpu_data,
            reg_.require_witness(delta).gpu_data,
            v_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "v add launch");
        check_drv_cuda(cudaDeviceSynchronize(), "v add sync");
        const std::uint32_t v = commit_next(std::move(v_t), false);
        consume_relation(kRecAffineEqual);
        reg_.release_witness(vbase);
        reg_.release_witness(delta);

        const std::uint32_t qr = do_rope(q, true);
        const std::uint32_t kr = do_rope(k, true);
        reg_.release_witness(q);
        reg_.release_witness(k);

        // ---- Stage 2: Forward Multi-Head Attention ----
        const std::uint32_t P_ALL = commit_next(std::move(p_all_pre), false);
        const std::uint32_t CONTEXT = commit_next(std::move(context_pre), false);
        for (uint b = 0; b < B_; ++b) {
            for (uint h = 0; h < kUnitS1NumHeads; ++h) {
                const std::uint32_t score = do_matmul_rescaled_new(
                    view_head_slice(qr, b, h, false),
                    view_head_slice(kr, b, h, true),
                    S, kUnitS1HeadDim, S);
                std::unique_ptr<FrTensor> score_sraw_t(new FrTensor(S * S));
                scale_scalar_kernel<<<drv_grid(S * S), 256>>>(
                    reg_.require_witness(score).gpu_data,
                    score_sraw_t->gpu_data, attn_scale_fr, S * S);
                check_drv_cuda(cudaGetLastError(), "score_sraw launch");
                check_drv_cuda(cudaDeviceSynchronize(), "score_sraw sync");
                auto s_rs = compute_rescale_decomp(*score_sraw_t, S, S, kUnitS1FixedPointQ, true);
                const std::uint32_t score_sraw = commit_next(std::move(score_sraw_t), false);
                const std::uint32_t score_s = commit_next(std::move(s_rs.quot), false);
                consume_relation(kRecAffineEqual);
                do_rescale_precomputed(std::move(s_rs));
                reg_.release_witness(score);
                reg_.release_witness(score_sraw);

                do_causal_softmax(score_s, view_bhs_slice(P_ALL, b, h, false));
                reg_.release_witness(score_s);

                do_matmul_rescaled_into(
                    view_bhs_slice(P_ALL, b, h, false),
                    view_head_slice(v, b, h, false),
                    S, S, kUnitS1HeadDim);
            }
        }

        // ---- Stage 3: Forward O-proj, Residual, RMSNorm2 & SwiGLU MLP ----
        const std::uint32_t attn_out = do_matmul_rescaled_new(
            view_direct(CONTEXT), view_direct(kTidWO), T_, D, D);
        reg_.release_witness(CONTEXT);

        std::unique_ptr<FrTensor> r1_t(new FrTensor(T_ * D));
        add2_kernel<<<drv_grid(T_ * D), 256>>>(
            reg_.require_witness(kTidLayerInputX).gpu_data,
            reg_.require_witness(attn_out).gpu_data,
            r1_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "r1 add launch");
        check_drv_cuda(cudaDeviceSynchronize(), "r1 add sync");
        const std::uint32_t r1 = commit_next(std::move(r1_t), false);
        consume_relation(kRecAffineEqual);
        reg_.release_witness(attn_out);

        auto rms2 = do_rms_norm_fwd(r1, kTidWGamma2);
        const std::uint32_t inv2 = rms2.first;
        const std::uint32_t n2 = rms2.second;

        const std::uint32_t up = do_matmul_rescaled_new(
            view_direct(n2), view_direct(kTidWUp), T_, D, FF);
        const std::uint32_t gate = do_matmul_rescaled_new(
            view_direct(n2), view_direct(kTidWGate), T_, D, FF);
        reg_.release_witness(n2);

        auto silu_pair = compute_lookup_mapping(
            reg_.require_witness(gate), reg_.ctx(), T_, FF, kTableSilu);
        const std::uint32_t act = commit_next_zp(std::move(silu_pair.first));
        const std::uint32_t silu_mult = commit_next(std::move(silu_pair.second), false);
        consume_relation(kRecLookupMapping);
        reg_.release_witness(silu_mult);

        const std::uint32_t hidden = do_hadamard_rescaled_new(
            view_direct(act), view_direct(up), T_, FF);
        const std::uint32_t mlp = do_matmul_rescaled_new(
            view_direct(hidden), view_direct(kTidWDown), T_, FF, D);
        consume_relation(kRecAffineEqual);  // TID 12 - r1 - mlp == 0
        reg_.release_witness(hidden);
        reg_.release_witness(mlp);

        // ---- Stage 4: Backward MLP & RMSNorm2 ----
        const std::uint32_t ghidden = do_matmul_rescaled_new(
            view_direct(kTidUpstreamGradDY), view_direct(kTidWDown, true), T_, D, FF);
        const std::uint32_t gact = do_hadamard_rescaled_new(
            view_direct(ghidden), view_direct(up), T_, FF);
        const std::uint32_t gup = do_hadamard_rescaled_new(
            view_direct(ghidden), view_direct(act), T_, FF);
        reg_.release_witness(ghidden);
        reg_.release_witness(up);
        reg_.release_witness(act);

        auto sgrad_pair = compute_lookup_mapping(
            reg_.require_witness(gate), reg_.ctx(), T_, FF, kTableSiluGrad);
        const std::uint32_t silu_deriv = commit_next_zp(std::move(sgrad_pair.first));
        const std::uint32_t sgrad_mult = commit_next(std::move(sgrad_pair.second), false);
        consume_relation(kRecLookupMapping);
        reg_.release_witness(sgrad_mult);
        reg_.release_witness(gate);

        const std::uint32_t ggate = do_hadamard_rescaled_new(
            view_direct(gact), view_direct(silu_deriv), T_, FF);
        reg_.release_witness(gact);
        reg_.release_witness(silu_deriv);

        const std::uint32_t gn2_up = do_matmul_rescaled_new(
            view_direct(gup), view_direct(kTidWUp, true), T_, FF, D);
        const std::uint32_t gn2_gate = do_matmul_rescaled_new(
            view_direct(ggate), view_direct(kTidWGate, true), T_, FF, D);
        reg_.release_witness(gup);
        reg_.release_witness(ggate);

        std::unique_ptr<FrTensor> gn2_t(new FrTensor(T_ * D));
        add2_kernel<<<drv_grid(T_ * D), 256>>>(
            reg_.require_witness(gn2_up).gpu_data,
            reg_.require_witness(gn2_gate).gpu_data,
            gn2_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "gn2 add launch");
        check_drv_cuda(cudaDeviceSynchronize(), "gn2 add sync");
        const std::uint32_t gn2 = commit_next(std::move(gn2_t), false);
        consume_relation(kRecAffineEqual);
        reg_.release_witness(gn2_up);
        reg_.release_witness(gn2_gate);

        const std::uint32_t gr1_norm = do_rms_norm_bwd(r1, kTidWGamma2, gn2, inv2);
        reg_.release_witness(r1);
        reg_.release_witness(gn2);
        reg_.release_witness(inv2);

        std::unique_ptr<FrTensor> gr1_t(new FrTensor(T_ * D));
        add2_kernel<<<drv_grid(T_ * D), 256>>>(
            reg_.require_witness(kTidUpstreamGradDY).gpu_data,
            reg_.require_witness(gr1_norm).gpu_data,
            gr1_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "gr1 add launch");
        check_drv_cuda(cudaDeviceSynchronize(), "gr1 add sync");
        const std::uint32_t gr1 = commit_next(std::move(gr1_t), false);
        consume_relation(kRecAffineEqual);
        reg_.release_witness(gr1_norm);

        const std::uint32_t gcontext = do_matmul_rescaled_new(
            view_direct(gr1), view_direct(kTidWO, true), T_, D, D);

        // ---- Stage 5: Backward Multi-Head Attention ----
        const std::uint32_t GV = commit_next(std::move(gv_pre), false);
        const std::uint32_t GQR = commit_next(std::move(gqr_pre), false);
        const std::uint32_t GKR = commit_next(std::move(gkr_pre), false);
        for (uint b = 0; b < B_; ++b) {
            for (uint h = 0; h < kUnitS1NumHeads; ++h) {
                do_matmul_rescaled_into(
                    view_bhs_slice(P_ALL, b, h, true),
                    view_head_slice(gcontext, b, h, false),
                    S, S, kUnitS1HeadDim);
                const std::uint32_t gp = do_matmul_rescaled_new(
                    view_head_slice(gcontext, b, h, false),
                    view_head_slice(v, b, h, true),
                    S, kUnitS1HeadDim, S);
                const std::uint32_t gs =
                    do_softmax_bwd(view_bhs_slice(P_ALL, b, h, false), gp);
                reg_.release_witness(gp);

                std::unique_ptr<FrTensor> gs_sraw_t(new FrTensor(S * S));
                scale_scalar_kernel<<<drv_grid(S * S), 256>>>(
                    reg_.require_witness(gs).gpu_data,
                    gs_sraw_t->gpu_data, attn_scale_fr, S * S);
                check_drv_cuda(cudaGetLastError(), "gs_sraw launch");
                check_drv_cuda(cudaDeviceSynchronize(), "gs_sraw sync");
                auto gsp_rs = compute_rescale_decomp(*gs_sraw_t, S, S, kUnitS1FixedPointQ, true);
                const std::uint32_t gs_sraw = commit_next(std::move(gs_sraw_t), false);
                const std::uint32_t gs_pre = commit_next(std::move(gsp_rs.quot), false);
                consume_relation(kRecAffineEqual);
                do_rescale_precomputed(std::move(gsp_rs));
                reg_.release_witness(gs);
                reg_.release_witness(gs_sraw);

                do_matmul_rescaled_into(
                    view_direct(gs_pre),
                    view_head_slice(kr, b, h, false),
                    S, S, kUnitS1HeadDim);
                do_matmul_rescaled_into(
                    view_direct(gs_pre, true),
                    view_head_slice(qr, b, h, false),
                    S, S, kUnitS1HeadDim);
                reg_.release_witness(gs_pre);
            }
        }
        reg_.release_witness(P_ALL);
        reg_.release_witness(gcontext);
        reg_.release_witness(v);
        reg_.release_witness(qr);
        reg_.release_witness(kr);

        // ---- Stage 6: Backward RoPE, LoRA dB/dA & Downstream DX ----
        const std::uint32_t gq = do_rope(GQR, false);
        const std::uint32_t gk = do_rope(GKR, false);
        reg_.release_witness(GQR);
        reg_.release_witness(GKR);

        do_matmul_rescaled_into(view_direct(GV, true), view_direct(l), D, T_, R);
        reg_.release_witness(l);

        const std::uint32_t dl = do_matmul_rescaled_new(
            view_direct(GV), view_direct(kTidLoraB), T_, D, R);
        do_matmul_rescaled_into(view_direct(dl, true), view_direct(n1), R, T_, D);
        reg_.release_witness(n1);

        const std::uint32_t gn1_q = do_matmul_rescaled_new(
            view_direct(gq), view_direct(kTidWQ, true), T_, D, D);
        const std::uint32_t gn1_k = do_matmul_rescaled_new(
            view_direct(gk), view_direct(kTidWK, true), T_, D, D);
        const std::uint32_t gn1_v = do_matmul_rescaled_new(
            view_direct(GV), view_direct(kTidWV, true), T_, D, D);
        const std::uint32_t gn1_lora = do_matmul_rescaled_new(
            view_direct(dl), view_direct(kTidLoraA), T_, R, D);
        reg_.release_witness(gq);
        reg_.release_witness(gk);
        reg_.release_witness(GV);
        reg_.release_witness(dl);

        std::unique_ptr<FrTensor> gn1_t(new FrTensor(T_ * D));
        add2_kernel<<<drv_grid(T_ * D), 256>>>(
            reg_.require_witness(gn1_q).gpu_data,
            reg_.require_witness(gn1_k).gpu_data, gn1_t->gpu_data, T_ * D);
        add2_kernel<<<drv_grid(T_ * D), 256>>>(
            gn1_t->gpu_data, reg_.require_witness(gn1_v).gpu_data,
            gn1_t->gpu_data, T_ * D);
        add2_kernel<<<drv_grid(T_ * D), 256>>>(
            gn1_t->gpu_data, reg_.require_witness(gn1_lora).gpu_data,
            gn1_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "gn1 sum launch");
        check_drv_cuda(cudaDeviceSynchronize(), "gn1 sum sync");
        const std::uint32_t gn1 = commit_next(std::move(gn1_t), false);
        consume_relation(kRecAffineEqual);
        reg_.release_witness(gn1_q);
        reg_.release_witness(gn1_k);
        reg_.release_witness(gn1_v);
        reg_.release_witness(gn1_lora);

        const std::uint32_t gx_norm =
            do_rms_norm_bwd(kTidLayerInputX, kTidWGamma1, gn1, inv1);
        reg_.release_witness(gn1);
        reg_.release_witness(inv1);
        consume_relation(kRecAffineEqual);  // TID 14 - gr1 - gx_norm == 0
        reg_.release_witness(gr1);
        reg_.release_witness(gx_norm);
    }

   private:
    UnitTensorRegistry& reg_;
    std::vector<std::uint8_t>& stream_;
    UnitRelationSink& sink_;
    std::int32_t fault_omit_tid_ = -1;
    uint B_ = 1;
    uint T_ = 64;

    std::uint32_t commit_next(std::unique_ptr<FrTensor> phys, bool check_zp) {
        const std::uint32_t seq = reg_.next_seq();
        const UnitScheduledRecord& srec = reg_.schedule().records[seq];
        if (srec.record_type != kRecCommitTensor) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "driver expected REC_COMMIT_TENSOR at seq=" +
                                     std::to_string(seq));
        }
        // Fault injection for T1.3 negative test: deliberately skip committing
        // `fault_omit_tid_` and let the very next relation reference fail!
        if (fault_omit_tid_ >= 0 &&
            srec.commit_meta.tensor_id == static_cast<std::uint32_t>(fault_omit_tid_)) {
            return srec.commit_meta.tensor_id;
        }
        return reg_.commit_intermediate_phys(
            seq, srec.commit_meta, std::move(phys), stream_, check_zp);
    }

    std::uint32_t commit_next_zp(std::unique_ptr<FrTensor> phys) {
        const std::uint32_t tid = commit_next(std::move(phys), true);
        const UnitTensorMeta& m = reg_.schedule().tensors[tid];
        if (m.logical_rows < m.phys_rows || m.logical_cols < m.phys_cols) {
            consume_relation(kRecMaskZero);
        }
        return tid;
    }

    void consume_relation(std::uint16_t rec_type) {
        const std::uint32_t seq = reg_.next_seq();
        if (seq >= reg_.schedule().records.size()) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD", "schedule exhausted");
        }
        const UnitScheduledRecord& srec_peek = reg_.schedule().records[seq];
        // If a commit was omitted, srec_peek is still REC_COMMIT_TENSOR; passing
        // empty ops to consume_scheduled_relation lets the registry itself reject
        // at the schedule boundary without any fault-only bypass!
        const std::vector<UnitTensorView> ops =
            (srec_peek.record_type == kRecCommitTensor)
                ? std::vector<UnitTensorView>{}
                : unit_scheduled_relation_operands(srec_peek);
        const UnitScheduledRecord& srec =
            reg_.consume_scheduled_relation(seq, rec_type, ops);
        sink_.on_relation(reg_, srec, stream_);
    }

    void do_rescale_precomputed(RescaleDecomp rs) {
        const std::uint32_t rem = commit_next(std::move(rs.rem), false);
        const std::uint32_t rem_m = commit_next(std::move(rs.rem_mult), false);
        const std::uint32_t ql = commit_next(std::move(rs.q_limbs), false);
        const std::uint32_t ql_m = commit_next(std::move(rs.ql_mult), false);
        consume_relation(kRecRescale);
        reg_.release_witness(rem);
        reg_.release_witness(rem_m);
        reg_.release_witness(ql);
        reg_.release_witness(ql_m);
    }

    void do_radix16(const UnitTensorView& val_view, uint M, uint N, uint L) {
        auto val_mat = materialize_view_phys(reg_, val_view, M, N);
        auto r16 = compute_radix16_decomp(*val_mat, M, N, L);
        const std::uint32_t limbs = commit_next(std::move(r16.first), false);
        consume_relation(kRecAffineEqual);
        const std::uint32_t mult = commit_next(std::move(r16.second), false);
        consume_relation(kRecLookupRange);
        reg_.release_witness(limbs);
        reg_.release_witness(mult);
    }

    std::uint32_t do_matmul_rescaled_new(const UnitTensorView& A,
                                         const UnitTensorView& B,
                                         uint M,
                                         uint K,
                                         uint N) {
        auto a_m = materialize_view_phys(reg_, A, M, K);
        auto b_m = materialize_view_phys(reg_, B, K, N);
        auto raw_t = compute_matmul_phys(*a_m, *b_m, M, K, N);
        auto rs = compute_rescale_decomp(*raw_t, M, N, kUnitS1FixedPointQ, true);
        const std::uint32_t raw = commit_next_zp(std::move(raw_t));
        const std::uint32_t out = commit_next_zp(std::move(rs.quot));
        consume_relation(kRecMatmul);
        do_rescale_precomputed(std::move(rs));
        reg_.release_witness(raw);
        return out;
    }

    void do_matmul_rescaled_into(const UnitTensorView& A,
                                 const UnitTensorView& B,
                                 uint M,
                                 uint K,
                                 uint N) {
        auto a_m = materialize_view_phys(reg_, A, M, K);
        auto b_m = materialize_view_phys(reg_, B, K, N);
        auto raw_t = compute_matmul_phys(*a_m, *b_m, M, K, N);
        auto rs = compute_rescale_decomp(*raw_t, M, N, kUnitS1FixedPointQ, false);
        const std::uint32_t raw = commit_next_zp(std::move(raw_t));
        consume_relation(kRecMatmul);
        do_rescale_precomputed(std::move(rs));
        reg_.release_witness(raw);
    }

    std::uint32_t do_hadamard_rescaled_new(const UnitTensorView& A,
                                           const UnitTensorView& B,
                                           uint M,
                                           uint N) {
        auto a_m = materialize_view_phys(reg_, A, M, N);
        auto b_m = materialize_view_phys(reg_, B, M, N);
        std::unique_ptr<FrTensor> raw_t(new FrTensor(a_m->size));
        hadamard_mul_kernel<<<drv_grid(a_m->size), 256>>>(
            a_m->gpu_data, b_m->gpu_data, raw_t->gpu_data, a_m->size);
        check_drv_cuda(cudaGetLastError(), "had_rescaled launch");
        check_drv_cuda(cudaDeviceSynchronize(), "had_rescaled sync");
        auto rs = compute_rescale_decomp(*raw_t, M, N, kUnitS1FixedPointQ, true);
        const std::uint32_t raw = commit_next_zp(std::move(raw_t));
        const std::uint32_t out = commit_next_zp(std::move(rs.quot));
        consume_relation(kRecHadamard);
        do_rescale_precomputed(std::move(rs));
        reg_.release_witness(raw);
        return out;
    }

    std::pair<std::uint32_t, std::uint32_t> do_rms_norm_fwd(std::uint32_t x_tid,
                                                            std::uint32_t gamma_tid) {
        const uint D = kUnitS1HiddenDim;
        const FrTensor& x = reg_.require_witness(x_tid);
        std::unique_ptr<FrTensor> sq_t(new FrTensor(T_ * D));
        hadamard_mul_kernel<<<drv_grid(T_ * D), 256>>>(
            x.gpu_data, x.gpu_data, sq_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "rms sq launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rms sq sync");

        std::unique_ptr<FrTensor> sums_t(new FrTensor(T_));
        row_sum_kernel<<<drv_grid(T_), 256>>>(sq_t->gpu_data, sums_t->gpu_data, T_, D, D);
        check_drv_cuda(cudaGetLastError(), "rms sums launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rms sums sync");

        RmsFwdAux1D aux = compute_rms_aux_1d(*sums_t, T_);

        FrTensor inv_bc(T_ * D);
        materialize_broadcast_kernel<<<drv_grid(T_ * D), 256>>>(
            aux.inv->gpu_data, inv_bc.gpu_data, T_, D, T_, D, true);
        std::unique_ptr<FrTensor> raw1_t(new FrTensor(T_ * D));
        hadamard_mul_kernel<<<drv_grid(T_ * D), 256>>>(
            x.gpu_data, inv_bc.gpu_data, raw1_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "rms raw1 launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rms raw1 sync");
        auto rs1 = compute_rescale_decomp(*raw1_t, T_, D, kUnitS1FixedPointQ, true);

        FrTensor gamma_bc(T_ * D);
        materialize_broadcast_kernel<<<drv_grid(T_ * D), 256>>>(
            reg_.require_witness(gamma_tid).gpu_data, gamma_bc.gpu_data, T_, D, T_, D, false);
        std::unique_ptr<FrTensor> raw2_t(new FrTensor(T_ * D));
        hadamard_mul_kernel<<<drv_grid(T_ * D), 256>>>(
            rs1.quot->gpu_data, gamma_bc.gpu_data, raw2_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "rms raw2 launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rms raw2 sync");
        auto rs2 = compute_rescale_decomp(*raw2_t, T_, D, kUnitS1FixedPointQ, true);

        // Commit all 16 RMSNormFwd tensors in exact Section 8.2 order.
        const std::uint32_t squares = commit_next(std::move(sq_t), false);
        const std::uint32_t sums = commit_next(std::move(sums_t), false);
        const std::uint32_t den = commit_next(std::move(aux.den), false);
        const std::uint32_t inv = commit_next(std::move(aux.inv), false);
        const std::uint32_t lo_f = commit_next(std::move(aux.lo_f), false);
        const std::uint32_t hi_f = commit_next(std::move(aux.hi_f), false);
        const std::uint32_t lo_sq = commit_next(std::move(aux.lo_sq), false);
        const std::uint32_t hi_sq = commit_next(std::move(aux.hi_sq), false);
        const std::uint32_t lo_p = commit_next(std::move(aux.lo_p), false);
        const std::uint32_t hi_p = commit_next(std::move(aux.hi_p), false);
        const std::uint32_t lo_sl = commit_next(std::move(aux.lo_sl), false);
        const std::uint32_t hi_sl = commit_next(std::move(aux.hi_sl), false);
        const std::uint32_t raw1 = commit_next(std::move(raw1_t), false);
        const std::uint32_t norm = commit_next(std::move(rs1.quot), false);
        const std::uint32_t raw2 = commit_next(std::move(raw2_t), false);
        const std::uint32_t out = commit_next(std::move(rs2.quot), false);

        consume_relation(kRecHadamard);     // squares = x * x
        consume_relation(kRecMatmul);       // sums = squares @ 1
        consume_relation(kRecAffineEqual);  // den - sums - eps = 0
        do_radix16(view_direct(inv), 1U, T_, 2U);
        do_radix16(view_direct(den), 1U, T_, 4U);
        consume_relation(kRecAffineEqual);  // lo_f - 2*inv + 1 = 0
        consume_relation(kRecAffineEqual);  // hi_f - 2*inv - 1 = 0
        consume_relation(kRecHadamard);     // lo_sq = lo_f^2
        consume_relation(kRecHadamard);     // hi_sq = hi_f^2
        consume_relation(kRecHadamard);     // lo_p = lo_sq * den
        consume_relation(kRecHadamard);     // hi_p = hi_sq * den
        consume_relation(kRecAffineEqual);  // lo_p + lo_sl - target = 0
        consume_relation(kRecAffineEqual);  // hi_p - hi_sl - target = 0
        do_radix16(view_direct(lo_sl), 1U, T_, 8U);
        do_radix16(view_direct(hi_sl), 1U, T_, 8U);
        consume_relation(kRecHadamard);     // raw1 = x * bc(inv)
        do_rescale_precomputed(std::move(rs1));
        consume_relation(kRecHadamard);     // raw2 = norm * bc(gamma)
        do_rescale_precomputed(std::move(rs2));

        for (std::uint32_t t : {squares, sums, den, lo_f, hi_f, lo_sq, hi_sq,
                                lo_p, hi_p, lo_sl, hi_sl, raw1, norm, raw2}) {
            reg_.release_witness(t);
        }
        return {inv, out};
    }

    std::uint32_t do_rope(std::uint32_t in_tid, bool forward) {
        const uint D = kUnitS1HiddenDim;
        const FrTensor& in_t = reg_.require_witness(in_tid);
        std::unique_ptr<FrTensor> paired_t(new FrTensor(T_ * D));
        rope_pair_perm_kernel<<<drv_grid(T_ * D), 256>>>(
            in_t.gpu_data, paired_t->gpu_data, T_ * D);

        auto cos_m = materialize_view_phys(
            reg_, view_public(kPubRopeCos), T_, D);
        auto sin_m = materialize_view_phys(
            reg_, view_public(forward ? kPubRopeSinFwd : kPubRopeSinInv), T_, D);

        std::unique_ptr<FrTensor> left_t(new FrTensor(T_ * D));
        std::unique_ptr<FrTensor> right_t(new FrTensor(T_ * D));
        std::unique_ptr<FrTensor> raw_t(new FrTensor(T_ * D));
        hadamard_mul_kernel<<<drv_grid(T_ * D), 256>>>(
            in_t.gpu_data, cos_m->gpu_data, left_t->gpu_data, T_ * D);
        hadamard_mul_kernel<<<drv_grid(T_ * D), 256>>>(
            paired_t->gpu_data, sin_m->gpu_data, right_t->gpu_data, T_ * D);
        add2_kernel<<<drv_grid(T_ * D), 256>>>(
            left_t->gpu_data, right_t->gpu_data, raw_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "rope kernels launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rope kernels sync");

        auto rs = compute_rescale_decomp(*raw_t, T_, D, kUnitS1FixedPointQ, true);
        const std::uint32_t paired = commit_next(std::move(paired_t), false);
        const std::uint32_t left = commit_next(std::move(left_t), false);
        const std::uint32_t right = commit_next(std::move(right_t), false);
        const std::uint32_t raw = commit_next(std::move(raw_t), false);
        const std::uint32_t out = commit_next(std::move(rs.quot), false);

        consume_relation(kRecRopePairPerm);
        consume_relation(kRecHadamard);
        consume_relation(kRecHadamard);
        consume_relation(kRecAffineEqual);
        do_rescale_precomputed(std::move(rs));

        for (std::uint32_t t : {paired, left, right, raw}) {
            reg_.release_witness(t);
        }
        return out;
    }

    void do_causal_softmax(std::uint32_t score_tid, const UnitTensorView& p_view) {
        const uint S = kUnitS1SeqLen;
        CausalSoftmaxAux aux =
            compute_causal_softmax_aux(reg_.require_witness(score_tid));

        auto neg_sh_mult = compute_lookup_range_mult(*aux.neg_sh, S, S, 0, 8192U);
        auto exp_map = compute_lookup_mapping(*aux.shifted, reg_.ctx(), S, S, kTableExp);

        const std::uint32_t sel = commit_next(std::move(aux.sel), false);
        const std::uint32_t diff = commit_next(std::move(aux.diff), false);
        const std::uint32_t shifted = commit_next(std::move(aux.shifted), false);
        const std::uint32_t neg_sh = commit_next(std::move(aux.neg_sh), false);
        const std::uint32_t mapped = commit_next(std::move(aux.mapped), false);
        const std::uint32_t exp_v = commit_next(std::move(aux.exp_v), false);
        const std::uint32_t q_prod = commit_next(std::move(aux.q_prod), false);
        const std::uint32_t rem = commit_next(std::move(aux.rem), false);
        const std::uint32_t rem_sl = commit_next(std::move(aux.rem_sl), false);
        const std::uint32_t max_v = commit_next(std::move(aux.max_v), false);
        const std::uint32_t den = commit_next(std::move(aux.den), false);
        const std::uint32_t half = commit_next(std::move(aux.half), false);
        const std::uint32_t parity = commit_next(std::move(aux.parity), false);

        consume_relation(kRecHadamard);     // sel = sel * sel
        consume_relation(kRecHadamard);     // sel = sel * mask
        consume_relation(kRecAffineEqual);  // diff - score + max_v = 0
        consume_relation(kRecHadamard);     // shifted = diff * mask
        consume_relation(kRecAffineEqual);  // neg_sh + shifted = 0
        const std::uint32_t m_neg = commit_next(std::move(neg_sh_mult), false);
        consume_relation(kRecLookupRange);  // neg_sh in [0, 8192)
        reg_.release_witness(m_neg);

        consume_relation(kRecHadamard);     // 0 = sel * neg_sh
        consume_relation(kRecMatmul);       // sel @ 1 = 1
        const std::uint32_t m_exp = commit_next(std::move(exp_map.second), false);
        consume_relation(kRecLookupMapping);  // EXP(shifted) = mapped
        reg_.release_witness(m_exp);

        consume_relation(kRecHadamard);     // exp_v = mapped * mask
        consume_relation(kRecMatmul);       // den = exp_v @ 1
        consume_relation(kRecHadamard);     // parity = parity * parity
        consume_relation(kRecAffineEqual);  // den - 2*half - parity = 0
        do_radix16(view_direct(half), 1U, S, 2U);
        do_radix16(p_view, S, S, 2U);
        consume_relation(kRecHadamard);     // q_prod = p * bc(den)
        consume_relation(kRecAffineEqual);  // 65536*exp_v + half - q_prod - rem = 0
        do_radix16(view_direct(rem), S, S, 2U);
        do_radix16(view_direct(rem_sl), S, S, 2U);
        consume_relation(kRecAffineEqual);  // rem + rem_sl + 1 - den = 0

        for (std::uint32_t t : {sel, diff, shifted, neg_sh, mapped, exp_v,
                                q_prod, rem, rem_sl, max_v, den, half, parity}) {
            reg_.release_witness(t);
        }
    }

    std::uint32_t do_softmax_bwd(const UnitTensorView& p_view, std::uint32_t gp_tid) {
        const uint S = kUnitS1SeqLen;
        auto p_m = materialize_view_phys(reg_, p_view, S, S);
        const FrTensor& gp_t = reg_.require_witness(gp_tid);

        std::unique_ptr<FrTensor> prods_t(new FrTensor(S * S));
        hadamard_mul_kernel<<<drv_grid(S * S), 256>>>(
            p_m->gpu_data, gp_t.gpu_data, prods_t->gpu_data, S * S);
        std::unique_ptr<FrTensor> dot_raw_t(new FrTensor(S));
        row_sum_kernel<<<drv_grid(S), 256>>>(prods_t->gpu_data, dot_raw_t->gpu_data, S, S, S);
        check_drv_cuda(cudaGetLastError(), "sm_bwd prods launch");
        check_drv_cuda(cudaDeviceSynchronize(), "sm_bwd prods sync");

        // Exact centered_div per VLUNIT v1.0 Section 2.3!
        auto dot_rs = compute_rescale_decomp(*dot_raw_t, 1U, S, kUnitS1FixedPointQ, true);

        FrTensor dot_bc(S * S);
        materialize_broadcast_kernel<<<drv_grid(S * S), 256>>>(
            dot_rs.quot->gpu_data, dot_bc.gpu_data, S, S, S, S, true);
        std::unique_ptr<FrTensor> diff_t(new FrTensor(S * S));
        sub2_kernel<<<drv_grid(S * S), 256>>>(
            gp_t.gpu_data, dot_bc.gpu_data, diff_t->gpu_data, S * S);
        std::unique_ptr<FrTensor> raw_t(new FrTensor(S * S));
        hadamard_mul_kernel<<<drv_grid(S * S), 256>>>(
            p_m->gpu_data, diff_t->gpu_data, raw_t->gpu_data, S * S);
        check_drv_cuda(cudaGetLastError(), "sm_bwd raw launch");
        check_drv_cuda(cudaDeviceSynchronize(), "sm_bwd raw sync");

        auto gs_rs = compute_rescale_decomp(*raw_t, S, S, kUnitS1FixedPointQ, true);

        const std::uint32_t prods = commit_next(std::move(prods_t), false);
        const std::uint32_t diff = commit_next(std::move(diff_t), false);
        const std::uint32_t raw = commit_next(std::move(raw_t), false);
        const std::uint32_t gs = commit_next(std::move(gs_rs.quot), false);
        const std::uint32_t dot_raw = commit_next(std::move(dot_raw_t), false);
        const std::uint32_t dot = commit_next(std::move(dot_rs.quot), false);

        consume_relation(kRecHadamard);
        consume_relation(kRecMatmul);
        do_rescale_precomputed(std::move(dot_rs));
        consume_relation(kRecAffineEqual);
        consume_relation(kRecHadamard);
        do_rescale_precomputed(std::move(gs_rs));

        for (std::uint32_t t : {prods, diff, raw, dot_raw, dot}) {
            reg_.release_witness(t);
        }
        return gs;
    }

    std::uint32_t do_rms_norm_bwd(std::uint32_t x_tid,
                                  std::uint32_t gamma_tid,
                                  std::uint32_t gy_tid,
                                  std::uint32_t inv_tid) {
        const uint D = kUnitS1HiddenDim;
        const FrTensor& x = reg_.require_witness(x_tid);
        const FrTensor& gy = reg_.require_witness(gy_tid);
        const FrTensor& inv = reg_.require_witness(inv_tid);

        FrTensor gamma_bc(T_ * D);
        materialize_broadcast_kernel<<<drv_grid(T_ * D), 256>>>(
            reg_.require_witness(gamma_tid).gpu_data, gamma_bc.gpu_data, T_, D, T_, D, false);
        std::unique_ptr<FrTensor> gw_raw_t(new FrTensor(T_ * D));
        hadamard_mul_kernel<<<drv_grid(T_ * D), 256>>>(
            gy.gpu_data, gamma_bc.gpu_data, gw_raw_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "rmsb gw_raw launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rmsb gw_raw sync");
        auto gw_rs = compute_rescale_decomp(*gw_raw_t, T_, D, kUnitS1FixedPointQ, true);

        std::unique_ptr<FrTensor> dt_raw_t(new FrTensor(T_ * D));
        hadamard_mul_kernel<<<drv_grid(T_ * D), 256>>>(
            gw_rs.quot->gpu_data, x.gpu_data, dt_raw_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "rmsb dt_raw launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rmsb dt_raw sync");
        auto dt_rs = compute_rescale_decomp(*dt_raw_t, T_, D, kUnitS1FixedPointQ, true);

        std::unique_ptr<FrTensor> dot_t(new FrTensor(T_));
        row_sum_kernel<<<drv_grid(T_), 256>>>(dt_rs.quot->gpu_data, dot_t->gpu_data, T_, D, D);
        check_drv_cuda(cudaGetLastError(), "rmsb dot launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rmsb dot sync");
        auto dm_rs = compute_rescale_decomp(*dot_t, 1U, T_, D, true);

        FrTensor inv_bc(T_ * D);
        materialize_broadcast_kernel<<<drv_grid(T_ * D), 256>>>(
            inv.gpu_data, inv_bc.gpu_data, T_, D, T_, D, true);
        std::unique_ptr<FrTensor> f_raw_t(new FrTensor(T_ * D));
        hadamard_mul_kernel<<<drv_grid(T_ * D), 256>>>(
            inv_bc.gpu_data, gw_rs.quot->gpu_data, f_raw_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "rmsb f_raw launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rmsb f_raw sync");
        auto first_rs = compute_rescale_decomp(*f_raw_t, T_, D, kUnitS1FixedPointQ, true);

        std::unique_ptr<FrTensor> inv2_raw_t(new FrTensor(T_));
        hadamard_mul_kernel<<<drv_grid(T_), 256>>>(
            inv.gpu_data, inv.gpu_data, inv2_raw_t->gpu_data, T_);
        check_drv_cuda(cudaGetLastError(), "rmsb inv2_raw launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rmsb inv2_raw sync");
        auto inv2_rs = compute_rescale_decomp(*inv2_raw_t, 1U, T_, kUnitS1FixedPointQ, true);

        std::unique_ptr<FrTensor> inv3_raw_t(new FrTensor(T_));
        hadamard_mul_kernel<<<drv_grid(T_), 256>>>(
            inv2_rs.quot->gpu_data, inv.gpu_data, inv3_raw_t->gpu_data, T_);
        check_drv_cuda(cudaGetLastError(), "rmsb inv3_raw launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rmsb inv3_raw sync");
        auto inv3_rs = compute_rescale_decomp(*inv3_raw_t, 1U, T_, kUnitS1FixedPointQ, true);

        FrTensor inv3_bc(T_ * D);
        materialize_broadcast_kernel<<<drv_grid(T_ * D), 256>>>(
            inv3_rs.quot->gpu_data, inv3_bc.gpu_data, T_, D, T_, D, true);
        std::unique_ptr<FrTensor> xinv_raw_t(new FrTensor(T_ * D));
        hadamard_mul_kernel<<<drv_grid(T_ * D), 256>>>(
            x.gpu_data, inv3_bc.gpu_data, xinv_raw_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "rmsb xinv_raw launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rmsb xinv_raw sync");
        auto xinv_rs = compute_rescale_decomp(*xinv_raw_t, T_, D, kUnitS1FixedPointQ, true);

        FrTensor dm_bc(T_ * D);
        materialize_broadcast_kernel<<<drv_grid(T_ * D), 256>>>(
            dm_rs.quot->gpu_data, dm_bc.gpu_data, T_, D, T_, D, true);
        std::unique_ptr<FrTensor> s_raw_t(new FrTensor(T_ * D));
        hadamard_mul_kernel<<<drv_grid(T_ * D), 256>>>(
            xinv_rs.quot->gpu_data, dm_bc.gpu_data, s_raw_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "rmsb s_raw launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rmsb s_raw sync");
        auto second_rs = compute_rescale_decomp(*s_raw_t, T_, D, kUnitS1FixedPointQ, true);

        std::unique_ptr<FrTensor> gx_out_t(new FrTensor(T_ * D));
        sub2_kernel<<<drv_grid(T_ * D), 256>>>(
            first_rs.quot->gpu_data, second_rs.quot->gpu_data, gx_out_t->gpu_data, T_ * D);
        check_drv_cuda(cudaGetLastError(), "rmsb gx_out launch");
        check_drv_cuda(cudaDeviceSynchronize(), "rmsb gx_out sync");

        // Commit all 17 RMSNormBwd tensors in exact Section 8.2 order.
        const std::uint32_t gw_raw = commit_next(std::move(gw_raw_t), false);
        const std::uint32_t gw = commit_next(std::move(gw_rs.quot), false);
        const std::uint32_t dt_raw = commit_next(std::move(dt_raw_t), false);
        const std::uint32_t dt = commit_next(std::move(dt_rs.quot), false);
        const std::uint32_t f_raw = commit_next(std::move(f_raw_t), false);
        const std::uint32_t first = commit_next(std::move(first_rs.quot), false);
        const std::uint32_t xinv_raw = commit_next(std::move(xinv_raw_t), false);
        const std::uint32_t xinv = commit_next(std::move(xinv_rs.quot), false);
        const std::uint32_t s_raw = commit_next(std::move(s_raw_t), false);
        const std::uint32_t second = commit_next(std::move(second_rs.quot), false);
        const std::uint32_t gx_out = commit_next(std::move(gx_out_t), false);

        const std::uint32_t dot = commit_next(std::move(dot_t), false);
        const std::uint32_t dot_mean = commit_next(std::move(dm_rs.quot), false);
        const std::uint32_t inv2_raw = commit_next(std::move(inv2_raw_t), false);
        const std::uint32_t inv2 = commit_next(std::move(inv2_rs.quot), false);
        const std::uint32_t inv3_raw = commit_next(std::move(inv3_raw_t), false);
        const std::uint32_t inv3 = commit_next(std::move(inv3_rs.quot), false);

        consume_relation(kRecHadamard);
        do_rescale_precomputed(std::move(gw_rs));
        consume_relation(kRecHadamard);
        do_rescale_precomputed(std::move(dt_rs));
        consume_relation(kRecMatmul);
        do_rescale_precomputed(std::move(dm_rs));
        consume_relation(kRecHadamard);
        do_rescale_precomputed(std::move(first_rs));
        consume_relation(kRecHadamard);
        do_rescale_precomputed(std::move(inv2_rs));
        consume_relation(kRecHadamard);
        do_rescale_precomputed(std::move(inv3_rs));
        consume_relation(kRecHadamard);
        do_rescale_precomputed(std::move(xinv_rs));
        consume_relation(kRecHadamard);
        do_rescale_precomputed(std::move(second_rs));
        consume_relation(kRecAffineEqual);

        for (std::uint32_t t : {gw_raw, gw, dt_raw, dt, f_raw, first, xinv_raw,
                                xinv, s_raw, second, dot, dot_mean, inv2_raw,
                                inv2, inv3_raw, inv3}) {
            reg_.release_witness(t);
        }
        return gx_out;
    }
};

// Pre-compute boundary outputs (Y, DX, LORA_DA, LORA_DB) and the 5 pre-committed
// aggregates (P_ALL, CONTEXT, GV, GQR, GKR) using exact Q16 centered_div semantics.
struct PrecomputedLayerState {
    std::unique_ptr<FrTensor> y;
    std::unique_ptr<FrTensor> dx;
    std::unique_ptr<FrTensor> lora_da;
    std::unique_ptr<FrTensor> lora_db;
    std::unique_ptr<FrTensor> p_all;
    std::unique_ptr<FrTensor> context;
    std::unique_ptr<FrTensor> gv;
    std::unique_ptr<FrTensor> gqr;
    std::unique_ptr<FrTensor> gkr;
};

std::unique_ptr<FrTensor> quick_rescale_quot(const FrTensor& in_phys,
                                             uint M,
                                             uint N,
                                             uint scale_s) {
    return compute_rescale_decomp(in_phys, M, N, scale_s, true).quot;
}

std::unique_ptr<FrTensor> quick_had(const FrTensor& a, const FrTensor& b) {
    std::unique_ptr<FrTensor> out(new FrTensor(a.size));
    hadamard_mul_kernel<<<drv_grid(a.size), 256>>>(a.gpu_data, b.gpu_data, out->gpu_data, a.size);
    check_drv_cuda(cudaGetLastError(), "quick_had launch");
    check_drv_cuda(cudaDeviceSynchronize(), "quick_had sync");
    return out;
}

std::unique_ptr<FrTensor> quick_add(const FrTensor& a, const FrTensor& b) {
    std::unique_ptr<FrTensor> out(new FrTensor(a.size));
    add2_kernel<<<drv_grid(a.size), 256>>>(a.gpu_data, b.gpu_data, out->gpu_data, a.size);
    check_drv_cuda(cudaGetLastError(), "quick_add launch");
    check_drv_cuda(cudaDeviceSynchronize(), "quick_add sync");
    return out;
}

std::unique_ptr<FrTensor> quick_sub(const FrTensor& a, const FrTensor& b) {
    std::unique_ptr<FrTensor> out(new FrTensor(a.size));
    sub2_kernel<<<drv_grid(a.size), 256>>>(a.gpu_data, b.gpu_data, out->gpu_data, a.size);
    check_drv_cuda(cudaGetLastError(), "quick_sub launch");
    check_drv_cuda(cudaDeviceSynchronize(), "quick_sub sync");
    return out;
}

std::unique_ptr<FrTensor> quick_transpose_padded(const FrTensor& src,
                                                 uint src_M,
                                                 uint src_N,
                                                 uint src_stride) {
    const uint dst_M = src_N;
    const uint dst_N = src_M;
    const uint dst_Mp = (dst_M == 1U) ? 1U : unit_next_pow2_u32(dst_M);
    const uint dst_Np = std::max<uint>(2U, unit_next_pow2_u32(dst_N));
    std::unique_ptr<FrTensor> out(new FrTensor(dst_Mp * dst_Np));
    materialize_direct_transpose_kernel<<<drv_grid(static_cast<std::uint64_t>(dst_Mp) * dst_Np), 256>>>(
        src.gpu_data, out->gpu_data, src_M, src_N, src_stride,
        dst_M, dst_N, dst_Mp, dst_Np, true);
    check_drv_cuda(cudaGetLastError(), "quick_transpose launch");
    check_drv_cuda(cudaDeviceSynchronize(), "quick_transpose sync");
    return out;
}

std::unique_ptr<FrTensor> quick_rms_fwd(const FrTensor& x,
                                        const FrTensor& gamma,
                                        uint T,
                                        std::unique_ptr<FrTensor>& inv_out) {
    const uint D = kUnitS1HiddenDim;
    auto sq = quick_had(x, x);
    FrTensor sums(T);
    row_sum_kernel<<<drv_grid(T), 256>>>(sq->gpu_data, sums.gpu_data, T, D, D);
    check_drv_cuda(cudaGetLastError(), "qrms sums launch");
    check_drv_cuda(cudaDeviceSynchronize(), "qrms sums sync");
    RmsFwdAux1D aux = compute_rms_aux_1d(sums, T);
    inv_out = std::move(aux.inv);
    FrTensor inv_bc(T * D), gam_bc(T * D);
    materialize_broadcast_kernel<<<drv_grid(T * D), 256>>>(
        inv_out->gpu_data, inv_bc.gpu_data, T, D, T, D, true);
    materialize_broadcast_kernel<<<drv_grid(T * D), 256>>>(
        gamma.gpu_data, gam_bc.gpu_data, T, D, T, D, false);
    check_drv_cuda(cudaGetLastError(), "qrms bc launch");
    check_drv_cuda(cudaDeviceSynchronize(), "qrms bc sync");
    auto norm = quick_rescale_quot(*quick_had(x, inv_bc), T, D, kUnitS1FixedPointQ);
    return quick_rescale_quot(*quick_had(*norm, gam_bc), T, D, kUnitS1FixedPointQ);
}

std::unique_ptr<FrTensor> quick_rms_bwd(const FrTensor& x,
                                        const FrTensor& gamma,
                                        const FrTensor& gy,
                                        const FrTensor& inv,
                                        uint T) {
    const uint D = kUnitS1HiddenDim;
    FrTensor gam_bc(T * D), inv_bc(T * D);
    materialize_broadcast_kernel<<<drv_grid(T * D), 256>>>(
        gamma.gpu_data, gam_bc.gpu_data, T, D, T, D, false);
    materialize_broadcast_kernel<<<drv_grid(T * D), 256>>>(
        inv.gpu_data, inv_bc.gpu_data, T, D, T, D, true);
    check_drv_cuda(cudaGetLastError(), "qrmsb bc launch");
    check_drv_cuda(cudaDeviceSynchronize(), "qrmsb bc sync");
    auto gw = quick_rescale_quot(*quick_had(gy, gam_bc), T, D, kUnitS1FixedPointQ);
    auto dt = quick_rescale_quot(*quick_had(*gw, x), T, D, kUnitS1FixedPointQ);
    FrTensor dot(T);
    row_sum_kernel<<<drv_grid(T), 256>>>(dt->gpu_data, dot.gpu_data, T, D, D);
    check_drv_cuda(cudaGetLastError(), "qrmsb dot launch");
    check_drv_cuda(cudaDeviceSynchronize(), "qrmsb dot sync");
    auto dm = quick_rescale_quot(dot, 1U, T, D);
    auto first = quick_rescale_quot(*quick_had(inv_bc, *gw), T, D, kUnitS1FixedPointQ);
    auto inv2 = quick_rescale_quot(*quick_had(inv, inv), 1U, T, kUnitS1FixedPointQ);
    auto inv3 = quick_rescale_quot(*quick_had(*inv2, inv), 1U, T, kUnitS1FixedPointQ);
    FrTensor inv3_bc(T * D), dm_bc(T * D);
    materialize_broadcast_kernel<<<drv_grid(T * D), 256>>>(
        inv3->gpu_data, inv3_bc.gpu_data, T, D, T, D, true);
    materialize_broadcast_kernel<<<drv_grid(T * D), 256>>>(
        dm->gpu_data, dm_bc.gpu_data, T, D, T, D, true);
    check_drv_cuda(cudaGetLastError(), "qrmsb bc2 launch");
    check_drv_cuda(cudaDeviceSynchronize(), "qrmsb bc2 sync");
    auto xinv = quick_rescale_quot(*quick_had(x, inv3_bc), T, D, kUnitS1FixedPointQ);
    auto second = quick_rescale_quot(*quick_had(*xinv, dm_bc), T, D, kUnitS1FixedPointQ);
    return quick_sub(*first, *second);
}

std::unique_ptr<FrTensor> quick_rope(const FrTensor& in_t,
                                     const UnitProverContext& ctx,
                                     uint T,
                                     bool forward) {
    const uint D = kUnitS1HiddenDim;
    FrTensor paired(T * D), cos_m(T * D), sin_m(T * D);
    rope_pair_perm_kernel<<<drv_grid(T * D), 256>>>(in_t.gpu_data, paired.gpu_data, T * D);
    materialize_public_sentinel_kernel<<<drv_grid(T * D), 256>>>(
        cos_m.gpu_data, kPubRopeCos, T, D, T, D,
        ctx.pub_rope_cos.gpu_data, ctx.pub_rope_sin.gpu_data);
    materialize_public_sentinel_kernel<<<drv_grid(T * D), 256>>>(
        sin_m.gpu_data, forward ? kPubRopeSinFwd : kPubRopeSinInv, T, D, T, D,
        ctx.pub_rope_cos.gpu_data, ctx.pub_rope_sin.gpu_data);
    check_drv_cuda(cudaGetLastError(), "qrope launch");
    check_drv_cuda(cudaDeviceSynchronize(), "qrope sync");
    auto raw = quick_add(*quick_had(in_t, cos_m), *quick_had(paired, sin_m));
    return quick_rescale_quot(*raw, T, D, kUnitS1FixedPointQ);
}

PrecomputedLayerState precompute_single_layer(
    uint B,
    const UnitProverContext& ctx,
    const FrTensor& gamma1,
    const FrTensor& gamma2,
    const FrTensor& wq,
    const FrTensor& wk,
    const FrTensor& wv,
    const FrTensor& wo,
    const FrTensor& wup_phys,
    const FrTensor& wgate_phys,
    const FrTensor& wdown_phys,
    const FrTensor& lora_a,
    const FrTensor& lora_b,
    const FrTensor& x,
    const FrTensor& dy) {
    const uint T = B * kUnitS1SeqLen;
    const uint D = kUnitS1HiddenDim;
    const uint FF = kUnitS1FfnDim;
    const uint S = kUnitS1SeqLen;
    const uint R = kUnitS1LoraRank;
    const Fr_t attn_scale_fr{kUnitS1AttnScale, 0, 0, 0, 0, 0, 0, 0};

    PrecomputedLayerState st;
    std::unique_ptr<FrTensor> inv1, inv2;
    auto n1 = quick_rms_fwd(x, gamma1, T, inv1);
    auto q = quick_rescale_quot(*compute_matmul_phys(*n1, wq, T, D, D), T, D, kUnitS1FixedPointQ);
    auto k = quick_rescale_quot(*compute_matmul_phys(*n1, wk, T, D, D), T, D, kUnitS1FixedPointQ);
    auto vbase = quick_rescale_quot(*compute_matmul_phys(*n1, wv, T, D, D), T, D, kUnitS1FixedPointQ);
    auto lora_a_tr = quick_transpose_padded(lora_a, R, D, D);
    auto lora_b_tr = quick_transpose_padded(lora_b, D, R, R);
    auto l = quick_rescale_quot(*compute_matmul_phys(*n1, *lora_a_tr, T, D, R), T, R, kUnitS1FixedPointQ);
    auto delta = quick_rescale_quot(*compute_matmul_phys(*l, *lora_b_tr, T, R, D), T, D, kUnitS1FixedPointQ);
    auto v = quick_add(*vbase, *delta);
    auto qr = quick_rope(*q, ctx, T, true);
    auto kr = quick_rope(*k, ctx, T, true);

    st.p_all.reset(new FrTensor(B * kUnitS1NumHeads * S * S));
    st.context.reset(new FrTensor(T * D));
    for (uint b = 0; b < B; ++b) {
        for (uint h = 0; h < kUnitS1NumHeads; ++h) {
            FrTensor qr_h(S * kUnitS1HeadDim), kr_ht(kUnitS1HeadDim * S), v_h(S * kUnitS1HeadDim);
            materialize_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                qr->gpu_data, qr_h.gpu_data, b, h, false);
            materialize_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                kr->gpu_data, kr_ht.gpu_data, b, h, true);
            materialize_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                v->gpu_data, v_h.gpu_data, b, h, false);
            check_drv_cuda(cudaGetLastError(), "pre head slice launch");
            check_drv_cuda(cudaDeviceSynchronize(), "pre head slice sync");

            auto score = quick_rescale_quot(
                *compute_matmul_phys(qr_h, kr_ht, S, kUnitS1HeadDim, S), S, S, kUnitS1FixedPointQ);
            FrTensor s_sraw(S * S);
            scale_scalar_kernel<<<drv_grid(S * S), 256>>>(
                score->gpu_data, s_sraw.gpu_data, attn_scale_fr, S * S);
            check_drv_cuda(cudaGetLastError(), "pre s_sraw launch");
            check_drv_cuda(cudaDeviceSynchronize(), "pre s_sraw sync");
            auto score_s = quick_rescale_quot(s_sraw, S, S, kUnitS1FixedPointQ);
            CausalSoftmaxAux sm = compute_causal_softmax_aux(*score_s);
            write_bhs_slice_kernel<<<drv_grid(S * S), 256>>>(
                sm.p->gpu_data, st.p_all->gpu_data, b, h);
            auto ctx_h = quick_rescale_quot(
                *compute_matmul_phys(*sm.p, v_h, S, S, kUnitS1HeadDim),
                S, kUnitS1HeadDim, kUnitS1FixedPointQ);
            write_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                ctx_h->gpu_data, st.context->gpu_data, b, h);
            check_drv_cuda(cudaGetLastError(), "pre write ctx launch");
            check_drv_cuda(cudaDeviceSynchronize(), "pre write ctx sync");
        }
    }

    auto attn_out = quick_rescale_quot(*compute_matmul_phys(*st.context, wo, T, D, D), T, D, kUnitS1FixedPointQ);
    auto r1 = quick_add(x, *attn_out);
    auto n2 = quick_rms_fwd(*r1, gamma2, T, inv2);
    auto up = quick_rescale_quot(*compute_matmul_phys(*n2, wup_phys, T, D, FF), T, FF, kUnitS1FixedPointQ);
    auto gate = quick_rescale_quot(*compute_matmul_phys(*n2, wgate_phys, T, D, FF), T, FF, kUnitS1FixedPointQ);
    auto act = compute_lookup_mapping(*gate, ctx, T, FF, kTableSilu).first;
    auto hidden = quick_rescale_quot(*quick_had(*act, *up), T, FF, kUnitS1FixedPointQ);
    auto mlp = quick_rescale_quot(*compute_matmul_phys(*hidden, wdown_phys, T, FF, D), T, D, kUnitS1FixedPointQ);
    st.y = quick_add(*r1, *mlp);

    // Backward
    auto wdown_tr = quick_transpose_padded(wdown_phys, FF, D, D);
    auto ghidden = quick_rescale_quot(*compute_matmul_phys(dy, *wdown_tr, T, D, FF), T, FF, kUnitS1FixedPointQ);
    wdown_tr.reset();
    auto gact = quick_rescale_quot(*quick_had(*ghidden, *up), T, FF, kUnitS1FixedPointQ);
    auto gup = quick_rescale_quot(*quick_had(*ghidden, *act), T, FF, kUnitS1FixedPointQ);
    auto silu_deriv = compute_lookup_mapping(*gate, ctx, T, FF, kTableSiluGrad).first;
    auto ggate = quick_rescale_quot(*quick_had(*gact, *silu_deriv), T, FF, kUnitS1FixedPointQ);
    auto wup_tr = quick_transpose_padded(wup_phys, D, FF, 16384U);
    auto gn2_up = quick_rescale_quot(*compute_matmul_phys(*gup, *wup_tr, T, FF, D), T, D, kUnitS1FixedPointQ);
    wup_tr.reset();
    auto wgate_tr = quick_transpose_padded(wgate_phys, D, FF, 16384U);
    auto gn2_gate = quick_rescale_quot(*compute_matmul_phys(*ggate, *wgate_tr, T, FF, D), T, D, kUnitS1FixedPointQ);
    wgate_tr.reset();
    auto gn2 = quick_add(*gn2_up, *gn2_gate);
    auto gr1_norm = quick_rms_bwd(*r1, gamma2, *gn2, *inv2, T);
    auto gr1 = quick_add(dy, *gr1_norm);
    auto wo_tr = quick_transpose_padded(wo, D, D, D);
    auto gcontext = quick_rescale_quot(*compute_matmul_phys(*gr1, *wo_tr, T, D, D), T, D, kUnitS1FixedPointQ);
    wo_tr.reset();

    st.gv.reset(new FrTensor(T * D));
    st.gqr.reset(new FrTensor(T * D));
    st.gkr.reset(new FrTensor(T * D));
    for (uint b = 0; b < B; ++b) {
        for (uint h = 0; h < kUnitS1NumHeads; ++h) {
            FrTensor p_h(S * S), p_ht(S * S), gctx_h(S * kUnitS1HeadDim),
                v_ht(kUnitS1HeadDim * S), kr_h(S * kUnitS1HeadDim), qr_h(S * kUnitS1HeadDim);
            materialize_bhs_slice_kernel<<<drv_grid(S * S), 256>>>(
                st.p_all->gpu_data, p_h.gpu_data, b, h, false);
            materialize_bhs_slice_kernel<<<drv_grid(S * S), 256>>>(
                st.p_all->gpu_data, p_ht.gpu_data, b, h, true);
            materialize_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                gcontext->gpu_data, gctx_h.gpu_data, b, h, false);
            materialize_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                v->gpu_data, v_ht.gpu_data, b, h, true);
            materialize_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                kr->gpu_data, kr_h.gpu_data, b, h, false);
            materialize_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                qr->gpu_data, qr_h.gpu_data, b, h, false);
            check_drv_cuda(cudaGetLastError(), "pre bwd slice launch");
            check_drv_cuda(cudaDeviceSynchronize(), "pre bwd slice sync");

            auto gv_h = quick_rescale_quot(
                *compute_matmul_phys(p_ht, gctx_h, S, S, kUnitS1HeadDim),
                S, kUnitS1HeadDim, kUnitS1FixedPointQ);
            write_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                gv_h->gpu_data, st.gv->gpu_data, b, h);

            auto gp = quick_rescale_quot(
                *compute_matmul_phys(gctx_h, v_ht, S, kUnitS1HeadDim, S),
                S, S, kUnitS1FixedPointQ);
            auto prods = quick_had(p_h, *gp);
            FrTensor dot_raw(S);
            row_sum_kernel<<<drv_grid(S), 256>>>(prods->gpu_data, dot_raw.gpu_data, S, S, S);
            check_drv_cuda(cudaGetLastError(), "pre sm_bwd dot launch");
            check_drv_cuda(cudaDeviceSynchronize(), "pre sm_bwd dot sync");
            auto dot = quick_rescale_quot(dot_raw, 1U, S, kUnitS1FixedPointQ);
            FrTensor dot_bc(S * S);
            materialize_broadcast_kernel<<<drv_grid(S * S), 256>>>(
                dot->gpu_data, dot_bc.gpu_data, S, S, S, S, true);
            check_drv_cuda(cudaGetLastError(), "pre sm_bwd bc launch");
            check_drv_cuda(cudaDeviceSynchronize(), "pre sm_bwd bc sync");
            auto diff = quick_sub(*gp, dot_bc);
            auto gs = quick_rescale_quot(*quick_had(p_h, *diff), S, S, kUnitS1FixedPointQ);

            FrTensor gs_sraw(S * S);
            scale_scalar_kernel<<<drv_grid(S * S), 256>>>(
                gs->gpu_data, gs_sraw.gpu_data, attn_scale_fr, S * S);
            check_drv_cuda(cudaGetLastError(), "pre gs_sraw launch");
            check_drv_cuda(cudaDeviceSynchronize(), "pre gs_sraw sync");
            auto gs_pre = quick_rescale_quot(gs_sraw, S, S, kUnitS1FixedPointQ);
            auto gs_pre_t = quick_transpose_padded(*gs_pre, S, S, S);

            auto gqr_h = quick_rescale_quot(
                *compute_matmul_phys(*gs_pre, kr_h, S, S, kUnitS1HeadDim),
                S, kUnitS1HeadDim, kUnitS1FixedPointQ);
            auto gkr_h = quick_rescale_quot(
                *compute_matmul_phys(*gs_pre_t, qr_h, S, S, kUnitS1HeadDim),
                S, kUnitS1HeadDim, kUnitS1FixedPointQ);
            write_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                gqr_h->gpu_data, st.gqr->gpu_data, b, h);
            write_head_slice_kernel<<<drv_grid(S * kUnitS1HeadDim), 256>>>(
                gkr_h->gpu_data, st.gkr->gpu_data, b, h);
            check_drv_cuda(cudaGetLastError(), "pre write gqr/gkr launch");
            check_drv_cuda(cudaDeviceSynchronize(), "pre write gqr/gkr sync");
        }
    }

    auto gq = quick_rope(*st.gqr, ctx, T, false);
    auto gk = quick_rope(*st.gkr, ctx, T, false);
    auto gv_tr = quick_transpose_padded(*st.gv, T, D, D);
    st.lora_db = quick_rescale_quot(*compute_matmul_phys(*gv_tr, *l, D, T, R), D, R, kUnitS1FixedPointQ);
    auto dl = quick_rescale_quot(*compute_matmul_phys(*st.gv, lora_b, T, D, R), T, R, kUnitS1FixedPointQ);
    auto dl_tr = quick_transpose_padded(*dl, T, R, R);
    st.lora_da = quick_rescale_quot(*compute_matmul_phys(*dl_tr, *n1, R, T, D), R, D, kUnitS1FixedPointQ);

    auto wq_tr = quick_transpose_padded(wq, D, D, D);
    auto gn1_q = quick_rescale_quot(*compute_matmul_phys(*gq, *wq_tr, T, D, D), T, D, kUnitS1FixedPointQ);
    wq_tr.reset();
    auto wk_tr = quick_transpose_padded(wk, D, D, D);
    auto gn1_k = quick_rescale_quot(*compute_matmul_phys(*gk, *wk_tr, T, D, D), T, D, kUnitS1FixedPointQ);
    wk_tr.reset();
    auto wv_tr = quick_transpose_padded(wv, D, D, D);
    auto gn1_v = quick_rescale_quot(*compute_matmul_phys(*st.gv, *wv_tr, T, D, D), T, D, kUnitS1FixedPointQ);
    wv_tr.reset();
    auto gn1_lora = quick_rescale_quot(*compute_matmul_phys(*dl, lora_a, T, R, D), T, D, kUnitS1FixedPointQ);
    auto gn1 = quick_add(*quick_add(*gn1_q, *gn1_k), *quick_add(*gn1_v, *gn1_lora));
    auto gx_norm = quick_rms_bwd(x, gamma1, *gn1, *inv1, T);
    st.dx = quick_add(*gr1, *gx_norm);
    return st;
}

}  // namespace

// ---- T1.3 Witness Verification Sink ----

void UnitWitnessVerifySink::on_relation(
    UnitTensorRegistry& reg,
    const UnitScheduledRecord& srec,
    std::vector<std::uint8_t>& /*record_stream*/) {
    const std::string tag = "seq=" + std::to_string(srec.seq_idx);

    switch (srec.record_type) {
        case kRecMaskZero: {
            const UnitCommittedTensor& t = reg.require_committed(srec.had_out.tensor_id);
            const FrTensor& w = reg.require_witness(srec.had_out.tensor_id);
            if (!unit_check_2d_zero_padded_gpu(
                    w, t.decl.meta.logical_rows, t.decl.meta.logical_cols,
                    t.decl.meta.phys_rows, t.decl.meta.phys_cols)) {
                throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                                     "REC_MASK_ZERO witness check failed at " + tag);
            }
            break;
        }
        case kRecAffineEqual: {
            const uint Mp = (srec.rows == 1U) ? 1U : unit_next_pow2_u32(srec.rows);
            const uint Np = std::max<uint>(2U, unit_next_pow2_u32(srec.cols));
            const uint total = Mp * Np;
            FrTensor acc(total);
            check_drv_cuda(cudaMemset(acc.gpu_data, 0, sizeof(Fr_t) * total), "aff acc zero");
            for (const auto& term : srec.affine_terms) {
                auto m = materialize_view_phys(
                    reg, term.view, srec.rows, srec.cols);
                affine_accum_kernel<<<drv_grid(total), 256>>>(
                    acc.gpu_data, m->gpu_data, unit_fr_to_fr(term.coeff), total);
            }
            if (!fr_is_zero(srec.const_term)) {
                affine_add_const_live_kernel<<<drv_grid(total), 256>>>(
                    acc.gpu_data, unit_fr_to_fr(srec.const_term),
                    srec.rows, srec.cols, Mp, Np);
            }
            check_drv_cuda(cudaGetLastError(), "aff verify launch");
            check_drv_cuda(cudaDeviceSynchronize(), "aff verify sync");
            require_gpu_all_zero(acc, "REC_AFFINE_EQUAL " + tag);
            break;
        }
        case kRecRopePairPerm: {
            const FrTensor& in_w = reg.require_witness(srec.perm_in.tensor_id);
            const FrTensor& pr_w = reg.require_witness(srec.perm_paired.tensor_id);
            DevMemGuard g;
            check_drv_cuda(cudaMalloc(&g.ptr, sizeof(int)), "rope check malloc");
            int* d_bad = static_cast<int*>(g.ptr);
            check_drv_cuda(cudaMemset(d_bad, 0, sizeof(int)), "rope check memset");
            check_rope_pair_kernel<<<drv_grid(in_w.size), 256>>>(
                in_w.gpu_data, pr_w.gpu_data, in_w.size, d_bad);
            check_drv_cuda(cudaGetLastError(), "rope check launch");
            check_drv_cuda(cudaDeviceSynchronize(), "rope check sync");
            int bad = 0;
            check_drv_cuda(cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost),
                           "rope check copy");
            if (bad != 0) {
                throw UnitProofError("ERR_PERM_MISMATCH",
                                     "REC_ROPE_PAIR_PERM failed at " + tag);
            }
            break;
        }
        case kRecHadamard: {
            auto out_m = materialize_view_phys(
                reg, srec.had_out, srec.rows, srec.cols);
            auto l_m = materialize_view_phys(
                reg, srec.had_left, srec.rows, srec.cols);
            auto r_m = materialize_view_phys(
                reg, srec.had_right, srec.rows, srec.cols);
            auto prod = quick_had(*l_m, *r_m);
            require_gpu_equal(*out_m, *prod, "REC_HADAMARD " + tag);
            break;
        }
        case kRecMatmul: {
            if (srec.mm_n == 1U &&
                srec.mm_b.tensor_id != kPubOnes &&
                srec.mm_b.tensor_id != kPubOnesS) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "unexpected n==1 matmul right-hand operand at " + tag);
            }
            auto a_m = materialize_view_phys(
                reg, srec.mm_a, srec.mm_m, srec.mm_k);
            auto b_m = materialize_view_phys(
                reg, srec.mm_b, srec.mm_k, srec.mm_n);
            auto c_m = (srec.mm_n == 1U)
                           ? materialize_view_phys(reg, srec.mm_c, 1U, srec.mm_m)
                           : materialize_view_phys(reg, srec.mm_c, srec.mm_m, srec.mm_n);
            auto prod = compute_matmul_phys(*a_m, *b_m, srec.mm_m, srec.mm_k, srec.mm_n);
            require_gpu_equal(*c_m, *prod, "REC_MATMUL " + tag);
            break;
        }
        case kRecLookupRange: {
            const UnitTensorMeta& qm =
                reg.require_committed(srec.lu_query_in.tensor_id).decl.meta;
            auto exp_mult = compute_lookup_range_mult(
                reg.require_witness(srec.lu_query_in.tensor_id),
                qm.logical_rows, qm.logical_cols, srec.lu_table_low, srec.lu_table_N);
            require_gpu_equal(reg.require_witness(srec.lu_mult.tensor_id), *exp_mult,
                              "REC_LOOKUP_RANGE mult " + tag);
            break;
        }
        case kRecLookupMapping: {
            const UnitTensorMeta& im =
                reg.require_committed(srec.lu_query_in.tensor_id).decl.meta;
            auto exp = compute_lookup_mapping(
                reg.require_witness(srec.lu_query_in.tensor_id), reg.ctx(),
                im.logical_rows, im.logical_cols, srec.lu_table_id);
            require_gpu_equal(reg.require_witness(srec.lu_query_out.tensor_id), *exp.first,
                              "REC_LOOKUP_MAPPING out " + tag);
            require_gpu_equal(reg.require_witness(srec.lu_mult.tensor_id), *exp.second,
                              "REC_LOOKUP_MAPPING mult " + tag);
            break;
        }
        case kRecRescale: {
            // Independently verify all 4 frozen VLUNIT v1.0 Section 6.3 0x0A
            // defining sub-relations in Fr (without invoking compute_rescale_decomp).
            const uint Mp = (srec.rows == 1U) ? 1U : unit_next_pow2_u32(srec.rows);
            const uint Np = std::max<uint>(2U, unit_next_pow2_u32(srec.cols));
            const uint plane = Mp * Np;
            auto in_m = materialize_view_phys(
                reg, srec.rs_input, srec.rows, srec.cols);
            auto q_m = materialize_view_phys(
                reg, srec.rs_quotient, srec.rows, srec.cols);
            const FrTensor& rem_w = reg.require_witness(srec.rs_remainder.tensor_id);
            const FrTensor& ql_w = reg.require_witness(srec.rs_q_limbs.tensor_id);

            // Sub-relation 1: eq: input - scale_s * quotient - remainder == 0
            {
                FrTensor acc(plane);
                check_drv_cuda(cudaMemset(acc.gpu_data, 0, sizeof(Fr_t) * plane),
                               "rs_eq zero");
                affine_accum_kernel<<<drv_grid(plane), 256>>>(
                    acc.gpu_data, in_m->gpu_data, unit_fr_to_fr(fr_one()), plane);
                affine_accum_kernel<<<drv_grid(plane), 256>>>(
                    acc.gpu_data, q_m->gpu_data,
                    unit_fr_to_fr(fr_neg(fr_from_u64(srec.rs_scale_s))), plane);
                affine_accum_kernel<<<drv_grid(plane), 256>>>(
                    acc.gpu_data, rem_w.gpu_data, unit_fr_to_fr(fr_neg(fr_one())), plane);
                check_drv_cuda(cudaGetLastError(), "rs_eq launch");
                check_drv_cuda(cudaDeviceSynchronize(), "rs_eq sync");
                require_gpu_all_zero(acc, "REC_RESCALE eq " + tag);
            }

            // Sub-relation 2: rem in [-s/2, s/2 - 1] (zero in padding) and histogram == rem_mult
            {
                if (!unit_check_2d_zero_padded_gpu(rem_w, srec.rows, srec.cols, Mp, Np)) {
                    throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                                         "REC_RESCALE rem non-zero padding " + tag);
                }
                const std::int32_t rem_low = -static_cast<std::int32_t>(srec.rs_scale_s >> 1);
                auto exp_rem_mult = compute_lookup_range_mult(
                    rem_w, srec.rows, srec.cols, rem_low, srec.rs_scale_s);
                require_gpu_equal(reg.require_witness(srec.rs_rem_mult_tid),
                                  *exp_rem_mult, "REC_RESCALE rem_mult " + tag);
            }

            // Sub-relation 3: q_recomp: quotient + 2^63 * chi_D - sum_{l=0}^3 2^{16l} q_limbs[l] == 0
            {
                FrTensor acc(plane);
                check_drv_cuda(cudaMemset(acc.gpu_data, 0, sizeof(Fr_t) * plane),
                               "rs_qrec zero");
                affine_accum_kernel<<<drv_grid(plane), 256>>>(
                    acc.gpu_data, q_m->gpu_data, unit_fr_to_fr(fr_one()), plane);
                affine_add_const_live_kernel<<<drv_grid(plane), 256>>>(
                    acc.gpu_data, unit_fr_to_fr(fr_from_u64(1ULL << 63)),
                    srec.rows, srec.cols, Mp, Np);
                const UnitFr base = fr_from_u64(65536ULL);
                UnitFr pow_val = fr_one();
                for (std::uint16_t l = 0; l < srec.rs_quotient_limbs; ++l) {
                    auto slice = materialize_view_phys(
                        reg, view_row_select(srec.rs_q_limbs.tensor_id, l, Mp),
                        srec.rows, srec.cols);
                    affine_accum_kernel<<<drv_grid(plane), 256>>>(
                        acc.gpu_data, slice->gpu_data,
                        unit_fr_to_fr(fr_neg(pow_val)), plane);
                    pow_val = fr_mul(pow_val, base);
                }
                check_drv_cuda(cudaGetLastError(), "rs_qrec launch");
                check_drv_cuda(cudaDeviceSynchronize(), "rs_qrec sync");
                require_gpu_all_zero(acc, "REC_RESCALE q_recomp " + tag);
            }

            // Sub-relation 4: q_limbs in [0, 65536) and histogram == ql_mult
            {
                const UnitTensorMeta& qlm =
                    reg.require_committed(srec.rs_q_limbs.tensor_id).decl.meta;
                auto exp_ql_mult = compute_lookup_range_mult(
                    ql_w, qlm.logical_rows, qlm.logical_cols, 0, 65536U);
                require_gpu_equal(reg.require_witness(srec.rs_ql_mult_tid),
                                  *exp_ql_mult, "REC_RESCALE ql_mult " + tag);
            }
            break;
        }
        default:
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "unsupported record_type in UnitWitnessVerifySink");
    }
    ++verified_relations;
}

// ---- Top-Level Driver ----

UnitLayerRunResult unit_run_single_layer_schedule(
    const UnitProverContext& ctx,
    const UnitLayerRunConfig& cfg,
    UnitRelationSink& sink) {
    if (cfg.batch_size != 1U && cfg.batch_size != 2U) {
        throw UnitProofError("ERR_UNSUPPORTED_SCOPE",
                             "unit_run_single_layer_schedule supports B in {1, 2}");
    }
    if (cfg.layer_start > 0xFFFFU) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "layer_start exceeds uint16 range");
    }
    const uint B = cfg.batch_size;
    const uint T = B * kUnitS1SeqLen;
    const uint D = kUnitS1HiddenDim;
    const uint FF = kUnitS1FfnDim;
    const uint R = kUnitS1LoraRank;
    const bool real_weights = !cfg.weight_dir.empty();
    const std::string layer_prefix =
        "layer-" + std::to_string(cfg.layer_start) + "-";

    const auto t_wit0 = Clock::now();
    std::unique_ptr<FrTensor> gamma1 = real_weights
        ? load_q16_weight(cfg.weight_dir, layer_prefix + "input_layernorm.weight-int.bin", 1U, D, false)
        : make_const_tensor(D, static_cast<int>(kUnitS1FixedPointQ));
    std::unique_ptr<FrTensor> gamma2 = real_weights
        ? load_q16_weight(cfg.weight_dir, layer_prefix + "post_attention_layernorm.weight-int.bin", 1U, D, false)
        : make_const_tensor(D, static_cast<int>(kUnitS1FixedPointQ));
    std::unique_ptr<FrTensor> wq = real_weights
        ? load_q16_weight(cfg.weight_dir, layer_prefix + "self_attn.q_proj.weight-int.bin", D, D, true)
        : make_const_tensor(D * D, 1);
    std::unique_ptr<FrTensor> wk = real_weights
        ? load_q16_weight(cfg.weight_dir, layer_prefix + "self_attn.k_proj.weight-int.bin", D, D, true)
        : make_const_tensor(D * D, 1);
    std::unique_ptr<FrTensor> wv = real_weights
        ? load_q16_weight(cfg.weight_dir, layer_prefix + "self_attn.v_proj.weight-int.bin", D, D, true)
        : make_const_tensor(D * D, 1);
    std::unique_ptr<FrTensor> wo = real_weights
        ? load_q16_weight(cfg.weight_dir, layer_prefix + "self_attn.o_proj.weight-int.bin", D, D, true)
        : make_const_tensor(D * D, 1);
    // Zero-pad W_UP/W_GATE/W_DOWN once (Premise P1), releasing each unpadded
    // source immediately to minimize peak GPU VRAM during setup.
    std::unique_ptr<FrTensor> wup_phys;
    {
        std::unique_ptr<FrTensor> wup_log = real_weights
            ? load_q16_weight(cfg.weight_dir, layer_prefix + "mlp.up_proj.weight-int.bin", FF, D, true)
            : make_const_tensor(D * FF, 1);
        wup_phys.reset(new FrTensor(unit_pad_2d_zero_gpu(*wup_log, D, FF, D, 16384U)));
    }
    std::unique_ptr<FrTensor> wgate_phys;
    {
        std::unique_ptr<FrTensor> wgate_log = real_weights
            ? load_q16_weight(cfg.weight_dir, layer_prefix + "mlp.gate_proj.weight-int.bin", FF, D, true)
            : make_const_tensor(D * FF, 1);
        wgate_phys.reset(new FrTensor(unit_pad_2d_zero_gpu(*wgate_log, D, FF, D, 16384U)));
    }
    std::unique_ptr<FrTensor> wdown_phys;
    {
        std::unique_ptr<FrTensor> wdown_log = real_weights
            ? load_q16_weight(cfg.weight_dir, layer_prefix + "mlp.down_proj.weight-int.bin", D, FF, true)
            : make_const_tensor(FF * D, 1);
        wdown_phys.reset(new FrTensor(unit_pad_2d_zero_gpu(*wdown_log, FF, D, 16384U, D)));
    }
    std::unique_ptr<FrTensor> lora_a = make_const_tensor(R * D, 1);
    std::unique_ptr<FrTensor> lora_b = make_const_tensor(D * R, 1);
    std::unique_ptr<FrTensor> x = make_const_tensor(T * D, static_cast<int>(kUnitS1FixedPointQ));
    std::unique_ptr<FrTensor> dy = make_const_tensor(T * D, static_cast<int>(kUnitS1FixedPointQ));

    PrecomputedLayerState pre = precompute_single_layer(
        B, ctx, *gamma1, *gamma2, *wq, *wk, *wv, *wo,
        *wup_phys, *wgate_phys, *wdown_phys, *lora_a, *lora_b, *x, *dy);
    const double witness_s =
        std::chrono::duration<double>(Clock::now() - t_wit0).count();

    // Commit all 17 boundaries into VLUSTM\x01\x00.
    const auto t_bc0 = Clock::now();
    UnitTensorRegistry reg(ctx, B, cfg.layer_start);
    reg.register_boundary_phys(kTidWGamma1, std::move(gamma1));
    reg.register_boundary_phys(kTidWGamma2, std::move(gamma2));
    reg.register_boundary_phys(kTidWQ, std::move(wq));
    reg.register_boundary_phys(kTidWK, std::move(wk));
    reg.register_boundary_phys(kTidWV, std::move(wv));
    reg.register_boundary_phys(kTidWO, std::move(wo));
    reg.register_boundary_phys(kTidWUp, std::move(wup_phys));
    reg.register_boundary_phys(kTidWGate, std::move(wgate_phys));
    reg.register_boundary_phys(kTidWDown, std::move(wdown_phys));
    reg.register_boundary_phys(kTidLoraA, std::move(lora_a));
    reg.register_boundary_phys(kTidLoraB, std::move(lora_b));
    reg.register_boundary_phys(kTidLayerInputX, std::move(x));
    reg.register_boundary_phys(kTidLayerOutputY, std::move(pre.y));
    reg.register_boundary_phys(kTidUpstreamGradDY, std::move(dy));
    reg.register_boundary_phys(kTidDownstreamGradDX, std::move(pre.dx));
    reg.register_boundary_phys(kTidLoraDA, std::move(pre.lora_da));
    reg.register_boundary_phys(kTidLoraDB, std::move(pre.lora_db));

    std::array<std::uint8_t, 32> stmt_hash{};
    const std::uint32_t scope_flags =
        real_weights ? 0U : kUnitScopeFlagSynthWeights;
    const std::vector<std::uint8_t> stmt_bytes = reg.finalize_statement(
        scope_flags, cfg.model_digest, cfg.model_revision, stmt_hash);
    const double boundary_commit_s =
        std::chrono::duration<double>(Clock::now() - t_bc0).count();

    // Replay all 6 stages committing all 2946/5538 intermediates and verifying
    // commitment-before-challenge on every single relation record!
    const auto t_rep0 = Clock::now();
    std::vector<std::uint8_t> record_stream;
    SingleLayerReplay replay(reg, record_stream, sink,
                             cfg.fault_omit_commit_tid);
    replay.run_all_6_stages(std::move(pre.p_all), std::move(pre.context),
                            std::move(pre.gv), std::move(pre.gqr),
                            std::move(pre.gkr));

    if (reg.next_seq() != reg.schedule().records.size() ||
        reg.next_tid() != reg.schedule().tensors.size()) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "single-layer schedule replay incomplete");
    }
    const double replay_s =
        std::chrono::duration<double>(Clock::now() - t_rep0).count();

    UnitTranscript final_fs = reg.transcript();
    {
        UnitByteWriter rc_w;
        rc_w.write_u32(reg.next_seq());
        final_fs.absorb("summary.record_count", rc_w.buf.data(), rc_w.buf.size());
    }

    UnitLayerRunResult res;
    res.statement_bytes = std::move(stmt_bytes);
    res.statement_sha256 = stmt_hash;
    res.record_stream = std::move(record_stream);
    res.transcript_digest = reg.transcript().digest_hex();
    res.final_transcript_digest = final_fs.state();
    res.committed_tensors = reg.next_tid();
    res.processed_records = reg.next_seq();
    res.witness_s = witness_s;
    res.boundary_commit_s = boundary_commit_s;
    res.replay_s = replay_s;
    return res;
}

void unit_check_rescale_representable_gpu(const FrTensor& in_phys,
                                          uint M,
                                          uint N,
                                          uint scale_s) {
    if (M == 0U || N == 0U || scale_s < 2U || scale_s > kUnitS1FixedPointQ ||
        !unit_is_pow2(scale_s)) {
        throw UnitProofError("ERR_BOUNDS",
                             "invalid rescale shape or power-of-two scale_s");
    }
    const uint Mp = (M == 1U) ? 1U : unit_next_pow2_u32(M);
    const uint Np = std::max<uint>(2U, unit_next_pow2_u32(N));
    const std::uint64_t plane = static_cast<std::uint64_t>(Mp) * Np;
    if (plane > kUnitMaxPhysElems ||
        static_cast<std::uint64_t>(in_phys.size) != plane) {
        throw UnitProofError("ERR_BOUNDS",
                             "rescale input physical tensor size mismatch");
    }
    (void)compute_rescale_decomp(in_phys, M, N, scale_s, true);
}

}  // namespace verilora_gpu
