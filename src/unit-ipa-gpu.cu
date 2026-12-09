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

template <typename T>
class IpaDeviceBuf {
 public:
    IpaDeviceBuf(std::size_t count, const char* context) : count_(count) {
        if (count > 0U) {
            check_ipa_cuda(
                cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)),
                context);
        }
    }
    ~IpaDeviceBuf() noexcept {
        if (ptr_) cudaFree(ptr_);
    }
    IpaDeviceBuf(const IpaDeviceBuf&) = delete;
    IpaDeviceBuf& operator=(const IpaDeviceBuf&) = delete;
    T* get() const noexcept { return ptr_; }

 private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

constexpr uint kIpaPippWinBits = 3U;
constexpr uint kIpaPippBuckets = (1U << kIpaPippWinBits) - 1U;  // 7
constexpr uint kIpaPippWindows = 85U;  // 85 * 3 = 255 bits (r < 2^255)
constexpr uint kIpaPippBlock = 32U;
constexpr uint kIpaReduceBlock = 128U;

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

__global__ void unit_ipa_expand_scalars_kernel(const Fr_t* a,
                                               const Fr_t* s,
                                               Fr_t* sc_l,
                                               Fr_t* sc_r,
                                               uint half_w,
                                               uint nh_shift) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= half_w) return;
    const uint nh = 1U << nh_shift;
    const uint m = idx >> nh_shift;
    const uint i = idx & (nh - 1U);
    const Fr_t sm_mont = blstrs__scalar__Scalar_mont(s[m]);
    sc_l[idx] = blstrs__scalar__Scalar_mul(sm_mont, a[i]);
    sc_r[idx] = blstrs__scalar__Scalar_mul(sm_mont, a[nh + i]);
}

__global__ void unit_ipa_pippenger_w3_smem_lr_kernel(const G1Jacobian_t* g_col,
                                                     const Fr_t* sc_l,
                                                     const Fr_t* sc_r,
                                                     G1Jacobian_t* grp_win,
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

    // 32 * 7 * 144 B = 32,256 B per block; each thread exclusively owns its
    // own row smem_bkt[tid][0..6], so no cross-thread synchronization is needed.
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
    const uint bit_off = win * kIpaPippWinBits;
    const uint limb = bit_off >> 5;
    const uint shift = bit_off & 31U;
    const uint nh = 1U << nh_shift;
    const uint nh_mask = nh - 1U;
    const Fp_t fp_one = blstrs__fp__Fp_ONE;

    for (uint idx = start; idx < end; ++idx) {
        const Fr_t sv = sc[idx];
        uint bits = sv.val[limb] >> shift;
        if (shift > 29U && limb < 7U) {
            bits |= sv.val[limb + 1U] << (32U - shift);
        }
        const uint digit = bits & 7U;
        if (digit == 0U) continue;
        const uint m = idx >> nh_shift;
        const uint i = idx & nh_mask;
        const uint g_idx = (((m << 1) | (is_r ^ 1U)) << nh_shift) | i;
        const G1Jacobian_t g = g_col[g_idx];
        const uint bi = digit - 1U;
        if (blstrs__fp__Fp_eq(g.z, fp_one)) {
            const G1Affine_t ga{g.x, g.y};
            smem_bkt[tid][bi] = blstrs__g1__G1Affine_add_mixed(smem_bkt[tid][bi], ga);
        } else {
            smem_bkt[tid][bi] = blstrs__g1__G1Affine_add(smem_bkt[tid][bi], g);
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
    grp_win[out_idx] = win_sum;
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
    G1Jacobian_t acc = p;
    for (int bit = msb - 1; bit >= 0; --bit) {
        acc = blstrs__g1__G1Affine_double(acc);
        if ((s.val[bit >> 5] >> (bit & 31)) & 1U) {
            acc = blstrs__g1__G1Affine_add(acc, p);
        }
    }
    return negate ? dev_g1_neg_canonical(acc) : acc;
}

__global__ void unit_commit_chunk_scale_kernel(const G1Jacobian_t* g_col,
                                               const Fr_t* chunk_scalars,
                                               G1Jacobian_t* out_scaled,
                                               uint chunk_rows,
                                               uint cols) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(chunk_rows) * static_cast<std::size_t>(cols);
    if (gid >= total) return;
    const uint col = static_cast<uint>(gid % cols);
    out_scaled[gid] = dev_g1_mul_subgroup_fast(g_col[col], chunk_scalars[gid]);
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
    // Chunk row commitments to cap temporary GPU G1Jacobian buffer at ~150 MiB
    // (1M G1Jacobian_t = 144 MiB) even for 4096x16384 or 16384x4096 matrices.
    constexpr std::uint64_t kMaxChunkElems = 1ULL << 20;
    uint chunk_rows = static_cast<uint>(
        std::max<std::uint64_t>(1ULL, kMaxChunkElems / static_cast<std::uint64_t>(cols)));
    if (chunk_rows > rows) chunk_rows = rows;

    std::vector<G1Jacobian_t> host_jac(rows);
    G1TensorJacobian scaled_buf(chunk_rows * cols);
    for (uint row_off = 0; row_off < rows; row_off += chunk_rows) {
        const uint cur_rows = std::min(chunk_rows, rows - row_off);
        const std::uint64_t cur_elems =
            static_cast<std::uint64_t>(cur_rows) * static_cast<std::uint64_t>(cols);
        const Fr_t* chunk_ptr =
            tensor.gpu_data +
            static_cast<std::size_t>(row_off) * static_cast<std::size_t>(cols);
        std::unique_ptr<G1TensorJacobian> tail_buf;
        G1TensorJacobian* active_buf = &scaled_buf;
        if (cur_rows != chunk_rows) {
            tail_buf.reset(new G1TensorJacobian(static_cast<uint>(cur_elems)));
            active_buf = tail_buf.get();
        }
        unit_commit_chunk_scale_kernel<<<ipa_grid(static_cast<uint>(cur_elems)), 256>>>(
            G_col.gpu_data, chunk_ptr, active_buf->gpu_data, cur_rows, cols);
        check_ipa_cuda(cudaGetLastError(), "commit_rows chunk scale launch");
        check_ipa_cuda(cudaDeviceSynchronize(), "commit_rows chunk scale sync");

        G1TensorJacobian row_jac = active_buf->rowwise_sum(cur_rows, cols);
        check_ipa_cuda(
            cudaMemcpy(host_jac.data() + row_off, row_jac.gpu_data,
                       static_cast<std::size_t>(cur_rows) * sizeof(G1Jacobian_t),
                       cudaMemcpyDeviceToHost),
            "commit_rows chunk readback");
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

    // Step 1: Fold rows on GPU to build a^(0) of length cols, then copy to host.
    const uint half_w = cols >> 1;
    const uint num_groups =
        std::min<uint>(512U, std::max<uint>(1U, (half_w + 15U) / 16U));
    IpaDeviceBuf<Fr_t> d_a(cols, "ipa d_a cudaMalloc");
    IpaDeviceBuf<Fr_t> d_s(half_w, "ipa d_s cudaMalloc");
    IpaDeviceBuf<Fr_t> d_sc_l(half_w, "ipa d_sc_l cudaMalloc");
    IpaDeviceBuf<Fr_t> d_sc_r(half_w, "ipa d_sc_r cudaMalloc");
    IpaDeviceBuf<G1Jacobian_t> d_grp_win(
        static_cast<std::size_t>(2U) * static_cast<std::size_t>(num_groups) *
            static_cast<std::size_t>(kIpaPippWindows),
        "ipa d_grp_win cudaMalloc");
    IpaDeviceBuf<G1Jacobian_t> d_win_out(
        static_cast<std::size_t>(2U) * static_cast<std::size_t>(kIpaPippWindows),
        "ipa d_win_out cudaMalloc");

    std::vector<Fr_t> a_fr(cols);
    if (rows == 1) {
        check_ipa_cuda(
            cudaMemcpy(a_fr.data(), tensor.gpu_data,
                       static_cast<std::size_t>(cols) * sizeof(Fr_t),
                       cudaMemcpyDeviceToHost),
            "a0 single-row readback");
    } else {
        const std::vector<UnitFr> w_row_unit = verilora_unit::unit_mle_weights(p_row);
        std::vector<Fr_t> w_row_fr(rows);
        for (uint r = 0; r < rows; ++r) w_row_fr[r] = unit_fr_to_fr(w_row_unit[r]);
        FrTensor w_row_dev(rows, w_row_fr.data());
        unit_ipa_fold_rows_kernel<<<ipa_grid(cols), 256>>>(
            tensor.gpu_data, w_row_dev.gpu_data, d_a.get(), rows, cols);
        check_ipa_cuda(cudaGetLastError(), "fold_rows launch");
        check_ipa_cuda(
            cudaMemcpy(a_fr.data(), d_a.get(),
                       static_cast<std::size_t>(cols) * sizeof(Fr_t),
                       cudaMemcpyDeviceToHost),
            "a0 folded readback");
    }

    std::vector<UnitFr> a_cur(cols);
    for (uint j = 0; j < cols; ++j) {
        a_cur[j] = fr_to_unit_fr_checked(a_fr[j]);
    }

    // Step 2: Build column weights b^(0) = eq(p_col, j) and compute claim = <a^(0), b^(0)>.
    std::vector<UnitFr> b_cur = verilora_unit::unit_mle_weights(p_col);
    UnitFr claim = verilora_unit::fr_zero();
    for (uint j = 0; j < cols; ++j) {
        claim = verilora_unit::fr_add(claim, verilora_unit::fr_mul(a_cur[j], b_cur[j]));
    }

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

    // Step 4: Unfolded Bulletproofs IPA rounds using on-chip window-3 GPU
    // Pippenger against the fixed generator basis G_col[0..cols-1].
    UnitIpaProof proof{};
    proof.claim = claim;
    proof.L.resize(d);
    proof.R.resize(d);

    std::vector<UnitFr> s_cur(1, verilora_unit::fr_one());
    std::vector<Fr_t> s_fr(half_w);
    std::vector<G1Jacobian_t> host_wins(2U * kIpaPippWindows);
    std::vector<verilora_unit::UnitMontJacobian> win_l(kIpaPippWindows);
    std::vector<verilora_unit::UnitMontJacobian> win_r(kIpaPippWindows);

    const uint pipp_threads = 2U * num_groups * kIpaPippWindows;
    const uint pipp_grid = (pipp_threads + kIpaPippBlock - 1U) / kIpaPippBlock;

    for (std::size_t k = 0; k < d; ++k) {
        const uint nh_shift = static_cast<uint>(d - 1U - k);
        const uint nh = 1U << nh_shift;
        const uint m_len = 1U << static_cast<uint>(k);
        const uint cur_len = nh << 1;

        for (uint j = 0; j < cur_len; ++j) a_fr[j] = unit_fr_to_fr(a_cur[j]);
        for (uint m = 0; m < m_len; ++m) s_fr[m] = unit_fr_to_fr(s_cur[m]);

        check_ipa_cuda(
            cudaMemcpy(d_a.get(), a_fr.data(),
                       static_cast<std::size_t>(cur_len) * sizeof(Fr_t),
                       cudaMemcpyHostToDevice),
            "ipa round a H2D");
        check_ipa_cuda(
            cudaMemcpy(d_s.get(), s_fr.data(),
                       static_cast<std::size_t>(m_len) * sizeof(Fr_t),
                       cudaMemcpyHostToDevice),
            "ipa round s H2D");

        unit_ipa_expand_scalars_kernel<<<ipa_grid(half_w), 256>>>(
            d_a.get(), d_s.get(), d_sc_l.get(), d_sc_r.get(), half_w, nh_shift);
        check_ipa_cuda(cudaGetLastError(), "expand_scalars launch");

        unit_ipa_pippenger_w3_smem_lr_kernel<<<pipp_grid, kIpaPippBlock>>>(
            G_col.gpu_data, d_sc_l.get(), d_sc_r.get(), d_grp_win.get(),
            half_w, nh_shift, num_groups);
        check_ipa_cuda(cudaGetLastError(), "pippenger_w3_smem_lr launch");

        unit_ipa_reduce_w3_windows_kernel<<<2U * kIpaPippWindows, kIpaReduceBlock>>>(
            d_grp_win.get(), d_win_out.get(), num_groups);
        check_ipa_cuda(cudaGetLastError(), "reduce_w3_windows launch");

        // Overlap scalar inner products cL, cR on CPU while GPU runs the MSM.
        UnitFr cL = verilora_unit::fr_zero();
        UnitFr cR = verilora_unit::fr_zero();
        for (uint i = 0; i < nh; ++i) {
            cL = verilora_unit::fr_add(cL, verilora_unit::fr_mul(a_cur[i], b_cur[nh + i]));
            cR = verilora_unit::fr_add(cR, verilora_unit::fr_mul(a_cur[nh + i], b_cur[i]));
        }

        check_ipa_cuda(
            cudaMemcpy(host_wins.data(), d_win_out.get(),
                       static_cast<std::size_t>(2U * kIpaPippWindows) *
                           sizeof(G1Jacobian_t),
                       cudaMemcpyDeviceToHost),
            "ipa round windows D2H");

        for (uint win = 0; win < kIpaPippWindows; ++win) {
            const G1Jacobian_t& wl = host_wins[win];
            const G1Jacobian_t& wr = host_wins[kIpaPippWindows + win];
            for (std::size_t limb = 0; limb < 12; ++limb) {
                win_l[win].x[limb] = wl.x.val[limb];
                win_l[win].y[limb] = wl.y.val[limb];
                win_l[win].z[limb] = wl.z.val[limb];
                win_r[win].x[limb] = wr.x.val[limb];
                win_r[win].y[limb] = wr.y.val[limb];
                win_r[win].z[limb] = wr.z.val[limb];
            }
        }
        const UnitG1Affine gL_sum =
            verilora_unit::g1_combine_mont_jacobian_windows_checked(
                win_l.data(), kIpaPippWindows, kIpaPippWinBits);
        const UnitG1Affine gR_sum =
            verilora_unit::g1_combine_mont_jacobian_windows_checked(
                win_r.data(), kIpaPippWindows, kIpaPippWinBits);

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

        std::vector<UnitFr> a_next(nh);
        std::vector<UnitFr> b_next(nh);
        for (uint i = 0; i < nh; ++i) {
            a_next[i] = verilora_unit::fr_add(
                verilora_unit::fr_mul(xk, a_cur[i]),
                verilora_unit::fr_mul(xinv, a_cur[nh + i]));
            b_next[i] = verilora_unit::fr_add(
                verilora_unit::fr_mul(xinv, b_cur[i]),
                verilora_unit::fr_mul(xk, b_cur[nh + i]));
        }
        a_cur = std::move(a_next);
        b_cur = std::move(b_next);

        if (k + 1U < d) {
            std::vector<UnitFr> s_next(static_cast<std::size_t>(m_len) * 2U);
            for (uint m = 0; m < m_len; ++m) {
                s_next[static_cast<std::size_t>(2U * m)] =
                    verilora_unit::fr_mul(s_cur[m], xinv);
                s_next[static_cast<std::size_t>(2U * m + 1U)] =
                    verilora_unit::fr_mul(s_cur[m], xk);
            }
            s_cur = std::move(s_next);
        }
    }

    proof.a_final = a_cur[0];
    fs.absorb_fr(prefix + ".ipa.a", proof.a_final);
    return proof;
}

}  // namespace verilora_gpu
