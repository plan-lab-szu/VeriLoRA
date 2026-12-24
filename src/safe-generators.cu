#include "safe-generators.cuh"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace verilora_gpu {
namespace {

void check_gen_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string("safe_generators: ") + context + ": " +
            cudaGetErrorString(status));
    }
}

template <typename T>
class GenDeviceBuf {
 public:
    GenDeviceBuf(std::size_t count, const char* context) : count_(count) {
        if (count > 0) {
            check_gen_cuda(
                cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)),
                context);
        }
    }
    ~GenDeviceBuf() noexcept {
        if (ptr_) cudaFree(ptr_);
    }
    GenDeviceBuf(const GenDeviceBuf&) = delete;
    GenDeviceBuf& operator=(const GenDeviceBuf&) = delete;
    T* get() const noexcept { return ptr_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }

 private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

__device__ __constant__ std::uint32_t kDevSha256K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

// 2^128 * R mod p, 4 * R mod p, (p + 1) / 4, cofactor h1 (little-endian 32-bit limbs).
__device__ __constant__ Fp_t kDevFpB128Mont = {{
    0xa62b6c9dU, 0x967d3988U, 0xa8eaff4eU, 0x4532383fU,
    0x03310846U, 0x82383087U, 0xd396d7cfU, 0x15efebb5U,
    0xee4e16bcU, 0xfab7cd07U, 0x884e56c4U, 0x02cb5d3aU}};

__device__ __constant__ Fp_t kDevFpFourMont = {{
    0x000cfff3U, 0xaa270000U, 0xfc34000aU, 0x53cc0032U,
    0x6b0a807fU, 0x478fe97aU, 0xe6ba24d7U, 0xb1d37ebeU,
    0xbf78ab2fU, 0x8ec9733bU, 0x3d83de7eU, 0x09d64551U}};

__device__ __constant__ std::uint32_t kDevFpSqrtExp[12] = {
    0xffffeaabU, 0xee7fbfffU, 0xac54ffffU, 0x07aaffffU,
    0x3dac3d89U, 0xd9cc34a8U, 0x3ce144afU, 0xd91dd2e1U,
    0x90d2eb35U, 0x92c6e9edU, 0x8e5ff9a6U, 0x0680447aU};

__device__ __constant__ std::uint32_t kDevCofactorH1[4] = {
    0x0000aaabU, 0x8c00aaabU, 0x5555e156U, 0x396c8c00U};

__device__ inline std::uint32_t dev_rotr32(std::uint32_t x, unsigned n) {
    return (x >> n) | (x << (32U - n));
}

__device__ void dev_sha256(const std::uint8_t* msg, std::uint32_t len,
                           std::uint8_t digest[32]) {
    std::uint32_t h[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    const std::uint64_t bit_len = static_cast<std::uint64_t>(len) * 8ULL;
    const std::uint32_t blocks = (len / 64U) + ((len % 64U) >= 56U ? 2U : 1U);

    for (std::uint32_t block = 0; block < blocks; ++block) {
        std::uint32_t w[64];
        for (unsigned i = 0; i < 16; ++i) w[i] = 0U;
        for (unsigned i = 0; i < 64; ++i) {
            const std::uint32_t off = block * 64U + i;
            std::uint8_t b = 0;
            if (off < len) {
                b = msg[off];
            } else if (off == len) {
                b = 0x80U;
            } else if (off >= blocks * 64U - 8U) {
                b = static_cast<std::uint8_t>(
                    bit_len >> ((blocks * 64U - 1U - off) * 8U));
            }
            w[i / 4U] |= static_cast<std::uint32_t>(b) << (24U - 8U * (i % 4U));
        }
        for (unsigned i = 16; i < 64; ++i) {
            const std::uint32_t s0 =
                dev_rotr32(w[i - 15], 7U) ^ dev_rotr32(w[i - 15], 18U) ^ (w[i - 15] >> 3U);
            const std::uint32_t s1 =
                dev_rotr32(w[i - 2], 17U) ^ dev_rotr32(w[i - 2], 19U) ^ (w[i - 2] >> 10U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], q = h[7];
        for (unsigned i = 0; i < 64; ++i) {
            const std::uint32_t s1 =
                dev_rotr32(e, 6U) ^ dev_rotr32(e, 11U) ^ dev_rotr32(e, 25U);
            const std::uint32_t ch = (e & f) ^ (~e & g);
            const std::uint32_t t1 = q + s1 + ch + kDevSha256K[i] + w[i];
            const std::uint32_t s0 =
                dev_rotr32(a, 2U) ^ dev_rotr32(a, 13U) ^ dev_rotr32(a, 22U);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = s0 + maj;
            q = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += q;
    }

    for (unsigned i = 0; i < 32; ++i) {
        digest[i] = static_cast<std::uint8_t>(h[i / 4U] >> (24U - 8U * (i % 4U)));
    }
}

__device__ inline std::uint32_t dev_read_be32(const std::uint8_t* p) {
    return (static_cast<std::uint32_t>(p[0]) << 24) |
           (static_cast<std::uint32_t>(p[1]) << 16) |
           (static_cast<std::uint32_t>(p[2]) << 8) |
           static_cast<std::uint32_t>(p[3]);
}

__device__ Fp_t dev_fp_from_wide_be64_mont(const std::uint8_t wide[64]) {
    Fp_t acc = blstrs__fp__Fp_ZERO;
    for (int chunk = 0; chunk < 4; ++chunk) {
        Fp_t c = blstrs__fp__Fp_ZERO;
        // Big-endian 16-byte chunk -> 4 little-endian u32 limbs (guaranteed < 2^128 < p).
        c.val[3] = dev_read_be32(wide + chunk * 16 + 0);
        c.val[2] = dev_read_be32(wide + chunk * 16 + 4);
        c.val[1] = dev_read_be32(wide + chunk * 16 + 8);
        c.val[0] = dev_read_be32(wide + chunk * 16 + 12);
        const Fp_t c_mont = blstrs__fp__Fp_mont(c);
        acc = blstrs__fp__Fp_add(blstrs__fp__Fp_mul(acc, kDevFpB128Mont), c_mont);
    }
    return acc;
}

__device__ Fp_t dev_fp_pow_sqrt(Fp_t base_mont) {
    Fp_t acc = blstrs__fp__Fp_ONE;
    for (int limb = 0; limb < 12; ++limb) {
        std::uint32_t w = kDevFpSqrtExp[limb];
        for (unsigned bit = 0; bit < 32; ++bit) {
            if (w & 1U) acc = blstrs__fp__Fp_mul(acc, base_mont);
            base_mont = blstrs__fp__Fp_sqr(base_mont);
            w >>= 1U;
        }
    }
    return acc;
}

__device__ inline bool dev_fp_lt(const Fp_t& a, const Fp_t& b) {
    for (int i = 11; i >= 0; --i) {
        if (a.val[i] != b.val[i]) return a.val[i] < b.val[i];
    }
    return false;
}

__device__ G1Jacobian_t dev_g1_mul_h1(const G1Jacobian_t& base) {
    G1Jacobian_t acc = blstrs__g1__G1Affine_ZERO;
    for (int bit = 127; bit >= 0; --bit) {
        acc = blstrs__g1__G1Affine_double(acc);
        if ((kDevCofactorH1[bit / 32] >> (bit % 32)) & 1U) {
            acc = blstrs__g1__G1Affine_add(acc, base);
        }
    }
    return acc;
}

__global__ void derive_safe_generators_kernel(const char* family_tag,
                                              std::uint32_t family_len,
                                              std::uint64_t start_index,
                                              std::uint32_t count,
                                              G1Jacobian_t* out,
                                              int* failed) {
    const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    // Prefix: "VeriLoRA-G1-Gen-v1|" (19 bytes) + family_tag (<= 128) + "|" + u64_le + "|" + u32_le + "|0"
    std::uint8_t buf[256];
    const char kHeader[19] = {'V','e','r','i','L','o','R','A','-','G','1','-','G','e','n','-','v','1','|'};
    std::uint32_t pos = 0;
    for (std::uint32_t i = 0; i < 19U; ++i) buf[pos++] = static_cast<std::uint8_t>(kHeader[i]);
    for (std::uint32_t i = 0; i < family_len; ++i) buf[pos++] = static_cast<std::uint8_t>(family_tag[i]);
    buf[pos++] = static_cast<std::uint8_t>('|');

    const std::uint64_t index = start_index + static_cast<std::uint64_t>(tid);
    for (int i = 0; i < 8; ++i) {
        buf[pos++] = static_cast<std::uint8_t>((index >> (8 * i)) & 0xffULL);
    }
    buf[pos++] = static_cast<std::uint8_t>('|');
    const std::uint32_t counter_off = pos;
    pos += 4U;
    buf[pos++] = static_cast<std::uint8_t>('|');
    const std::uint32_t suffix_off = pos;
    pos += 1U;
    const std::uint32_t msg_len = pos;

    for (std::uint32_t c = 0; c < (1U << 20); ++c) {
        buf[counter_off + 0] = static_cast<std::uint8_t>(c & 0xffU);
        buf[counter_off + 1] = static_cast<std::uint8_t>((c >> 8) & 0xffU);
        buf[counter_off + 2] = static_cast<std::uint8_t>((c >> 16) & 0xffU);
        buf[counter_off + 3] = static_cast<std::uint8_t>((c >> 24) & 0xffU);

        std::uint8_t wide[64];
        buf[suffix_off] = static_cast<std::uint8_t>('0');
        dev_sha256(buf, msg_len, wide);
        buf[suffix_off] = static_cast<std::uint8_t>('1');
        dev_sha256(buf, msg_len, wide + 32);

        const Fp_t xm = dev_fp_from_wide_be64_mont(wide);
        const Fp_t rhs_m = blstrs__fp__Fp_add(
            blstrs__fp__Fp_mul(blstrs__fp__Fp_sqr(xm), xm), kDevFpFourMont);
        if (blstrs__fp__Fp_eq(rhs_m, blstrs__fp__Fp_ZERO)) continue;

        const Fp_t y0_m = dev_fp_pow_sqrt(rhs_m);
        if (!blstrs__fp__Fp_eq(blstrs__fp__Fp_sqr(y0_m), rhs_m)) continue;

        const Fp_t y0_std = blstrs__fp__Fp_unmont(y0_m);
        const Fp_t neg_y0_std = blstrs__fp__Fp_sub(blstrs__fp__Fp_ZERO, y0_std);
        const Fp_t y_std = dev_fp_lt(y0_std, neg_y0_std) ? y0_std : neg_y0_std;
        const Fp_t y_m = blstrs__fp__Fp_mont(y_std);

        const G1Jacobian_t cand{xm, y_m, blstrs__fp__Fp_ONE};
        const G1Jacobian_t cleared = dev_g1_mul_h1(cand);
        if (blstrs__fp__Fp_eq(cleared.z, blstrs__fp__Fp_ZERO)) continue;

        out[tid] = cleared;
        return;
    }

    atomicExch(failed, 1);
}

}  // namespace

G1TensorJacobian derive_safe_generators_gpu(std::uint16_t suite_id,
                                            const std::string& family_tag,
                                            std::uint64_t start_index,
                                            uint count) {
    if (suite_id != verilora_unit::kGeneratorSuiteSha256TaiCofactorV1) {
        throw verilora_unit::UnitProofError(
            "ERR_UNSUPPORTED_GENERATOR_SUITE",
            "unsupported generator_suite_id=" + std::to_string(suite_id));
    }
    if (family_tag.empty() || family_tag.size() > 128) {
        throw verilora_unit::UnitProofError(
            "ERR_BOUNDS", "safe generator family_tag length out of range");
    }
    if (count > 0 &&
        start_index > std::numeric_limits<std::uint64_t>::max() -
                          static_cast<std::uint64_t>(count - 1)) {
        throw verilora_unit::UnitProofError(
            "ERR_BOUNDS", "safe generator index range overflows uint64");
    }
    G1TensorJacobian out(count);
    if (count == 0) return out;

    GenDeviceBuf<char> dev_family(family_tag.size(), "family cudaMalloc");
    GenDeviceBuf<int> dev_failed(1, "failed flag cudaMalloc");
    check_gen_cuda(
        cudaMemcpy(dev_family.get(), family_tag.data(), family_tag.size(),
                   cudaMemcpyHostToDevice),
        "family cudaMemcpy");
    const int zero_flag = 0;
    check_gen_cuda(
        cudaMemcpy(dev_failed.get(), &zero_flag, sizeof(int),
                   cudaMemcpyHostToDevice),
        "failed init cudaMemcpy");

    constexpr std::uint32_t kThreads = 128U;
    const std::uint32_t grid = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(count) + kThreads - 1ULL) / kThreads);
    derive_safe_generators_kernel<<<grid, kThreads>>>(
        dev_family.get(), static_cast<std::uint32_t>(family_tag.size()),
        start_index, count, out.gpu_data, dev_failed.get());
    check_gen_cuda(cudaGetLastError(), "derive_safe_generators_kernel launch");
    check_gen_cuda(cudaDeviceSynchronize(),
                   "derive_safe_generators_kernel synchronize");

    int host_failed = 0;
    check_gen_cuda(
        cudaMemcpy(&host_failed, dev_failed.get(), sizeof(int),
                   cudaMemcpyDeviceToHost),
        "failed readback cudaMemcpy");
    if (host_failed != 0) {
        throw verilora_unit::UnitProofError(
            "ERR_GENERATOR_DERIVATION",
            "GPU retry counter exhausted for " + family_tag);
    }
    return out;
}

G1Jacobian_t derive_safe_generator_gpu(std::uint16_t suite_id,
                                       const std::string& family_tag,
                                       std::uint64_t index) {
    G1TensorJacobian single = derive_safe_generators_gpu(
        suite_id, family_tag, index, 1);
    return single(0);
}

verilora_unit::UnitG1Affine g1_jacobian_to_unit_affine_checked(
    const G1Jacobian_t& point) {
    return verilora_unit::g1_from_mont_jacobian_checked(
        point.x.val, point.y.val, point.z.val);
}

G1Jacobian_t unit_affine_to_g1_jacobian(
    const verilora_unit::UnitG1Affine& point) {
    G1Jacobian_t out{};
    verilora_unit::g1_to_mont_jacobian(point, out.x.val, out.y.val, out.z.val);
    return out;
}

verilora_unit::UnitFr fr_to_unit_fr_checked(const Fr_t& value) {
    verilora_unit::UnitFr out{};
    for (std::size_t i = 0; i < 8; ++i) out.limbs[i] = value.val[i];
    if (!verilora_unit::fr_is_canonical(out)) {
        throw verilora_unit::UnitProofError(
            "ERR_NONCANONICAL_FR", "GPU Fr_t value >= modulus r");
    }
    return out;
}

Fr_t unit_fr_to_fr(const verilora_unit::UnitFr& value) {
    Fr_t out{};
    for (std::size_t i = 0; i < 8; ++i) out.val[i] = value.limbs[i];
    return out;
}

}  // namespace verilora_gpu
